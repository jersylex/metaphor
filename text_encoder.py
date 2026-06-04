import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, XLMRobertaForMaskedLM, XLMRobertaModel


language_model = "/data/lyx/model/xlm-roberta-base/models--xlm-roberta-base/snapshots/e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"


class SemanticIncongruityEncoder(nn.Module):
    """
    Text encoder that models shift-based intra-text and cross-modal incongruity:
    1) semantic shift between a real token and its MLM-based contextual expectation
    2) cross-modal shift between a text token and its nearest ViT image region
    """

    def __init__(
        self,
        top_k=5,
        lambda_shift=0.5,
        lambda_cross_shift=0.35,
        score_eps=1e-8,
        **_,
    ):
        super(SemanticIncongruityEncoder, self).__init__()

        self.top_k = top_k
        self.lambda_shift = lambda_shift
        self.lambda_cross_shift = lambda_cross_shift
        self.score_eps = score_eps

        self.tokenizer = AutoTokenizer.from_pretrained(language_model)
        self.encoder = XLMRobertaModel.from_pretrained(language_model)
        self.mlm = XLMRobertaForMaskedLM.from_pretrained(language_model)

        hidden_size = self.encoder.config.hidden_size

        self.feature_proj = nn.Linear(hidden_size + 2, hidden_size)
        self.pool_scorer = nn.Linear(hidden_size, 1)
        self.fusion_hint_proj = nn.Sequential(
            nn.Linear(4, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.Tanh(),
        )
        self.last_incongruity_outputs = {}

        self.register_buffer(
            "special_token_ids",
            torch.tensor(sorted(set(self.tokenizer.all_special_ids)), dtype=torch.long),
            persistent=False,
        )

    def build_content_mask(self, input_ids, attention_mask):
        content_mask = attention_mask.bool()
        for token_id in self.special_token_ids.tolist():
            content_mask &= input_ids.ne(token_id)
        return content_mask

    def compute_semantic_shift(self, input_ids, attention_mask, token_embeddings, content_mask):
        batch_size, seq_len, _ = token_embeddings.shape
        semantic_shifts = token_embeddings.new_zeros(batch_size, seq_len)

        if self.tokenizer.mask_token_id is None:
            raise ValueError("Tokenizer must provide a mask_token_id for semantic shift modeling.")

        for position in range(seq_len):
            valid_rows = content_mask[:, position]
            if not valid_rows.any():
                continue

            masked_input = input_ids.clone()
            masked_input[valid_rows, position] = self.tokenizer.mask_token_id

            outputs = self.mlm(
                input_ids=masked_input,
                attention_mask=attention_mask,
            )

            logits = outputs.logits[valid_rows, position, :]
            topk = torch.topk(logits, self.top_k, dim=-1).indices

            expected_embeddings = self.encoder.embeddings.word_embeddings(topk).mean(dim=1)
            real_embedding = token_embeddings[valid_rows, position, :]

            cosine = F.cosine_similarity(real_embedding, expected_embeddings, dim=-1, eps=self.score_eps)
            semantic_shifts[valid_rows, position] = 1 - cosine

        return semantic_shifts

    def compute_cross_modal_tension(self, token_embeddings, image_regions, content_mask, region_mask=None):
        if image_regions is None:
            zeros = token_embeddings.new_zeros(token_embeddings.size()[:2])
            return zeros

        if region_mask is None:
            region_mask = torch.ones(
                image_regions.size(0),
                image_regions.size(1),
                dtype=torch.bool,
                device=image_regions.device,
            )

        text_norm = F.normalize(token_embeddings, p=2, dim=-1, eps=self.score_eps)
        image_norm = F.normalize(image_regions, p=2, dim=-1, eps=self.score_eps)
        cosine_similarity = torch.matmul(text_norm, image_norm.transpose(1, 2))

        valid_region_mask = region_mask.unsqueeze(1)
        masked_cosine = cosine_similarity.masked_fill(~valid_region_mask, -1.0)
        best_similarity, best_region_idx = masked_cosine.max(dim=-1)
        gathered_regions = torch.gather(
            image_norm,
            dim=1,
            index=best_region_idx.unsqueeze(-1).expand(-1, -1, image_norm.size(-1)),
        )

        cross_shift = 1 - F.cosine_similarity(text_norm, gathered_regions, dim=-1, eps=self.score_eps)

        valid_mask = content_mask.to(cross_shift.dtype)
        return cross_shift * valid_mask

    def incongruity_aware_pooling(self, token_features, content_mask, incongruity_score):
        base_score = self.pool_scorer(token_features).squeeze(-1)
        masked_score = (base_score + incongruity_score).masked_fill(~content_mask, -1e4)
        attention = torch.softmax(masked_score, dim=-1)
        attention = attention * content_mask.to(attention.dtype)
        attention = attention / attention.sum(dim=-1, keepdim=True).clamp(min=self.score_eps)
        text_feature = torch.sum(token_features * attention.unsqueeze(-1), dim=1)
        return text_feature, attention

    def build_fusion_hint(
        self,
        semantic_shift,
        cross_shift,
        content_mask,
    ):
        valid_mask = content_mask.to(semantic_shift.dtype)
        token_count = valid_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)

        score_list = [
            semantic_shift,
            cross_shift,
        ]
        mean_stats = [(score * valid_mask).sum(dim=-1, keepdim=True) / token_count for score in score_list]
        max_stats = [score.masked_fill(~content_mask, 0.0).max(dim=-1, keepdim=True).values for score in score_list]

        stats = torch.cat(mean_stats + max_stats, dim=-1)
        fusion_hint = self.fusion_hint_proj(stats)
        return fusion_hint, stats

    def forward(self, input_ids, attention_mask, image_regions=None, region_mask=None):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        token_embeddings = outputs.last_hidden_state

        content_mask = self.build_content_mask(input_ids, attention_mask)

        semantic_shift = self.compute_semantic_shift(
            input_ids,
            attention_mask,
            token_embeddings,
            content_mask,
        )
        cross_shift = self.compute_cross_modal_tension(
            token_embeddings,
            image_regions,
            content_mask,
            region_mask=region_mask,
        )

        incongruity_score = (
            self.lambda_shift * semantic_shift
            + self.lambda_cross_shift * cross_shift
        )
        incongruity_score = incongruity_score * content_mask.to(incongruity_score.dtype)

        scalar_features = torch.cat(
            [
                semantic_shift.unsqueeze(-1),
                cross_shift.unsqueeze(-1),
            ],
            dim=-1,
        )

        token_features = torch.cat([token_embeddings, scalar_features], dim=-1)
        token_features = self.feature_proj(token_features)

        text_feature, attention_weights = self.incongruity_aware_pooling(
            token_features,
            content_mask,
            incongruity_score,
        )
        fusion_hint, fusion_hint_stats = self.build_fusion_hint(
            semantic_shift,
            cross_shift,
            content_mask,
        )

        self.last_incongruity_outputs = {
            "semantic_shift": semantic_shift,
            "cross_shift": cross_shift,
            "text_incongruity": incongruity_score,
            "token_attention": attention_weights,
            "content_mask": content_mask,
            "fusion_hint": fusion_hint,
            "fusion_hint_stats": fusion_hint_stats,
        }
        return text_feature
