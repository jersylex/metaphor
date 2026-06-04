import torch
import torch.nn as nn
from transformers import XLMRobertaModel


language_model = "/data/lyx/model/xlm-roberta-base/models--xlm-roberta-base/snapshots/e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"


class ConceptEncoder(nn.Module):
    """
    Encodes explicit visual concepts, such as Qwen3-VL image captions, into the
    same hidden space as the text and vision branches.
    """

    def __init__(self, hidden_dim=768):
        super(ConceptEncoder, self).__init__()
        self.encoder = XLMRobertaModel.from_pretrained(language_model)
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
        )

    def forward(self, concept_input_ids=None, concept_attention_mask=None):
        if concept_input_ids is None or concept_attention_mask is None:
            return None

        outputs = self.encoder(
            input_ids=concept_input_ids,
            attention_mask=concept_attention_mask,
        )
        hidden_states = outputs.last_hidden_state
        mask = concept_attention_mask.unsqueeze(-1).to(hidden_states.dtype)
        pooled = (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.proj(pooled)
