import torch
import torch.nn as nn

from text_encoder import SemanticIncongruityEncoder
from vision_encoder import VisionEncoder
from fusion import GatedFusion
from concept_encoder import ConceptEncoder
from transformers import ViTModel


vision_model = "/data/lyx/model/vit-base-patch16-224"


class MetaphorDetectionModel(nn.Module):
    def __init__(self, hidden_dim=768, num_classes=2, text_encoder_kwargs=None):
        super(MetaphorDetectionModel, self).__init__()

        self.text_encoder = SemanticIncongruityEncoder(**(text_encoder_kwargs or {}))
        self.concept_encoder = ConceptEncoder(hidden_dim)

        vit = ViTModel.from_pretrained(vision_model)
        self.vision_encoder = VisionEncoder(vit, hidden_dim)

        self.fusion = GatedFusion(hidden_dim)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(
        self,
        input_ids,
        attention_mask,
        image_frcnn,
        image_vit,
        concept_input_ids=None,
        concept_attention_mask=None,
    ):
        vision_feature, image_regions, region_mask = self.vision_encoder(image_frcnn, image_vit)
        concept_feature = self.concept_encoder(concept_input_ids, concept_attention_mask)

        text_feature = self.text_encoder(
            input_ids,
            attention_mask,
            image_regions=image_regions,
            region_mask=region_mask,
        )
        incongruity_outputs = getattr(self.text_encoder, "last_incongruity_outputs", {})
        fusion_hint = incongruity_outputs.get("fusion_hint")

        fused_feature, alpha = self.fusion(
            text_feature,
            vision_feature,
            text_incongruity_hint=fusion_hint,
            concept_feature=concept_feature,
        )
        logits = self.classifier(fused_feature)

        return logits, alpha, incongruity_outputs
