import torch
import torch.nn as nn


class GatedFusion(nn.Module):

    def __init__(self, hidden_dim=768):
        super(GatedFusion, self).__init__()

        self.text_adapter = nn.Linear(hidden_dim, hidden_dim)
        self.vision_adapter = nn.Linear(hidden_dim, hidden_dim)
        self.gate = nn.Linear(hidden_dim * 3, 1)
        self.out_proj = nn.Linear(hidden_dim * 3, hidden_dim)

    def forward(self, text_feature, vision_feature, text_incongruity_hint=None):
        if text_incongruity_hint is None:
            text_incongruity_hint = torch.zeros_like(text_feature)

        adapted_text = self.text_adapter(text_feature + text_incongruity_hint)
        adapted_vision = self.vision_adapter(vision_feature)

        gate_input = torch.cat([adapted_text, adapted_vision, text_incongruity_hint], dim=-1)

        alpha = torch.sigmoid(self.gate(gate_input))

        fused = alpha * adapted_text + (1 - alpha) * adapted_vision
        fused = self.out_proj(torch.cat([fused, text_feature, vision_feature], dim=-1))

        return fused, alpha
