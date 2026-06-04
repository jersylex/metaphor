from torchvision import models
import torch
import torch.nn as nn


class VisionEncoder(nn.Module):
    def __init__(self, vit, hidden_dim=768):
        super(VisionEncoder, self).__init__()

        self.faster_rcnn = models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
        self.vit = vit

        self.linear_box = nn.Linear(4, 1024)
        self.linear_pos = nn.Linear(4, 12544)
        self.frcnn_fc = nn.Linear(2048, hidden_dim)
        self.out_fc = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, image_frcnn, image_vit):
        self.faster_rcnn.eval()

        detections = self.faster_rcnn(image_frcnn)
        batch_features = []

        for det in detections:
            boxes = det["boxes"]
            device = image_frcnn.device

            if boxes.shape[0] == 0:
                img_feat = torch.zeros(self.out_fc.in_features, device=device)
            else:
                box_feat = self.linear_box(boxes)
                pos_feat = self.linear_pos(boxes)

                obj_feat = self.faster_rcnn.roi_heads.box_head.fc7(box_feat)
                pos_embed = self.faster_rcnn.roi_heads.box_head.fc6(pos_feat)

                region_features = torch.cat([obj_feat, pos_embed], dim=1)
                region_features = self.frcnn_fc(region_features)
                img_feat = region_features.mean(dim=0)

            batch_features.append(img_feat)

        updated_features = torch.stack(batch_features, dim=0)

        vit_outputs = self.vit(pixel_values=image_vit)
        pool_output = vit_outputs.pooler_output

        # Use ViT patch tokens as image regions for token-level cross-modal scoring.
        patch_features = vit_outputs.last_hidden_state[:, 1:, :]
        patch_mask = torch.ones(
            patch_features.size(0),
            patch_features.size(1),
            dtype=torch.bool,
            device=patch_features.device,
        )

        img_combined = pool_output + updated_features
        vision_feature = self.out_fc(img_combined)

        return vision_feature, patch_features, patch_mask
