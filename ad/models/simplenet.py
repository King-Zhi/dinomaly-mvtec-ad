"""Per-category SimpleNet (CVPR 2023) implementation for compliant comparison."""

from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleNetModel(nn.Module):
    """Frozen WideResNet-50 backbone + trainable Feature Adapter + MLP Discriminator."""

    def __init__(
        self,
        backbone_name: str = "wide_resnet50_2",
        img_size: int = 256,
        pretrained: bool = True,
        noise_std: float = 0.015,
        th_pos: float = 0.5,
        th_neg: float = -0.5,
    ) -> None:
        super().__init__()
        self.img_size = int(img_size)
        self.noise_std = float(noise_std)
        self.th_pos = float(th_pos)
        self.th_neg = float(th_neg)

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(2, 3),
        )
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()

        feat_dim = 512 + 1024  # layer2 + layer3
        self.pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        self.adapter = nn.Linear(feat_dim, feat_dim, bias=True)
        self.discriminator = nn.Sequential(
            nn.Linear(feat_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(1024, 1),
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        return {
            "adapter": self.adapter.state_dict(),
            "discriminator": self.discriminator.state_dict(),
        }

    def load_trainable_state_dict(self, state: dict[str, dict[str, torch.Tensor]]) -> None:
        self.adapter.load_state_dict(state["adapter"])
        self.discriminator.load_state_dict(state["discriminator"])

    def _extract_patch_features(self, images: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        with torch.no_grad():
            f2, f3 = self.backbone(images)
            f2 = self.pool(f2)
            f3 = self.pool(f3)
            target_hw = (f2.shape[2], f2.shape[3])
            f3_up = F.interpolate(f3, size=target_hw, mode="bilinear", align_corners=False)
            cat_feat = torch.cat([f2, f3_up], dim=1)  # [B, 1536, H, W]

        bsz, dim, h_f, w_f = cat_feat.shape
        tokens = cat_feat.permute(0, 2, 3, 1).reshape(bsz * h_f * w_f, dim)
        adapted = self.adapter(tokens)
        return adapted, h_f, w_f

    def compute_loss(self, images: torch.Tensor, step: int = 0) -> torch.Tensor:
        del step
        true_feats, _, _ = self._extract_patch_features(images)
        noise = torch.randn_like(true_feats) * self.noise_std
        fake_feats = true_feats + noise

        all_feats = torch.cat([true_feats, fake_feats], dim=0)
        all_scores = self.discriminator(all_feats).float().squeeze(-1)
        n_true = true_feats.shape[0]
        scores_true = all_scores[:n_true]
        scores_fake = all_scores[n_true:]

        true_loss = torch.clamp(self.th_pos - scores_true, min=0.0)
        fake_loss = torch.clamp(scores_fake - self.th_neg, min=0.0)
        return true_loss.mean() + fake_loss.mean()

    @torch.no_grad()
    def predict_anomaly_map(self, images: torch.Tensor) -> torch.Tensor:
        """Higher value means more anomalous (`-discriminator_score`)."""
        bsz = images.shape[0]
        feats, h_f, w_f = self._extract_patch_features(images)
        logits = -self.discriminator(feats).float().squeeze(-1)
        return logits.reshape(bsz, h_f, w_f)
