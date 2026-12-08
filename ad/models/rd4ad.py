"""Per-category RD4AD (Reverse Distillation, CVPR 2022) implementation."""

from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv3x3(in_c: int, out_c: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=False)


def _deconv2x2(in_c: int, out_c: int) -> nn.ConvTranspose2d:
    return nn.ConvTranspose2d(in_c, out_c, kernel_size=2, stride=2, bias=False)


class ReverseBottleneckBlock(nn.Module):
    """Symmetric reverse ResNet bottleneck block optionally upsampling spatial resolution by 2x."""

    expansion: int = 4

    def __init__(self, in_planes: int, planes: int, upsample: bool = False) -> None:
        super().__init__()
        out_planes = planes * self.expansion
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        if upsample:
            self.conv2 = _deconv2x2(planes, planes)
        else:
            self.conv2 = _conv3x3(planes, planes, stride=1)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, out_planes, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)

        if upsample or in_planes != out_planes:
            layers = [
                _deconv2x2(in_planes, out_planes)
                if upsample
                else nn.Conv2d(in_planes, out_planes, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_planes),
            ]
            self.shortcut = nn.Sequential(*layers)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return self.relu(out + identity)


class OCEBottleneck(nn.Module):
    """One-Class Embedding (OCBE): multi-scale feature fusion + compact bottleneck."""

    def __init__(self) -> None:
        super().__init__()
        self.down1 = nn.Sequential(
            _conv3x3(256, 512, stride=2),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            _conv3x3(512, 1024, stride=2),
            nn.BatchNorm2d(1024),
            nn.ReLU(inplace=True),
        )
        self.down2 = nn.Sequential(
            _conv3x3(512, 1024, stride=2),
            nn.BatchNorm2d(1024),
            nn.ReLU(inplace=True),
        )
        self.down3 = nn.Sequential(
            _conv3x3(1024, 1024, stride=1),
            nn.BatchNorm2d(1024),
            nn.ReLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(3072, 2048, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(2048),
            nn.ReLU(inplace=True),
            nn.Conv2d(2048, 2048, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(2048),
            nn.ReLU(inplace=True),
        )

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        f1, f2, f3 = feats
        fused = torch.cat([self.down1(f1), self.down2(f2), self.down3(f3)], dim=1)
        return self.fuse(fused)


class ReverseResNetDecoder(nn.Module):
    """Symmetric reverse WideResNet-50 decoder restoring 3 teacher scales."""

    def __init__(self) -> None:
        super().__init__()
        self.stage3 = nn.Sequential(
            ReverseBottleneckBlock(2048, 256, upsample=True),
            ReverseBottleneckBlock(1024, 256, upsample=False),
            ReverseBottleneckBlock(1024, 256, upsample=False),
        )
        self.stage2 = nn.Sequential(
            ReverseBottleneckBlock(1024, 128, upsample=True),
            ReverseBottleneckBlock(512, 128, upsample=False),
            ReverseBottleneckBlock(512, 128, upsample=False),
        )
        self.stage1 = nn.Sequential(
            ReverseBottleneckBlock(512, 64, upsample=True),
            ReverseBottleneckBlock(256, 64, upsample=False),
            ReverseBottleneckBlock(256, 64, upsample=False),
        )

    def forward(self, z: torch.Tensor) -> list[torch.Tensor]:
        d3 = self.stage3(z)
        d2 = self.stage2(d3)
        d1 = self.stage1(d2)
        return [d1, d2, d3]


class RD4ADModel(nn.Module):
    """Frozen WideResNet-50 teacher + trainable OCBE bottleneck + reverse decoder."""

    def __init__(
        self,
        backbone_name: str = "wide_resnet50_2",
        img_size: int = 256,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.img_size = int(img_size)
        self.teacher = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(1, 2, 3),
        )
        for p in self.teacher.parameters():
            p.requires_grad = False
        self.teacher.eval()

        self.bn = OCEBottleneck()
        self.decoder = ReverseResNetDecoder()

    def train(self, mode: bool = True):
        super().train(mode)
        self.teacher.eval()
        return self

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        return {
            "bn": self.bn.state_dict(),
            "decoder": self.decoder.state_dict(),
        }

    def load_trainable_state_dict(self, state: dict[str, dict[str, torch.Tensor]]) -> None:
        self.bn.load_state_dict(state["bn"])
        self.decoder.load_state_dict(state["decoder"])

    def forward_features(self, images: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        with torch.no_grad():
            t_feats = self.teacher(images)
        z = self.bn(t_feats)
        s_feats = self.decoder(z)
        return t_feats, s_feats

    def compute_loss(self, images: torch.Tensor, step: int = 0) -> torch.Tensor:
        del step
        t_feats, s_feats = self.forward_features(images)
        loss = images.new_zeros((), dtype=torch.float32)
        for ft, fs in zip(t_feats, s_feats):
            ft_f = ft.detach().float().flatten(1)
            fs_f = fs.float().flatten(1)
            loss = loss + (1.0 - F.cosine_similarity(ft_f, fs_f, dim=1)).mean()
        return loss

    @torch.no_grad()
    def predict_anomaly_map(self, images: torch.Tensor) -> torch.Tensor:
        t_feats, s_feats = self.forward_features(images)
        out_hw = (images.shape[2], images.shape[3])
        amap = images.new_zeros((images.shape[0], out_hw[0], out_hw[1]), dtype=torch.float32)
        for ft, fs in zip(t_feats, s_feats):
            d = 1.0 - F.cosine_similarity(ft.float(), fs.float(), dim=1)  # [B, h, w]
            up = F.interpolate(
                d.unsqueeze(1), size=out_hw, mode="bilinear", align_corners=False
            ).squeeze(1)
            amap = amap + up
        return amap / float(len(t_feats))
