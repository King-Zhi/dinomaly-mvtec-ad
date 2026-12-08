"""Per-category Dinomaly (CVPR 2025) implementation with strict frozen encoder."""

from __future__ import annotations

import math
from typing import Sequence

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class BottleneckMLP(nn.Module):
    """Noisy bottleneck MLP using Dropout as structural noise injection."""

    def __init__(self, dim: int, hidden_ratio: int = 4, dropout: float = 0.2) -> None:
        super().__init__()
        hidden = dim * hidden_ratio
        self.drop1 = nn.Dropout(dropout)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.drop2 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop1(x)
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop2(x)
        x = self.fc2(x)
        return x


class LinearAttention(nn.Module):
    """Kernel linear attention (`elu(x) + 1`) computed safely in float32."""

    def __init__(self, dim: int, num_heads: int, qkv_bias: bool = True) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim {dim} must be divisible by num_heads {num_heads}")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, n_tok, dim = x.shape
        qkv = self.qkv(x).reshape(bsz, n_tok, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, H, N, D_h]
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Compute kernel contraction in fp32 to avoid fp16 AMP overflow.
        with torch.amp.autocast("cuda", enabled=False):
            qf = F.elu(q.float()) + 1.0
            kf = F.elu(k.float()) + 1.0
            vf = v.float()
            scale = float(max(1, n_tok))
            kf_scaled = kf / scale
            kv = torch.einsum("bhnd,bhne->bhde", kf_scaled, vf)
            k_sum = kf_scaled.sum(dim=2)  # [B, H, D_h]
            denom = torch.einsum("bhnd,bhd->bhn", qf, k_sum).clamp(min=1e-6)
            out = torch.einsum("bhnd,bhde->bhne", qf, kv) / denom.unsqueeze(-1)

        out = out.to(dtype=x.dtype).transpose(1, 2).reshape(bsz, n_tok, dim)
        return self.proj(out)


class SoftmaxAttention(nn.Module):
    """Standard scaled dot-product multi-head self-attention (ablation variant)."""

    def __init__(self, dim: int, num_heads: int, qkv_bias: bool = True) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim {dim} must be divisible by num_heads {num_heads}")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, n_tok, dim = x.shape
        qkv = self.qkv(x).reshape(bsz, n_tok, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(bsz, n_tok, dim)
        return self.proj(out)


class DecoderBlock(nn.Module):
    """Pre-norm Transformer decoder block with selectable attention mechanism."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        attention_type: str = "linear",
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        if attention_type == "linear":
            self.attn = LinearAttention(dim, num_heads=num_heads)
        elif attention_type == "softmax":
            self.attn = SoftmaxAttention(dim, num_heads=num_heads)
        else:
            raise ValueError(f"Unsupported attention_type: {attention_type!r}")
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class DinomalyModel(nn.Module):
    """Minimalist ViT bottleneck-decoder anomaly detector (per-category setting)."""

    def __init__(
        self,
        encoder_name: str = "vit_base_patch14_reg4_dinov2.lvd142m",
        img_size: int = 392,
        pretrained: bool = True,
        target_layers: Sequence[int] = (2, 3, 4, 5, 6, 7, 8, 9),
        decoder_depth: int = 8,
        bottleneck_dropout: float = 0.2,
        attention_type: str = "linear",
        loss_type: str = "hard_cosine",
        hm_p_final: float = 0.9,
        hm_warmup_steps: int = 200,
        hm_factor: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder_name = encoder_name
        self.img_size = int(img_size)
        self.target_layers = tuple(int(i) for i in target_layers)
        if len(self.target_layers) != 8:
            raise ValueError(f"Expected 8 target layers for 2-group loose loss, got {self.target_layers}")
        if decoder_depth != 8:
            raise ValueError(f"Expected decoder_depth=8 for 2-group loose loss, got {decoder_depth}")
        self.loss_type = loss_type
        self.hm_p_final = float(hm_p_final)
        self.hm_warmup_steps = int(hm_warmup_steps)
        self.hm_factor = float(hm_factor)

        self.encoder = timm.create_model(
            encoder_name,
            pretrained=pretrained,
            num_classes=0,
            img_size=self.img_size,
            dynamic_img_size=True,
        )
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder.eval()

        embed_dim = int(self.encoder.embed_dim)
        num_heads = max(1, embed_dim // 64)
        self.num_prefix_tokens = int(getattr(self.encoder, "num_prefix_tokens", 1))
        patch_size = self.encoder.patch_embed.patch_size
        self.patch_size = int(patch_size[0] if isinstance(patch_size, (tuple, list)) else patch_size)

        self.bottleneck = BottleneckMLP(embed_dim, hidden_ratio=4, dropout=bottleneck_dropout)
        self.decoder = nn.ModuleList(
            [
                DecoderBlock(embed_dim, num_heads=num_heads, attention_type=attention_type)
                for _ in range(decoder_depth)
            ]
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()
        return self

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """Return only trainable parameters (bottleneck + decoder) for compact checkpoints."""
        return {
            "bottleneck": self.bottleneck.state_dict(),
            "decoder": self.decoder.state_dict(),
        }

    def load_trainable_state_dict(self, state: dict[str, dict[str, torch.Tensor]]) -> None:
        self.bottleneck.load_state_dict(state["bottleneck"])
        self.decoder.load_state_dict(state["decoder"])

    @staticmethod
    def _fuse_to_spatial(tokens_list: list[torch.Tensor], h_p: int, w_p: int) -> torch.Tensor:
        fused = torch.stack(tokens_list, dim=0).mean(dim=0)  # [B, N, D]
        bsz, n_tok, dim = fused.shape
        if n_tok != h_p * w_p:
            raise RuntimeError(f"Token count {n_tok} != {h_p}*{w_p}")
        return fused.transpose(1, 2).reshape(bsz, dim, h_p, w_p)

    def _extract_groups(self, images: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        bsz, _, height, width = images.shape
        h_p = height // self.patch_size
        w_p = width // self.patch_size
        target_set = set(self.target_layers)
        en_spatial: list[torch.Tensor] = []

        with torch.no_grad():
            x = self.encoder.patch_embed(images)
            x = self.encoder._pos_embed(x)
            x = self.encoder.patch_drop(x)
            x = self.encoder.norm_pre(x)
            for idx, blk in enumerate(self.encoder.blocks):
                x = blk(x)
                if idx in target_set:
                    en_spatial.append(x[:, self.num_prefix_tokens :, :])

        if len(en_spatial) != len(self.target_layers):
            raise RuntimeError(
                f"Extracted {len(en_spatial)} encoder layers, expected {len(self.target_layers)}"
            )

        latent = torch.stack(en_spatial, dim=0).mean(dim=0)
        dec_in = self.bottleneck(latent)
        de_spatial: list[torch.Tensor] = []
        cur = dec_in
        for blk in self.decoder:
            cur = blk(cur)
            de_spatial.append(cur)

        en_groups = [
            self._fuse_to_spatial(en_spatial[0:4], h_p, w_p),
            self._fuse_to_spatial(en_spatial[4:8], h_p, w_p),
        ]
        de_groups = [
            self._fuse_to_spatial(de_spatial[0:4], h_p, w_p),
            self._fuse_to_spatial(de_spatial[4:8], h_p, w_p),
        ]
        return en_groups, de_groups

    def compute_loss(self, images: torch.Tensor, step: int = 0) -> torch.Tensor:
        en_groups, de_groups = self._extract_groups(images)
        total_loss = images.new_zeros((), dtype=torch.float32)

        for fs, ft in zip(en_groups, de_groups):
            fs_det = fs.detach().float()
            ft_f = ft.float()
            if self.loss_type == "hard_cosine":
                d_map = 1.0 - F.cosine_similarity(fs_det, ft_f, dim=1)  # [B, H_p, W_p]
                p = min(
                    self.hm_p_final,
                    self.hm_p_final * float(step) / float(max(1, self.hm_warmup_steps)),
                )
                if p > 0.0:
                    thresh = torch.quantile(d_map.detach().reshape(-1), q=p)
                    easy_mask = (d_map.detach() < thresh).unsqueeze(1)
                    ft_eff = torch.where(
                        easy_mask,
                        ft_f * self.hm_factor + ft_f.detach() * (1.0 - self.hm_factor),
                        ft_f,
                    )
                else:
                    ft_eff = ft_f
            elif self.loss_type == "cosine":
                ft_eff = ft_f
            else:
                raise ValueError(f"Unsupported loss_type: {self.loss_type!r}")

            group_loss = (
                1.0 - F.cosine_similarity(fs_det.flatten(1), ft_eff.flatten(1), dim=1)
            ).mean()
            total_loss = total_loss + group_loss

        return total_loss / float(len(en_groups))

    @torch.no_grad()
    def predict_anomaly_map(self, images: torch.Tensor) -> torch.Tensor:
        """Return continuous patch-grid anomaly maps of shape `[B, H_p, W_p]`."""
        en_groups, de_groups = self._extract_groups(images)
        maps = []
        for fs, ft in zip(en_groups, de_groups):
            d_map = 1.0 - F.cosine_similarity(fs.float(), ft.float(), dim=1)
            maps.append(d_map)
        return torch.stack(maps, dim=0).mean(dim=0)
