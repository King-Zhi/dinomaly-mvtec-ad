"""Model registry and parameter counting utilities."""

from __future__ import annotations

from typing import Any

from ad.models.dinomaly import DinomalyModel
from ad.models.rd4ad import RD4ADModel
from ad.models.simplenet import SimpleNetModel


def build_model(cfg: dict[str, Any]):
    """Instantiate a configured per-category anomaly detection model."""
    model_cfg = cfg["model"]
    arch = model_cfg["arch"].lower()
    img_size = int(cfg["data"]["img_size"])
    pretrained = bool(model_cfg.get("pretrained", True))

    if arch == "dinomaly":
        return DinomalyModel(
            encoder_name=model_cfg.get("encoder_name", "vit_base_patch14_reg4_dinov2.lvd142m"),
            img_size=img_size,
            pretrained=pretrained,
            target_layers=tuple(model_cfg.get("target_layers", [2, 3, 4, 5, 6, 7, 8, 9])),
            decoder_depth=int(model_cfg.get("decoder_depth", 8)),
            bottleneck_dropout=float(model_cfg.get("bottleneck_dropout", 0.2)),
            attention_type=str(model_cfg.get("attention_type", "linear")),
            loss_type=str(model_cfg.get("loss_type", "hard_cosine")),
            hm_p_final=float(model_cfg.get("hm_p_final", 0.9)),
            hm_warmup_steps=int(model_cfg.get("hm_warmup_steps", 200)),
            hm_factor=float(model_cfg.get("hm_factor", 0.1)),
        )
    if arch == "rd4ad":
        return RD4ADModel(
            backbone_name=model_cfg.get("encoder_name", "wide_resnet50_2"),
            img_size=img_size,
            pretrained=pretrained,
        )
    if arch == "simplenet":
        return SimpleNetModel(
            backbone_name=model_cfg.get("encoder_name", "wide_resnet50_2"),
            img_size=img_size,
            pretrained=pretrained,
            noise_std=float(model_cfg.get("noise_std", 0.015)),
            th_pos=float(model_cfg.get("th_pos", 0.5)),
            th_neg=float(model_cfg.get("th_neg", -0.5)),
        )
    raise ValueError(f"Unsupported model arch: {arch!r}")


def count_parameters(model) -> dict[str, int]:
    """Return exact total, trainable, and frozen parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "frozen_params": int(frozen),
    }


__all__ = [
    "DinomalyModel",
    "RD4ADModel",
    "SimpleNetModel",
    "build_model",
    "count_parameters",
]
