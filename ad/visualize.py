"""Report-ready plots and qualitative anomaly heatmap generation (display copy only)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


def generate_run_visualizations(run_dir: str | Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(run_dir).resolve()
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    results_path = out_dir / "results.json"
    if results_path.is_file():
        res = json.loads(results_path.read_text(encoding="utf-8"))
        classes = res.get("classes", {})
        if classes:
            cats = list(classes.keys())
            img_vals = [classes[c]["image_auroc"] for c in cats]
            pix_vals = [classes[c]["pixel_auroc"] for c in cats]
            x = np.arange(len(cats))
            width = 0.38

            fig, ax = plt.subplots(figsize=(12, 4.8), dpi=180)
            ax.bar(x - width / 2, img_vals, width, label="Image AUROC", color="#2563eb")
            ax.bar(x + width / 2, pix_vals, width, label="Pixel AUROC", color="#ea580c")
            ax.set_xticks(x)
            ax.set_xticklabels(cats, rotation=35, ha="right")
            ax.set_ylim(0.80, 1.01)
            ax.set_ylabel("AUROC")
            ax.set_title(f"{res['method']} — Per-Category AUROC ({res['status']})")
            ax.grid(axis="y", linestyle="--", alpha=0.4)
            ax.legend()
            fig.tight_layout()
            p = fig_dir / "per_category_auroc.png"
            fig.savefig(p)
            plt.close(fig)
            generated.append(p)

    logs_dir = out_dir / "logs"
    if logs_dir.is_dir():
        loss_files = sorted(logs_dir.glob("*/loss.csv"))
        if loss_files:
            fig, ax = plt.subplots(figsize=(9, 4.8), dpi=180)
            for lf in loss_files:
                cat = lf.parent.name
                steps, losses = [], []
                with open(lf, "r", encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        steps.append(int(row["step"]))
                        losses.append(float(row["loss"]))
                if steps:
                    ax.plot(steps, losses, label=cat, linewidth=1.3)
            ax.set_xlabel("Optimizer Step")
            ax.set_ylabel("Training Loss")
            ax.set_title("Training Loss Curves (train/good only)")
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.legend(ncol=3, fontsize=7)
            fig.tight_layout()
            p = fig_dir / "training_loss_curves.png"
            fig.savefig(p)
            plt.close(fig)
            generated.append(p)

    qual_dir = out_dir / "qualitative"
    if qual_dir.is_dir():
        for npz_path in sorted(qual_dir.glob("*.npz")):
            cat = npz_path.stem
            data = np.load(npz_path, allow_pickle=False)
            tags = list(data["tags"])
            sample_ids = list(data["sample_ids"])
            scores = list(data["scores"])
            n = len(tags)
            if n == 0:
                continue

            # Fixed shared display min-max across this category's gallery (never feeds into AUROC).
            amaps = [data[f"amap_{k}"] for k in range(n)]
            vmin = float(min(a.min() for a in amaps))
            vmax = float(max(a.max() for a in amaps))
            if vmax <= vmin:
                vmax = vmin + 1e-6

            fig, axes = plt.subplots(n, 3, figsize=(9.5, 3.0 * n), dpi=160)
            if n == 1:
                axes = np.expand_dims(axes, axis=0)
            for k in range(n):
                img = data[f"img_{k}"]
                mask = data[f"mask_{k}"]
                amap = amaps[k]
                axes[k, 0].imshow(img)
                axes[k, 0].set_title(f"{tags[k]} | {sample_ids[k]}\nscore={scores[k]:.4f}", fontsize=8)
                axes[k, 1].imshow(mask, cmap="gray", vmin=0, vmax=255)
                axes[k, 1].set_title("GT Mask", fontsize=8)
                axes[k, 2].imshow(img)
                im_hm = axes[k, 2].imshow(amap, cmap="jet", alpha=0.52, vmin=vmin, vmax=vmax)
                axes[k, 2].set_title("Anomaly Heatmap (shared scale)", fontsize=8)
                for col in range(3):
                    axes[k, col].axis("off")

            cbar = fig.colorbar(im_hm, ax=axes[:, 2], fraction=0.046, pad=0.04)
            cbar.set_label("Raw Anomaly Score (display range)", fontsize=8)
            fig.suptitle(f"{cat} — Qualitative Gallery", fontsize=11)
            fig.tight_layout()
            p = fig_dir / f"gallery_{cat}.png"
            fig.savefig(p)
            plt.close(fig)
            generated.append(p)

    return generated
