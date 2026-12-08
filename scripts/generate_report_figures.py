"""Generate 7 publication-grade figures (300 DPI) strictly from locked run artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PROJ_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = PROJ_ROOT / "runs"
OUT_DIR = RUNS_DIR / "report_figures"


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def fig1_task_overview() -> Path:
    data = np.load(RUNS_DIR / "main_dinomaly" / "qualitative" / "bottle.npz", allow_pickle=False)
    tags = list(data["tags"])
    sids = list(data["sample_ids"])
    scores = [float(x) for x in data["scores"]]

    idx_good = tags.index("fp_highest_normal")
    idx_bad = tags.index("tp_highest")
    rows = [
        ("正常样本 (y = 0)", idx_good),
        ("异常样本 (y = 1)", idx_bad),
    ]
    amaps = [data[f"amap_{idx_good}"], data[f"amap_{idx_bad}"]]
    vmin = float(min(a.min() for a in amaps))
    vmax = float(max(a.max() for a in amaps))

    fig, axes = plt.subplots(2, 3, figsize=(10.2, 6.2), dpi=300)
    col_titles = ["输入测试图像（原图）", "官方像素真值 Mask", "模型预测异常热图"]
    for c, title in enumerate(col_titles):
        axes[0, c].set_title(title, fontsize=11, fontweight="bold", pad=8)

    im_hm = None
    for r, (label, idx) in enumerate(rows):
        img = data[f"img_{idx}"]
        mask = data[f"mask_{idx}"]
        amap = data[f"amap_{idx}"]
        axes[r, 0].imshow(img)
        axes[r, 0].set_ylabel(f"{label}\n{sids[idx]}", fontsize=9.5, fontweight="bold")
        axes[r, 1].imshow(mask, cmap="gray", vmin=0, vmax=255)
        axes[r, 2].imshow(img)
        im_hm = axes[r, 2].imshow(amap, cmap="jet", alpha=0.55, vmin=vmin, vmax=vmax)
        axes[r, 2].text(
            0.03,
            0.95,
            f"Image Score s = {scores[idx]:.4f}",
            transform=axes[r, 2].transAxes,
            va="top",
            ha="left",
            fontsize=8.5,
            color="white",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="black", alpha=0.72),
        )
        for c in range(3):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

    cbar_ax = fig.add_axes([0.915, 0.11, 0.022, 0.77])
    cbar = fig.colorbar(im_hm, cax=cbar_ax)
    cbar.set_label("连续异常分数（同类别统一显示色标）", fontsize=9)
    fig.suptitle("工业异常检测双目标任务示意图（以 Bottle 为例）", fontsize=12.5, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.09, right=0.89, top=0.87, bottom=0.05, wspace=0.10, hspace=0.12)
    out = OUT_DIR / "fig1_task_overview.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig2_architecture() -> Path:
    fig, ax = plt.subplots(figsize=(13.8, 5.4), dpi=300)
    ax.set_aspect("equal")
    ax.axis("off")

    # Load real sample and heatmap from locked qualitative artifact for visual clarity
    data = np.load(RUNS_DIR / "main_dinomaly" / "qualitative" / "bottle.npz", allow_pickle=False)
    tags = list(data["tags"])
    idx_bad = tags.index("tp_highest")
    sample_img = data[f"img_{idx_bad}"]
    sample_amap = data[f"amap_{idx_bad}"]
    norm_amap = (sample_amap - sample_amap.min()) / max(float(sample_amap.max() - sample_amap.min()), 1e-8)

    def draw_card(x, y, w, h, fc, ec, lw=1.5, ls="-", radius=0.14, zorder=1):
        rect = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0.0,rounding_size={radius}",
            linewidth=lw,
            linestyle=ls,
            edgecolor=ec,
            facecolor=fc,
            zorder=zorder,
        )
        ax.add_patch(rect)

    def draw_pill(cx, cy, w, h, text, fc, tc="#ffffff", fs=7.8, ec="none", lw=0.0, bold=True, zorder=4):
        rect = patches.FancyBboxPatch(
            (cx - w / 2, cy - h / 2),
            w,
            h,
            boxstyle=f"round,pad=0.0,rounding_size={h / 2}",
            linewidth=lw,
            edgecolor=ec,
            facecolor=fc,
            zorder=zorder,
        )
        ax.add_patch(rect)
        ax.text(
            cx,
            cy,
            text,
            ha="center",
            va="center",
            fontsize=fs,
            fontweight="bold" if bold else "normal",
            color=tc,
            zorder=zorder + 1,
        )

    def draw_arrow(x1, y1, x2, y2, color="#334155", lw=1.6, ls="-", zorder=2):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>,head_width=0.22,head_length=0.34",
                lw=lw,
                linestyle=ls,
                color=color,
                shrinkA=0,
                shrinkB=0,
            ),
            zorder=zorder,
        )

    # Header: Title & Legend
    ax.text(
        6.9,
        5.22,
        "Dinomaly 按类别独立特征蒸馏与像素级异常定位架构",
        ha="center",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color="#0f172a",
    )

    legend_items = [
        ("#2563eb", "冻结编码器 (86.13M)", 3.20),
        ("#ea580c", "可训练模块 (61.43M)", 5.65),
        ("#16a34a", "仅训练损失分支 (--→)", 8.10),
        ("#7c3aed", "推理定位输出 (──→)", 10.60),
    ]
    for lcol, ltxt, lx in legend_items:
        ax.add_patch(
            patches.FancyBboxPatch(
                (lx - 0.92, 4.80),
                0.18,
                0.14,
                boxstyle="round,pad=0.0,rounding_size=0.03",
                facecolor=lcol,
                edgecolor="none",
            )
        )
        ax.text(lx - 0.68, 4.87, ltxt, ha="left", va="center", fontsize=8.4, color="#334155")

    # 1. Input Image Card
    draw_card(0.20, 2.15, 1.40, 1.95, "#f8fafc", "#64748b", lw=1.3)
    ax.text(0.90, 3.92, "输入图像", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#1e293b")
    ax.imshow(sample_img, extent=[0.42, 1.38, 2.77, 3.73], zorder=3)
    ax.add_patch(patches.Rectangle((0.42, 2.77), 0.96, 0.96, fill=False, edgecolor="#94a3b8", linewidth=1.0, zorder=4))
    ax.text(
        0.90,
        2.45,
        "392×392 RGB\n整图无裁剪缩放",
        ha="center",
        va="center",
        fontsize=8.0,
        color="#334155",
        linespacing=1.3,
    )

    # 2. Frozen Teacher Encoder
    draw_card(2.20, 2.05, 2.50, 2.15, "#eff6ff", "#2563eb", lw=1.6)
    draw_pill(3.45, 3.98, 1.55, 0.24, "Frozen · 86.13M", "#2563eb", fs=7.8)
    ax.text(3.45, 3.68, "DINOv2-ViT-B/14 + reg4", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#1e3a8a")
    draw_pill(3.45, 3.27, 2.24, 0.34, "特征组 1: L2–L5 (28×28×768)", "#dbeafe", tc="#1e40af", fs=7.7, ec="#60a5fa", lw=1.0, bold=False)
    draw_pill(3.45, 2.81, 2.24, 0.34, "特征组 2: L6–L9 (28×28×768)", "#dbeafe", tc="#1e40af", fs=7.7, ec="#60a5fa", lw=1.0, bold=False)
    ax.text(3.45, 2.34, "剥离 [CLS] 与 4 个 Register", ha="center", va="center", fontsize=8.0, color="#1e3a8a")

    # 3. Mean Fusion Node (sits cleanly in open gap 4.70 .. 6.00)
    mean_cx, mean_cy = 5.35, 3.12
    circle = patches.Circle((mean_cx, mean_cy), 0.27, facecolor="#e0f2fe", edgecolor="#0284c7", linewidth=1.6, zorder=3)
    ax.add_patch(circle)
    ax.text(mean_cx, mean_cy, "Σ / 8", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#0369a1", zorder=4)
    ax.text(mean_cx, 2.72, "8 层空间均值\n(融合输入 $Z_{\\mathrm{in}}$)", ha="center", va="top", fontsize=7.8, color="#0369a1", linespacing=1.25)

    # 4. Noisy Bottleneck MLP
    draw_card(6.00, 2.15, 1.85, 1.95, "#fff7ed", "#ea580c", lw=1.6)
    draw_pill(6.925, 3.92, 1.48, 0.24, "Trainable · 4.72M", "#ea580c", fs=7.6)
    ax.text(6.925, 3.63, "噪声瓶颈 MLP", ha="center", va="center", fontsize=9.3, fontweight="bold", color="#9a3412")
    draw_pill(6.925, 3.27, 1.58, 0.27, "Drop(0.2) → FC(4D)", "#ffedd5", tc="#7c2d12", fs=7.6, ec="#fb923c", lw=0.9, bold=False)
    draw_pill(6.925, 2.89, 1.58, 0.27, "GELU → Drop(0.2)", "#ffedd5", tc="#7c2d12", fs=7.6, ec="#fb923c", lw=0.9, bold=False)
    draw_pill(6.925, 2.51, 1.58, 0.27, "FC(D) 阻断恒等映射", "#ffedd5", tc="#7c2d12", fs=7.6, ec="#fb923c", lw=0.9, bold=False)

    # 5. Linear Attention Decoder
    draw_card(8.45, 2.05, 2.25, 2.15, "#fff7ed", "#ea580c", lw=1.6)
    draw_pill(9.575, 3.98, 1.62, 0.24, "Trainable · 56.70M", "#ea580c", fs=7.8)
    ax.text(9.575, 3.68, "线性注意力解码器 (8 层)", ha="center", va="center", fontsize=9.3, fontweight="bold", color="#9a3412")
    draw_pill(9.575, 3.27, 1.96, 0.34, "解码组 1: Blocks D1–D4", "#ffedd5", tc="#7c2d12", fs=7.9, ec="#fb923c", lw=1.0, bold=False)
    draw_pill(9.575, 2.81, 1.96, 0.34, "解码组 2: Blocks D5–D8", "#ffedd5", tc="#7c2d12", fs=7.9, ec="#fb923c", lw=1.0, bold=False)
    ax.text(9.575, 2.34, "$\\varphi(x)=\\mathrm{ELU}(x)+1$ · FP32 收缩", ha="center", va="center", fontsize=7.9, color="#9a3412")

    # 6. Inference & Anomaly Map Output
    draw_card(11.30, 2.05, 2.25, 2.15, "#faf5ff", "#7c3aed", lw=1.6)
    draw_pill(12.425, 3.98, 1.40, 0.24, "Inference Only", "#7c3aed", fs=7.8)
    ax.text(12.425, 3.68, "异常图生成与分数", ha="center", va="center", fontsize=9.4, fontweight="bold", color="#5b21b6")
    draw_pill(12.425, 3.29, 1.96, 0.30, "逐点余弦距离 $1 - \\cos$", "#ede9fe", tc="#4c1d95", fs=7.8, ec="#a78bfa", lw=0.9, bold=False)
    ax.imshow(sample_img, extent=[11.46, 12.26, 2.22, 3.02], zorder=3)
    ax.imshow(norm_amap, cmap="jet", alpha=0.55, vmin=0.0, vmax=1.0, extent=[11.46, 12.26, 2.22, 3.02], zorder=4)
    ax.add_patch(patches.Rectangle((11.46, 2.22), 0.80, 0.80, fill=False, edgecolor="#7c3aed", linewidth=1.0, zorder=5))
    ax.text(
        12.35,
        2.62,
        "$\\sigma=4.0$ 高斯平滑\n原尺寸恢复 $A(p)$\n图像分 $s=\\max A$",
        ha="left",
        va="center",
        fontsize=7.6,
        color="#4c1d95",
        linespacing=1.35,
    )

    # Bottom Training Branch (generous horizontal width to avoid border crowding)
    draw_card(4.15, 0.22, 6.80, 1.32, "#f0fdf4", "#16a34a", lw=1.5, ls="--")
    draw_pill(5.55, 1.34, 2.40, 0.23, "Training Only · 仅 train/good", "#16a34a", fs=7.5)
    ax.text(8.85, 1.34, "两阶段松散特征分组与难样本余弦损失", ha="center", va="center", fontsize=9.3, fontweight="bold", color="#166534")
    ax.text(
        7.55,
        0.72,
        "分组对照: $\\mathrm{Mean}(L_{2..5})$ vs. $\\mathrm{Mean}(D_{1..4})$  |  $\\mathrm{Mean}(L_{6..9})$ vs. $\\mathrm{Mean}(D_{5..8})$\n"
        "Hard-Mining 余弦损失 ($q_t: 0\\to 0.9$, $\\gamma=0.1$)  ·  StableAdamW (1,000 步, AMP FP16)",
        ha="center",
        va="center",
        fontsize=7.8,
        color="#14532d",
        linespacing=1.42,
    )

    # Main horizontal arrows
    draw_arrow(1.62, 3.12, 2.17, 3.12, color="#334155")
    draw_arrow(4.72, 3.12, 5.05, 3.12, color="#2563eb")
    draw_arrow(5.65, 3.12, 5.97, 3.12, color="#ea580c")
    draw_arrow(7.87, 3.12, 8.42, 3.12, color="#ea580c")
    draw_arrow(10.72, 3.12, 11.27, 3.12, color="#7c3aed")

    # Orthogonal top bridge: Teacher -> Inference
    ax.plot([3.45, 3.45, 12.425], [4.22, 4.46, 4.46], color="#2563eb", lw=1.5, zorder=2)
    draw_arrow(12.425, 4.46, 12.425, 4.23, color="#2563eb", lw=1.5)
    ax.text(
        7.94,
        4.46,
        "  冻结教师多尺度参考特征 (推理对比)  ",
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color="#1d4ed8",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none"),
        zorder=5,
    )

    # Training branch orthogonal dashed arrows
    ax.plot([3.45, 3.45], [2.03, 0.88], color="#2563eb", lw=1.45, ls="--", zorder=2)
    draw_arrow(3.45, 0.88, 4.12, 0.88, color="#2563eb", lw=1.45, ls="--")
    ax.text(3.30, 1.45, "教师分组特征\n$F_E^{(1)},\\,F_E^{(2)}$", ha="right", va="center", fontsize=7.9, fontweight="bold", color="#1d4ed8", linespacing=1.25)

    draw_arrow(9.575, 2.03, 9.575, 1.57, color="#ea580c", lw=1.45, ls="--")
    ax.text(9.72, 1.80, "重建特征 $F_D^{(1)},\\,F_D^{(2)}$", ha="left", va="center", fontsize=7.9, fontweight="bold", color="#c2410c")

    ax.set_xlim(0, 13.8)
    ax.set_ylim(0, 5.42)

    out = OUT_DIR / "fig2_architecture.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return out


def fig3_main_15cat_auroc() -> Path:
    res = _load_json(RUNS_DIR / "main_dinomaly" / "results.json")
    cats = list(res["expected_categories"])
    img_vals = [res["classes"][c]["image_auroc"] for c in cats] + [res["macro"]["image_auroc"]]
    pix_vals = [res["classes"][c]["pixel_auroc"] for c in cats] + [res["macro"]["pixel_auroc"]]
    labels = cats + ["MACRO_AVG_15"]

    x = np.arange(len(labels))
    w = 0.38
    fig, ax = plt.subplots(figsize=(13.2, 5.2), dpi=300)
    b1 = ax.bar(x - w / 2, img_vals, w, label="Image AUROC", color="#2563eb", alpha=0.92)
    b2 = ax.bar(x + w / 2, pix_vals, w, label="Pixel AUROC", color="#ea580c", alpha=0.92)

    ax.axvline(len(cats) - 0.5, color="#475569", linestyle="--", linewidth=1.1)
    ax.axhline(res["macro"]["image_auroc"], color="#2563eb", linestyle=":", linewidth=1.0, alpha=0.65)
    ax.axhline(res["macro"]["pixel_auroc"], color="#ea580c", linestyle=":", linewidth=1.0, alpha=0.65)

    for rect, v in zip(b1, img_vals):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            v + 0.0012,
            f"{v:.4f}",
            ha="center",
            va="bottom",
            fontsize=6.5,
            rotation=90,
            color="#1e3a8a",
        )
    for rect, v in zip(b2, pix_vals):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            v + 0.0012,
            f"{v:.4f}",
            ha="center",
            va="bottom",
            fontsize=6.5,
            rotation=90,
            color="#9a3412",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=9)
    ax.set_ylim(0.92, 1.018)
    ax.set_ylabel("AUROC（完整 FPR [0, 1] 积分）", fontsize=10)
    ax.set_title(
        f"主方案 Dinomaly (ViT-B/14, 392px) MVTec AD 全 15 类及宏平均结果 "
        f"(Image={res['macro']['image_auroc_4dp']}, Pixel={res['macro']['pixel_auroc_4dp']})",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", frameon=True)
    fig.tight_layout()
    out = OUT_DIR / "fig3_main_15cat_auroc.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig4_training_loss_curves() -> Path:
    textures = ["carpet", "grid", "leather", "tile", "wood"]
    objects = [
        "bottle", "cable", "capsule", "hazelnut", "metal_nut",
        "pill", "screw", "toothbrush", "transistor", "zipper",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6), dpi=300, sharey=True)

    for ax, group_cats, title in [
        (axes[0], textures, "纹理类（5 类）训练 Loss 曲线"),
        (axes[1], objects, "物体类（10 类）训练 Loss 曲线"),
    ]:
        for cat in group_cats:
            lf = RUNS_DIR / "main_dinomaly" / "logs" / cat / "loss.csv"
            steps, losses = [], []
            with open(lf, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    steps.append(int(row["step"]))
                    losses.append(float(row["loss"]))
            ax.plot(steps, losses, label=f"{cat} ({losses[-1]:.3f})", linewidth=1.6)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("优化器步数 (Step，共 1000 步)", fontsize=9.5)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8, ncol=2 if len(group_cats) > 5 else 1, loc="upper right")

    axes[0].set_ylabel("Hard-Mining 余弦重建损失", fontsize=10)
    fig.suptitle("主方案 15 类仅训练集 (train/good) 收敛过程监控", fontsize=12, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = OUT_DIR / "fig4_training_loss_curves.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig5_cross_paradigm_and_ablations() -> Path:
    subset5 = ["carpet", "grid", "screw", "transistor", "cable"]
    main_res = _load_json(RUNS_DIR / "main_dinomaly" / "results.json")
    rd_res = _load_json(RUNS_DIR / "cmp_rd4ad_5cat" / "results.json")
    sn_res = _load_json(RUNS_DIR / "cmp_simplenet_5cat" / "results.json")

    base_img5 = sum(main_res["classes"][c]["image_auroc"] for c in subset5) / 5.0
    base_pix5 = sum(main_res["classes"][c]["pixel_auroc"] for c in subset5) / 5.0

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=300)

    # Left panel: Cross-paradigm per-category Pixel & Image comparison
    x_cats = subset5 + ["5类宏平均"]
    x = np.arange(len(x_cats))
    w = 0.26
    dino_img = [main_res["classes"][c]["image_auroc"] for c in subset5] + [base_img5]
    rd_img = [rd_res["classes"][c]["image_auroc"] for c in subset5] + [rd_res["macro"]["image_auroc"]]
    sn_img = [sn_res["classes"][c]["image_auroc"] for c in subset5] + [sn_res["macro"]["image_auroc"]]

    dino_pix = [main_res["classes"][c]["pixel_auroc"] for c in subset5] + [base_pix5]
    rd_pix = [rd_res["classes"][c]["pixel_auroc"] for c in subset5] + [rd_res["macro"]["pixel_auroc"]]
    sn_pix = [sn_res["classes"][c]["pixel_auroc"] for c in subset5] + [sn_res["macro"]["pixel_auroc"]]

    ax0 = axes[0]
    ax0.bar(x - w, dino_img, w, label="Dinomaly (ViT-B/14) Image", color="#2563eb")
    ax0.bar(x, rd_img, w, label="RD4AD (WRN-50) Image", color="#16a34a")
    ax0.bar(x + w, sn_img, w, label="SimpleNet (严格末轮) Image", color="#94a3b8")
    ax0.plot(x - w, dino_pix, "o--", color="#1e3a8a", markersize=4.5, label="Dinomaly Pixel")
    ax0.plot(x, rd_pix, "s--", color="#14532d", markersize=4.5, label="RD4AD Pixel")
    ax0.plot(x + w, sn_pix, "^--", color="#475569", markersize=4.5, label="SimpleNet Pixel")

    for xi, (d_i, r_i, s_i) in enumerate(zip(dino_img, rd_img, sn_img)):
        if xi == len(x_cats) - 1:
            ax0.text(xi - w, d_i + 0.008, f"{d_i:.4f}", ha="center", va="bottom", fontsize=7.2, rotation=90, fontweight="bold", color="#1e3a8a")
            ax0.text(xi, r_i + 0.008, f"{r_i:.4f}", ha="center", va="bottom", fontsize=7.2, rotation=90, fontweight="bold", color="#14532d")
            ax0.text(xi + w, s_i + 0.008, f"{s_i:.4f}", ha="center", va="bottom", fontsize=7.2, rotation=90, fontweight="bold", color="#334155")

    ax0.set_xticks(x)
    ax0.set_xticklabels(x_cats, fontsize=9)
    ax0.set_ylim(0.70, 1.075)
    ax0.set_ylabel("AUROC")
    ax0.set_title("(a) 跨范式对照（同协议禁挑 epoch 末轮）", fontsize=10.5, fontweight="bold")
    ax0.grid(axis="y", linestyle="--", alpha=0.35)
    ax0.legend(fontsize=7.2, ncol=2, loc="lower left")

    # Right panel: Ablations A/B/C on 5-class subset
    ab_specs = [
        ("主方案基线\n(p=0.2, Linear, HardCos, B/14)", base_img5, base_pix5),
        ("Dropout p=0.0\n(无瓶颈噪声)", _load_json(RUNS_DIR / "ablation_dropout0_5cat" / "results.json")["macro"]["image_auroc"], _load_json(RUNS_DIR / "ablation_dropout0_5cat" / "results.json")["macro"]["pixel_auroc"]),
        ("Dropout p=0.6\n(强瓶颈噪声)", _load_json(RUNS_DIR / "ablation_dropout06_5cat" / "results.json")["macro"]["image_auroc"], _load_json(RUNS_DIR / "ablation_dropout06_5cat" / "results.json")["macro"]["pixel_auroc"]),
        ("Softmax Attn\n(标准注意力)", _load_json(RUNS_DIR / "ablation_softmax_5cat" / "results.json")["macro"]["image_auroc"], _load_json(RUNS_DIR / "ablation_softmax_5cat" / "results.json")["macro"]["pixel_auroc"]),
        ("Uniform Cosine\n(无难样本挖掘)", _load_json(RUNS_DIR / "ablation_cosine_5cat" / "results.json")["macro"]["image_auroc"], _load_json(RUNS_DIR / "ablation_cosine_5cat" / "results.json")["macro"]["pixel_auroc"]),
        ("DINOv2-ViT-S/14\n(轻量骨干 15.38M)", _load_json(RUNS_DIR / "ablation_vits_5cat" / "results.json")["macro"]["image_auroc"], _load_json(RUNS_DIR / "ablation_vits_5cat" / "results.json")["macro"]["pixel_auroc"]),
    ]
    ax1 = axes[1]
    y = np.arange(len(ab_specs))
    h = 0.36
    vals_i = [s[1] for s in ab_specs]
    vals_p = [s[2] for s in ab_specs]
    ax1.barh(y - h / 2, vals_i, h, label="5类 Image AUROC", color="#2563eb", alpha=0.9)
    ax1.barh(y + h / 2, vals_p, h, label="5类 Pixel AUROC", color="#ea580c", alpha=0.9)
    ax1.axvline(base_img5, color="#2563eb", linestyle=":", linewidth=1.0, alpha=0.7)
    ax1.axvline(base_pix5, color="#ea580c", linestyle=":", linewidth=1.0, alpha=0.7)

    for yi, (vi, vp) in enumerate(zip(vals_i, vals_p)):
        di = (vi - base_img5) * 100
        dp = (vp - base_pix5) * 100
        s_i = f"{vi:.4f}" + ("" if yi == 0 else f" ({di:+.2f}%)")
        s_p = f"{vp:.4f}" + ("" if yi == 0 else f" ({dp:+.2f}%)")
        ax1.text(vi + 0.0004, yi - h / 2, s_i, va="center", ha="left", fontsize=7.5, color="#1e3a8a")
        ax1.text(vp + 0.0004, yi + h / 2, s_p, va="center", ha="left", fontsize=7.5, color="#9a3412")

    ax1.set_yticks(y)
    ax1.set_yticklabels([s[0] for s in ab_specs], fontsize=8.2)
    ax1.invert_yaxis()
    ax1.set_xlim(0.975, 1.012)
    ax1.set_xlabel("5 类宏平均 AUROC")
    ax1.set_title("(b) Dinomaly 组件与骨干规模消融（5 类子集）", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8)

    fig.suptitle("先验 5 类代表子集（carpet / grid / screw / transistor / cable）对照与消融实验", fontsize=12, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = OUT_DIR / "fig5_cross_paradigm_and_ablations.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig6_efficiency_tradeoff() -> Path:
    subset5 = ["carpet", "grid", "screw", "transistor", "cable"]
    main_res = _load_json(RUNS_DIR / "main_dinomaly" / "results.json")
    main_ts = {m["category"]: m for m in _load_json(RUNS_DIR / "main_dinomaly" / "train_summary.json")}
    main_5_img = sum(main_res["classes"][c]["image_auroc"] for c in subset5) / 5.0
    main_5_pix = sum(main_res["classes"][c]["pixel_auroc"] for c in subset5) / 5.0
    main_5_sec = sum(main_ts[c]["train_seconds"] for c in subset5) / 5.0

    configs = [
        ("Dinomaly ViT-B/14 (Linear)", main_ts["carpet"]["trainable_params"] / 1e6, 4.2935, main_5_sec, main_5_img, main_5_pix, "#2563eb"),
        ("Dinomaly ViT-B/14 (Softmax)", None, None, None, None, None, "#7c3aed"),
        ("Dinomaly ViT-S/14 (Linear)", None, None, None, None, None, "#0891b2"),
        ("RD4AD (WRN-50)", None, None, None, None, None, "#16a34a"),
        ("SimpleNet (WRN-50)", None, None, None, None, None, "#64748b"),
    ]
    run_map = {
        "Dinomaly ViT-B/14 (Softmax)": "ablation_softmax_5cat",
        "Dinomaly ViT-S/14 (Linear)": "ablation_vits_5cat",
        "RD4AD (WRN-50)": "cmp_rd4ad_5cat",
        "SimpleNet (WRN-50)": "cmp_simplenet_5cat",
    }
    resolved = []
    for label, tr_m, vram_gb, avg_s, img_auc, pix_auc, color in configs:
        if label in run_map:
            rdir = RUNS_DIR / run_map[label]
            res = _load_json(rdir / "results.json")
            ts = _load_json(rdir / "train_summary.json")
            tr_m = ts[0]["trainable_params"] / 1e6
            vram_gb = max(m["peak_mem_allocated_mb"] for m in ts) / 1024.0
            avg_s = sum(m["train_seconds"] for m in ts) / len(ts)
            img_auc = res["macro"]["image_auroc"]
            pix_auc = res["macro"]["pixel_auroc"]
        resolved.append((label, tr_m, vram_gb, avg_s, img_auc, pix_auc, color))

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8), dpi=300)
    ax0 = axes[0]
    label_offsets = {
        "Dinomaly ViT-B/14 (Linear)": (52.0, 1.012, "center"),
        "Dinomaly ViT-B/14 (Softmax)": (61.4, 0.930, "center"),
        "Dinomaly ViT-S/14 (Linear)": (-2.0, 0.954, "left"),
        "RD4AD (WRN-50)": (142.0, 0.958, "right"),
        "SimpleNet (WRN-50)": (16.0, 0.896, "left"),
    }
    for label, tr_m, vram_gb, avg_s, img_auc, pix_auc, color in resolved:
        ax0.scatter(tr_m, img_auc, s=vram_gb * 95 + 40, color=color, alpha=0.82, edgecolors="white", linewidth=1.2)
        tx, ty, ha = label_offsets[label]
        ax0.annotate(
            f"{label}\n({tr_m:.1f}M, {vram_gb:.2f}GB, Img={img_auc:.4f})",
            xy=(tr_m, img_auc),
            xytext=(tx, ty),
            fontsize=7.6,
            ha=ha,
            va="center",
            arrowprops=dict(arrowstyle="->", color=color, lw=0.9),
        )
    ax0.set_xlabel("可训练参数量 (Million)", fontsize=9.5)
    ax0.set_ylabel("5 类宏平均 Image AUROC", fontsize=9.5)
    ax0.set_ylim(0.88, 1.024)
    ax0.set_xlim(-6, 146)
    ax0.set_title("(a) 可训练参数量、显存气泡大小与精度权衡", fontsize=10.5, fontweight="bold")
    ax0.grid(True, linestyle="--", alpha=0.35)

    ax1 = axes[1]
    y = np.arange(len(resolved))
    h = 0.36
    vrams = [r[2] for r in resolved]
    times = [r[3] for r in resolved]
    ax1_t = ax1.twiny()
    b_v = ax1.barh(y - h / 2, vrams, h, label="峰值显存 Alloc (GB)", color="#0284c7", alpha=0.88)
    b_t = ax1_t.barh(y + h / 2, times, h, label="单类平均训练耗时 (s)", color="#f59e0b", alpha=0.88)
    for yi, (v, t) in enumerate(zip(vrams, times)):
        ax1.text(v + 0.08, yi - h / 2, f"{v:.2f} GB", va="center", ha="left", fontsize=7.8, color="#0369a1")
        ax1_t.text(t + 15, yi + h / 2, f"{t:.0f} s", va="center", ha="left", fontsize=7.8, color="#b45309")

    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in resolved], fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 6.2)
    ax1_t.set_xlim(0, 1280)
    ax1.set_xlabel("Tesla T4 峰值显存 Allocated (GB)", fontsize=9, color="#0369a1")
    ax1_t.set_xlabel("单类平均训练耗时 (秒)", fontsize=9, color="#b45309")
    ax1.set_title("(b) 训练资源与时间开销对比（T4 FP16 AMP）", fontsize=10.5, fontweight="bold", pad=12)
    ax1.grid(axis="x", linestyle="--", alpha=0.3)

    fig.suptitle("模型规模、注意力机制与不同检测范式的资源-精度权衡", fontsize=12, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = OUT_DIR / "fig6_efficiency_tradeoff.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig7_qualitative_gallery() -> Path:
    cases = [
        ("bottle", "tp_highest", "成功定位 (彩色物体 TP)"),
        ("screw", "tp_highest", "成功定位 (灰度旋转微划痕 TP)"),
        ("transistor", "fn_lowest_defect", "困难定位 (全局逻辑位移 Pixel 偏低)"),
        ("capsule", "fn_lowest_defect", "困难样本 (微弱印字缺陷低分)"),
        ("wood", "fp_highest_normal", "正常误报 (天然木结纹理高分 FP)"),
    ]
    fig, axes = plt.subplots(len(cases), 3, figsize=(10.4, 13.8), dpi=300)
    headers = ["输入测试图像", "官方像素真值 Mask", "叠加异常热图 (原图尺度恢复)"]
    for c, htxt in enumerate(headers):
        axes[0, c].set_title(htxt, fontsize=10.5, fontweight="bold", pad=8)

    for r, (cat, target_tag, desc) in enumerate(cases):
        data = np.load(RUNS_DIR / "main_dinomaly" / "qualitative" / f"{cat}.npz", allow_pickle=False)
        tags = list(data["tags"])
        sids = list(data["sample_ids"])
        scores = [float(x) for x in data["scores"]]
        idx = tags.index(target_tag)
        amaps_all = [data[f"amap_{k}"] for k in range(len(tags))]
        vmin = float(min(a.min() for a in amaps_all))
        vmax = float(max(a.max() for a in amaps_all))

        img = data[f"img_{idx}"]
        mask = data[f"mask_{idx}"]
        amap = data[f"amap_{idx}"]

        axes[r, 0].imshow(img)
        axes[r, 0].set_ylabel(f"{desc}\n{sids[idx]}\nScore={scores[idx]:.4f}", fontsize=8.5, fontweight="bold")
        axes[r, 1].imshow(mask, cmap="gray", vmin=0, vmax=255)
        axes[r, 2].imshow(img)
        im_hm = axes[r, 2].imshow(amap, cmap="jet", alpha=0.52, vmin=vmin, vmax=vmax)
        cbar = fig.colorbar(im_hm, ax=axes[r, 2], fraction=0.046, pad=0.03)
        cbar.ax.tick_params(labelsize=7)
        for c in range(3):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

    fig.suptitle("主方案定性成功样例与典型失败案例（同类别统一显示色标）", fontsize=12.5, fontweight="bold", y=0.992)
    fig.tight_layout(rect=[0, 0, 1, 0.978])
    out = OUT_DIR / "fig7_qualitative_success_and_failure.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = [
        fig1_task_overview(),
        fig2_architecture(),
        fig3_main_15cat_auroc(),
        fig4_training_loss_curves(),
        fig5_cross_paradigm_and_ablations(),
        fig6_efficiency_tradeoff(),
        fig7_qualitative_gallery(),
    ]
    for p in paths:
        print(f"Generated: {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
