"""Locked evaluation runner using unmodified course `metrics.py`."""

from __future__ import annotations

import csv
import gc
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from ad.data import load_gt_mask, load_rgb_image, make_test_dataset, resolve_mvtec_root, scan_test_split
from ad.geometry import compute_image_score, restore_anomaly_map
from ad.manifest import verify_eval_manifest
from ad.train import run_course_self_check


def _get_peak_rss_mb() -> float:
    try:
        import resource

        val = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux returns KiB, macOS returns bytes.
        return float(val) / (1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0)
    except ImportError:
        return 0.0


def _downsample_for_vis(arr: np.ndarray, max_side: int = 512, is_mask: bool = False) -> np.ndarray:
    h, w = arr.shape
    scale = min(1.0, float(max_side) / float(max(h, w)))
    if scale >= 1.0:
        return arr.copy()
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    mode = Image.Resampling.NEAREST if is_mask else Image.Resampling.BILINEAR
    im = Image.fromarray(arr)
    return np.asarray(im.resize((nw, nh), mode))


def _save_qualitative_examples(
    run_dir: Path,
    category: str,
    records,
    image_scores: list[float],
    pixel_masks: list[np.ndarray],
    anomaly_maps: list[np.ndarray],
) -> None:
    qual_dir = run_dir / "qualitative"
    qual_dir.mkdir(parents=True, exist_ok=True)

    defect_indices = [i for i, r in enumerate(records) if r.is_defect]
    good_indices = [i for i, r in enumerate(records) if not r.is_defect]
    defect_sorted = sorted(defect_indices, key=lambda i: image_scores[i], reverse=True)
    good_sorted = sorted(good_indices, key=lambda i: image_scores[i], reverse=True)

    chosen: list[tuple[str, int]] = []
    if defect_sorted:
        chosen.append(("tp_highest", defect_sorted[0]))
        if len(defect_sorted) > 1:
            chosen.append(("tp_second", defect_sorted[1]))
        chosen.append(("fn_lowest_defect", defect_sorted[-1]))
    if good_sorted:
        chosen.append(("fp_highest_normal", good_sorted[0]))

    payload: dict[str, Any] = {"tags": [], "sample_ids": [], "scores": [], "image_paths": []}
    for k, (tag, idx) in enumerate(chosen):
        rec = records[idx]
        rgb, _ = load_rgb_image(rec.image_path)
        rgb_np = np.asarray(rgb, dtype=np.uint8)
        h, w = pixel_masks[idx].shape
        scale = min(1.0, 512.0 / float(max(h, w)))
        if scale < 1.0:
            nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
            rgb_vis = np.asarray(rgb.resize((nw, nh), Image.Resampling.BILINEAR), dtype=np.uint8)
        else:
            rgb_vis = rgb_np
        payload["tags"].append(tag)
        payload["sample_ids"].append("/".join(rec.sample_id))
        payload["scores"].append(float(image_scores[idx]))
        payload["image_paths"].append(str(rec.image_path))
        payload[f"img_{k}"] = rgb_vis
        payload[f"mask_{k}"] = _downsample_for_vis(pixel_masks[idx], is_mask=True)
        payload[f"amap_{k}"] = _downsample_for_vis(anomaly_maps[idx], is_mask=False).astype(np.float32)

    np.savez_compressed(qual_dir / f"{category}.npz", **payload)


def evaluate_single_category(
    manifest_path: str | Path,
    data_root: str | Path,
    project_root: str | Path,
    category: str,
) -> dict[str, Any]:
    """Evaluate one category strictly against locked manifest and unmodified `course/metrics.py`."""
    import torch
    from torch.utils.data import DataLoader

    proj_path = Path(project_root).resolve()
    course_dir = proj_path / "course"
    if str(course_dir) not in sys.path:
        sys.path.insert(0, str(course_dir))
    from metrics import image_auroc, pixel_auroc

    manifest, cfg = verify_eval_manifest(manifest_path, proj_path)
    run_dir = Path(manifest_path).resolve().parent
    resolved_root = resolve_mvtec_root(data_root)

    from ad.models import build_model

    records = scan_test_split(resolved_root, category)
    img_size = int(manifest["locked_scoring_protocol"]["img_size"])
    sigma = float(manifest["locked_scoring_protocol"]["gaussian_sigma_at_input"])
    score_mode = str(manifest["locked_scoring_protocol"]["image_score_mode"])
    eval_bs = int(cfg.get("eval", {}).get("batch_size", 16))
    num_workers = int(cfg.get("eval", {}).get("num_workers", 2))

    ckpt_path = run_dir / manifest["checkpoints"][category]["relative_path"]
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    model.load_trainable_state_dict(ckpt["trainable_state_dict"])
    model.eval()

    dataset = make_test_dataset(records, img_size=img_size)
    loader = DataLoader(
        dataset,
        batch_size=eval_bs,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    t0 = time.perf_counter()
    raw_maps: list[tuple[int, tuple[int, int], np.ndarray]] = []
    with torch.no_grad():
        for tensors, indices, hs, ws in loader:
            tensors = tensors.to(device, non_blocking=True)
            preds = model.predict_anomaly_map(tensors).detach().cpu()  # [B, H_p, W_p]
            for j in range(preds.shape[0]):
                idx = int(indices[j].item())
                orig_hw = (int(hs[j].item()), int(ws[j].item()))
                raw_maps.append((idx, orig_hw, preds[j].numpy()))

    del model, ckpt, loader, dataset
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    raw_maps.sort(key=lambda x: x[0])
    if [x[0] for x in raw_maps] != list(range(len(records))):
        raise RuntimeError(f"Index alignment mismatch during evaluation for {category}")

    image_labels: list[int] = []
    image_scores: list[float] = []
    pixel_masks: list[np.ndarray] = []
    anomaly_maps: list[np.ndarray] = []
    n_pixels = 0

    for idx, orig_hw, raw_map in raw_maps:
        rec = records[idx]
        score_map = restore_anomaly_map(
            raw_map,
            orig_hw=orig_hw,
            input_hw=(img_size, img_size),
            gaussian_sigma_at_input=sigma,
        )
        gt_mask = load_gt_mask(rec, orig_hw=orig_hw)
        if score_map.shape != gt_mask.shape:
            raise ValueError(f"Shape mismatch for {rec.sample_id}: {score_map.shape} vs {gt_mask.shape}")

        img_score = compute_image_score(score_map, mode=score_mode)
        image_labels.append(1 if rec.is_defect else 0)
        image_scores.append(img_score)
        pixel_masks.append(gt_mask)
        anomaly_maps.append(score_map)
        n_pixels += int(gt_mask.size)

    img_auc = image_auroc(np.asarray(image_labels, dtype=np.uint8), np.asarray(image_scores, dtype=np.float32))
    pix_auc = pixel_auroc(pixel_masks, anomaly_maps)
    elapsed = time.perf_counter() - t0
    peak_rss_mb = _get_peak_rss_mb()

    _save_qualitative_examples(run_dir, category, records, image_scores, pixel_masks, anomaly_maps)

    del raw_maps, pixel_masks, anomaly_maps
    gc.collect()

    n_defect = sum(image_labels)
    n_good = len(image_labels) - n_defect
    cat_result = {
        "category": category,
        "n_images": len(records),
        "n_good": n_good,
        "n_defect": n_defect,
        "n_pixels": n_pixels,
        "image_auroc": float(img_auc),
        "pixel_auroc": float(pix_auc),
        "image_auroc_4dp": f"{img_auc:.4f}",
        "pixel_auroc_4dp": f"{pix_auc:.4f}",
        "infer_eval_seconds": round(elapsed, 2),
        "peak_rss_mb": round(peak_rss_mb, 2),
    }

    eval_dir = run_dir / "eval_per_category"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / f"eval_{category}.json").write_text(
        json.dumps(cat_result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[EVAL {category:12s}] Image AUROC={img_auc:.4f}, Pixel AUROC={pix_auc:.4f}, "
        f"pixels={n_pixels:,}, rss={peak_rss_mb:.1f} MB, time={elapsed:.1f}s",
        flush=True,
    )
    return cat_result


def aggregate_results(
    run_dir: str | Path,
    expected_categories: Sequence[str],
    method_name: str,
    manifest_sha256: str,
) -> dict[str, Any]:
    """Aggregate per-category results; macro is null if any expected category is missing."""
    out_dir = Path(run_dir).resolve()
    eval_dir = out_dir / "eval_per_category"
    classes: dict[str, Any] = {}
    missing: list[str] = []

    for cat in expected_categories:
        cat_file = eval_dir / f"eval_{cat}.json"
        if cat_file.is_file():
            classes[cat] = json.loads(cat_file.read_text(encoding="utf-8"))
        else:
            missing.append(cat)

    if len(missing) == 0 and len(expected_categories) > 0:
        status = "complete"
        # Compute macro average from full-precision unrounded per-class scores.
        macro_img = sum(float(classes[c]["image_auroc"]) for c in expected_categories) / float(
            len(expected_categories)
        )
        macro_pix = sum(float(classes[c]["pixel_auroc"]) for c in expected_categories) / float(
            len(expected_categories)
        )
        macro = {
            "num_categories": len(expected_categories),
            "image_auroc": float(macro_img),
            "pixel_auroc": float(macro_pix),
            "image_auroc_4dp": f"{macro_img:.4f}",
            "pixel_auroc_4dp": f"{macro_pix:.4f}",
        }
    else:
        status = "incomplete"
        macro = None

    summary = {
        "run_id": out_dir.name,
        "method": method_name,
        "manifest_sha256": manifest_sha256,
        "status": status,
        "expected_categories": list(expected_categories),
        "missing_categories": missing,
        "classes": classes,
        "macro": macro,
    }
    (out_dir / "results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    csv_rows: list[dict[str, Any]] = []
    for cat in expected_categories:
        if cat in classes:
            r = classes[cat]
            csv_rows.append(
                {
                    "method": method_name,
                    "category": cat,
                    "n_images": r["n_images"],
                    "n_good": r["n_good"],
                    "n_defect": r["n_defect"],
                    "n_pixels": r["n_pixels"],
                    "image_auroc": r["image_auroc"],
                    "pixel_auroc": r["pixel_auroc"],
                    "image_auroc_4dp": r["image_auroc_4dp"],
                    "pixel_auroc_4dp": r["pixel_auroc_4dp"],
                }
            )
    if macro is not None:
        csv_rows.append(
            {
                "method": method_name,
                "category": f"MACRO_AVG_{len(expected_categories)}",
                "n_images": sum(classes[c]["n_images"] for c in expected_categories),
                "n_good": sum(classes[c]["n_good"] for c in expected_categories),
                "n_defect": sum(classes[c]["n_defect"] for c in expected_categories),
                "n_pixels": sum(classes[c]["n_pixels"] for c in expected_categories),
                "image_auroc": macro["image_auroc"],
                "pixel_auroc": macro["pixel_auroc"],
                "image_auroc_4dp": macro["image_auroc_4dp"],
                "pixel_auroc_4dp": macro["pixel_auroc_4dp"],
            }
        )

    csv_path = out_dir / "results_table.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "method",
            "category",
            "n_images",
            "n_good",
            "n_defect",
            "n_pixels",
            "image_auroc",
            "pixel_auroc",
            "image_auroc_4dp",
            "pixel_auroc_4dp",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    return summary


def run_evaluation(
    manifest_path: str | Path,
    data_root: str | Path,
    project_root: str | Path,
    isolated_subprocesses: bool = True,
) -> dict[str, Any]:
    """Run locked per-category evaluation (each category in its own subprocess by default)."""
    proj_path = Path(project_root).resolve()
    m_path = Path(manifest_path).resolve()
    run_course_self_check(proj_path)

    manifest, _ = verify_eval_manifest(m_path, proj_path)
    run_dir = m_path.parent
    categories = list(manifest["locked_scoring_protocol"]["categories"])
    manifest_sha = ""
    from ad.manifest import sha256_file

    manifest_sha = sha256_file(m_path)

    for cat in categories:
        if isolated_subprocesses:
            cmd = [
                sys.executable,
                "-m",
                "ad",
                "eval-single",
                "--manifest",
                str(m_path),
                "--data-root",
                str(data_root),
                "--project-root",
                str(proj_path),
                "--category",
                cat,
            ]
            subprocess.run(cmd, cwd=str(proj_path), check=True)
        else:
            evaluate_single_category(m_path, data_root, proj_path, cat)

    return aggregate_results(
        run_dir=run_dir,
        expected_categories=categories,
        method_name=str(manifest["method"]),
        manifest_sha256=manifest_sha,
    )
