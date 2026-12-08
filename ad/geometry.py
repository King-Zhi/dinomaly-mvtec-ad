"""Geometry restoration and spatial alignment utilities (zero CenterCrop)."""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.ndimage import gaussian_filter


def bilinear_resize_align_corners_false_np(
    arr_2d: np.ndarray, out_hw: tuple[int, int]
) -> np.ndarray:
    """Pure-NumPy exact reference for `F.interpolate(..., mode='bilinear', align_corners=False)`."""
    arr = np.asarray(arr_2d, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {arr.shape}")
    in_h, in_w = arr.shape
    out_h, out_w = int(out_hw[0]), int(out_hw[1])
    if out_h <= 0 or out_w <= 0:
        raise ValueError(f"Output shape must be positive, got {out_hw}")
    if (in_h, in_w) == (out_h, out_w):
        return arr.copy()

    def _axis_weights(in_n: int, out_n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        scale = float(in_n) / float(out_n)
        src = (np.arange(out_n, dtype=np.float64) + 0.5) * scale - 0.5
        src = np.clip(src, 0.0, float(in_n - 1))
        idx0 = np.floor(src).astype(np.int64)
        idx1 = np.minimum(idx0 + 1, in_n - 1)
        w1 = (src - idx0).astype(np.float32)
        return idx0, idx1, w1

    y0, y1, wy = _axis_weights(in_h, out_h)
    x0, x1, wx = _axis_weights(in_w, out_w)

    v00 = arr[y0[:, None], x0[None, :]]
    v01 = arr[y0[:, None], x1[None, :]]
    v10 = arr[y1[:, None], x0[None, :]]
    v11 = arr[y1[:, None], x1[None, :]]

    wy2 = wy[:, None]
    wx2 = wx[None, :]
    top = v00 * (1.0 - wx2) + v01 * wx2
    bot = v10 * (1.0 - wx2) + v11 * wx2
    out = top * (1.0 - wy2) + bot * wy2
    return out.astype(np.float32, copy=False)


def _interpolate_bilinear_align_false(arr_2d, out_hw: tuple[int, int]) -> np.ndarray:
    try:
        import torch
        import torch.nn.functional as F

        if isinstance(arr_2d, torch.Tensor):
            t = arr_2d.detach().to(dtype=torch.float32)
        else:
            t = torch.from_numpy(np.asarray(arr_2d, dtype=np.float32))
        if t.ndim != 2:
            raise ValueError(f"Expected 2D anomaly map, got shape {tuple(t.shape)}")
        out = F.interpolate(
            t[None, None], size=out_hw, mode="bilinear", align_corners=False
        )[0, 0]
        return out.cpu().contiguous().numpy().astype(np.float32, copy=False)
    except ImportError:
        arr = np.asarray(arr_2d, dtype=np.float32)
        return bilinear_resize_align_corners_false_np(arr, out_hw)


def restore_anomaly_map(
    amap_2d,
    orig_hw: tuple[int, int],
    input_hw: Optional[tuple[int, int]] = None,
    gaussian_sigma_at_input: float = 0.0,
) -> np.ndarray:
    """Restore a continuous 2D anomaly map to `orig_hw` via `bilinear` with `align_corners=False`.

    If `gaussian_sigma_at_input > 0` and `input_hw` is provided:
    1) bilinearly upsample (align_corners=False) to fixed `input_hw`,
    2) apply Gaussian smoothing at fixed `input_hw` scale,
    3) bilinearly restore (align_corners=False) to `orig_hw`.
    """
    orig_h, orig_w = int(orig_hw[0]), int(orig_hw[1])
    if gaussian_sigma_at_input < 0:
        raise ValueError(f"gaussian_sigma_at_input must be >= 0, got {gaussian_sigma_at_input}")

    if gaussian_sigma_at_input > 0.0:
        target_smooth_hw = (
            (int(input_hw[0]), int(input_hw[1])) if input_hw is not None else (orig_h, orig_w)
        )
        at_input = _interpolate_bilinear_align_false(amap_2d, target_smooth_hw)
        smoothed = gaussian_filter(
            at_input, sigma=float(gaussian_sigma_at_input), mode="reflect"
        ).astype(np.float32, copy=False)
        restored = _interpolate_bilinear_align_false(smoothed, (orig_h, orig_w))
    else:
        restored = _interpolate_bilinear_align_false(amap_2d, (orig_h, orig_w))

    if restored.shape != (orig_h, orig_w):
        raise RuntimeError(f"Restored shape mismatch: {restored.shape} != {(orig_h, orig_w)}")
    if not np.isfinite(restored).all():
        raise ValueError("Non-finite values encountered in restored anomaly map.")
    return np.ascontiguousarray(restored, dtype=np.float32)


def compute_image_score(score_map: np.ndarray, mode: str = "max") -> float:
    """Compute pre-registered image-level anomaly score from original-size continuous map."""
    if mode == "max":
        return float(np.max(score_map))
    if mode == "top1pct_mean":
        flat = score_map.ravel()
        k = max(1, int(np.ceil(flat.size * 0.01)))
        top_vals = np.partition(flat, -k)[-k:]
        return float(np.mean(top_vals))
    raise ValueError(f"Unsupported image_score_mode: {mode!r}")
