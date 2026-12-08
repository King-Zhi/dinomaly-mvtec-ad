"""Dataset scanning, strict pairing, image/mask loading, and fingerprint audit."""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from PIL import Image

from ad.constants import IMAGENET_MEAN, IMAGENET_STD, MVTEC_CATEGORIES


@dataclass(frozen=True)
class SampleRecord:
    """Single MVTec AD test sample with strict full-identity pairing."""

    category: str
    defect_type: str
    filename: str
    sample_id: tuple[str, str, str]
    image_path: Path
    mask_path: Optional[Path]
    is_defect: bool


def resolve_mvtec_root(root: str | Path) -> Path:
    """Resolve the directory whose direct children are the 15 MVTec categories."""
    base = Path(root)
    if not base.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {base}")
    if all((base / cat).is_dir() for cat in MVTEC_CATEGORIES):
        return base
    for child in sorted(base.iterdir()):
        if child.is_dir() and all((child / cat).is_dir() for cat in MVTEC_CATEGORIES):
            return child
    for candidate in sorted(base.rglob("bottle")):
        parent = candidate.parent
        if all((parent / cat).is_dir() for cat in MVTEC_CATEGORIES):
            return parent
    raise FileNotFoundError(
        f"Could not find all 15 MVTec AD category directories under: {base}"
    )


def scan_train_good(data_root: str | Path, category: str) -> list[Path]:
    """Scan ONLY `<category>/train/good/*.png`. Never touches `test` or `ground_truth`."""
    train_good_dir = Path(data_root) / category / "train" / "good"
    if not train_good_dir.is_dir():
        raise FileNotFoundError(f"Missing train/good directory: {train_good_dir}")
    files = sorted(
        (p for p in train_good_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png"),
        key=lambda p: p.name,
    )
    if not files:
        raise ValueError(f"No PNG images found in {train_good_dir}")
    names = [p.name for p in files]
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate training filenames in {train_good_dir}")
    return files


def scan_test_split(data_root: str | Path, category: str) -> list[SampleRecord]:
    """Scan `<category>/test` and `<category>/ground_truth` with strict 1-to-1 pairing."""
    cat_dir = Path(data_root) / category
    test_dir = cat_dir / "test"
    gt_dir = cat_dir / "ground_truth"
    if not test_dir.is_dir():
        raise FileNotFoundError(f"Missing test directory: {test_dir}")

    defect_dirs = sorted((d for d in test_dir.iterdir() if d.is_dir()), key=lambda d: d.name)
    if not defect_dirs:
        raise ValueError(f"No test subdirectories found in {test_dir}")

    gt_defect_dirs = (
        {d.name: d for d in gt_dir.iterdir() if d.is_dir()} if gt_dir.is_dir() else {}
    )
    test_defect_names = {d.name for d in defect_dirs if d.name != "good"}
    if "good" in gt_defect_dirs:
        raise ValueError(f"Unexpected ground_truth/good directory in {gt_dir}")
    extra_gt_dirs = set(gt_defect_dirs.keys()) - test_defect_names
    if extra_gt_dirs:
        raise ValueError(
            f"Orphan ground_truth defect directories for {category}: {sorted(extra_gt_dirs)}"
        )

    records: list[SampleRecord] = []
    seen_ids: set[tuple[str, str, str]] = set()
    n_good = 0
    n_defect = 0

    for d_dir in defect_dirs:
        defect_type = d_dir.name
        img_files = sorted(
            (p for p in d_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png"),
            key=lambda p: p.name,
        )
        if not img_files:
            raise ValueError(f"Empty test defect directory: {d_dir}")

        if defect_type == "good":
            for img_path in img_files:
                sid = (category, defect_type, img_path.name)
                if sid in seen_ids:
                    raise ValueError(f"Duplicate sample_id: {sid}")
                seen_ids.add(sid)
                records.append(
                    SampleRecord(
                        category=category,
                        defect_type=defect_type,
                        filename=img_path.name,
                        sample_id=sid,
                        image_path=img_path,
                        mask_path=None,
                        is_defect=False,
                    )
                )
                n_good += 1
        else:
            gt_sub = gt_defect_dirs.get(defect_type)
            if gt_sub is None or not gt_sub.is_dir():
                raise ValueError(
                    f"Missing ground_truth/{defect_type} directory for {category}"
                )
            gt_files = {
                p.name: p
                for p in gt_sub.iterdir()
                if p.is_file() and p.suffix.lower() == ".png"
            }
            matched_gt: set[str] = set()
            for img_path in img_files:
                sid = (category, defect_type, img_path.name)
                if sid in seen_ids:
                    raise ValueError(f"Duplicate sample_id: {sid}")
                seen_ids.add(sid)
                expected_mask_name = f"{img_path.stem}_mask.png"
                if expected_mask_name not in gt_files:
                    raise ValueError(
                        f"Missing ground truth mask for {sid}: expected {gt_sub / expected_mask_name}"
                    )
                matched_gt.add(expected_mask_name)
                records.append(
                    SampleRecord(
                        category=category,
                        defect_type=defect_type,
                        filename=img_path.name,
                        sample_id=sid,
                        image_path=img_path,
                        mask_path=gt_files[expected_mask_name],
                        is_defect=True,
                    )
                )
                n_defect += 1
            orphan_masks = set(gt_files.keys()) - matched_gt
            if orphan_masks:
                raise ValueError(
                    f"Orphan ground_truth masks in {gt_sub}: {sorted(orphan_masks)}"
                )

    if n_good == 0 or n_defect == 0:
        raise ValueError(
            f"Category {category} must contain both normal and defect test images "
            f"(got good={n_good}, defect={n_defect})"
        )

    records.sort(key=lambda r: r.sample_id)
    return records


def load_rgb_image(path: str | Path) -> tuple[Image.Image, tuple[int, int]]:
    """Open an image, capture `(orig_h, orig_w)`, and convert to 3-channel RGB."""
    with Image.open(path) as im:
        im.load()
        orig_hw = (im.height, im.width)
        rgb = im.convert("RGB")
    return rgb, orig_hw


def load_gt_mask(record: SampleRecord, orig_hw: tuple[int, int]) -> np.ndarray:
    """Load and validate original-resolution `{0, 255}` uint8 ground-truth mask."""
    if not record.is_defect:
        if record.mask_path is not None:
            raise ValueError(f"Normal sample should not have mask_path: {record.sample_id}")
        return np.zeros(orig_hw, dtype=np.uint8)

    if record.mask_path is None or not record.mask_path.is_file():
        raise FileNotFoundError(f"Missing mask file for defect sample: {record.sample_id}")

    with Image.open(record.mask_path) as im:
        im.load()
        arr = np.asarray(im)

    if arr.ndim != 2:
        raise ValueError(
            f"Mask must be 2D single-channel for {record.sample_id}, got shape {arr.shape}"
        )
    if arr.shape != orig_hw:
        raise ValueError(
            f"Mask shape {arr.shape} does not match image orig_hw {orig_hw} for {record.sample_id}"
        )
    if arr.dtype == np.bool_:
        raise ValueError(
            f"Mask must use 0/255 encoding rather than boolean image mode for {record.sample_id}"
        )
    if not np.isin(arr, (0, 255)).all():
        bad_vals = np.unique(arr)
        raise ValueError(
            f"Mask values must be strictly in {{0, 255}} for {record.sample_id}, got {bad_vals}"
        )
    if not bool(arr.any()):
        raise ValueError(f"Defect sample has an all-zero mask: {record.sample_id}")

    return arr.astype(np.uint8, copy=False)


def image_to_normalized_tensor(rgb_image: Image.Image, img_size: int):
    """Direct full-image bilinear resize (NO CenterCrop) -> normalized CHW float32 tensor."""
    import torch

    if rgb_image.mode != "RGB":
        rgb_image = rgb_image.convert("RGB")
    resized = rgb_image.resize((img_size, img_size), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean) / std


def _read_png_wh(path: Path) -> tuple[int, int]:
    with open(path, "rb") as f:
        header = f.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n":
        with Image.open(path) as im:
            return im.width, im.height
    return struct.unpack(">II", header[16:24])


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_dataset_fingerprint(
    data_root: str | Path,
    fingerprint_path: str | Path,
    check_sha256: bool = True,
) -> dict[str, Any]:
    """Verify an extracted MVTec AD directory against `course_dataset_fingerprint.json`."""
    resolved_root = resolve_mvtec_root(data_root)
    with open(fingerprint_path, "r", encoding="utf-8") as f:
        fp = json.load(f)

    expected_files: dict[str, dict[str, Any]] = fp["files"]
    actual_files: dict[str, Path] = {}
    for cat in MVTEC_CATEGORIES:
        cat_dir = resolved_root / cat
        for p in cat_dir.rglob("*.png"):
            rel = p.relative_to(resolved_root).as_posix()
            actual_files[rel] = p

    expected_keys = set(expected_files.keys())
    actual_keys = set(actual_files.keys())
    missing = sorted(expected_keys - actual_keys)
    extra = sorted(actual_keys - expected_keys)
    size_mismatches: list[dict[str, Any]] = []
    sha_mismatches: list[dict[str, Any]] = []

    for rel in sorted(expected_keys & actual_keys):
        p = actual_files[rel]
        meta = expected_files[rel]
        w, h = _read_png_wh(p)
        if w != meta["width"] or h != meta["height"]:
            size_mismatches.append(
                {
                    "path": rel,
                    "expected": [meta["width"], meta["height"]],
                    "actual": [w, h],
                }
            )
        if check_sha256:
            sha = _sha256_file(p)
            if sha != meta["sha256"]:
                sha_mismatches.append(
                    {
                        "path": rel,
                        "expected": meta["sha256"],
                        "actual": sha,
                    }
                )

    exact_match = (
        len(missing) == 0
        and len(extra) == 0
        and len(size_mismatches) == 0
        and len(sha_mismatches) == 0
    )
    return {
        "resolved_root": str(resolved_root),
        "expected_png_count": len(expected_keys),
        "actual_png_count": len(actual_keys),
        "missing_count": len(missing),
        "extra_count": len(extra),
        "size_mismatch_count": len(size_mismatches),
        "sha256_mismatch_count": len(sha_mismatches),
        "missing_sample": missing[:20],
        "extra_sample": extra[:20],
        "size_mismatch_sample": size_mismatches[:20],
        "sha256_mismatch_sample": sha_mismatches[:20],
        "exact_match": exact_match,
    }


def make_train_dataset(
    paths: list[Path],
    img_size: int,
    transform: Optional[Callable[[Image.Image], Image.Image]] = None,
):
    """Build a torch Dataset over train/good image paths without importing torch at module top."""
    from torch.utils.data import Dataset

    class _TrainGoodDataset(Dataset):
        def __init__(self) -> None:
            self.paths = list(paths)

        def __len__(self) -> int:
            return len(self.paths)

        def __getitem__(self, idx: int):
            rgb, _ = load_rgb_image(self.paths[idx])
            if transform is not None:
                rgb = transform(rgb)
            return image_to_normalized_tensor(rgb, img_size=img_size)

    return _TrainGoodDataset()


def make_test_dataset(records: list[SampleRecord], img_size: int):
    """Build a torch Dataset yielding `(tensor, index)` while preserving original indices."""
    from torch.utils.data import Dataset

    class _TestEvalDataset(Dataset):
        def __init__(self) -> None:
            self.records = list(records)

        def __len__(self) -> int:
            return len(self.records)

        def __getitem__(self, idx: int):
            rec = self.records[idx]
            rgb, orig_hw = load_rgb_image(rec.image_path)
            tensor = image_to_normalized_tensor(rgb, img_size=img_size)
            return tensor, idx, orig_hw[0], orig_hw[1]

    return _TestEvalDataset()
