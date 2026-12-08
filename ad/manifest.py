"""Locking manifest creation and cryptographic verification for zero-leakage evaluation."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import PIL
import scipy
import sklearn
import yaml


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _runtime_versions() -> dict[str, str]:
    versions = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "pillow": PIL.__version__,
        "scipy": scipy.__version__,
        "pyyaml": yaml.__version__,
    }
    for mod_name in ("torch", "torchvision", "timm"):
        try:
            mod = __import__(mod_name)
            versions[mod_name] = getattr(mod, "__version__", "installed")
        except ImportError:
            versions[mod_name] = "not_installed"
    return versions


def create_eval_manifest(
    run_dir: str | Path,
    config_path: str | Path,
    project_root: str | Path,
) -> Path:
    """Create `eval_manifest.json` locking config, scorer, and trained checkpoints."""
    run_path = Path(run_dir).resolve()
    cfg_path = Path(config_path).resolve()
    proj_path = Path(project_root).resolve()

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    categories: list[str] = list(cfg["data"]["categories"])
    metrics_py = proj_path / "course" / "metrics.py"
    check_py = proj_path / "course" / "check_metrics.py"
    if not metrics_py.is_file() or not check_py.is_file():
        raise FileNotFoundError("Missing course/metrics.py or course/check_metrics.py")

    checkpoints: dict[str, dict[str, Any]] = {}
    for cat in categories:
        ckpt = run_path / "checkpoints" / cat / "final.pth"
        if not ckpt.is_file():
            raise FileNotFoundError(
                f"Cannot lock manifest: missing trained checkpoint for {cat}: {ckpt}"
            )
        checkpoints[cat] = {
            "relative_path": f"checkpoints/{cat}/final.pth",
            "size_bytes": ckpt.stat().st_size,
            "sha256": sha256_file(ckpt),
        }

    locked_config_copy = run_path / "protocol_locked.yaml"
    locked_config_copy.write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8")

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_path.name,
        "method": cfg["experiment"]["name"],
        "config_path": str(cfg_path),
        "locked_config_file": "protocol_locked.yaml",
        "config_sha256": sha256_file(locked_config_copy),
        "course_metrics_sha256": sha256_file(metrics_py),
        "course_check_metrics_sha256": sha256_file(check_py),
        "locked_scoring_protocol": {
            "categories": categories,
            "img_size": int(cfg["data"]["img_size"]),
            "resize_mode": "direct_full_image_bilinear_no_center_crop",
            "restore_mode": "bilinear",
            "align_corners": False,
            "gaussian_sigma_at_input": float(cfg["eval"]["gaussian_sigma_at_input"]),
            "image_score_mode": str(cfg["eval"]["image_score_mode"]),
            "checkpoint_selection_rule": str(cfg["train"]["checkpoint_rule"]),
        },
        "runtime_versions": _runtime_versions(),
        "checkpoints": checkpoints,
    }

    manifest_path = run_path / "eval_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest_path


def verify_eval_manifest(
    manifest_path: str | Path,
    project_root: str | Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify SHA-256 integrity of locked config, course scorer, and all checkpoints."""
    m_path = Path(manifest_path).resolve()
    run_path = m_path.parent
    proj_path = Path(project_root).resolve()

    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    locked_cfg_path = run_path / manifest["locked_config_file"]
    if not locked_cfg_path.is_file():
        raise FileNotFoundError(f"Missing locked config file: {locked_cfg_path}")
    if sha256_file(locked_cfg_path) != manifest["config_sha256"]:
        raise RuntimeError("Integrity check failed: protocol_locked.yaml SHA-256 mismatch!")

    metrics_py = proj_path / "course" / "metrics.py"
    check_py = proj_path / "course" / "check_metrics.py"
    if sha256_file(metrics_py) != manifest["course_metrics_sha256"]:
        raise RuntimeError("Integrity check failed: course/metrics.py was modified!")
    if sha256_file(check_py) != manifest["course_check_metrics_sha256"]:
        raise RuntimeError("Integrity check failed: course/check_metrics.py was modified!")

    for cat, meta in manifest["checkpoints"].items():
        ckpt = run_path / meta["relative_path"]
        if not ckpt.is_file():
            raise FileNotFoundError(f"Missing locked checkpoint for {cat}: {ckpt}")
        if sha256_file(ckpt) != meta["sha256"]:
            raise RuntimeError(f"Integrity check failed: checkpoint SHA-256 mismatch for {cat}!")

    cfg = yaml.safe_load(locked_cfg_path.read_text(encoding="utf-8"))
    return manifest, cfg
