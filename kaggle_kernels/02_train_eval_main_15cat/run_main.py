"""Kaggle GPU full 15-category locked Dinomaly training -> manifest lock -> isolated eval -> visualize."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


def _copy_code_to_working(input_root: Path, proj_dir: Path) -> None:
    zips = list(input_root.rglob("project_bundle.zip"))
    if zips:
        with zipfile.ZipFile(zips[0], "r") as z:
            z.extractall(proj_dir)
        return
    cfg_matches = [p for p in input_root.rglob("protocol.yaml") if p.parent.name == "configs"]
    if cfg_matches:
        shutil.copytree(cfg_matches[0].parent.parent, proj_dir, dirs_exist_ok=True)
        return
    raise FileNotFoundError(f"Could not find project code under {input_root}")


def _find_mvtec_root(search_root: Path) -> Path:
    required = ("bottle", "cable", "grid", "screw", "transistor", "zipper")
    for p in [search_root, *sorted(search_root.rglob("bottle"))]:
        parent = p if p == search_root else p.parent
        if all((parent / c).is_dir() for c in required):
            return parent
    raise FileNotFoundError(f"Could not locate 15-category MVTec AD root under {search_root}")


def _ensure_timm() -> None:
    try:
        import timm
        from packaging.version import Version

        if Version(timm.__version__) >= Version("1.0.0"):
            return
    except Exception:
        pass
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--upgrade", "timm>=1.0.0"],
        check=True,
    )


def main() -> None:
    input_root = Path("/kaggle/input")
    work_root = Path("/kaggle/working")
    proj_dir = Path("/tmp/project")
    if proj_dir.exists():
        shutil.rmtree(proj_dir)
    proj_dir.mkdir(parents=True, exist_ok=True)

    _copy_code_to_working(input_root, proj_dir)

    mvtec_root = _find_mvtec_root(input_root)
    _ensure_timm()

    sys.path.insert(0, str(proj_dir))
    os.chdir(proj_dir)

    import torch

    num_gpus = max(1, torch.cuda.device_count()) if torch.cuda.is_available() else 1
    print(f"Detected {num_gpus} GPU(s) for parallel category training.", flush=True)

    run_dir = work_root / "runs" / "main_dinomaly"
    from ad.evaluate import run_evaluation
    from ad.manifest import create_eval_manifest
    from ad.train import run_training
    from ad.visualize import generate_run_visualizations

    cfg_path = proj_dir / "configs" / "protocol.yaml"
    run_training(
        config_path=cfg_path,
        train_root=mvtec_root,
        run_dir=run_dir,
        project_root=proj_dir,
        resume=True,
        num_gpus=num_gpus,
    )
    manifest_path = create_eval_manifest(run_dir, cfg_path, proj_dir)
    summary = run_evaluation(
        manifest_path=manifest_path,
        data_root=mvtec_root,
        project_root=proj_dir,
        isolated_subprocesses=True,
    )
    generate_run_visualizations(run_dir)
    print("MAIN 15-CATEGORY MACRO:", json.dumps(summary["macro"], indent=2))

    if summary["status"] == "complete":
        # Checkpoint SHA-256 digests are locked in eval_manifest.json; remove heavy weights before bundling.
        shutil.rmtree(run_dir / "checkpoints", ignore_errors=True)
        bundle_zip = work_root / "report_bundle_main_15cat.zip"
        with zipfile.ZipFile(bundle_zip, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for p in sorted(run_dir.rglob("*")):
                if p.is_file():
                    z.write(p, (Path("main_dinomaly") / p.relative_to(run_dir)).as_posix())
        print(f"Created {bundle_zip} ({bundle_zip.stat().st_size / (1024**2):.2f} MB)")


if __name__ == "__main__":
    main()
