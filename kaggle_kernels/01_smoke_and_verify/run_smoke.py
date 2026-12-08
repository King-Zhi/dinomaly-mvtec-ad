"""Kaggle GPU smoke test: unit tests + dataset fingerprint audit + short train-only smoke + screw RAM bench."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path


def _copy_code_to_working(input_root: Path, proj_dir: Path) -> None:
    print("Top-level /kaggle/input entries:", sorted(str(p) for p in input_root.iterdir()))
    zips = list(input_root.rglob("project_bundle.zip"))
    if zips:
        print("Unpacking code bundle:", zips[0])
        with zipfile.ZipFile(zips[0], "r") as z:
            z.extractall(proj_dir)
        return
    cfg_matches = [p for p in input_root.rglob("protocol.yaml") if p.parent.name == "configs"]
    if cfg_matches:
        code_root = cfg_matches[0].parent.parent
        print("Copying unpacked code dataset from:", code_root)
        shutil.copytree(code_root, proj_dir, dirs_exist_ok=True)
        return
    raise FileNotFoundError(f"Could not find project_bundle.zip or configs/protocol.yaml under {input_root}")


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
    smoke_tmp = Path("/tmp/smoke_tmp")
    for d in (proj_dir, smoke_tmp):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    _copy_code_to_working(input_root, proj_dir)

    mvtec_root = _find_mvtec_root(input_root)
    print("Resolved MVTec AD root:", mvtec_root)

    _ensure_timm()

    sys.path.insert(0, str(proj_dir))
    os.chdir(proj_dir)

    import timm
    import torch

    gpu_info = {
        "python": sys.version,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0,
        "timm": timm.__version__,
        "disk_free_gb": round(shutil.disk_usage(work_root).free / (1024**3), 2),
    }
    print("Environment:", json.dumps(gpu_info, indent=2))
    (work_root / "env_info.json").write_text(json.dumps(gpu_info, indent=2), encoding="utf-8")

    # 1. Official course metric checks + all 5 unit tests (including PyTorch models & F.interpolate)
    subprocess.run([sys.executable, "-B", "check_metrics.py"], cwd=str(proj_dir / "course"), check=True)
    subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], cwd=str(proj_dir), check=True)

    # Verify exact numerical agreement between NumPy reference and PyTorch F.interpolate
    import numpy as np
    import torch.nn.functional as F
    from ad.geometry import bilinear_resize_align_corners_false_np

    arr = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)
    t_out = F.interpolate(torch.from_numpy(arr)[None, None], size=(4, 4), mode="bilinear", align_corners=False)[0, 0].numpy()
    n_out = bilinear_resize_align_corners_false_np(arr, (4, 4))
    assert np.allclose(t_out, n_out, atol=1e-6), f"Torch vs NumPy mismatch: {t_out} vs {n_out}"
    assert abs(float(t_out[1, 1]) - 0.75) < 1e-6, f"Expected 0.75 at [1,1], got {t_out[1, 1]}"
    print("Verified Torch F.interpolate == NumPy reference and [1,1] == 0.75.")

    # 2. Cryptographic fingerprint audit against user's dataset1.zip + dataset2.zip
    t_audit = time.perf_counter()
    from ad.data import verify_dataset_fingerprint

    audit_report = verify_dataset_fingerprint(
        data_root=mvtec_root,
        fingerprint_path=proj_dir / "configs" / "course_dataset_fingerprint.json",
        check_sha256=True,
    )
    audit_report["audit_seconds"] = round(time.perf_counter() - t_audit, 2)
    (work_root / "dataset_audit.json").write_text(
        json.dumps(audit_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"Dataset audit exact_match={audit_report['exact_match']}, "
        f"matched={audit_report['actual_png_count']}/{audit_report['expected_png_count']}, "
        f"sha_mismatches={audit_report['sha256_mismatch_count']}"
    )

    # 3. Training-only short smoke runs on grid (grayscale) & toothbrush (RGB) — ZERO test set access!
    smoke_results = {}

    # 3a. Dinomaly 30 steps
    from ad.train import run_training

    dinomaly_metas = run_training(
        config_path=proj_dir / "configs" / "protocol.yaml",
        train_root=mvtec_root,
        run_dir=smoke_tmp / "smoke_runs" / "dinomaly_smoke",
        project_root=proj_dir,
        categories_override=["grid", "toothbrush"],
        steps_override=30,
        resume=False,
    )
    smoke_results["dinomaly"] = dinomaly_metas

    # 3b. RD4AD 2 epochs (via temp patched yaml)
    import yaml

    rd_cfg = yaml.safe_load((proj_dir / "configs" / "ablations" / "cmp_rd4ad_5cat.yaml").read_text(encoding="utf-8"))
    rd_cfg["data"]["categories"] = ["grid", "toothbrush"]
    rd_cfg["train"]["epochs"] = 2
    rd_cfg["train"]["log_every"] = 5
    rd_tmp = smoke_tmp / "smoke_rd4ad.yaml"
    rd_tmp.write_text(yaml.safe_dump(rd_cfg), encoding="utf-8")
    smoke_results["rd4ad"] = run_training(
        config_path=rd_tmp,
        train_root=mvtec_root,
        run_dir=smoke_tmp / "smoke_runs" / "rd4ad_smoke",
        project_root=proj_dir,
        resume=False,
    )

    # 3c. SimpleNet 2 epochs
    sn_cfg = yaml.safe_load((proj_dir / "configs" / "ablations" / "cmp_simplenet_5cat.yaml").read_text(encoding="utf-8"))
    sn_cfg["data"]["categories"] = ["grid", "toothbrush"]
    sn_cfg["train"]["epochs"] = 2
    sn_cfg["train"]["log_every"] = 5
    sn_tmp = smoke_tmp / "smoke_simplenet.yaml"
    sn_tmp.write_text(yaml.safe_dump(sn_cfg), encoding="utf-8")
    smoke_results["simplenet"] = run_training(
        config_path=sn_tmp,
        train_root=mvtec_root,
        run_dir=smoke_tmp / "smoke_runs" / "simplenet_smoke",
        project_root=proj_dir,
        resume=False,
    )

    (work_root / "smoke_train_summary.json").write_text(
        json.dumps(smoke_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Clean temp smoke checkpoints
    shutil.rmtree(smoke_tmp, ignore_errors=True)

    # 4. Synthetic screw-scale (160 x 1024 x 1024) pixel_auroc RAM benchmark in isolated subprocess
    bench_out = subprocess.check_output(
        [sys.executable, "-m", "ad", "bench-screw-ram", "--project-root", str(proj_dir)],
        cwd=str(proj_dir),
        text=True,
    )
    print("Screw-scale RAM benchmark:\n", bench_out)
    (work_root / "screw_ram_benchmark.json").write_text(bench_out, encoding="utf-8")
    print("SMOKE TEST COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
