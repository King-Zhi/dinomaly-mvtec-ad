"""Unified CLI entrypoint for `python -m ad ...`."""

from __future__ import annotations

import argparse
import json
import sys
import tracemalloc
from pathlib import Path

import numpy as np


def _default_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _cmd_verify_dataset(args) -> None:
    from ad.data import verify_dataset_fingerprint

    report = verify_dataset_fingerprint(
        data_root=args.data_root,
        fingerprint_path=args.fingerprint,
        check_sha256=not args.skip_sha256,
    )
    out = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(out, encoding="utf-8")
    print(out)
    if not report["exact_match"]:
        sys.exit(2)


def _cmd_bench_screw_ram(args) -> None:
    proj = Path(args.project_root).resolve()
    course_dir = proj / "course"
    if str(course_dir) not in sys.path:
        sys.path.insert(0, str(course_dir))
    from metrics import pixel_auroc

    n_imgs = int(args.n_images)
    side = int(args.side)
    rng = np.random.default_rng(0)
    masks = []
    maps = []
    tracemalloc.start()
    for i in range(n_imgs):
        m = np.zeros((side, side), dtype=np.uint8)
        if i >= 41:
            m[100:120, 100:120] = 255
        masks.append(m)
        maps.append(rng.random((side, side), dtype=np.float32))
    auc = pixel_auroc(masks, maps)
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_mb = 0.0
    try:
        import resource

        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except ImportError:
        pass
    print(
        json.dumps(
            {
                "n_images": n_imgs,
                "side": side,
                "total_pixels": n_imgs * side * side,
                "synthetic_pixel_auroc": round(auc, 6),
                "tracemalloc_current_mb": round(current / (1024**2), 2),
                "tracemalloc_peak_mb": round(peak / (1024**2), 2),
                "process_peak_rss_mb": round(rss_mb, 2),
            },
            indent=2,
        )
    )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m ad")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train on train/good only")
    p_train.add_argument("--config", required=True)
    p_train.add_argument("--train-root", required=True)
    p_train.add_argument("--run", required=True)
    p_train.add_argument("--project-root", default=str(_default_project_root()))
    p_train.add_argument("--categories", nargs="*", default=None)
    p_train.add_argument("--steps", type=int, default=None)
    p_train.add_argument("--no-resume", action="store_true")
    p_train.add_argument("--num-gpus", type=int, default=1)

    p_ts = sub.add_parser("train-single", help="Train a single category (multi-GPU worker target)")
    p_ts.add_argument("--config", required=True)
    p_ts.add_argument("--train-root", required=True)
    p_ts.add_argument("--run", required=True)
    p_ts.add_argument("--project-root", default=str(_default_project_root()))
    p_ts.add_argument("--category", required=True)
    p_ts.add_argument("--cat-index", type=int, required=True)
    p_ts.add_argument("--no-resume", action="store_true")

    p_man = sub.add_parser("manifest", help="Create locked eval_manifest.json")
    p_man.add_argument("--config", required=True)
    p_man.add_argument("--run", required=True)
    p_man.add_argument("--project-root", default=str(_default_project_root()))

    p_eval = sub.add_parser("eval", help="Evaluate all locked categories")
    p_eval.add_argument("--manifest", required=True)
    p_eval.add_argument("--data-root", required=True)
    p_eval.add_argument("--project-root", default=str(_default_project_root()))
    p_eval.add_argument("--in-process", action="store_true")

    p_es = sub.add_parser("eval-single", help="Evaluate single category (subprocess target)")
    p_es.add_argument("--manifest", required=True)
    p_es.add_argument("--data-root", required=True)
    p_es.add_argument("--project-root", default=str(_default_project_root()))
    p_es.add_argument("--category", required=True)

    p_vis = sub.add_parser("visualize", help="Generate plots and qualitative galleries")
    p_vis.add_argument("--run", required=True)

    p_rep = sub.add_parser("reproduce", help="Train -> lock manifest -> eval -> visualize")
    p_rep.add_argument("--config", required=True)
    p_rep.add_argument("--train-root", required=True)
    p_rep.add_argument("--data-root", required=True)
    p_rep.add_argument("--run", required=True)
    p_rep.add_argument("--project-root", default=str(_default_project_root()))
    p_rep.add_argument("--no-resume", action="store_true")
    p_rep.add_argument("--num-gpus", type=int, default=1)

    p_ver = sub.add_parser("verify-dataset", help="Audit extracted dataset against fingerprint")
    p_ver.add_argument("--data-root", required=True)
    p_ver.add_argument(
        "--fingerprint",
        default=str(_default_project_root() / "configs" / "course_dataset_fingerprint.json"),
    )
    p_ver.add_argument("--out", default=None)
    p_ver.add_argument("--skip-sha256", action="store_true")

    p_bench = sub.add_parser("bench-screw-ram", help="Benchmark screw-scale pixel_auroc RAM")
    p_bench.add_argument("--project-root", default=str(_default_project_root()))
    p_bench.add_argument("--n-images", type=int, default=160)
    p_bench.add_argument("--side", type=int, default=1024)

    args = parser.parse_args(argv)
    if args.command == "train":
        from ad.train import run_training

        run_training(
            config_path=args.config,
            train_root=args.train_root,
            run_dir=args.run,
            project_root=args.project_root,
            categories_override=args.categories,
            steps_override=args.steps,
            resume=not args.no_resume,
            num_gpus=args.num_gpus,
        )
    elif args.command == "train-single":
        import yaml
        from ad.train import train_single_category

        cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
        train_single_category(
            cfg=cfg,
            category=args.category,
            cat_index=args.cat_index,
            train_root=Path(args.train_root),
            run_dir=Path(args.run).resolve(),
            resume=not args.no_resume,
        )
    elif args.command == "manifest":
        from ad.manifest import create_eval_manifest

        m = create_eval_manifest(args.run, args.config, args.project_root)
        print("Created manifest:", m)
    elif args.command == "eval":
        from ad.evaluate import run_evaluation

        res = run_evaluation(
            manifest_path=args.manifest,
            data_root=args.data_root,
            project_root=args.project_root,
            isolated_subprocesses=not args.in_process,
        )
        print("Macro:", json.dumps(res["macro"], indent=2))
    elif args.command == "eval-single":
        from ad.evaluate import evaluate_single_category

        evaluate_single_category(
            manifest_path=args.manifest,
            data_root=args.data_root,
            project_root=args.project_root,
            category=args.category,
        )
    elif args.command == "visualize":
        from ad.visualize import generate_run_visualizations

        paths = generate_run_visualizations(args.run)
        print(f"Generated {len(paths)} figures.")
    elif args.command == "reproduce":
        from ad.evaluate import run_evaluation
        from ad.manifest import create_eval_manifest
        from ad.train import run_training
        from ad.visualize import generate_run_visualizations

        run_training(
            config_path=args.config,
            train_root=args.train_root,
            run_dir=args.run,
            project_root=args.project_root,
            resume=not args.no_resume,
            num_gpus=args.num_gpus,
        )
        manifest_path = create_eval_manifest(args.run, args.config, args.project_root)
        run_evaluation(
            manifest_path=manifest_path,
            data_root=args.data_root,
            project_root=args.project_root,
            isolated_subprocesses=True,
        )
        generate_run_visualizations(args.run)
    elif args.command == "verify-dataset":
        _cmd_verify_dataset(args)
    elif args.command == "bench-screw-ram":
        _cmd_bench_screw_ram(args)


if __name__ == "__main__":
    main()
