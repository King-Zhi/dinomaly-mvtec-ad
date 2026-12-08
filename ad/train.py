"""Training runner (strictly isolated from test/ and ground_truth/)."""

from __future__ import annotations

import csv
import gc
import json
import math
import os
import queue
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml

from ad.data import make_train_dataset, resolve_mvtec_root, scan_train_good


def run_course_self_check(project_root: str | Path) -> None:
    """Run unmodified `course/check_metrics.py` before any training or evaluation."""
    course_dir = Path(project_root).resolve() / "course"
    check_py = course_dir / "check_metrics.py"
    if not check_py.is_file():
        raise FileNotFoundError(f"Missing course check script: {check_py}")
    subprocess.run([sys.executable, "-B", str(check_py)], cwd=str(course_dir), check=True)


def seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _build_worker_init_fn(base_seed: int):
    def _init_fn(worker_id: int) -> None:
        s = (base_seed + worker_id) % (2**32)
        random.seed(s)
        np.random.seed(s)

    return _init_fn


def _compute_lr_multiplier(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.01) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, float(step - warmup_steps) / float(denom))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine


def make_stable_adamw(
    params,
    lr: float = 2e-3,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-10,
    weight_decay: float = 1e-4,
    amsgrad: bool = True,
):
    """Build StableAdamW optimizer (Wortsman et al. 2023) without top-level torch import."""
    import torch

    class StableAdamW(torch.optim.Optimizer):
        def __init__(self, opt_params) -> None:
            defaults = dict(
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
                amsgrad=amsgrad,
            )
            super().__init__(opt_params, defaults)

        @torch.no_grad()
        def step(self, closure=None):
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()

            for group in self.param_groups:
                beta1, beta2 = group["betas"]
                group_lr = float(group["lr"])
                group_eps = float(group["eps"])
                wd = float(group["weight_decay"])
                use_amsgrad = bool(group["amsgrad"])

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    grad = p.grad
                    if grad.is_sparse:
                        raise RuntimeError("StableAdamW does not support sparse gradients")

                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                        if use_amsgrad:
                            state["max_exp_avg_sq"] = torch.zeros_like(p)

                    state["step"] += 1
                    step_num = state["step"]

                    if wd != 0.0:
                        p.mul_(1.0 - group_lr * wd)

                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg.lerp_(grad, 1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                    bc1 = 1.0 - (beta1**step_num)
                    bc2 = 1.0 - (beta2**step_num)

                    if use_amsgrad:
                        max_sq = state["max_exp_avg_sq"]
                        torch.maximum(max_sq, exp_avg_sq, out=max_sq)
                        v_hat = max_sq / bc2
                    else:
                        v_hat = exp_avg_sq / bc2

                    denom_sq = torch.clamp(v_hat, min=group_eps * group_eps)
                    rms = float(torch.sqrt(torch.mean((grad * grad) / denom_sq)).item())
                    rms_scale = max(1.0, rms)

                    denom = torch.sqrt(v_hat).add_(group_eps)
                    step_size = (group_lr / bc1) / rms_scale
                    p.addcdiv_(exp_avg, denom, value=-step_size)

            return loss

    return StableAdamW(params)


def precache_backbone(cfg: dict[str, Any]) -> None:
    """Instantiate model once on CPU to populate pretrained weight cache before multi-GPU dispatch."""
    from ad.models import build_model

    model = build_model(cfg)
    del model
    gc.collect()


def train_single_category(
    cfg: dict[str, Any],
    category: str,
    cat_index: int,
    train_root: Path,
    run_dir: Path,
    resume: bool = True,
) -> dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader

    ckpt_dir = run_dir / "checkpoints" / category
    log_dir = run_dir / "logs" / category
    ckpt_path = ckpt_dir / "final.pth"
    meta_path = log_dir / "train_meta.json"
    loss_csv_path = log_dir / "loss.csv"

    if resume and ckpt_path.is_file() and meta_path.is_file():
        print(f"[SKIP] {category}: already has final.pth and train_meta.json")
        return json.loads(meta_path.read_text(encoding="utf-8"))

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    base_seed = int(cfg["train"]["seed"])
    cat_seed = base_seed + cat_index * 100
    seed_everything(cat_seed)

    train_paths = scan_train_good(train_root, category)
    img_size = int(cfg["data"]["img_size"])
    batch_size = int(cfg["train"]["batch_size"])
    grad_accum = int(cfg["train"].get("grad_accum", 1))
    num_workers = int(cfg["train"].get("num_workers", 2))
    lr = float(cfg["train"]["lr"])
    weight_decay = float(cfg["train"].get("weight_decay", 1e-4))
    grad_clip = float(cfg["train"].get("grad_clip", 1.0))
    opt_name = str(cfg["train"].get("optimizer", "adamw")).lower()
    min_lr_ratio = float(cfg["train"].get("min_lr_ratio", 0.01))
    use_amp = bool(cfg["train"].get("amp", True)) and torch.cuda.is_available()

    dataset = make_train_dataset(train_paths, img_size=img_size, transform=None)
    gen = torch.Generator().manual_seed(cat_seed)
    drop_last = len(dataset) >= batch_size and cfg["model"]["arch"].lower() == "simplenet"
    loader = DataLoader(
        dataset,
        batch_size=min(batch_size, len(dataset)),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=drop_last,
        worker_init_fn=_build_worker_init_fn(cat_seed),
        generator=gen,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from ad.models import build_model, count_parameters

    model = build_model(cfg).to(device)
    param_counts = count_parameters(model)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("No trainable parameters found in model!")

    if opt_name == "stable_adamw":
        optimizer = make_stable_adamw(
            trainable_params,
            lr=lr,
            betas=(0.9, 0.999),
            eps=1e-10,
            weight_decay=weight_decay,
            amsgrad=True,
        )
    elif opt_name == "adamw":
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer: {opt_name!r}")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if "steps" in cfg["train"] and cfg["train"]["steps"] is not None:
        total_opt_steps = int(cfg["train"]["steps"])
        step_mode = True
    else:
        epochs = int(cfg["train"]["epochs"])
        steps_per_epoch = max(1, math.ceil(len(loader) / max(1, grad_accum)))
        total_opt_steps = epochs * steps_per_epoch
        step_mode = False

    warmup_steps = int(cfg["train"].get("warmup_steps", min(100, total_opt_steps // 10)))
    log_every = int(cfg["train"].get("log_every", max(1, total_opt_steps // 20)))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
        gpu_name = torch.cuda.get_device_name(device)
        gpu_total_mem_mb = float(torch.cuda.get_device_properties(device).total_memory) / (1024.0**2)
    else:
        gpu_name = "cpu"
        gpu_total_mem_mb = 0.0

    model.train()
    optimizer.zero_grad(set_to_none=True)

    t0 = time.perf_counter()
    opt_step = 0
    micro_step = 0
    epoch = 0
    running_loss = 0.0
    running_count = 0
    last_loss = float("nan")
    loss_rows: list[dict[str, Any]] = []

    data_iter = iter(loader)
    while opt_step < total_opt_steps:
        try:
            images = next(data_iter)
        except StopIteration:
            epoch += 1
            data_iter = iter(loader)
            images = next(data_iter)

        images = images.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            loss = model.compute_loss(images, step=opt_step)
            scaled_loss = loss / float(grad_accum)

        scaler.scale(scaled_loss).backward()
        running_loss += float(loss.detach().item())
        running_count += 1
        micro_step += 1

        if micro_step % grad_accum == 0:
            mult = _compute_lr_multiplier(opt_step, total_opt_steps, warmup_steps, min_ratio=min_lr_ratio)
            cur_lr = lr * mult
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=grad_clip)

            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1

            if opt_step == 1 or opt_step % log_every == 0 or opt_step == total_opt_steps:
                avg_loss = running_loss / float(max(1, running_count))
                last_loss = avg_loss
                elapsed = time.perf_counter() - t0
                loss_rows.append(
                    {
                        "step": opt_step,
                        "epoch": epoch,
                        "loss": round(avg_loss, 6),
                        "lr": cur_lr,
                        "elapsed_sec": round(elapsed, 3),
                    }
                )
                print(
                    f"[{category}] step {opt_step}/{total_opt_steps} (ep={epoch}) "
                    f"loss={avg_loss:.5f} lr={cur_lr:.2e} elapsed={elapsed:.1f}s",
                    flush=True,
                )
                running_loss = 0.0
                running_count = 0

    train_seconds = time.perf_counter() - t0
    if torch.cuda.is_available():
        peak_alloc_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0**2)
        peak_res_mb = float(torch.cuda.max_memory_reserved(device)) / (1024.0**2)
    else:
        peak_alloc_mb = 0.0
        peak_res_mb = 0.0

    with open(loss_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "epoch", "loss", "lr", "elapsed_sec"])
        writer.writeheader()
        writer.writerows(loss_rows)

    torch.save(
        {
            "category": category,
            "arch": cfg["model"]["arch"],
            "trainable_state_dict": model.trainable_state_dict(),
            "seed": cat_seed,
            "total_opt_steps": total_opt_steps,
        },
        ckpt_path,
    )

    meta = {
        "category": category,
        "arch": cfg["model"]["arch"],
        "encoder_name": cfg["model"].get("encoder_name"),
        "img_size": img_size,
        "n_train": len(train_paths),
        "seed": cat_seed,
        "step_mode": "steps" if step_mode else "epochs",
        "total_opt_steps": total_opt_steps,
        "epochs_completed": epoch + 1,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "effective_batch_size": batch_size * grad_accum,
        "lr": lr,
        "optimizer": opt_name,
        "min_lr_ratio": min_lr_ratio,
        "amp_fp16": use_amp,
        **param_counts,
        "gpu_name": gpu_name,
        "gpu_total_mem_mb": round(gpu_total_mem_mb, 2),
        "peak_mem_allocated_mb": round(peak_alloc_mb, 2),
        "peak_mem_reserved_mb": round(peak_res_mb, 2),
        "train_seconds": round(train_seconds, 2),
        "final_loss": round(last_loss, 6),
        "checkpoint_rule": cfg["train"]["checkpoint_rule"],
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    del model, optimizer, scaler, loader, dataset
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return meta


def run_training(
    config_path: str | Path,
    train_root: str | Path,
    run_dir: str | Path,
    project_root: str | Path,
    categories_override: Optional[list[str]] = None,
    steps_override: Optional[int] = None,
    resume: bool = True,
    num_gpus: int = 1,
) -> list[dict[str, Any]]:
    """Train configured categories using ONLY `train/good` (multi-GPU subprocess pool when num_gpus > 1)."""
    run_course_self_check(project_root)

    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if steps_override is not None:
        cfg["train"]["steps"] = int(steps_override)
    if categories_override:
        cfg["data"]["categories"] = list(categories_override)

    resolved_root = resolve_mvtec_root(train_root)
    out_dir = Path(run_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    used_cfg_path = out_dir / "config_used.yaml"
    used_cfg_path.write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    cats = list(cfg["data"]["categories"])
    n_workers_gpu = max(1, int(num_gpus))
    if n_workers_gpu > 1 and len(cats) > 1:
        precache_backbone(cfg)
        gpu_queue: queue.Queue[int] = queue.Queue()
        for gid in range(n_workers_gpu):
            gpu_queue.put(gid)
        proj_resolved = str(Path(project_root).resolve())

        def _worker(idx: int, cat: str) -> None:
            gid = gpu_queue.get()
            try:
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = str(gid)
                cmd = [
                    sys.executable,
                    "-m",
                    "ad",
                    "train-single",
                    "--config",
                    str(used_cfg_path),
                    "--train-root",
                    str(resolved_root),
                    "--run",
                    str(out_dir),
                    "--project-root",
                    proj_resolved,
                    "--category",
                    cat,
                    "--cat-index",
                    str(idx),
                ]
                if not resume:
                    cmd.append("--no-resume")
                print(
                    f"\n=== Dispatching category {idx + 1}/{len(cats)}: {cat} -> GPU {gid} ===",
                    flush=True,
                )
                subprocess.run(cmd, cwd=proj_resolved, env=env, check=True)
            finally:
                gpu_queue.put(gid)

        with ThreadPoolExecutor(max_workers=n_workers_gpu) as pool:
            futures = [pool.submit(_worker, idx, cat) for idx, cat in enumerate(cats)]
            for fut in futures:
                fut.result()

        metas = [
            json.loads((out_dir / "logs" / cat / "train_meta.json").read_text(encoding="utf-8"))
            for cat in cats
        ]
    else:
        metas = []
        for idx, cat in enumerate(cats):
            print(f"\n=== Training category {idx + 1}/{len(cats)}: {cat} ===", flush=True)
            meta = train_single_category(
                cfg=cfg,
                category=cat,
                cat_index=idx,
                train_root=resolved_root,
                run_dir=out_dir,
                resume=resume,
            )
            metas.append(meta)

    (out_dir / "train_summary.json").write_text(
        json.dumps(metas, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return metas
