#!/usr/bin/env python3
"""Train the conditional diffusion model for Occam2DMT inversion data.

The script runs in two modes:
- normal single process: python scripts/internal/train_diffusion_model.py --data-dir ...
- distributed: torchrun ... scripts/internal/train_diffusion_model.py --distributed --data-dir ...
"""

import argparse
import io
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import ConcatDataset, DataLoader, random_split
from torch.utils.data.distributed import DistributedSampler
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, *args, **kwargs):
        return iterable

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from models.diffusion.diffusion_config import OccamDiffusionConfig
from models.diffusion.gaussian_diffusion import GaussianDiffusion
from models.diffusion.unet_plus_model_CBAM_diffusion import DiffusionAttentionUNetPlusPlus64x20
from models.diffusion.unet_model_diffusion import DiffusionUNet64x20
from models.loss import DiffusionCompositeLoss
from utils.dataloader import OccamInversionDataset
from scripts.tools.industry_depth_grid import (
    nonuniform_depth_edges_m,
    uniform_0_40km_source_edges_m,
)


def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def rank() -> int:
    return dist.get_rank() if is_dist() else 0


def world_size() -> int:
    return dist.get_world_size() if is_dist() else 1


def is_main() -> bool:
    return rank() == 0


def log(message: str) -> None:
    if is_main():
        print(message, flush=True)


def seed_everything(seed: int) -> None:
    """Seed every RNG used by this training process."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_distributed(enabled: bool) -> tuple[torch.device, int | None]:
    if not enabled:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return device, None

    if not torch.cuda.is_available():
        raise RuntimeError("Distributed training requires CUDA on the cluster nodes.")

    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    return torch.device(f"cuda:{local_rank}"), local_rank


def cleanup_distributed() -> None:
    if is_dist():
        dist.destroy_process_group()


def reduce_sum(value: float, device: torch.device) -> float:
    tensor = torch.tensor(value, dtype=torch.float64, device=device)
    if is_dist():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return float(tensor.item())


def build_datasets(
    data_dirs: list[str],
    val_split: float,
    preload: bool,
    depth_rows: int = 20,
    output_depth_rows: int | None = None,
    industry_nonuniform_0_10km: bool = False,
    seed: int = 42,
):
    sub_datasets = []
    log("Scanning data directories...")
    for data_dir in data_dirs:
        log(f"  - {data_dir}")
        dataset = OccamInversionDataset(
            root_dir=data_dir,
            is_log=True,
            preload_to_memory=preload,
            depth_rows=depth_rows,
            output_depth_rows=output_depth_rows,
            source_depth_edges_m=uniform_0_40km_source_edges_m() if industry_nonuniform_0_10km else None,
            target_depth_edges_m=nonuniform_depth_edges_m() if industry_nonuniform_0_10km else None,
        )
        if len(dataset) > 0:
            sub_datasets.append((data_dir, dataset))
        else:
            log(f"    skipped: no valid samples found")

    if not sub_datasets:
        raise RuntimeError("No valid samples were found in any --data-dir path.")

    train_subsets = []
    val_subsets = []
    seed_gen = torch.Generator().manual_seed(seed)
    for data_dir, dataset in sub_datasets:
        n_samples = len(dataset)
        n_val = int(n_samples * val_split)
        n_train = n_samples - n_val
        if n_val == 0 or n_train == 0:
            log(f"  - {Path(data_dir).name}: {n_samples} samples, all used for training")
            train_subsets.append(dataset)
            continue
        train_subset, val_subset = random_split(dataset, [n_train, n_val], generator=seed_gen)
        train_subsets.append(train_subset)
        val_subsets.append(val_subset)
        log(f"  - {Path(data_dir).name}: train {n_train} | val {n_val}")

    if not val_subsets:
        raise RuntimeError("No validation samples were available. Lower --val-split or add more data.")

    train_dataset = ConcatDataset(train_subsets) if len(train_subsets) > 1 else train_subsets[0]
    val_dataset = ConcatDataset(val_subsets) if len(val_subsets) > 1 else val_subsets[0]
    return train_dataset, val_dataset, sum(len(ds) for _, ds in sub_datasets)


def make_loader(
    dataset,
    batch_size: int,
    workers: int,
    shuffle: bool,
    distributed: bool,
    seed: int,
):
    sampler = DistributedSampler(dataset, shuffle=shuffle, seed=seed) if distributed else None
    use_workers = workers > 0
    generator = torch.Generator().manual_seed(seed + rank())
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=use_workers,
        generator=generator,
    )
    return loader, sampler


def plot_training_history(train_losses: list[float], val_losses: list[float], save_path: Path) -> Path:
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, train_losses, "b-", label="Train Composite Loss", linewidth=2)
    plt.plot(epochs, val_losses, "r-", label="Val Composite Loss", linewidth=2)
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Composite Loss", fontsize=12)
    plt.title("Diffusion Model Training and Validation Loss", fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    figure_path = save_path.with_name(f"{save_path.stem}_loss_curve.png")
    plt.savefig(figure_path, dpi=150, bbox_inches="tight")
    plt.close()
    return figure_path


def run_epoch(
    model,
    diffusion,
    loader,
    loss_fn,
    optimizer,
    config,
    device,
    train: bool,
    sampler=None,
    max_batches: int | None = None,
    gradient_accumulation_steps: int = 1,
):
    if train:
        model.train()
        if sampler is not None:
            sampler.set_epoch(run_epoch.epoch)
    else:
        model.eval()

    component_sums = {
        "total": 0.0,
        "noise": 0.0,
        "reconstruction": 0.0,
        "high_res": 0.0,
        "auxiliary_active_fraction": 0.0,
    }
    sample_count = 0
    iterator = loader
    if is_main():
        iterator = tqdm(loader, desc=f"Epoch {run_epoch.epoch + 1}", unit="batch", disable=not train)

    if gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be at least 1")
    effective_batches = len(loader)
    if max_batches is not None:
        effective_batches = min(effective_batches, max_batches)

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for batch_index, (inputs, targets) in enumerate(iterator):
            if max_batches is not None and batch_index >= max_batches:
                break
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            batch_size = targets.size(0)
            t = torch.randint(0, config.num_timesteps, (batch_size,), device=device).long()
            noise = torch.randn_like(targets)
            x_t = diffusion.q_sample(x_start=targets, t=t, noise=noise)
            model_input = torch.cat([x_t, inputs], dim=1)

            if train:
                accumulation_index = batch_index % gradient_accumulation_steps
                if accumulation_index == 0:
                    optimizer.zero_grad(set_to_none=True)
                accumulation_group_size = min(
                    gradient_accumulation_steps,
                    effective_batches - batch_index + accumulation_index,
                )
                predicted_noise = model(model_input, t)
                loss, components = loss_fn(predicted_noise, noise, x_t, targets, t)
                (loss / accumulation_group_size).backward()
                should_step = (
                    accumulation_index + 1 == accumulation_group_size
                    or batch_index + 1 == effective_batches
                )
                if should_step:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
            else:
                predicted_noise = model(model_input, t)
                loss, components = loss_fn(predicted_noise, noise, x_t, targets, t)

            for name, value in components.items():
                component_sums[name] += float(value.item()) * batch_size
            sample_count += batch_size
            if train and is_main():
                iterator.set_postfix(
                    {
                        "total": f"{component_sums['total'] / max(sample_count, 1):.5f}",
                        "noise": f"{component_sums['noise'] / max(sample_count, 1):.5f}",
                        "x0": f"{component_sums['reconstruction'] / max(sample_count, 1):.5f}",
                        "high": f"{component_sums['high_res'] / max(sample_count, 1):.5f}",
                    }
                )

    total_count = reduce_sum(sample_count, device)
    return {
        name: reduce_sum(value, device) / max(total_count, 1.0)
        for name, value in component_sums.items()
    }


run_epoch.epoch = 0


TERM_NAMES = ("noise", "reconstruction", "high_res")


def record_grad_stats(model, diffusion, term_fns, inputs, targets, device):
    """Raw per-term gradient norms and pairwise angles on one batch."""
    t = torch.randint(0, diffusion.num_timesteps, (targets.size(0),), device=device).long()
    noise = torch.randn_like(targets)
    x_t = diffusion.q_sample(x_start=targets, t=t, noise=noise)
    model_input = torch.cat([x_t, inputs], dim=1)
    predicted_noise = model(model_input, t)
    grads = []
    for term_fn in term_fns:
        loss, _ = term_fn(predicted_noise, noise, x_t, targets, t)
        g = torch.autograd.grad(loss, model.parameters(), retain_graph=True, allow_unused=True)
        flat = torch.cat([gg.reshape(-1) for gg in g if gg is not None])
        grads.append(flat)
    norms = {name: float(g.norm()) for name, g in zip(TERM_NAMES, grads)}
    angles = {}
    for i in range(3):
        for j in range(i + 1, 3):
            a, b = grads[i], grads[j]
            angles[f"{TERM_NAMES[i]}_{TERM_NAMES[j]}_cosine"] = float(
                (a @ b) / (a.norm() * b.norm() + 1e-12)
            )
    return {"epoch": None, "norms": norms, **angles}


def train_diffusion(args: argparse.Namespace) -> Path:
    device, local_rank = setup_distributed(args.distributed)
    try:
        process_seed = args.seed + rank()
        seed_everything(process_seed)
        config = OccamDiffusionConfig()
        config.device = str(device)
        config.batch_size = args.batch_size
        config.learning_rate = args.learning_rate
        config.epochs = args.epochs
        config.num_timesteps = args.timesteps

        save_path = Path(args.save_path).expanduser().resolve()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        best_path = save_path.with_name(f"{save_path.stem}_best{save_path.suffix}")

        log(f"Device: {device} | distributed: {is_dist()} | world size: {world_size()}")
        effective_batch_size = config.batch_size * world_size() * args.gradient_accumulation_steps
        log(
            f"Timesteps: {config.num_timesteps} | batch per process: {config.batch_size} | "
            f"gradient accumulation: {args.gradient_accumulation_steps} | "
            f"effective batch size: {effective_batch_size}"
        )
        log(
            f"Base seed: {args.seed} | process seed: {process_seed} | "
            f"split seed: {args.split_seed} | CBAM: {not args.disable_cbam}"
        )

        train_dataset, val_dataset, full_len = build_datasets(
            args.data_dir,
            args.val_split,
            not args.no_preload,
            args.source_depth_rows,
            args.output_depth_rows,
            args.industry_nonuniform_0_10km,
            args.split_seed,
        )
        log(
            f"Prediction domain: {args.output_depth_rows}x64 rows | "
            f"depth 0--{args.depth_km:g} km | "
            f"{args.depth_km / args.output_depth_rows:g} km/row"
        )
        train_loader, train_sampler = make_loader(
            train_dataset, config.batch_size, args.workers, shuffle=True, distributed=is_dist(), seed=args.seed
        )
        val_loader, _ = make_loader(
            val_dataset, config.batch_size, args.workers, shuffle=False, distributed=is_dist(), seed=args.seed
        )
        log(f"Dataset: total {full_len} | train {len(train_dataset)} | val {len(val_dataset)}")

        diffusion = GaussianDiffusion(config)
        model = (
            DiffusionUNet64x20(
                in_channels=config.in_channels,
                out_channels=config.out_channels,
                time_emb_dim=config.time_emb_dim,
            )
            if args.denoiser == "unet"
            else DiffusionAttentionUNetPlusPlus64x20(
                in_channels=config.in_channels,
                out_channels=config.out_channels,
                time_emb_dim=config.time_emb_dim,
                use_cbam=not args.disable_cbam,
            )
        ).to(device)
        if is_dist():
            model = DDP(model, device_ids=[local_rank], output_device=local_rank)

        loss_fn = DiffusionCompositeLoss(
            diffusion,
            reconstruction_weight=args.reconstruction_loss_weight,
            high_res_weight=args.high_res_loss_weight,
            auxiliary_timestep_fraction=args.auxiliary_timestep_fraction,
            high_res_threshold_k=args.high_res_threshold_k,
            smooth_l1_beta=args.smooth_l1_beta,
        )
        grad_stats = []
        term_fns = None
        if args.grad_stats_interval > 0:
            term_fns = (
                DiffusionCompositeLoss(
                    diffusion, 1.0, 0.0, args.auxiliary_timestep_fraction,
                    args.high_res_threshold_k, args.smooth_l1_beta,
                ),
                DiffusionCompositeLoss(
                    diffusion, 0.0, 1.0, args.auxiliary_timestep_fraction,
                    args.high_res_threshold_k, args.smooth_l1_beta,
                ),
                DiffusionCompositeLoss(
                    diffusion, 0.0, 1.0, args.auxiliary_timestep_fraction,
                    args.high_res_threshold_k, args.smooth_l1_beta,
                ),
            )
        loss_config = {
            "noise_loss_weight": 1.0,
            "reconstruction_loss_weight": args.reconstruction_loss_weight,
            "high_res_loss_weight": args.high_res_loss_weight,
            "auxiliary_timestep_fraction": args.auxiliary_timestep_fraction,
            "high_res_threshold_k": args.high_res_threshold_k,
            "smooth_l1_beta": args.smooth_l1_beta,
        }
        model_config = {
            "architecture": (
                "DiffusionUNet64x20" if args.denoiser == "unet"
                else "DiffusionAttentionUNetPlusPlus64x20"
            ),
            "use_cbam": (not args.disable_cbam) if args.denoiser != "unet" else False,
            "timesteps": config.num_timesteps,
            "seed": args.seed,
            "split_seed": args.split_seed,
        }
        log(f"Loss configuration: {json.dumps(loss_config, sort_keys=True)}")
        optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=args.weight_decay)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=args.lr_patience
        )

        start_epoch = 0
        train_losses = []
        val_losses = []
        train_component_history = []
        val_component_history = []
        best_val_loss = float("inf")
        patience_counter = 0

        checkpoint_path = args.resume
        if checkpoint_path and checkpoint_path.strip():
            checkpoint_path = Path(checkpoint_path).expanduser().resolve()
            if checkpoint_path.exists():
                log(f"Loading checkpoint from {checkpoint_path}...")
                checkpoint = torch.load(checkpoint_path, map_location=device)
                
                # Check if it is a full checkpoint or just model weights (state_dict)
                if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                    if isinstance(model, DDP):
                        model.module.load_state_dict(checkpoint["model_state_dict"])
                    else:
                        model.load_state_dict(checkpoint["model_state_dict"])
                    
                    if "optimizer_state_dict" in checkpoint and optimizer is not None:
                        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                    if "scheduler_state_dict" in checkpoint and scheduler is not None and checkpoint["scheduler_state_dict"] is not None:
                        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
                    
                    start_epoch = checkpoint.get("epoch", 0) + 1
                    best_val_loss = checkpoint.get("best_val_loss", float("inf"))
                    patience_counter = checkpoint.get("patience_counter", 0)
                    train_losses = checkpoint.get("train_losses", [])
                    val_losses = checkpoint.get("val_losses", [])
                    train_component_history = checkpoint.get("train_component_history", [])
                    val_component_history = checkpoint.get("val_component_history", [])
                    log(f"Resuming training from epoch {start_epoch} (best validation loss so far: {best_val_loss:.6f})")
                else:
                    if isinstance(model, DDP):
                        model.module.load_state_dict(checkpoint)
                    else:
                        model.load_state_dict(checkpoint)
                    log("Loaded model weights from checkpoint. Starting training from epoch 1.")
            else:
                log(f"Warning: Checkpoint path {checkpoint_path} not found. Starting from scratch.")

        start = time.time()

        log("\n================ Start diffusion training ================")
        for epoch in range(start_epoch, config.epochs):
            run_epoch.epoch = epoch
            epoch_start = time.time()
            train_metrics = run_epoch(
                model,
                diffusion,
                train_loader,
                loss_fn,
                optimizer,
                config,
                device,
                True,
                train_sampler,
                args.max_train_batches,
                args.gradient_accumulation_steps,
            )
            val_metrics = run_epoch(
                model,
                diffusion,
                val_loader,
                loss_fn,
                optimizer,
                config,
                device,
                False,
                max_batches=args.max_val_batches,
                gradient_accumulation_steps=1,
            )
            if (
                args.grad_stats_interval > 0
                and is_main()
                and (epoch + 1) % args.grad_stats_interval == 0
            ):
                sample_inputs, sample_targets = next(iter(train_loader))
                sample_inputs = sample_inputs.to(device, non_blocking=True)
                sample_targets = sample_targets.to(device, non_blocking=True)
                stats = record_grad_stats(
                    model, diffusion, term_fns, sample_inputs, sample_targets, device
                )
                stats["epoch"] = epoch + 1
                grad_stats.append(stats)

            train_loss = train_metrics["total"]
            val_loss = val_metrics["total"]
            scheduler.step(val_loss)
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            train_component_history.append(train_metrics)
            val_component_history.append(val_metrics)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                if is_main():
                    state_dict = model.module.state_dict() if isinstance(model, DDP) else model.state_dict()
                    torch.save(state_dict, best_path)
                status = "improved"
            else:
                patience_counter += 1
                status = f"no improvement {patience_counter}/{args.early_stop_patience}"

            if is_main():
                checkpoint_state = {
                    "epoch": epoch,
                    "model_state_dict": model.module.state_dict() if isinstance(model, DDP) else model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
                    "best_val_loss": best_val_loss,
                    "patience_counter": patience_counter,
                    "train_losses": train_losses,
                    "val_losses": val_losses,
                    "train_component_history": train_component_history,
                    "val_component_history": val_component_history,
                    "loss_config": loss_config,
                    "model_config": model_config,
                }
                torch.save(checkpoint_state, save_path)

            log(
                f"Epoch [{epoch + 1}/{config.epochs}] train={train_loss:.6f} "
                f"val={val_loss:.6f} "
                f"val_noise={val_metrics['noise']:.6f} "
                f"val_x0={val_metrics['reconstruction']:.6f} "
                f"val_high={val_metrics['high_res']:.6f} "
                f"time={time.time() - epoch_start:.1f}s {status}"
            )

            if patience_counter >= args.early_stop_patience:
                log(f"Early stopping after {args.early_stop_patience} epochs without improvement.")
                break

        if is_main():
            if grad_stats:
                grad_path = save_path.with_suffix(".grad_stats.jsonl")
                with grad_path.open("w", encoding="utf-8") as handle:
                    for stats in grad_stats:
                        handle.write(json.dumps(stats) + "\n")
                log(f"Gradient stats: {grad_path}")
            curve_path = plot_training_history(train_losses, val_losses, save_path)
            summary = {
                "best_checkpoint": str(best_path),
                "loss_curve": str(curve_path),
                "best_val_loss": best_val_loss,
                "epochs_ran": len(train_losses),
                "elapsed_seconds": time.time() - start,
                "world_size": world_size(),
                "batch_size_per_process": config.batch_size,
                "gradient_accumulation_steps": args.gradient_accumulation_steps,
                "effective_batch_size": effective_batch_size,
                "data_dirs": args.data_dir,
                "loss_config": loss_config,
                "model_config": model_config,
                "train_component_history": train_component_history,
                "val_component_history": val_component_history,
            }
            summary_path = save_path.with_name(f"{save_path.stem}_summary.json")
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            log("\n================ Training complete ================")
            log(f"Best validation loss: {best_val_loss:.6f}")
            log(f"Best checkpoint: {best_path}")
            log(f"Summary: {summary_path}")

        if is_dist():
            dist.barrier()
        return best_path
    finally:
        cleanup_distributed()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Occam conditional diffusion model.")
    parser.add_argument(
        "--data-dir",
        action="append",
        required=True,
        help="Training data directory containing sample_* folders. Repeat this option for multiple datasets.",
    )
    parser.add_argument(
        "--save-path",
        default=str(project_root / "runs" / "train" / f"occam_diffusion_{datetime.now():%Y%m%d_%H%M%S}.pth"),
        help="Base checkpoint path. The best checkpoint is saved as *_best.pth.",
    )
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--source-depth-rows", type=int, default=20, choices=range(1, 21))
    parser.add_argument("--output-depth-rows", type=int, default=20)
    parser.add_argument("--depth-km", type=float, default=40.0)
    parser.add_argument("--industry-nonuniform-0-10km", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--split-seed",
        type=int,
        default=None,
        help=(
            "Seed used only for the train/validation split. Defaults to --seed "
            "for backward compatibility; set it explicitly for fair multi-seed comparisons."
        ),
    )
    parser.add_argument(
        "--disable-cbam",
        action="store_true",
        help="Replace every CBAM block with identity for the controlled attention ablation.",
    )
    parser.add_argument(
        "--denoiser",
        default="unetpp",
        choices=["unetpp", "unet"],
        help=(
            "Denoiser backbone: 'unetpp' (default, CBA-DiffU UNet++ + timestep + CBAM) or "
            "'unet' (plain diffusion-UNet control with no nested skips and no CBAM)."
        ),
    )
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--reconstruction-loss-weight",
        type=float,
        default=0.1,
        help="Weight of direct x0 Smooth-L1 consistency loss; set to 0 for noise-only training.",
    )
    parser.add_argument(
        "--high-res-loss-weight",
        type=float,
        default=0.1,
        help="Weight of Smooth-L1 loss on target pixels above mean + k*std.",
    )
    parser.add_argument(
        "--auxiliary-timestep-fraction",
        type=float,
        default=0.5,
        help="Fraction of early diffusion steps eligible for x0-space auxiliary losses.",
    )
    parser.add_argument(
        "--high-res-threshold-k",
        type=float,
        default=0.5,
        help="High-resistivity threshold in target standard deviations above its mean.",
    )
    parser.add_argument("--smooth-l1-beta", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--early-stop-patience", type=int, default=30)
    parser.add_argument("--lr-patience", type=int, default=10)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=1,
        help="Accumulate this many micro-batches before each optimizer step.",
    )
    parser.add_argument("--no-preload", action="store_true", help="Do not preload all iter tensors into RAM.")
    parser.add_argument("--grad-stats-interval", type=int, default=0,
                        help="Every N epochs, record per-term gradient norms and pairwise angles; 0 disables.")
    parser.add_argument("--distributed", action="store_true", help="Enable torch.distributed DDP mode.")
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume training from.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.split_seed is None:
        args.split_seed = args.seed
    train_diffusion(args)
