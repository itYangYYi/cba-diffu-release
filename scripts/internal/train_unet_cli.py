#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Command line wrapper for UNet-family training."""

from __future__ import annotations

import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from train_unet_model import train_occam_model

from models.unet.unet_model import UNet64x20
from models.unet.unet_plus_model import UNetPlusPlus64x20
from models.unet.unet_plus_model_CBAM import AttentionUNetPlusPlus64x20
from models.resnet.resunet import (
    ResUNet18_64x20,
    ResUNet34_64x20,
    ResUNet34Narrow_64x20,
)
from scripts.tools.industry_depth_grid import (
    nonuniform_depth_edges_m,
    uniform_0_40km_source_edges_m,
)

def build_model(model_choice: str):
    if model_choice == "UNet":
        return UNet64x20(in_channels=1, out_channels=1), "occam_unet_baseline"
    if model_choice == "UNet++":
        return UNetPlusPlus64x20(in_channels=1, out_channels=1), "occam_unet_plusplus"
    if model_choice == "UNet++_CBAM":
        return AttentionUNetPlusPlus64x20(in_channels=1, out_channels=1), "occam_unet_plusplus_cbam"
    if model_choice == "ResUNet18":
        return ResUNet18_64x20(in_channels=1, out_channels=1), "occam_resunet18"
    if model_choice == "ResUNet34":
        return ResUNet34_64x20(in_channels=1, out_channels=1), "occam_resunet34"
    if model_choice == "ResUNet34Narrow":
        return ResUNet34Narrow_64x20(in_channels=1, out_channels=1), "occam_resunet34_narrow"
    raise ValueError(f"Unsupported model choice: {model_choice}")


def main():
    parser = argparse.ArgumentParser(description="Train CBA-DiffU_Net UNet-family model")
    parser.add_argument(
        "--model_choice",
        default="UNet++_CBAM",
        choices=["UNet", "UNet++", "UNet++_CBAM", "ResUNet18", "ResUNet34", "ResUNet34Narrow"],
    )
    parser.add_argument("--data_dir", nargs="+", required=True, help="one or more training dataset directories")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--val_split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--early_stop_patience", type=int, default=15)
    parser.add_argument("--grad_clip_norm", type=float, default=None)
    parser.add_argument(
        "--optimizer",
        default="adam",
        choices=["adam", "adamw"],
        help="Optimizer for protocol-matched ablations; default 'adam' preserves historical runs.",
    )
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument(
        "--lr_scheduler_patience",
        type=int,
        default=5,
        help="ReduceLROnPlateau patience; CBA-DiffU uses 10, historical baselines used 5.",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output_dir", default=str(PROJECT_ROOT / "runs" / "train"))
    parser.add_argument(
        "--run_name",
        default=None,
        help="Deterministic checkpoint stem; defaults to the historical timestamped name.",
    )
    parser.add_argument("--init_weights", default=None)
    parser.add_argument(
        "--resume",
        default=None,
        help="Path to a *_state.pth written by a previous run; restores model, optimizer, "
             "scheduler, epoch counter and loss history and continues from the next epoch.",
    )
    parser.add_argument("--industry_nonuniform_0_10km", action="store_true")
    parser.add_argument(
        "--canonical_best",
        action="store_true",
        help="also copy the timestamped *_best.pth checkpoint to the canonical <model>_best.pth path",
    )
    args = parser.parse_args()

    model, base_name = build_model(args.model_choice)
    if args.init_weights:
        import torch
        model.load_state_dict(torch.load(args.init_weights, map_location="cpu"))
        print(f"Initialized from: {args.init_weights}")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_stem = args.run_name or f"{base_name}_{timestamp}"
    save_path = output_dir / f"{checkpoint_stem}.pth"

    train_occam_model(
        model=model,
        data_dir=args.data_dir,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        save_path=str(save_path),
        val_split=args.val_split,
        source_depth_edges_m=uniform_0_40km_source_edges_m() if args.industry_nonuniform_0_10km else None,
        target_depth_edges_m=nonuniform_depth_edges_m() if args.industry_nonuniform_0_10km else None,
        seed=args.seed,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        early_stop_patience=args.early_stop_patience,
        grad_clip_norm=args.grad_clip_norm,
        workers=args.workers,
        optimizer_name=args.optimizer,
        weight_decay=args.weight_decay,
        lr_scheduler_patience=args.lr_scheduler_patience,
        resume_from=args.resume,
    )

    if args.canonical_best:
        timestamped_best = save_path.with_name(f"{save_path.stem}_best{save_path.suffix}")
        canonical_best = output_dir / f"{base_name}_best.pth"
        if timestamped_best.exists():
            shutil.copy2(timestamped_best, canonical_best)
            print(f"Canonical best checkpoint updated: {canonical_best}")
        else:
            print(f"Warning: expected best checkpoint was not found: {timestamped_best}")


if __name__ == "__main__":
    main()
