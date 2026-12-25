#!/usr/bin/env python3
"""P0-1 metric sensitivity evaluation (single pass per model).

For one model over the shared test set, compute in a single inference pass:
  - mask mIoU at threshold_k in {0.25, 0.5, 1.0} (sigma-scaled anomaly masks)
  - directional high/low IoU at k in {0.25, 0.5, 1.0}
  - boundary IoU at dilation radius in {1, 2, 3} (k=0.5 fixed)
plus the standard metrics (RMSE/MAE/SSIM/PSNR/IoU@0.5...) for reference.
Outputs per-sample and summary CSVs; ranking stability is analysed afterwards.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(PROJECT_ROOT))
from utils.dataloader import OccamInversionDataset
from scripts.internal.ablation_iou import load_model, run_inference, compute_iou  # noqa: E402

K_VARIANTS = (0.25, 0.5, 1.0)
R_VARIANTS = (1, 2, 3)


def masks(target, pred, k):
    bg_mean = np.mean(target)
    bg_std = np.std(target)
    if bg_std < 1e-8:
        return np.ones_like(target, dtype=bool), np.ones_like(pred, dtype=bool)
    return (np.abs(target - bg_mean) > k * bg_std), (np.abs(pred - bg_mean) > k * bg_std)


def directional_masks(target, pred, k, direction):
    bg_mean = np.mean(target)
    bg_std = np.std(target)
    if bg_std < 1e-8:
        return np.ones_like(target, dtype=bool), np.ones_like(pred, dtype=bool)
    if direction == "high":
        return (target > bg_mean + k * bg_std), (pred > bg_mean + k * bg_std)
    if direction == "low":
        return (target < bg_mean - k * bg_std), (pred < bg_mean - k * bg_std)
    raise ValueError(f"unsupported direction: {direction}")


def boundary_iou(target, pred, k, radius):
    from scipy import ndimage
    tm, pm = masks(target, pred, k)
    struct = ndimage.generate_binary_structure(2, 1)
    tb = ndimage.binary_dilation(tm, structure=struct, iterations=radius) ^ ndimage.binary_erosion(tm, structure=struct, iterations=radius)
    pb = ndimage.binary_dilation(pm, structure=struct, iterations=radius) ^ ndimage.binary_erosion(pm, structure=struct, iterations=radius)
    if tb.sum() == 0 and pb.sum() == 0:
        return 1.0
    return compute_iou(tb, pb)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--type", required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--test_data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = OccamInversionDataset(root_dir=str(args.test_data), is_log=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    sample_names = [str(s["sample_name"]) for s in dataset.samples]
    model, is_diffusion = load_model(args.type, str(args.weights), device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    fields = (["RMSE", "MAE", "R2", "SSIM", "PSNR"]
              + [f"mIoU_k{k}" for k in K_VARIANTS]
              + [f"IoU_high_k{k}" for k in K_VARIANTS]
              + [f"IoU_low_k{k}" for k in K_VARIANTS]
              + [f"BoundaryIoU_r{r}" for r in R_VARIANTS])
    per_sample = []
    cursor = 0
    with torch.no_grad():
        for inputs, targets in loader:
            output = run_inference(model, is_diffusion, inputs, device, timesteps=args.timesteps)
            predictions = output.squeeze(1).detach().cpu().numpy()
            target_batch = targets.squeeze(1).numpy()
            for pred, target in zip(predictions, target_batch):
                data_range = float(target.max() - target.min())
                row = {
                    "Model": args.name,
                    "Sample": sample_names[cursor],
                    "RMSE": float(np.sqrt(mean_squared_error(target, pred))),
                    "MAE": float(mean_absolute_error(target, pred)),
                    "R2": float(r2_score(target.ravel(), pred.ravel())),
                    "SSIM": float(structural_similarity(target, pred, data_range=data_range)) if data_range > 1e-8 else 1.0,
                    "PSNR": float(peak_signal_noise_ratio(target, pred, data_range=data_range)) if data_range > 1e-8 else float("inf"),
                }
                for k in K_VARIANTS:
                    tm, pm = masks(target, pred, k)
                    row[f"mIoU_k{k}"] = compute_iou(tm, pm)
                    hm, hp = directional_masks(target, pred, k, "high")
                    row[f"IoU_high_k{k}"] = compute_iou(hm, hp)
                    lm, lp = directional_masks(target, pred, k, "low")
                    row[f"IoU_low_k{k}"] = compute_iou(lm, lp)
                for r in R_VARIANTS:
                    row[f"BoundaryIoU_r{r}"] = boundary_iou(target, pred, 0.5, r)
                per_sample.append(row)
                cursor += 1
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "metric_sensitivity_per_sample.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["Model", "Sample"] + fields)
        writer.writeheader()
        writer.writerows(per_sample)
    summary = {
        "Model": args.name,
        "Parameters": parameter_count,
        "EvalSeed": args.seed,
        "Samples": len(per_sample),
    }
    for field in fields:
        vals = [r[field] for r in per_sample]
        summary[f"{field}_mean"] = float(np.mean(vals))
        summary[f"{field}_std"] = float(np.std(vals))
    with (args.output / "metric_sensitivity_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)
    print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
