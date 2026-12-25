#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate inversion-reconstruction models on one shared test set."""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader, Subset

from ablation_iou import (
    build_model,
    compute_boundary_iou,
    compute_directional_iou,
    compute_multi_threshold_iou,
    load_model,
    run_inference,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

import sys

sys.path.insert(0, str(PROJECT_ROOT))
from utils.dataloader import OccamInversionDataset


def gradient_energy(image: np.ndarray) -> float:
    grad_y = ndimage.sobel(image, axis=0, mode="reflect")
    grad_x = ndimage.sobel(image, axis=1, mode="reflect")
    return float(np.mean(np.hypot(grad_x, grad_y)))


def parse_models(config_path: Path) -> OrderedDict:
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    items = raw["models"] if isinstance(raw, dict) else raw
    models = OrderedDict()
    for item in items:
        weight = Path(item["weights"])
        models[item["name"]] = {
            "type": item["type"],
            "weights": weight if weight.is_absolute() else PROJECT_ROOT / weight,
            "timesteps": item.get("timesteps"),
        }
    return models


def metric_summary(values: list[float]) -> tuple[float, float]:
    return float(np.mean(values)), float(np.std(values))


def evaluate_model_variant(
    name: str,
    model_type: str,
    weights: Path,
    loader: DataLoader,
    device: torch.device,
    thresholds: list[float],
    sample_names: list[str],
    timesteps: int | None = None,
) -> tuple[dict[str, float], list[dict[str, float | str]]]:
    if not weights.exists():
        raise FileNotFoundError(f"Missing weights for {name}: {weights}")

    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    model, is_diffusion = load_model(model_type, weights, device)
    values: dict[str, list[float]] = {
        "RMSE": [], "MAE": [], "R2": [], "SSIM": [], "PSNR": [],
        "Gradient_Energy_Ratio": [], "mIoU": [], "IoU@0.5": [],
        "IoU_high": [], "IoU_low": [], "Boundary_IoU": [], "Inference_ms": [],
    }
    per_sample_rows: list[dict[str, float | str]] = []
    sample_cursor = 0

    with torch.no_grad():
        for inputs, targets in loader:
            batch_size = inputs.shape[0]
            if device.type == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            output = run_inference(model, is_diffusion, inputs, device, timesteps=timesteps)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - started) * 1000.0 / batch_size

            predictions = output.squeeze(1).detach().cpu().numpy()
            target_batch = targets.squeeze(1).numpy()
            for pred, target in zip(predictions, target_batch):
                sample_values: dict[str, float] = {
                    "Inference_ms": elapsed_ms,
                    "RMSE": float(np.sqrt(mean_squared_error(target, pred))),
                    "MAE": float(mean_absolute_error(target, pred)),
                    "R2": float(r2_score(target.ravel(), pred.ravel())),
                }
                data_range = float(target.max() - target.min())
                if data_range > 1e-8:
                    sample_values["SSIM"] = float(structural_similarity(target, pred, data_range=data_range))
                    sample_values["PSNR"] = float(peak_signal_noise_ratio(target, pred, data_range=data_range))
                else:
                    sample_values["SSIM"] = 1.0
                    sample_values["PSNR"] = float("inf")
                sample_values["Gradient_Energy_Ratio"] = gradient_energy(pred) / (gradient_energy(target) + 1e-8)

                ious = compute_multi_threshold_iou(target, pred, thresholds)
                sample_values["mIoU"] = float(np.mean(ious))
                sample_values["IoU@0.5"] = float(ious[thresholds.index(0.5)])
                high, low = compute_directional_iou(target, pred, threshold_k=0.5)
                sample_values["IoU_high"] = high
                sample_values["IoU_low"] = low
                sample_values["Boundary_IoU"] = compute_boundary_iou(target, pred, threshold_k=0.5)
                for key, value in sample_values.items():
                    values[key].append(value)
                per_sample_rows.append({
                    "Model": name,
                    "Sample": sample_names[sample_cursor],
                    **sample_values,
                })
                sample_cursor += 1

    result = {"Model": name, "Parameters": sum(p.numel() for p in model.parameters())}
    for key, metric_values in values.items():
        mean, std = metric_summary(metric_values)
        result[f"{key}_mean"] = mean
        result[f"{key}_std"] = std
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result, per_sample_rows


def write_outputs(
    rows: list[dict[str, float]],
    per_sample_rows: list[dict[str, float | str]],
    output_dir: Path,
    test_samples: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    ordered = [
        "Model", "Parameters", "RMSE_mean", "RMSE_std", "MAE_mean", "MAE_std",
        "R2_mean", "R2_std", "SSIM_mean", "SSIM_std", "PSNR_mean", "PSNR_std",
        "Gradient_Energy_Ratio_mean", "Gradient_Energy_Ratio_std", "mIoU_mean", "mIoU_std",
        "IoU@0.5_mean", "IoU@0.5_std", "IoU_high_mean", "IoU_high_std",
        "IoU_low_mean", "IoU_low_std", "Boundary_IoU_mean", "Boundary_IoU_std",
        "Inference_ms_mean", "Inference_ms_std",
    ]
    with (output_dir / "comprehensive_metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=ordered)
        writer.writeheader()
        writer.writerows(rows)

    per_sample_fields = [
        "Model", "Sample", "RMSE", "MAE", "R2", "SSIM", "PSNR",
        "Gradient_Energy_Ratio", "mIoU", "IoU@0.5", "IoU_high",
        "IoU_low", "Boundary_IoU", "Inference_ms",
    ]
    with (output_dir / "comprehensive_metrics_per_sample.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=per_sample_fields)
        writer.writeheader()
        writer.writerows(per_sample_rows)

    def fmt(row: dict[str, float], key: str) -> str:
        return f"{row[f'{key}_mean']:.4f} +/- {row[f'{key}_std']:.4f}"

    lines = [
        "# Comprehensive Model Evaluation",
        "",
        f"Test samples: {test_samples}. Lower is better for RMSE, MAE and inference time; higher is better for all other metrics except gradient energy ratio, where 1.0 is ideal.",
        "",
        "| Model | Parameters | RMSE | MAE | R2 | SSIM | PSNR (dB) | mIoU | IoU@0.5 | High IoU | Low IoU | Boundary IoU | Inference (ms/sample) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['Model']} | {row['Parameters'] / 1e6:.2f} M | {fmt(row, 'RMSE')} | {fmt(row, 'MAE')} | "
            f"{fmt(row, 'R2')} | {fmt(row, 'SSIM')} | {fmt(row, 'PSNR')} | {fmt(row, 'mIoU')} | "
            f"{fmt(row, 'IoU@0.5')} | {fmt(row, 'IoU_high')} | {fmt(row, 'IoU_low')} | "
            f"{fmt(row, 'Boundary_IoU')} | {fmt(row, 'Inference_ms')} |"
        )
    (output_dir / "comprehensive_metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all inversion models with numerical, structural and anomaly metrics")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "ablation.default.json"))
    parser.add_argument("--test_data", default=str(PROJECT_ROOT / "data" / "test_data"))
    parser.add_argument("--output", default=str(PROJECT_ROOT / "runs" / "ablation" / "comprehensive_validation_20260720"))
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument(
        "--subset_csv",
        default=None,
        help="Optional CSV with a 'sample' column and a numeric column (see --subset_column) "
             "used to restrict evaluation to a subset, e.g. the frozen test-set misfit table.",
    )
    parser.add_argument("--subset_column", default="misfit_value")
    parser.add_argument("--subset_min", type=float, default=None)
    parser.add_argument("--subset_max", type=float, default=None)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail when a configured checkpoint is missing; by default missing models are skipped.",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = OccamInversionDataset(root_dir=args.test_data, is_log=True)
    if not dataset:
        raise RuntimeError(f"No valid test samples found in {args.test_data}")

    sample_names = [str(sample["sample_name"]) for sample in dataset.samples]
    if args.subset_csv:
        keep: set[str] = set()
        with open(args.subset_csv, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                try:
                    value = float(row[args.subset_column])
                except (KeyError, TypeError, ValueError):
                    continue
                if args.subset_min is not None and value < args.subset_min:
                    continue
                if args.subset_max is not None and value > args.subset_max:
                    continue
                keep.add(row["sample"])
        indices = [i for i, name in enumerate(sample_names) if name in keep]
        if not indices:
            raise SystemExit(
                f"subset filter {args.subset_min}..{args.subset_max} on {args.subset_column} "
                f"selected no samples from {args.subset_csv}"
            )
        dataset = Subset(dataset, indices)
        sample_names = [sample_names[i] for i in indices]
        print(f"Subset filter: {len(indices)} / {len(keep)} samples kept")

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    thresholds = [0.3, 0.5, 0.75, 1.0, 1.5]

    rows = []
    per_sample_rows = []
    for name, config in parse_models(Path(args.config)).items():
        weights = Path(config["weights"])
        if not weights.exists():
            if args.strict:
                raise FileNotFoundError(f"Missing weights for {name}: {weights}")
            print(f"SKIP {name}: missing weights {weights}")
            continue
        print(f"Evaluating {name} on {device}...")
        summary, sample_rows = evaluate_model_variant(
            name, config["type"], config["weights"], loader, device, thresholds,
            sample_names, config.get("timesteps"),
        )
        rows.append(summary)
        per_sample_rows.extend(sample_rows)
    write_outputs(rows, per_sample_rows, Path(args.output), len(dataset))
    print(f"Saved comprehensive metrics to {args.output}")


if __name__ == "__main__":
    main()
