#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Ablation study runner for CBA-DiffU_Net.

The script evaluates UNet / UNet++ / UNet++_CBAM / conditional diffusion
variants on the same test set and exports CSV, Markdown and figures.
"""

from __future__ import annotations

import json
import sys
from collections import OrderedDict
from pathlib import Path

if sys.platform == "win32":
    # Reconfigure the existing wrappers instead of replacing them. Re-wrapping
    # ``.buffer`` can let the old TextIOWrapper close the shared descriptor and
    # produce the misleading ``I/O operation on closed file`` failure.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import ndimage
from torch.utils.data import DataLoader
from tqdm import tqdm

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from models.diffusion.diffusion_config import OccamDiffusionConfig
from models.diffusion.gaussian_diffusion import GaussianDiffusion
from models.diffusion.unet_plus_model_CBAM_diffusion import DiffusionAttentionUNetPlusPlus64x20
from models.diffusion.unet_model_diffusion import DiffusionUNet64x20
from models.resnet.resunet import (
    ResUNet18_64x20,
    ResUNet34_64x20,
    ResUNet34Narrow_64x20,
)
from models.unet.unet_model import UNet64x20
from models.unet.unet_plus_model import UNetPlusPlus64x20
from models.unet.unet_plus_model_CBAM import AttentionUNetPlusPlus64x20
from utils.dataloader import OccamInversionDataset


def compute_iou(mask_true: np.ndarray, mask_pred: np.ndarray) -> float:
    intersection = np.logical_and(mask_true, mask_pred).sum()
    union = np.logical_or(mask_true, mask_pred).sum()
    return float(intersection / union) if union > 0 else 1.0


def compute_multi_threshold_iou(
    target: np.ndarray,
    pred: np.ndarray,
    thresholds: list[float] | tuple[float, ...],
) -> list[float]:
    bg_mean = np.mean(target)
    bg_std = np.std(target)
    if bg_std < 1e-8:
        return [1.0] * len(thresholds)

    values = []
    for k in thresholds:
        target_mask = np.abs(target - bg_mean) > k * bg_std
        pred_mask = np.abs(pred - bg_mean) > k * bg_std
        values.append(compute_iou(target_mask, pred_mask))
    return values


def compute_directional_iou(target: np.ndarray, pred: np.ndarray, threshold_k: float = 0.5) -> tuple[float, float]:
    bg_mean = np.mean(target)
    bg_std = np.std(target)
    if bg_std < 1e-8:
        return 1.0, 1.0

    high_target = target > bg_mean + threshold_k * bg_std
    high_pred = pred > bg_mean + threshold_k * bg_std
    low_target = target < bg_mean - threshold_k * bg_std
    low_pred = pred < bg_mean - threshold_k * bg_std
    return compute_iou(high_target, high_pred), compute_iou(low_target, low_pred)


def compute_boundary_iou(
    target: np.ndarray,
    pred: np.ndarray,
    threshold_k: float = 0.5,
    dilation_radius: int = 2,
) -> float:
    bg_mean = np.mean(target)
    bg_std = np.std(target)
    if bg_std < 1e-8:
        return 1.0

    target_mask = np.abs(target - bg_mean) > threshold_k * bg_std
    pred_mask = np.abs(pred - bg_mean) > threshold_k * bg_std
    struct = ndimage.generate_binary_structure(2, 1)
    target_boundary = (
        ndimage.binary_dilation(target_mask, structure=struct, iterations=dilation_radius)
        ^ ndimage.binary_erosion(target_mask, structure=struct, iterations=dilation_radius)
    )
    pred_boundary = (
        ndimage.binary_dilation(pred_mask, structure=struct, iterations=dilation_radius)
        ^ ndimage.binary_erosion(pred_mask, structure=struct, iterations=dilation_radius)
    )
    if target_boundary.sum() == 0 and pred_boundary.sum() == 0:
        return 1.0
    return compute_iou(target_boundary, pred_boundary)


def build_model(model_type: str):
    if model_type == "UNet":
        return UNet64x20(in_channels=1, out_channels=1), False
    if model_type == "UNet++":
        return UNetPlusPlus64x20(in_channels=1, out_channels=1), False
    if model_type == "UNet++_CBAM":
        return AttentionUNetPlusPlus64x20(in_channels=1, out_channels=1), False
    if model_type == "Diffusion":
        config = OccamDiffusionConfig()
        model = DiffusionAttentionUNetPlusPlus64x20(
            in_channels=config.in_channels,
            out_channels=config.out_channels,
            time_emb_dim=config.time_emb_dim,
        )
        return model, True
    if model_type == "DiffusionNoCBAM":
        config = OccamDiffusionConfig()
        model = DiffusionAttentionUNetPlusPlus64x20(
            in_channels=config.in_channels,
            out_channels=config.out_channels,
            time_emb_dim=config.time_emb_dim,
            use_cbam=False,
        )
        return model, True
    if model_type == "ResUNet18":
        return ResUNet18_64x20(in_channels=1, out_channels=1), False
    if model_type == "ResUNet34":
        return ResUNet34_64x20(in_channels=1, out_channels=1), False
    if model_type == "ResUNet34Narrow":
        return ResUNet34Narrow_64x20(in_channels=1, out_channels=1), False
    if model_type == "DiffusionUNet":
        config = OccamDiffusionConfig()
        model = DiffusionUNet64x20(
            in_channels=config.in_channels,
            out_channels=config.out_channels,
            time_emb_dim=config.time_emb_dim,
        )
        return model, True
    raise ValueError(f"Unsupported model type: {model_type}")


def load_model(model_type: str, weights_path: str | Path, device: torch.device):
    model, is_diffusion = build_model(model_type)
    checkpoint = torch.load(weights_path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    state_dict = {k[7:] if k.startswith("module.") else k: v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model, is_diffusion


@torch.no_grad()
def diffusion_sample(model, condition: torch.Tensor, config: OccamDiffusionConfig, diffusion: GaussianDiffusion, device):
    batch = condition.shape[0]
    img = torch.randn_like(condition, device=device)
    for i in tqdm(reversed(range(config.num_timesteps)), total=config.num_timesteps, desc="DDPM", leave=False):
        t = torch.full((batch,), i, device=device, dtype=torch.long)
        pred_noise = model(torch.cat([img, condition], dim=1), t)
        alpha_t = diffusion.alphas[i]
        alpha_cumprod_t = diffusion.alphas_cumprod[i]
        beta_t = diffusion.betas[i]
        z = torch.randn_like(img) if i > 0 else torch.zeros_like(img)
        img = (1.0 / torch.sqrt(alpha_t)) * (
            img - (1.0 - alpha_t) / torch.sqrt(1.0 - alpha_cumprod_t) * pred_noise
        ) + torch.sqrt(beta_t) * z
    return img


def run_inference(
    model,
    is_diffusion: bool,
    inputs: torch.Tensor,
    device: torch.device,
    timesteps: int | None = None,
):
    inputs_dev = inputs.to(device)
    if not is_diffusion:
        return model(inputs_dev)
    config = OccamDiffusionConfig()
    if timesteps is not None:
        config.num_timesteps = int(timesteps)
    config.device = str(device)
    diffusion = GaussianDiffusion(config)
    return diffusion_sample(model, inputs_dev, config, diffusion, device)


def default_ablation_configs() -> OrderedDict:
    train_dir = project_root / "runs" / "train"
    return OrderedDict(
        [
            ("UNet (Baseline)", {"type": "UNet", "weights": str(train_dir / "occam_unet_baseline_best.pth")}),
            ("UNet++", {"type": "UNet++", "weights": str(train_dir / "occam_unet_plusplus_best.pth")}),
            ("UNet++ + CBAM", {"type": "UNet++_CBAM", "weights": str(train_dir / "occam_unet_plusplus_cbam_best.pth")}),
            ("Cond. Diffusion", {"type": "Diffusion", "weights": str(train_dir / "occam_diffusion_best.pth")}),
        ]
    )


def load_ablation_config(config_path: str | Path) -> OrderedDict:
    raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
    raw_models = raw["models"] if isinstance(raw, dict) and "models" in raw else raw
    configs = OrderedDict()
    for item in raw_models:
        weights = Path(item["weights"])
        if not weights.is_absolute():
            weights = project_root / weights
        configs[item["name"]] = {"type": item["type"], "weights": str(weights)}
    return configs


def run_ablation(
    ablation_configs: OrderedDict,
    test_data_dir: str | Path,
    output_dir: str | Path,
    miou_thresholds=(0.3, 0.5, 0.75, 1.0, 1.5),
    skip_missing: bool = True,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    test_dataset = OccamInversionDataset(root_dir=test_data_dir, is_log=True)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    if len(test_dataset) == 0:
        raise RuntimeError(f"No valid samples found in {test_data_dir}")

    all_results = OrderedDict()
    skipped = []

    for model_name, cfg in ablation_configs.items():
        weights_path = Path(cfg["weights"])
        if not weights_path.exists():
            message = f"{model_name}: missing weights {weights_path}"
            if skip_missing:
                print(f"Skip: {message}")
                skipped.append(message)
                continue
            raise FileNotFoundError(message)

        print(f"\n{'=' * 72}\nEvaluating {model_name} [{cfg['type']}]\nWeights: {weights_path}\n{'=' * 72}")
        model, is_diffusion = load_model(cfg["type"], weights_path, device)
        metrics = {"mIoU": [], "IoU_high": [], "IoU_low": [], "Boundary_IoU": []}
        for k in miou_thresholds:
            metrics[f"IoU@{k}"] = []

        for inputs, targets in tqdm(test_loader, desc=model_name):
            outputs = run_inference(model, is_diffusion, inputs, device)
            pred_img = outputs.squeeze().detach().cpu().numpy()
            target_img = targets.squeeze().numpy()

            per_threshold = compute_multi_threshold_iou(target_img, pred_img, miou_thresholds)
            for k, value in zip(miou_thresholds, per_threshold):
                metrics[f"IoU@{k}"].append(value)
            metrics["mIoU"].append(float(np.mean(per_threshold)))
            iou_high, iou_low = compute_directional_iou(target_img, pred_img)
            metrics["IoU_high"].append(iou_high)
            metrics["IoU_low"].append(iou_low)
            metrics["Boundary_IoU"].append(compute_boundary_iou(target_img, pred_img))

        all_results[model_name] = metrics
        print(
            f"{model_name}: mIoU={np.mean(metrics['mIoU']):.4f}, "
            f"High={np.mean(metrics['IoU_high']):.4f}, "
            f"Low={np.mean(metrics['IoU_low']):.4f}, "
            f"Boundary={np.mean(metrics['Boundary_IoU']):.4f}"
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not all_results:
        raise RuntimeError("No model was evaluated. Check weights in the ablation config.")

    print_ablation_table(all_results, miou_thresholds)
    save_ablation_csv(all_results, miou_thresholds, output_dir / "ablation_iou_results.csv")
    save_ablation_markdown(all_results, miou_thresholds, output_dir / "ablation_iou_report.md", skipped)
    plot_ablation_bar(all_results, output_dir)
    plot_threshold_curves(all_results, miou_thresholds, output_dir)
    print(f"\nAll ablation artifacts saved to: {output_dir}")
    return all_results


def metric_keys(thresholds):
    return ["mIoU"] + [f"IoU@{k}" for k in thresholds] + ["IoU_high", "IoU_low", "Boundary_IoU"]


def print_ablation_table(all_results: OrderedDict, thresholds):
    keys = metric_keys(thresholds)
    names = list(all_results.keys())
    best = {key: max(np.mean(all_results[name][key]) for name in names) for key in keys}
    print("\nAblation results (higher is better; * marks best)")
    print("-" * 118)
    print(f"{'Model':<22}" + "".join(f"{key:>13}" for key in keys))
    print("-" * 118)
    for name in names:
        row = f"{name:<22}"
        for key in keys:
            value = np.mean(all_results[name][key])
            mark = "*" if abs(value - best[key]) < 1e-8 else " "
            row += f"{value:>11.4f}{mark} "
        print(row)
    print("-" * 118)


def save_ablation_csv(all_results: OrderedDict, thresholds, csv_path: Path):
    keys = metric_keys(thresholds)
    with csv_path.open("w", encoding="utf-8") as f:
        f.write("Model," + ",".join(f"{key}_mean,{key}_std" for key in keys) + "\n")
        for name, result in all_results.items():
            row = [name]
            for key in keys:
                row.extend([f"{np.mean(result[key]):.6f}", f"{np.std(result[key]):.6f}"])
            f.write(",".join(row) + "\n")
    print(f"CSV saved: {csv_path}")


def save_ablation_markdown(all_results: OrderedDict, thresholds, report_path: Path, skipped: list[str]):
    keys = metric_keys(thresholds)
    lines = [
        "# Ablation Study Report",
        "",
        "| Model | " + " | ".join(keys) + " |",
        "| --- | " + " | ".join(["---"] * len(keys)) + " |",
    ]
    for name, result in all_results.items():
        values = [f"{np.mean(result[key]):.4f} ± {np.std(result[key]):.4f}" for key in keys]
        lines.append(f"| {name} | " + " | ".join(values) + " |")
    if skipped:
        lines.extend(["", "## Skipped Models", ""])
        lines.extend(f"- {item}" for item in skipped)
    lines.extend(
        [
            "",
            "## Metric Notes",
            "",
            "- mIoU is the mean IoU over multiple anomaly thresholds.",
            "- IoU_high and IoU_low separately measure high- and low-resistivity anomaly reconstruction.",
            "- Boundary_IoU measures anomaly boundary reconstruction and is useful for edge-sharpness ablations.",
        ]
    )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Markdown report saved: {report_path}")


def plot_ablation_bar(all_results: OrderedDict, output_dir: Path):
    names = list(all_results.keys())
    keys = ["mIoU", "IoU_high", "IoU_low", "Boundary_IoU"]
    display = ["mIoU", "High-R IoU", "Low-R IoU", "Boundary IoU"]
    x = np.arange(len(keys))
    width = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = plt.cm.Set2(np.linspace(0, 1, len(names)))
    for i, name in enumerate(names):
        means = [np.mean(all_results[name][key]) for key in keys]
        stds = [np.std(all_results[name][key]) for key in keys]
        offset = (i - len(names) / 2 + 0.5) * width
        ax.bar(x + offset, means, width, yerr=stds, label=name, color=colors[i], capsize=3)
    ax.set_ylabel("IoU Score")
    ax.set_title("Ablation Study: IoU Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(display)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = output_dir / "ablation_iou_bar.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Bar chart saved: {path}")


def plot_threshold_curves(all_results: OrderedDict, thresholds, output_dir: Path):
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.tab10(np.linspace(0, 1, len(all_results)))
    markers = ["o", "s", "^", "D", "v", "p"]
    for i, (name, result) in enumerate(all_results.items()):
        means = [np.mean(result[f"IoU@{k}"]) for k in thresholds]
        stds = [np.std(result[f"IoU@{k}"]) for k in thresholds]
        ax.errorbar(
            thresholds,
            means,
            yerr=stds,
            label=name,
            color=colors[i],
            marker=markers[i % len(markers)],
            linewidth=2,
            capsize=4,
        )
    ax.set_xlabel("Threshold (k x std)")
    ax.set_ylabel("IoU")
    ax.set_title("IoU vs. Binarization Threshold")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = output_dir / "ablation_iou_threshold_curve.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Threshold curve saved: {path}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="CBA-DiffU_Net ablation study runner")
    parser.add_argument("--test_data", default=str(project_root / "data" / "test_data"), help="test dataset directory")
    parser.add_argument("--output", default=str(project_root / "runs" / "ablation"), help="output directory")
    parser.add_argument("--config", help="JSON config with model variants")
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.3, 0.5, 0.75, 1.0, 1.5])
    parser.add_argument("--strict", action="store_true", help="fail instead of skipping missing weights")
    args = parser.parse_args()

    configs = load_ablation_config(args.config) if args.config else default_ablation_configs()
    run_ablation(
        configs,
        test_data_dir=args.test_data,
        output_dir=args.output,
        miou_thresholds=args.thresholds,
        skip_missing=not args.strict,
    )


if __name__ == "__main__":
    main()
