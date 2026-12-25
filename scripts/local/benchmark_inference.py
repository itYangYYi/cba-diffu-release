#!/usr/bin/env python3
"""Single-sample inference benchmark under one documented protocol.

Protocol (matches the manuscript's timing experiment):
  * same GPU, FP32, batch 1, 20x64 grid
  * 5 warm-up calls, then 30 timed calls with cuda synchronisation
  * report mean and sample SD in milliseconds

The deterministic models run one forward pass; CBA-DiffU runs the full 500-step
ancestral sampler (``ablation_iou.diffusion_sample``).

Usage (run only when the GPU is idle):
    python scripts/local/benchmark_inference.py \
        --weights-dir C:\\...\\_weights_bench
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "internal"))

from ablation_iou import diffusion_sample, load_model  # noqa: E402
from models.diffusion.diffusion_config import OccamDiffusionConfig  # noqa: E402
from models.diffusion.gaussian_diffusion import GaussianDiffusion  # noqa: E402

MODELS = [
    ("U-Net", "UNet", "occam_unet_baseline_best.pth"),
    ("U-Net++", "UNet++", "occam_unet_plusplus_best.pth"),
    ("U-Net++ + CBAM", "UNet++_CBAM", "occam_unet_plusplus_cbam_best.pth"),
    ("CBA-DiffU", "Diffusion", "occam_diffusion_best.pth"),
]


def bench(call, warmup: int = 5, repeats: int = 30) -> tuple[float, float]:
    for _ in range(warmup):
        call()
    torch.cuda.synchronize()
    times: list[float] = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        call()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000.0)
    return statistics.mean(times), statistics.stdev(times) if len(times) > 1 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights-dir", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'n/a'}")
    print(f"torch={torch.__version__} cudnn={torch.backends.cudnn.version() if torch.cuda.is_available() else 'n/a'}")

    condition = torch.randn(1, 1, 20, 64, device=device)

    results = []
    for name, model_type, filename in MODELS:
        weights = args.weights_dir / filename
        if not weights.exists():
            print(f"SKIP {name}: missing {weights}")
            continue
        model, is_diffusion = load_model(model_type, weights, device)

        if is_diffusion:
            config = OccamDiffusionConfig()
            config.device = str(device)
            diffusion = GaussianDiffusion(config)
            steps = config.num_timesteps

            def call() -> None:  # noqa: ANN401
                diffusion_sample(model, condition, config, diffusion, device)

            label = f"{name} (T={steps})"
        else:
            def call() -> None:  # noqa: ANN401
                model(condition)

            label = name

        mean, sd = bench(call, warmup=args.warmup, repeats=args.repeats)
        model_ms = sum(p.numel() for p in model.parameters()) / 1e6
        results.append((label, model_ms, mean, sd))
        print(f"{label:24s} params={model_ms:6.2f}M  {mean:9.2f} +/- {sd:7.2f} ms")

    print("\n| Model | Params (M) | Latency (ms) |")
    print("|---|---:|---:|")
    for label, model_ms, mean, sd in results:
        print(f"| {label} | {model_ms:.2f} | {mean:.1f} ± {sd:.1f} |")


if __name__ == "__main__":
    main()
