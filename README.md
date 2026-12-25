# CBA-DiffU: reproducibility package for Occam-conditioned diffusion in 2-D magnetotelluric imaging

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Code, trained checkpoints, evaluation scripts and per-sample results for the manuscript
"Occam-conditioned diffusion for two-dimensional magnetotelluric model enhancement: a
matched-protocol benchmark and data-space screening framework", submitted to
*Computers & Geosciences*.

## License and patent notice

The MIT License covers copyright in the software only. It does not grant any rights
under patents or patent applications of the authors.

## Requirements

- Python 3.10
- PyTorch 2.x (CUDA 12.x; CPU works for evaluation, GPU is recommended for training)
- Install: `pip install -r requirements.txt`
- Detailed environment: `docs/environment.md`

## Repository layout

| Path | Contents |
|---|---|
| `models/` | Model definitions: U-Net, U-Net++, attention blocks, conditional diffusion denoiser |
| `utils/` | Data loaders, metrics, data-generation helpers |
| `configs/` | Evaluation configurations for the matched-protocol arms and ablations |
| `scripts/` | Training, evaluation and benchmark entry points |
| `checkpoints/` | Trained weights for all reported models and seeds; MD5 sums in `checkpoints/MD5SUMS` |
| `manifests/` | Frozen test set (`test5000.csv`), convergence strata, deduplication screen |
| `results/` | Per-sample and summary CSVs behind every reported table |
| `figures/` | Vector PDFs of the manuscript figures |
| `docs/` | Table map, data generation, field data, environment |

## Data

The frozen 5,000-sample test set is included as `data/test5000_frozen.tar.gz` (35 MB;
one directory per sample with `startup.iter` and `inversion/bothNN.iter`, matching
`manifests/test5000.csv`). Extract it before evaluation:

```bash
tar -xzf data/test5000_frozen.tar.gz -C data/
```

The synthetic training corpus is regenerated from scripts and is not shipped. Data
generation calls the external Occam2D v3.0 code, which is not redistributed here; see
`docs/data_generation.md`.

Field magnetotelluric data are subject to the data provider's permission and are not
redistributed. Field RMS values and the sensitivity analyses are in `results/field/`
and described in `docs/field_data.md`.

## Reproducing the reported results

Run commands from the repository root.

```bash
# after: tar -xzf data/test5000_frozen.tar.gz -C data/

# deterministic baselines (Arm A)
python scripts/internal/ablation_comprehensive_metrics.py \
    --config configs/armA_deterministic.json \
    --test_data data/test_data --output results/armA_check

# diffusion models (Arm B)
python scripts/internal/ablation_comprehensive_metrics.py \
    --config configs/armB_diffusion.json \
    --test_data data/test_data --output results/armB_check

# CBAM ablation
python scripts/internal/ablation_comprehensive_metrics.py \
    --config configs/cbam_ablation.json \
    --test_data data/test_data --output results/cbam_check
```

Per-sample and summary CSVs in `results/` are the outputs of these commands. The
mapping from manuscript tables and figures to files is in `docs/table_map.md`.

### Quick check

A three-sample subset in the same format is included in `examples/frozen_subset/`
to verify that the evaluation path runs end to end without extracting the full set:

```bash
python scripts/internal/ablation_comprehensive_metrics.py \
    --config configs/armB_diffusion.json \
    --test_data examples/frozen_subset --output results/smoke_check
```

The numbers from this subset are not the published table values.

### Reproducing the published per-sample results

The per-sample CSVs in `results/formal/` were produced with
`scripts/internal/evaluate_final_model.py`, which seeds each sample from
`sha256(inference_seed, sample_name)` (default `--inference-seed 42`):

```bash
python scripts/internal/evaluate_final_model.py \
    --name CBA-DiffU_seed42 --type Diffusion \
    --weights checkpoints/cba_diffu_s42.pth \
    --test-data data/test_data --output results/formal_check \
    --timesteps 500 --inference-seed 42
```

On the three-sample `examples/frozen_subset/` this script reproduces the published
per-sample RMSE to six decimals. The formal evaluation requires CUDA.

Training:

```bash
python scripts/internal/train_diffusion_model.py --data-dir <dataset> --save-path <out.pth>
python scripts/internal/train_unet_cli.py --data_dir <dataset> --epochs 1000
```

## Hardware and cost

| Task | Hardware | Time |
|---|---|---|
| Training one model, up to 1000 epochs | 1x NVIDIA GPU, 24 GB | 5-7 h |
| Evaluation on 5000 samples, 500 diffusion steps | 1x RTX 4060 Laptop, FP32 | about 47 min per model |
| Single-sample inference | same GPU, batch 1 | 539 ms |

Peak GPU memory: 55.5 MiB for one 500-step sample (batch 1) and 438.5 MiB for one
training step (batch 16, AdamW), measured with `torch.cuda.max_memory_allocated`.

## Third-party software

Occam2D v3.0 is external software and is not included. The data-generation scripts
expect the executable to be placed in `utils/generate_data/occam2d/`; see
`docs/data_generation.md`.

## Contact

Questions and issues: please open an issue on this repository.
