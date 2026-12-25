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

The synthetic corpus is regenerated from scripts; it is not shipped to keep the
repository small. The frozen 5,000-sample test set is identified by
`manifests/test5000.csv`, and a 54-sample recovered subset is included in
`examples/recovered_a/` and `examples/recovered_b/`. Data generation calls the external Occam2D v3.0 code, which
is not redistributed here; see `docs/data_generation.md`.

Field magnetotelluric data are subject to the data provider's permission and are not
redistributed. Field RMS values and the sensitivity analyses are in `results/field/`
and described in `docs/field_data.md`.

## Reproducing the reported results

Run commands from the repository root.

```bash
# deterministic baselines (Arm A)
python scripts/internal/ablation_comprehensive_metrics.py     --config configs/armA_deterministic.json     --test_data <test_data_dir> --output results/armA_check

# diffusion models (Arm B)
python scripts/internal/ablation_comprehensive_metrics.py     --config configs/armB_diffusion.json     --test_data <test_data_dir> --output results/armB_check

# CBAM ablation
python scripts/internal/ablation_comprehensive_metrics.py     --config configs/cbam_ablation.json     --test_data <test_data_dir> --output results/cbam_check
```

Per-sample and summary CSVs in `results/` are the outputs of these commands. The
mapping from manuscript tables and figures to files is in `docs/table_map.md`.

### Quick check

54 samples from the frozen generation are included under `examples/recovered_a/`
(20 samples) and `examples/recovered_b/` (34 samples) to verify that the evaluation
path runs end to end:

```bash
python scripts/internal/ablation_comprehensive_metrics.py \
    --config configs/armB_diffusion.json \
    --test_data examples/recovered_b --output results/smoke_check
```

These samples are a recovered subset of the frozen generation (the full
5,000-sample evaluation set is identified by `manifests/test5000.csv` and can be
regenerated with `docs/data_generation.md`). The numbers from the subset are not the
published table values.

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
