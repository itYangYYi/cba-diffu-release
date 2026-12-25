# Synthetic data generation

The synthetic corpus is built by forward modelling with the external Occam2D v3.0 code
followed by 2-D inversion of the model responses.

## Prerequisites

- Occam2D v3.0 executable, placed in `utils/generate_data/occam2d/`
- Python packages listed in `requirements.txt`

## Steps

1. `utils/generate_data/generate_training_data_3.py` generates random resistivity
   models, calls the forward and inversion routines and writes paired
   `input.npy` / `target.npy` samples.
2. `utils/generate_data/run_occam2D_inversion.py` wraps the Occam2D inversion with the
   mesh and model templates used in the paper.
3. `utils/generate_data/plot2DMT_iter.py` reads the Occam2D iteration, model and response
   files.

The frozen 5,000-sample evaluation set is identified by `manifests/test5000.csv`.

## Notes

- The scripts were developed on Windows and write Windows-style paths in a few
  docstrings; adjust the output directory arguments to your environment.
- Third-party Occam2D binaries are not included in this repository because of their
  license.
