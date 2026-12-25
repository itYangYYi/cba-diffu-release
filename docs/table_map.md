# Table and figure map

Every reported table and figure traces to a file in this repository.

## Main tables

| Item | Files |
|---|---|
| Arm A (matched deterministic backbones) | `results/matched_protocol/armA/comprehensive_metrics.csv`, per-sample `comprehensive_metrics_per_sample.csv` |
| Arm B (matched diffusion models) | `results/formal/cba_s*/summary.csv` and `per_sample.csv` |
| Convergence strata | `results/matched_protocol/{converged,not_converged}/comprehensive_metrics.csv`; labels `manifests/convergence.csv` |
| Deduplication split | `results/matched_protocol/dedup/comprehensive_metrics.csv`; kept samples `manifests/dedup_screen.csv` |
| CBAM ablation | `results/matched_protocol/cbam_ablation/comprehensive_metrics.csv` |
| Diffusion-UNet multi-seed | `results/matched_protocol/diffusion/comprehensive_metrics.csv` |
| Field screening | `results/field/field_forward_rms_summary.csv`, `field_forward_rms_by_component.csv` |

## Per-model evaluation

`results/formal/<model>/` contains `per_sample.csv` and `summary.csv` for the
12 matched-protocol models evaluated on the frozen 5,000-sample test set
(`data/test5000_frozen.tar.gz`). They are produced by
`scripts/internal/evaluate_final_model.py` with the per-sample seed rule described in
the README.

## Figures

`figures/Fig1_*.pdf` to `figures/Fig14_*.pdf`.

## Supplementary analyses

| Item | File |
|---|---|
| Scale-matched field-window test | `results/field/scale_match_C1_zero_shot.md`, `scale_match_C3_finetuned_960.md` |
| Field-inversion mesh-depth check | `results/field/deep_mesh_trial_stage2.logfile` |
| Error-floor sensitivity | `results/field/error_floor_sensitivity.json` |
| Computational and memory complexity | `results/field/complexity.json` |
