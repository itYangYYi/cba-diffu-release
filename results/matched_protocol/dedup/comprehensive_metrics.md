# Comprehensive Model Evaluation

Test samples: 5000. Lower is better for RMSE, MAE and inference time; higher is better for all other metrics except gradient energy ratio, where 1.0 is ideal.

| Model | Parameters | RMSE | MAE | R2 | SSIM | PSNR (dB) | mIoU | IoU@0.5 | High IoU | Low IoU | Boundary IoU | Inference (ms/sample) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| UNet++ dedup s42 | 8.93 M | 0.3354 +/- 0.1848 | 0.0972 +/- 0.0832 | 0.5294 +/- 0.5578 | 0.7660 +/- 0.2596 | 16.1440 +/- 4.0915 | 0.6754 +/- 0.1676 | 0.6875 +/- 0.2025 | 0.7544 +/- 0.3179 | 0.6946 +/- 0.2026 | 0.6188 +/- 0.1580 | 1.0236 +/- 0.5454 |
| UNet++ s42 (original split) | 8.93 M | 0.3302 +/- 0.1826 | 0.0933 +/- 0.0820 | 0.5507 +/- 0.3039 | 0.7717 +/- 0.1756 | 16.2750 +/- 4.0295 | 0.6838 +/- 0.1629 | 0.6954 +/- 0.1984 | 0.7855 +/- 0.2913 | 0.7034 +/- 0.1977 | 0.6286 +/- 0.1543 | 0.9597 +/- 0.0240 |
