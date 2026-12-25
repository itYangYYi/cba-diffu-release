# B scheme (7 km x 4.4 km window) — C1 zero-shot

- samples: 500
- identity RMSE: mean 0.6431 median 0.6055

# Comprehensive Model Evaluation

Test samples: 516. Lower is better for RMSE, MAE and inference time; higher is better for all other metrics except gradient energy ratio, where 1.0 is ideal.

| Model | Parameters | RMSE | MAE | R2 | SSIM | PSNR (dB) | mIoU | IoU@0.5 | High IoU | Low IoU | Boundary IoU | Inference (ms/sample) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CBA-DiffU s7 | 9.60 M | 0.6776 +/- 0.2742 | 0.3383 +/- 0.1549 | 0.0091 +/- 0.4137 | 0.3355 +/- 0.1326 | 9.3093 +/- 2.4929 | 0.4659 +/- 0.1923 | 0.5895 +/- 0.3258 | 0.3438 +/- 0.3230 | 0.5145 +/- 0.2405 | 0.5358 +/- 0.2915 | 2917.9041 +/- 1111.7829 |
| CBA-DiffU s42 | 9.60 M | 0.6840 +/- 0.2703 | 0.3444 +/- 0.1557 | -0.0542 +/- 0.6272 | 0.3305 +/- 0.1315 | 9.1724 +/- 2.6134 | 0.4691 +/- 0.1909 | 0.5955 +/- 0.3233 | 0.3403 +/- 0.3197 | 0.4758 +/- 0.2381 | 0.5363 +/- 0.2819 | 1017.4665 +/- 119.3735 |
| CBA-DiffU s123 | 9.60 M | 0.6830 +/- 0.2817 | 0.3478 +/- 0.1594 | 0.0089 +/- 0.3415 | 0.3207 +/- 0.1392 | 9.2710 +/- 2.5279 | 0.4536 +/- 0.1978 | 0.5719 +/- 0.3234 | 0.3292 +/- 0.3292 | 0.4682 +/- 0.2345 | 0.5239 +/- 0.2878 | 971.0231 +/- 123.4005 |
