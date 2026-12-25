# Comprehensive Model Evaluation

Test samples: 5000. Lower is better for RMSE, MAE and inference time; higher is better for all other metrics except gradient energy ratio, where 1.0 is ideal.

| Model | Parameters | RMSE | MAE | R2 | SSIM | PSNR (dB) | mIoU | IoU@0.5 | High IoU | Low IoU | Boundary IoU | Inference (ms/sample) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DiffusionUNet s7 | 8.28 M | 0.3319 +/- 0.1952 | 0.0951 +/- 0.0893 | 0.3944 +/- 7.1466 | 0.7713 +/- 0.1562 | 16.3559 +/- 4.4385 | 0.6833 +/- 0.1723 | 0.7043 +/- 0.2089 | 0.7504 +/- 0.3245 | 0.6773 +/- 0.2388 | 0.6918 +/- 0.2018 | 263.8882 +/- 15.3286 |
| DiffusionUNet s123 | 8.28 M | 0.3306 +/- 0.1939 | 0.0932 +/- 0.0886 | 0.5224 +/- 1.3759 | 0.7756 +/- 0.1534 | 16.3906 +/- 4.4482 | 0.6879 +/- 0.1708 | 0.7083 +/- 0.2070 | 0.7634 +/- 0.3144 | 0.6799 +/- 0.2371 | 0.6986 +/- 0.1988 | 266.0992 +/- 14.9226 |
