# Environment

- Python 3.10
- PyTorch 2.x (reported runs used CUDA 12.x; CPU is sufficient for evaluation)
- NumPy, SciPy, pandas, scikit-image, matplotlib, tqdm
- Evaluation hardware: NVIDIA RTX 4060 Laptop GPU, FP32

## Reported computational cost

- 9.60 M trainable parameters
- 3.80 GFLOP per denoiser forward pass; 1.90 TFLOP per 500-step sample
- Peak GPU memory: 55.5 MiB per 500-step sample (batch 1); 438.5 MiB per batch-16
  training step
- Inference: 539 ms per sample (RTX 4060 Laptop, FP32, batch 1)
