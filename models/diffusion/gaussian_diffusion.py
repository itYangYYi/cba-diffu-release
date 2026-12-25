import torch
import numpy as np


class GaussianDiffusion:
    """
    高斯扩散过程的核心调度器 (DDPM Scheduler)。
    负责预计算所有前向加噪所需的数学系数，并提供一步到位的加噪方法。
    """

    def __init__(self, config):
        self.num_timesteps = config.num_timesteps
        self.device = config.device

        # 1. 生成基础的 beta 序列 (从 beta_start 线性增长到 beta_end)
        if config.beta_schedule == "linear":
            self.betas = torch.linspace(
                config.beta_start,
                config.beta_end,
                config.num_timesteps,
                dtype=torch.float32
            ).to(self.device)
        else:
            raise NotImplementedError(f"未实现的调度策略: {config.beta_schedule}")

        self.alphas = 1.0 - self.betas

        # alphas_cumprod 即公式中的 \bar{\alpha}_t
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)

        # 3. 预计算前向加噪公式所需的两个核心系数
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)

        # sqrt_one_minus_alphas_cumprod: 混合噪声 \epsilon 的权重
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

    def extract(self, a, t, x_shape):
        """
        辅助函数：从预计算的一维张量 a 中，根据时间步 t 提取对应的系数，
        并将其变形为与图像 x 相同的维度 (B, 1, 1, 1)，以便进行广播相乘。
        """
        batch_size = t.shape[0]
        out = a.gather(-1, t)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))

    def q_sample(self, x_start, t, noise=None):
        """
        前向加噪过程 (Forward Process)
        利用重参数化技巧，一步到位计算出在时间步 t 时的带噪图像 x_t。

        参数:
            x_start: 纯净的真实标签图像 (B, C, H, W)
            t: 随机抽取的时间步张量 (B,)
            noise: 采样的标准高斯噪声，若为 None 则内部自动生成
        返回:
            x_t: 加噪后的图像
        """
        if noise is None:
            noise = torch.randn_like(x_start)

        # 提取当前时间步 t 对应的图像保留系数
        sqrt_alphas_cumprod_t = self.extract(self.sqrt_alphas_cumprod, t, x_start.shape)

        # 提取当前时间步 t 对应的噪声混合系数
        sqrt_one_minus_alphas_cumprod_t = self.extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)

        # 核心公式：x_t = sqrt(\bar{\alpha}_t) * x_0 + sqrt(1 - \bar{\alpha}_t) * noise
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

    def predict_start_from_noise(self, x_t, t, predicted_noise):
        """Recover the model's differentiable ``x_0`` estimate from epsilon.

        Auxiliary image-space losses should only use this estimate at modest
        noise levels. Near the end of the diffusion chain the denominator is
        very small, so reconstructing ``x_0`` is intentionally ill-conditioned.
        """
        sqrt_alphas_cumprod_t = self.extract(self.sqrt_alphas_cumprod, t, x_t.shape)
        sqrt_one_minus_alphas_cumprod_t = self.extract(
            self.sqrt_one_minus_alphas_cumprod, t, x_t.shape
        )
        denominator = sqrt_alphas_cumprod_t.clamp_min(torch.finfo(x_t.dtype).eps)
        return (x_t - sqrt_one_minus_alphas_cumprod_t * predicted_noise) / denominator

    @torch.no_grad()
    def ddim_sample(self, model, condition, steps=50, eta=0.0, generator=None):
        """Deterministic (eta=0) or stochastic DDIM sampling.

        elsewhere: the denoiser receives ``cat([x_t, condition])`` and the
        timestep, and returns the predicted noise.

        Parameters
        ----------
        model : callable
            ``model(x, t)`` -> predicted noise of shape ``condition.shape``.
        condition : torch.Tensor
            ``(B, 1, H, W)`` Occam conditioning model.
        steps : int
            Number of reverse steps; ``steps == num_timesteps`` reduces to the
            usual fully-iterated schedule.
        eta : float
            ``0`` gives deterministic DDIM; ``1`` recovers DDPM-like noise.
        """
        if steps < 1 or steps > self.num_timesteps:
            raise ValueError(f"steps must be in [1, {self.num_timesteps}], got {steps}")

        device = condition.device
        batch = condition.shape[0]
        alphas_cumprod = self.alphas_cumprod.to(device)

        times = torch.linspace(
            self.num_timesteps - 1, 0, steps + 1, device=device, dtype=torch.long
        )
        x = torch.randn(condition.shape, device=device, generator=generator)
        for index in range(steps):
            t = times[index]
            t_next = times[index + 1]
            eps = model(torch.cat([x, condition], dim=1), t.expand(batch))

            alpha_t = alphas_cumprod[t]
            alpha_next = (
                alphas_cumprod[t_next]
                if index < steps - 1
                else torch.ones((), device=device, dtype=alphas_cumprod.dtype)
            )

            x0 = (x - torch.sqrt(1.0 - alpha_t) * eps) / torch.sqrt(alpha_t)
            sigma = eta * torch.sqrt(
                (1.0 - alpha_next) / (1.0 - alpha_t) * (1.0 - alpha_t / alpha_next)
            )
            direction = torch.sqrt(torch.clamp(1.0 - alpha_next - sigma**2, min=0.0)) * eps
            x = torch.sqrt(alpha_next) * x0 + direction
            if eta > 0.0 and index < steps - 1:
                x = x + sigma * torch.randn(
                    condition.shape, device=device, generator=generator
                )
        return x
