"""Composite objective for conditional epsilon-prediction diffusion training."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiffusionCompositeLoss(nn.Module):
    """Combine noise prediction with stable image- and high-resistivity losses.

    The two auxiliary terms are evaluated only for early diffusion timesteps.
    This keeps the reconstructed ``x_0`` estimate well conditioned while still
    giving the network direct supervision in log10-resistivity space.
    """

    def __init__(
        self,
        diffusion,
        reconstruction_weight: float = 0.1,
        high_res_weight: float = 0.1,
        auxiliary_timestep_fraction: float = 0.5,
        high_res_threshold_k: float = 0.5,
        smooth_l1_beta: float = 0.1,
    ):
        super().__init__()
        if reconstruction_weight < 0 or high_res_weight < 0:
            raise ValueError("loss weights must be non-negative")
        if not 0 < auxiliary_timestep_fraction <= 1:
            raise ValueError("auxiliary_timestep_fraction must be in (0, 1]")
        if high_res_threshold_k < 0:
            raise ValueError("high_res_threshold_k must be non-negative")
        if smooth_l1_beta <= 0:
            raise ValueError("smooth_l1_beta must be positive")

        self.diffusion = diffusion
        self.reconstruction_weight = reconstruction_weight
        self.high_res_weight = high_res_weight
        self.high_res_threshold_k = high_res_threshold_k
        self.smooth_l1_beta = smooth_l1_beta
        self.max_auxiliary_timestep = int(
            (diffusion.num_timesteps - 1) * auxiliary_timestep_fraction
        )

    @staticmethod
    def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask = mask.to(dtype=values.dtype).expand_as(values)
        return (values * mask).sum() / mask.sum().clamp_min(1.0)

    def forward(self, predicted_noise, noise, x_t, x_start, t):
        noise_loss = F.mse_loss(predicted_noise, noise)
        predicted_start = self.diffusion.predict_start_from_noise(x_t, t, predicted_noise)

        per_pixel = F.smooth_l1_loss(
            predicted_start,
            x_start,
            reduction="none",
            beta=self.smooth_l1_beta,
        )
        active_samples = (t <= self.max_auxiliary_timestep).view(
            t.shape[0], *((1,) * (x_start.ndim - 1))
        )
        reconstruction_loss = self._masked_mean(per_pixel, active_samples)

        spatial_dims = tuple(range(1, x_start.ndim))
        target_mean = x_start.mean(dim=spatial_dims, keepdim=True)
        target_std = x_start.std(dim=spatial_dims, keepdim=True, unbiased=False)
        high_res_threshold = target_mean + self.high_res_threshold_k * target_std
        high_res_mask = (x_start > high_res_threshold) & active_samples
        high_res_loss = self._masked_mean(per_pixel, high_res_mask)

        total = (
            noise_loss
            + self.reconstruction_weight * reconstruction_loss
            + self.high_res_weight * high_res_loss
        )
        components = {
            "total": total.detach(),
            "noise": noise_loss.detach(),
            "reconstruction": reconstruction_loss.detach(),
            "high_res": high_res_loss.detach(),
            "auxiliary_active_fraction": active_samples.float().mean().detach(),
        }
        return total, components
