"""Plain conditional Diffusion-UNet baseline for the 20x64 MT task.

Why this file exists
--------------------
The rejected manuscript compares CBA-DiffU (diffusion + UNet++ + CBAM) with
*discriminative* UNet baselines only.  That comparison cannot separate the
effect of diffusion from the effect of the UNet++ backbone.  This module adds
the missing diffusion control: the same DDPM objective, sampler and timestep
injection as CBA-DiffU, but with a plain U-Net encoder-decoder and **no CBAM**.

Interface (identical to ``DiffusionAttentionUNetPlusPlus64x20``)
---------------------------------------------------------------
    forward(x, t)
        x : (B, 2, H, W)  channel 0 = noisy log10 rho (x_t),
                          channel 1 = Occam conditioning model (c)
        t : (B,) integer diffusion timestep
    returns (B, 1, H, W) predicted noise

The 20-row grid is internally padded to a multiple of 8 (20 -> 24) and cropped
back, matching CBA-DiffU so Arm A and Arm B share the same effective domain.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPositionEmbeddings(nn.Module):
    """Same 256-d sinusoidal embedding used by CBA-DiffU."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        return torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)


class TimeDoubleConv(nn.Module):
    """conv3x3-BN-ReLU  ->  (+ timestep bias)  ->  conv3x3-BN-ReLU.

    Deliberately no CBAM: this is the ablation control for the attention module.
    """

    def __init__(self, in_channels: int, out_channels: int, time_emb_dim: int):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor | None) -> torch.Tensor:
        x = self.conv1(x)
        if t_emb is not None:
            time_emb = self.time_mlp(t_emb)
            x = x + time_emb[(...,) + (None,) * 2]
        return self.conv2(x)


class DiffusionUNet64x20(nn.Module):
    """Plain conditional DDPM denoiser: 3 down/3 up levels, channels 64/128/256/512."""

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 1,
        time_emb_dim: int = 256,
        nb_filter: tuple[int, int, int, int] = (64, 128, 256, 512),
        pad_multiple: int = 8,
    ) -> None:
        super().__init__()
        self.time_emb_dim = time_emb_dim
        self.pad_multiple = pad_multiple

        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.GELU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

        f0, f1, f2, f3 = nb_filter
        self.pool = nn.MaxPool2d(2, 2)

        self.conv0 = TimeDoubleConv(in_channels, f0, time_emb_dim)
        self.conv1 = TimeDoubleConv(f0, f1, time_emb_dim)
        self.conv2 = TimeDoubleConv(f1, f2, time_emb_dim)
        self.conv3 = TimeDoubleConv(f2, f3, time_emb_dim)

        self.up3 = TimeDoubleConv(f3 + f2, f2, time_emb_dim)
        self.up2 = TimeDoubleConv(f2 + f1, f1, time_emb_dim)
        self.up1 = TimeDoubleConv(f1 + f0, f0, time_emb_dim)

        self.final = nn.Conv2d(f0, out_channels, kernel_size=1)

    @staticmethod
    def _match(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=True)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        height, width = x.shape[-2:]
        m = self.pad_multiple
        ph = ((height + m - 1) // m) * m
        pw = ((width + m - 1) // m) * m
        pad_top = (ph - height) // 2
        pad_left = (pw - width) // 2
        x_padded = F.pad(
            x,
            (pad_left, pw - width - pad_left, pad_top, ph - height - pad_top),
            mode="constant",
            value=0.0,
        )

        t_emb = self.time_mlp(t)

        e0 = self.conv0(x_padded, t_emb)
        e1 = self.conv1(self.pool(e0), t_emb)
        e2 = self.conv2(self.pool(e1), t_emb)
        e3 = self.conv3(self.pool(e2), t_emb)

        d2 = self.up3(torch.cat([self._match(e3, e2), e2], dim=1), t_emb)
        d1 = self.up2(torch.cat([self._match(d2, e1), e1], dim=1), t_emb)
        d0 = self.up1(torch.cat([self._match(d1, e0), e0], dim=1), t_emb)

        out = self.final(d0)
        return out[:, :, pad_top:pad_top + height, pad_left:pad_left + width]


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
