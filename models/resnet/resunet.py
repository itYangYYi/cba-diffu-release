"""ResNet / ResUNet baselines for the 20x64 MT model-space task.

Purpose
-------
The manuscript's matched-protocol ablation (Arm A) needs a residual-network
baseline that shares the *exact* tensor interface of ``UNet64x20``::

    input  (B, 1, 20, 64)  log10 rho (Occam conditioning model)
    output (B, 1, 20, 64)  log10 rho (enhanced model / ground-truth target)

Implementation notes
--------------------
* Depth rows are padded internally to a multiple of 8 (20 -> 24) and cropped
  back, matching the CBA-DiffU convention so that Arm A and Arm B see the same
  effective field of view.
* ``ResUNet18_64x20`` uses 2 residual blocks per stage, ``ResUNet34_64x20``
  uses 3/4/6 blocks (ResNet-18/34 depth pattern) with BasicBlocks.
* No CBAM, no timestep embedding: this is the deterministic control.

Both classes expose ``forward(x)`` and are drop-in replacements for
``UNet64x20`` in ``scripts/internal/train_unet_cli.py``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1):
        padding = kernel_size // 2
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class BasicBlock(nn.Module):
    """Standard ResNet basic residual block (two 3x3 convolutions)."""

    expansion = 1

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)

        self.downsample = None
        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


def _make_stage(in_ch: int, out_ch: int, n_blocks: int, stride: int = 1) -> nn.Sequential:
    blocks = [BasicBlock(in_ch, out_ch, stride=stride)]
    for _ in range(n_blocks - 1):
        blocks.append(BasicBlock(out_ch, out_ch, stride=1))
    return nn.Sequential(*blocks)


class _ResUNetBase(nn.Module):
    """Residual encoder-decoder with the same 20x64 interface as UNet64x20."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        blocks: tuple[int, int, int] = (2, 2, 2),
        channels: tuple[int, int, int, int] = (64, 128, 256, 512),
        pad_multiple: int = 8,
    ) -> None:
        super().__init__()
        self.pad_multiple = pad_multiple
        c0, c1, c2, c3 = channels

        self.stem = ConvBNReLU(in_channels, c0, 3, stride=1)
        self.stage1 = _make_stage(c0, c1, blocks[0], stride=2)
        self.stage2 = _make_stage(c1, c2, blocks[1], stride=2)
        self.stage3 = _make_stage(c2, c3, blocks[2], stride=2)

        self.up3 = ConvBNReLU(c3 + c2, c2)
        self.up2 = ConvBNReLU(c2 + c1, c1)
        self.up1 = ConvBNReLU(c1 + c0, c0)

        self.outc = nn.Conv2d(c0, out_channels, kernel_size=1)

    @staticmethod
    def _match(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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

        e0 = self.stem(x_padded)
        e1 = self.stage1(e0)
        e2 = self.stage2(e1)
        e3 = self.stage3(e2)

        d2 = self.up3(torch.cat([self._match(e3, e2), e2], dim=1))
        d1 = self.up2(torch.cat([self._match(d2, e1), e1], dim=1))
        d0 = self.up1(torch.cat([self._match(d1, e0), e0], dim=1))

        out = self.outc(d0)
        return out[:, :, pad_top:pad_top + height, pad_left:pad_left + width]


class ResUNet18_64x20(_ResUNetBase):
    """ResNet-18-depth residual encoder-decoder for 20x64 grids."""

    def __init__(self, in_channels: int = 1, out_channels: int = 1) -> None:
        super().__init__(in_channels=in_channels, out_channels=out_channels, blocks=(2, 2, 2))


class ResUNet34_64x20(_ResUNetBase):
    """ResNet-34-depth residual encoder-decoder for 20x64 grids."""

    def __init__(self, in_channels: int = 1, out_channels: int = 1) -> None:
        super().__init__(in_channels=in_channels, out_channels=out_channels, blocks=(3, 4, 6))


class ResUNet34Narrow_64x20(_ResUNetBase):
    """ResNet-34-depth at half width.

    Added because the full-width ``ResUNet34_64x20`` has ~34.9 M parameters
    (3.6x CBA-DiffU, 9.6 M).  A parameter-comparable baseline prevents the
    result being dismissed as an unfairly sized network.  Measured size is
    ~8.7 M; always call ``count_parameters`` after instantiation instead of
    trusting this docstring.
    """

    def __init__(self, in_channels: int = 1, out_channels: int = 1) -> None:
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            blocks=(3, 4, 6),
            channels=(32, 64, 128, 256),
        )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
