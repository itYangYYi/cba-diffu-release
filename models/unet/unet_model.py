import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """
    连续的两次卷积操作，每次卷积后接批归一化和 ReLU 激活函数。
    这是 U-Net 提取特征的基础模块。
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """
    下采样模块，使用最大池化将空间尺寸减半，然后通过双卷积提取深层特征。
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """
    上采样模块，使用转置卷积将空间尺寸翻倍，并与来自编码器的跳跃连接特征图进行通道拼接，最后进行双卷积。
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class UNet64x20(nn.Module):
    """
    专为 64x20 分辨率定制的 U-Net 模型。
    通过内部的 Padding 机制完美解决非 2 的幂次方带来的下采样对齐问题。
    """

    def __init__(self, in_channels=1, out_channels=1):
        super().__init__()

        self.inc = DoubleConv(in_channels, 64)

        # 编码器：只进行 3 次下采样，避免特征图过小
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)

        self.up1 = Up(512, 256)
        self.up2 = Up(256, 128)
        self.up3 = Up(128, 64)

        # 输出层：使用 1x1 卷积将通道数映射回目标图像的通道数
        self.outc = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x):
        # 1. 内部填充机制：将 (B, C, 20, 64) 填充为 (B, C, 32, 64)
        x_padded = F.pad(x, (0, 0, 6, 6), mode='constant', value=0)

        # 2. 编码过程 (尺寸变化：32x64 -> 16x32 -> 8x16 -> 4x8)
        x1 = self.inc(x_padded)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)

        out_padded = self.outc(x)

        out = out_padded[:, :, 6:-6, :]

        return out
