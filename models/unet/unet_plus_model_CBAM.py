import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """
    通道注意力机制：评估不同特征通道的重要性。
    """

    def __init__(self, in_planes, ratio=8):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    """
    空间注意力机制：聚焦特征图上真正有价值的空间位置（小目标所在区域）。
    """

    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)

        out = self.conv1(x_cat)
        return self.sigmoid(out)


class CBAM(nn.Module):
    """
    完整的卷积注意力模块，串联通道注意力与空间注意力。
    """

    def __init__(self, in_planes, ratio=8, kernel_size=7):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x


class AttentionDoubleConv(nn.Module):
    """
    带有 CBAM 注意力机制的双卷积模块。
    它是注意力版 U-Net++ 提取特征的基础模块。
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
        # 在标准的双卷积之后，立刻接上注意力模块对特征进行提纯
        self.attention = CBAM(out_channels)

    def forward(self, x):
        x = self.double_conv(x)
        x = self.attention(x)
        return x


class AttentionUNetPlusPlus64x20(nn.Module):
    """
    结合了 CBAM 注意力机制与密集嵌套跳跃连接的终极反演模型。
    """

    def __init__(self, in_channels=1, out_channels=1):
        super().__init__()

        nb_filter = [64, 128, 256, 512]

        self.pool = nn.MaxPool2d(2, 2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        # ==================== 编码器骨干 (Backbone) ====================
        # 全部替换为带有注意力机制的 AttentionDoubleConv
        self.conv0_0 = AttentionDoubleConv(in_channels, nb_filter[0])
        self.conv1_0 = AttentionDoubleConv(nb_filter[0], nb_filter[1])
        self.conv2_0 = AttentionDoubleConv(nb_filter[1], nb_filter[2])
        self.conv3_0 = AttentionDoubleConv(nb_filter[2], nb_filter[3])

        # ==================== 嵌套的密集跳跃连接 ====================
        self.conv0_1 = AttentionDoubleConv(nb_filter[0] + nb_filter[1], nb_filter[0])
        self.conv1_1 = AttentionDoubleConv(nb_filter[1] + nb_filter[2], nb_filter[1])
        self.conv2_1 = AttentionDoubleConv(nb_filter[2] + nb_filter[3], nb_filter[2])

        self.conv0_2 = AttentionDoubleConv(nb_filter[0] * 2 + nb_filter[1], nb_filter[0])
        self.conv1_2 = AttentionDoubleConv(nb_filter[1] * 2 + nb_filter[2], nb_filter[1])

        self.conv0_3 = AttentionDoubleConv(nb_filter[0] * 3 + nb_filter[1], nb_filter[0])

        self.final = nn.Conv2d(nb_filter[0], out_channels, kernel_size=1)

    def forward(self, x):
        x_padded = F.pad(x, (0, 0, 6, 6), mode='constant', value=0)

        x0_0 = self.conv0_0(x_padded)
        x1_0 = self.conv1_0(self.pool(x0_0))
        x2_0 = self.conv2_0(self.pool(x1_0))
        x3_0 = self.conv3_0(self.pool(x2_0))

        x0_1 = self.conv0_1(torch.cat([x0_0, self.up(x1_0)], dim=1))
        x1_1 = self.conv1_1(torch.cat([x1_0, self.up(x2_0)], dim=1))
        x2_1 = self.conv2_1(torch.cat([x2_0, self.up(x3_0)], dim=1))

        x0_2 = self.conv0_2(torch.cat([x0_0, x0_1, self.up(x1_1)], dim=1))
        x1_2 = self.conv1_2(torch.cat([x1_0, x1_1, self.up(x2_1)], dim=1))

        x0_3 = self.conv0_3(torch.cat([x0_0, x0_1, x0_2, self.up(x1_2)], dim=1))

        out_padded = self.final(x0_3)
        out = out_padded[:, :, 6:-6, :]

        return out
