import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """
    连续的两次卷积操作，每次卷积后接批归一化和 ReLU 激活函数。
    这是特征提取的基础模块。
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


class UNetPlusPlus64x20(nn.Module):
    """
    专为 64x20 分辨率定制的 U-Net++ 模型。
    采用密集的嵌套跳跃连接，极大地增强了对微小目标和边缘细节的捕捉能力。
    """

    def __init__(self, in_channels=1, out_channels=1):
        super().__init__()

        # 定义每一层的通道数，与你原先的 U-Net 保持一致
        nb_filter = [64, 128, 256, 512]

        self.pool = nn.MaxPool2d(2, 2)
        # 上采样操作：这里推荐使用双线性插值配合 1x1 卷积，能有效减少转置卷积带来的棋盘格伪影
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        # ==================== 编码器骨干 (Backbone) ====================
        # 对应图纸上的第一列节点：X^{0,0}, X^{1,0}, X^{2,0}, X^{3,0}
        self.conv0_0 = DoubleConv(in_channels, nb_filter[0])
        self.conv1_0 = DoubleConv(nb_filter[0], nb_filter[1])
        self.conv2_0 = DoubleConv(nb_filter[1], nb_filter[2])
        self.conv3_0 = DoubleConv(nb_filter[2], nb_filter[3])

        # ==================== 嵌套的密集跳跃连接 ====================

        self.conv0_1 = DoubleConv(nb_filter[0] + nb_filter[1], nb_filter[0])
        self.conv1_1 = DoubleConv(nb_filter[1] + nb_filter[2], nb_filter[1])
        self.conv2_1 = DoubleConv(nb_filter[2] + nb_filter[3], nb_filter[2])

        self.conv0_2 = DoubleConv(nb_filter[0] * 2 + nb_filter[1], nb_filter[0])
        self.conv1_2 = DoubleConv(nb_filter[1] * 2 + nb_filter[2], nb_filter[1])

        # 输入通道计算：同一层的 X^{0,0}, X^{0,1}, X^{0,2} + 下一层的上采样
        self.conv0_3 = DoubleConv(nb_filter[0] * 3 + nb_filter[1], nb_filter[0])

        # ==================== 最终输出层 ====================
        self.final = nn.Conv2d(nb_filter[0], out_channels, kernel_size=1)

    def forward(self, x):
        # 1. 内部填充机制：(B, C, 20, 64) -> (B, C, 32, 64)
        x_padded = F.pad(x, (0, 0, 6, 6), mode='constant', value=0)

        x0_0 = self.conv0_0(x_padded)
        x1_0 = self.conv1_0(self.pool(x0_0))
        x2_0 = self.conv2_0(self.pool(x1_0))
        x3_0 = self.conv3_0(self.pool(x2_0))

        x0_1 = self.conv0_1(torch.cat([x0_0, self.up(x1_0)], dim=1))
        x1_1 = self.conv1_1(torch.cat([x1_0, self.up(x2_0)], dim=1))
        x2_1 = self.conv2_1(torch.cat([x2_0, self.up(x3_0)], dim=1))

        # 4. 密集融合过程 - 深度 2 (注意这里拼接了更早期的节点)
        x0_2 = self.conv0_2(torch.cat([x0_0, x0_1, self.up(x1_1)], dim=1))
        x1_2 = self.conv1_2(torch.cat([x1_0, x1_1, self.up(x2_1)], dim=1))

        x0_3 = self.conv0_3(torch.cat([x0_0, x0_1, x0_2, self.up(x1_2)], dim=1))

        out_padded = self.final(x0_3)

        out = out_padded[:, :, 6:-6, :]

        return out
