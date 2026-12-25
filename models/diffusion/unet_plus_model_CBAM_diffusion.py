import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# 1. 基础注意力机制模块 (保留原有的 CBAM)
class ChannelAttention(nn.Module):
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
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv1(x_cat))


class CBAM(nn.Module):
    def __init__(self, in_planes, ratio=8, kernel_size=7):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x


class SinusoidalPositionEmbeddings(nn.Module):
    """
    将标量时间步 t (例如 t=500) 映射为高频和低频交错的连续高维向量。
    这种数学变换能让神经网络敏锐地捕捉到时间步之间的微小差异。
    """

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class AttentionTimeDoubleConv(nn.Module):
    """
    支持时间步注入的 CBAM 双卷积模块。
    在第一次卷积提取特征后，将时间步向量进行空间广播并与其相加，
    然后再进行第二次卷积和注意力提纯。
    """

    def __init__(self, in_channels, out_channels, time_emb_dim, use_attention=True):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.attention = CBAM(out_channels) if use_attention else nn.Identity()

    def forward(self, x, t_emb):
        x = self.conv1(x)
        if t_emb is not None:
            time_emb = self.time_mlp(t_emb)
            # 将 (Batch, Channels) 广播为 (Batch, Channels, 1, 1) 以便与图像相加
            time_emb = time_emb[(...,) + (None,) * 2]
            x = x + time_emb

        x = self.conv2(x)
        x = self.attention(x)
        return x


class DiffusionAttentionUNetPlusPlus64x20(nn.Module):
    """
    结合了密集跳跃连接、CBAM 注意力机制以及时间步感知能力的终极扩散去噪网络。
    输入通道默认必须为 2 (带噪图 x_t + 引导条件 c)。
    """

    def __init__(self, in_channels=2, out_channels=1, time_emb_dim=256, use_cbam=True):
        super().__init__()
        self.time_emb_dim = time_emb_dim
        self.use_cbam = use_cbam

        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.GELU(),
            nn.Linear(time_emb_dim, time_emb_dim)
        )

        nb_filter = [64, 128, 256, 512]

        self.pool = nn.MaxPool2d(2, 2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        # 编码器骨干 (Backbone)，全部替换为支持时间注入的 AttentionTimeDoubleConv
        self.conv0_0 = AttentionTimeDoubleConv(in_channels, nb_filter[0], time_emb_dim, use_cbam)
        self.conv1_0 = AttentionTimeDoubleConv(nb_filter[0], nb_filter[1], time_emb_dim, use_cbam)
        self.conv2_0 = AttentionTimeDoubleConv(nb_filter[1], nb_filter[2], time_emb_dim, use_cbam)
        self.conv3_0 = AttentionTimeDoubleConv(nb_filter[2], nb_filter[3], time_emb_dim, use_cbam)

        self.conv0_1 = AttentionTimeDoubleConv(nb_filter[0] + nb_filter[1], nb_filter[0], time_emb_dim, use_cbam)
        self.conv1_1 = AttentionTimeDoubleConv(nb_filter[1] + nb_filter[2], nb_filter[1], time_emb_dim, use_cbam)
        self.conv2_1 = AttentionTimeDoubleConv(nb_filter[2] + nb_filter[3], nb_filter[2], time_emb_dim, use_cbam)

        self.conv0_2 = AttentionTimeDoubleConv(nb_filter[0] * 2 + nb_filter[1], nb_filter[0], time_emb_dim, use_cbam)
        self.conv1_2 = AttentionTimeDoubleConv(nb_filter[1] * 2 + nb_filter[2], nb_filter[1], time_emb_dim, use_cbam)

        self.conv0_3 = AttentionTimeDoubleConv(nb_filter[0] * 3 + nb_filter[1], nb_filter[0], time_emb_dim, use_cbam)

        self.final = nn.Conv2d(nb_filter[0], out_channels, kernel_size=1)

    def forward(self, x, t):
        """
        前向传播
        参数:
            x: 拼接后的双通道张量 (Batch, 2, Height, Width)
            t: 当前的时间步张量 (Batch,)
        """
        # Pad each spatial dimension to a multiple of 8 so the same learned
        # architecture supports both the legacy 20x64 grid and the strict
        # 0--10 km grid (5x64). Padding is internal context, not predicted depth.
        height, width = x.shape[-2:]
        padded_height = ((height + 7) // 8) * 8
        padded_width = ((width + 7) // 8) * 8
        pad_top = (padded_height - height) // 2
        pad_bottom = padded_height - height - pad_top
        pad_left = (padded_width - width) // 2
        pad_right = padded_width - width - pad_left
        x_padded = F.pad(
            x, (pad_left, pad_right, pad_top, pad_bottom),
            mode='constant', value=0,
        )

        t_emb = self.time_mlp(t)

        x0_0 = self.conv0_0(x_padded, t_emb)
        x1_0 = self.conv1_0(self.pool(x0_0), t_emb)
        x2_0 = self.conv2_0(self.pool(x1_0), t_emb)
        x3_0 = self.conv3_0(self.pool(x2_0), t_emb)

        x0_1 = self.conv0_1(torch.cat([x0_0, self.up(x1_0)], dim=1), t_emb)
        x1_1 = self.conv1_1(torch.cat([x1_0, self.up(x2_0)], dim=1), t_emb)
        x2_1 = self.conv2_1(torch.cat([x2_0, self.up(x3_0)], dim=1), t_emb)

        x0_2 = self.conv0_2(torch.cat([x0_0, x0_1, self.up(x1_1)], dim=1), t_emb)
        x1_2 = self.conv1_2(torch.cat([x1_0, x1_1, self.up(x2_1)], dim=1), t_emb)

        x0_3 = self.conv0_3(torch.cat([x0_0, x0_1, x0_2, self.up(x1_2)], dim=1), t_emb)

        # 5. Restore exactly the requested input/output domain.
        out_padded = self.final(x0_3)
        out = out_padded[:, :, pad_top:pad_top + height, pad_left:pad_left + width]

        return out
