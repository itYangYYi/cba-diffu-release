import torch
import torch.nn as nn
import torch.nn.functional as F


class EdgeWeightedL1Loss(nn.Module):
    """
    边缘加权 L1 损失函数。
    专为大地电磁中 98% 都是平滑背景、仅有极小高阻/低阻异常体的场景定制。
    利用真实标签的梯度来放大边缘处的像素级误差惩罚，打破模型的“躺平抹平”策略。
    """

    def __init__(self, edge_weight=15.0):
        super().__init__()
        # 这里的 edge_weight 越大，模型越会被强迫去拟合那些突变的小目标
        self.edge_weight = edge_weight
        # 注意：reduction='none' 使得我们可以获取每个像素点的独立误差，从而进行空间加权
        self.l1 = nn.L1Loss(reduction='none')

    def forward(self, pred, target):
        target_dx = torch.abs(target[:, :, :, 1:] - target[:, :, :, :-1])
        target_dx = F.pad(target_dx, (0, 1, 0, 0))

        target_dy = torch.abs(target[:, :, 1:, :] - target[:, :, :-1, :])
        target_dy = F.pad(target_dy, (0, 0, 0, 1))

        target_edges = target_dx + target_dy

        target_edges = torch.clamp(target_edges, 0.0, 1.0)

        weight_map = 1.0 + target_edges * self.edge_weight

        pixel_loss = self.l1(pred, target)

        weighted_loss = pixel_loss * weight_map

        return weighted_loss.mean()
