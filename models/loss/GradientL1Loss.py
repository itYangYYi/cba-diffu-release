import torch.nn as nn

class GradientL1Loss(nn.Module):
    """
    结合了基础 L1 损失和空间梯度 L1 损失的复合目标函数。
    专为增强图像中高频细节（小目标、锐利边缘、电阻率突变）的重建能力而设计。
    """
    def __init__(self, alpha=1.0):
        super().__init__()
        self.l1 = nn.L1Loss()
        self.alpha = alpha  # 梯度惩罚的权重系数

    def forward(self, pred, target):
        base_loss = self.l1(pred, target)

        pred_dx = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        target_dx = target[:, :, :, 1:] - target[:, :, :, :-1]
        loss_dx = self.l1(pred_dx, target_dx)

        pred_dy = pred[:, :, 1:, :] - pred[:, :, :-1, :]
        target_dy = target[:, :, 1:, :] - target[:, :, :-1, :]
        loss_dy = self.l1(pred_dy, target_dy)

        return base_loss + self.alpha * (loss_dx + loss_dy)
