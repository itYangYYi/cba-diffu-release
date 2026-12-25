import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from dataloader import OccamInversionDataset


def analyze_dataset_gradients(data_dir):
    print("正在加载数据集进行深度特征分析...")
    dataset = OccamInversionDataset(root_dir=data_dir, is_log=True, preload_to_memory=False)

    if len(dataset) == 0:
        print("未找到数据，请检查路径。")
        return

    input_tensor, target_tensor = dataset[0]

    inp_np = input_tensor.squeeze().numpy()
    tgt_np = target_tensor.squeeze().numpy()

    print("\n================ 基础数值统计 (Log10 电阻率) ================")
    print(f"真实模型 (Target) - 最小值: {tgt_np.min():.4f}, 最大值: {tgt_np.max():.4f}, 平均值: {tgt_np.mean():.4f}")
    print(f"反演输入 (Input)  - 最小值: {inp_np.min():.4f}, 最大值: {inp_np.max():.4f}, 平均值: {inp_np.mean():.4f}")

    grad_x = np.abs(tgt_np[:, 1:] - tgt_np[:, :-1])
    grad_y = np.abs(tgt_np[1:, :] - tgt_np[:-1, :])

    print("\n================ 空间梯度统计 ================")
    print(f"水平最大梯度 (最大像素跳变): {grad_x.max():.4f}")
    print(f"深度最大梯度 (最大像素跳变): {grad_y.max():.4f}")
    print(
        f"全图梯度为 0 的平滑区域占比: {((grad_x == 0).sum() + (grad_y == 0).sum()) / (grad_x.size + grad_y.size) * 100:.2f}%")

    plt.figure(figsize=(15, 8))

    plt.subplot(2, 2, 1)
    plt.title("True Model (startup.iter)", fontsize=12)
    plt.imshow(tgt_np, cmap='jet', aspect='auto')
    plt.colorbar(label='Log10(Rho)')

    plt.subplot(2, 2, 2)
    plt.title("Smoothed Input (both*.iter)", fontsize=12)
    plt.imshow(inp_np, cmap='jet', aspect='auto')
    plt.colorbar(label='Log10(Rho)')

    plt.subplot(2, 2, 3)
    plt.title("Target X-Gradient (What the Loss function penalizes)", fontsize=12)
    plt.imshow(grad_x, cmap='magma', aspect='auto')
    plt.colorbar(label='Absolute Difference')

    plt.subplot(2, 2, 4)
    plt.title("Target Y-Gradient", fontsize=12)
    plt.imshow(grad_y, cmap='magma', aspect='auto')
    plt.colorbar(label='Absolute Difference')

    plt.tight_layout()
    plt.savefig('dataset_gradient_analysis.png', dpi=150)
    print("\n可视化分析图已保存为 'dataset_gradient_analysis.png'。")


if __name__ == '__main__':
    from pathlib import Path
    project_root = Path(__file__).resolve().parent.parent
    DATA_DIRECTORY = str(project_root / "data" / "auto_training_data")
    analyze_dataset_gradients(DATA_DIRECTORY)
