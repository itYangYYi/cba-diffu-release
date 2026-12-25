#!/usr/bin/env python3
import sys
import os
import time
import json
import random
from copy import deepcopy
from pathlib import Path

import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader, random_split, ConcatDataset
import matplotlib.pyplot as plt
from tqdm import tqdm
from datetime import datetime


# 将项目根目录添加到 sys.path
project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from models.unet.unet_model import UNet64x20
from models.unet.unet_plus_model import UNetPlusPlus64x20
from models.unet.unet_plus_model_CBAM import AttentionUNetPlusPlus64x20

from models.loss.GradientL1Loss import GradientL1Loss
from models.loss.EdgeWeightedL1Loss import EdgeWeightedL1Loss
from utils.dataloader import OccamInversionDataset



def train_occam_model(model, data_dir, num_epochs=50, batch_size=4, learning_rate=1e-4,
                      save_path="occam_model.pth", val_split=0.2,
                      source_depth_edges_m=None, target_depth_edges_m=None,
                      seed=42, gradient_accumulation_steps=1,
                      early_stop_patience=15, grad_clip_norm=None, workers=None,
                      optimizer_name="adam", weight_decay=0.0,
                      lr_scheduler_patience=5, resume_from=None):
    """
    通用的模型训练循环，支持传入任意网络架构
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"当前使用的训练设备: {device}")

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # 将外部传入的模型部署到计算设备上
    model = model.to(device)

    # 支持单个路径或多个路径（list/tuple）。每个数据集分别按 val_split 切分后再拼接。
    if isinstance(data_dir, (list, tuple)):
        data_dirs = list(data_dir)
    else:
        data_dirs = [data_dir]

    print("正在扫描目录并构建数据集...")
    sub_datasets = []
    for d in data_dirs:
        print(f"  - 加载: {d}")
        sub = OccamInversionDataset(
            root_dir=d,
            is_log=True,
            source_depth_edges_m=source_depth_edges_m,
            target_depth_edges_m=target_depth_edges_m,
        )
        if len(sub) > 0:
            sub_datasets.append((d, sub))
        else:
            print(f"  警告: {d} 中未找到有效样本，已跳过")

    if not sub_datasets:
        print("错误：所有数据目录均未找到有效样本，请检查路径。")
        return None, [], []

    # 按数据集分别切分训练/验证集，确保每个数据集的样本都按相同比例进入验证集
    train_subsets = []
    val_subsets = []
    seed_gen = torch.Generator().manual_seed(seed)
    for d, sub in sub_datasets:
        n = len(sub)
        v = int(n * val_split)
        t = n - v
        if v == 0 or t == 0:
            print(f"  警告: {d} 样本数 {n} 太少，无法按 {val_split} 切出验证集，全部归入训练集")
            train_subsets.append(sub)
            continue
        sub_train, sub_val = random_split(sub, [t, v], generator=seed_gen)
        train_subsets.append(sub_train)
        val_subsets.append(sub_val)
        print(f"  - {Path(d).parent.name}: 训练 {t} | 验证 {v}")

    train_dataset = ConcatDataset(train_subsets) if len(train_subsets) > 1 else train_subsets[0]
    if not val_subsets:
        print("错误：没有任何验证集样本。")
        return None, [], []
    val_dataset = ConcatDataset(val_subsets) if len(val_subsets) > 1 else val_subsets[0]
    full_dataset_len = sum(len(s) for _, s in sub_datasets)
    train_size = len(train_dataset)
    val_size = len(val_dataset)

    loader_workers = min(8, os.cpu_count() or 4) if workers is None else workers
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=loader_workers, pin_memory=True,
        persistent_workers=loader_workers > 0,
        prefetch_factor=16 if loader_workers > 0 else None,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=loader_workers, pin_memory=True,
        persistent_workers=loader_workers > 0,
        prefetch_factor=8 if loader_workers > 0 else None,
    )

    print(f"数据集加载完毕: 总样本数 {full_dataset_len} | 训练集 {train_size} | 验证集 {val_size}")

    print("\n" + "=" * 60)
    print(f"当前训练模型结构 ({model.__class__.__name__}):")
    print("=" * 60)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n模型参数统计:")
    print(f"  - 总参数数量: {total_params:,}")
    print(f"  - 可训练参数数量: {trainable_params:,}")
    print("=" * 60 + "\n")

    # criterion = nn.L1Loss()
    # criterion = GradientL1Loss(alpha=2.0)
    criterion = EdgeWeightedL1Loss(edge_weight=15.0)

    if optimizer_name == "adamw":
        optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    else:
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=lr_scheduler_patience
    )

    train_losses, val_losses = [], []
    best_val_loss = float('inf')
    best_model_state = None
    best_epoch = 0

    patience = early_stop_patience
    patience_counter = 0
    min_delta = 1e-4

    start_epoch = 0
    state_path = Path(save_path).with_name(f"{Path(save_path).stem}_state.pth")
    if resume_from:
        resume_path = Path(resume_from)
        if not resume_path.exists():
            raise FileNotFoundError(f"resume checkpoint not found: {resume_path}")
        state = torch.load(resume_path, map_location="cpu")
        model.load_state_dict(state["model_state_dict"])
        if "optimizer_state_dict" in state:
            optimizer.load_state_dict(state["optimizer_state_dict"])
        if "scheduler_state_dict" in state:
            scheduler.load_state_dict(state["scheduler_state_dict"])
        best_val_loss = state.get("best_val_loss", best_val_loss)
        best_epoch = state.get("best_epoch", best_epoch)
        patience_counter = state.get("patience_counter", 0)
        train_losses = list(state.get("train_losses", []))
        val_losses = list(state.get("val_losses", []))
        start_epoch = int(state.get("epoch", 0))
        print(
            f"RESUMED from {resume_path} at epoch {start_epoch} "
            f"(best_val_loss={best_val_loss:.6f}, patience_counter={patience_counter})"
        )

    print("================ 开始训练 ================")
    start_time = time.time()

    for epoch in range(start_epoch, num_epochs):
        epoch_start_time = time.time()

        # ===== 训练阶段 =====
        model.train()
        running_train_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch [{epoch + 1}/{num_epochs}]", unit="batch")

        optimizer.zero_grad(set_to_none=True)
        total_batches = len(train_loader)
        for batch_index, (inputs, targets) in enumerate(pbar):
            inputs, targets = inputs.to(device), targets.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, targets)
            group_start = (batch_index // gradient_accumulation_steps) * gradient_accumulation_steps
            group_size = min(gradient_accumulation_steps, total_batches - group_start)
            (loss / group_size).backward()
            if (batch_index + 1) % gradient_accumulation_steps == 0 or batch_index + 1 == total_batches:
                if grad_clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            running_train_loss += loss.item()
            pbar.set_postfix({'Avg Loss': f'{(running_train_loss / (pbar.n + 1)):.6f}'})

        avg_train_loss = running_train_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # ===== 验证阶段 =====
        model.eval()
        running_val_loss = 0.0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                running_val_loss += loss.item()

        avg_val_loss = running_val_loss / len(val_loader)
        val_losses.append(avg_val_loss)
        scheduler.step(avg_val_loss)

        # Early Stopping 与模型保存逻辑
        if avg_val_loss < best_val_loss - min_delta:
            best_val_loss = avg_val_loss
            best_epoch = epoch + 1
            patience_counter = 0
            best_model_state = deepcopy(model.state_dict())
            torch.save(model.state_dict(), save_path.replace('.pth', '_best.pth'))
            torch.save({
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "epoch": epoch + 1,
                "best_val_loss": best_val_loss,
                "best_epoch": best_epoch,
                "patience_counter": 0,
                "train_losses": train_losses,
                "val_losses": val_losses,
            }, state_path)
            improvement_msg = f"IMPROVED ({best_val_loss:.6f})"
        else:
            patience_counter += 1
            improvement_msg = f"NO_IMPROVEMENT ({patience_counter}/{patience})"
            if patience_counter >= patience:
                print(f"\n*** 触发 Early Stopping: 验证损失连续 {patience} 个 epoch 没有改善 ***")
                if best_model_state is not None:
                    model.load_state_dict(best_model_state)
                break

        print(
            f"Epoch [{epoch + 1}/{num_epochs}] - 训练损失: {avg_train_loss:.6f}, 验证损失: {avg_val_loss:.6f}, 耗时: {time.time() - epoch_start_time:.1f}s - {improvement_msg}")

    print("\n================ 训练完成 ================")
    print(f"最佳验证损失: {best_val_loss:.6f} (Epoch {best_epoch})")

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    torch.save(model.state_dict(), save_path)

    # 6. 绘制损失曲线
    print("\n正在生成损失曲线图...")
    plot_training_history(train_losses, val_losses, save_path)

    summary_path = Path(save_path).with_name(f"{Path(save_path).stem}_summary.json")
    summary_path.write_text(json.dumps({
        "best_checkpoint": str(Path(save_path).with_name(f"{Path(save_path).stem}_best{Path(save_path).suffix}")),
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "epochs_ran": len(train_losses),
        "batch_size": batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "effective_batch_size": batch_size * gradient_accumulation_steps,
        "seed": seed,
        "early_stop_patience": early_stop_patience,
        "grad_clip_norm": grad_clip_norm,
        "data_dirs": data_dirs,
        "train_losses": train_losses,
        "val_losses": val_losses,
    }, indent=2), encoding="utf-8")
    print(f"训练摘要已保存: {summary_path}")

    return model, train_losses, val_losses


def plot_training_history(train_losses, val_losses, save_path):
    """绘制训练过程中的损失曲线"""
    import matplotlib
    matplotlib.rcParams['axes.unicode_minus'] = False

    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(12, 5))

    train_label = 'Train Loss'
    val_label = 'Val Loss'
    title1 = 'Training & Validation Loss'
    title2 = 'Loss Curve (Log Scale)'
    xlabel = 'Epoch'
    ylabel1 = 'Loss'
    ylabel2 = 'Loss (Log Scale)'

    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, 'b-', label=train_label, linewidth=2)
    plt.plot(epochs, val_losses, 'r-', label=val_label, linewidth=2)
    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel(ylabel1, fontsize=12)
    plt.title(title1, fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.semilogy(epochs, train_losses, 'b-', label=train_label, linewidth=2)
    plt.semilogy(epochs, val_losses, 'r-', label=val_label, linewidth=2)
    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel(ylabel2.replace('(', '').replace(')', '').replace('-', ''), fontsize=12)
    ax = plt.gca()
    ax.tick_params(axis='y', which='major')
    plt.title(title2, fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    save_fig_path = save_path.replace('.pth', '_loss_curve.png')
    plt.savefig(save_fig_path, dpi=150, bbox_inches='tight')
    print(f"Loss curve saved to: {save_fig_path}")

    plt.close()


if __name__ == '__main__':
    DATA_DIRECTORIES = [
        r"data/synthetic",
    ]
    # MODEL_CHOICE = "UNet"
    # MODEL_CHOICE = "UNet++"
    MODEL_CHOICE = "UNet++_CBAM"

    if MODEL_CHOICE == "UNet":
        current_model = UNet64x20(in_channels=1, out_channels=1)
        base_save_filename = "occam_unet_baseline"
    elif MODEL_CHOICE == "UNet++":
        current_model = UNetPlusPlus64x20(in_channels=1, out_channels=1)
        base_save_filename = "occam_unet_plusplus"
    elif MODEL_CHOICE == "UNet++_CBAM":
        current_model = AttentionUNetPlusPlus64x20(in_channels=1, out_channels=1)
        base_save_filename = "occam_unet_plusplus_cbam"
    else:
        raise ValueError("不支持的模型选择，请检查 MODEL_CHOICE 变量")

    # 在文件名后追加训练启动时间戳
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_filename = f"{base_save_filename}_{timestamp}.pth"
    target_save_path = str(project_root / "runs" / "train" / save_filename)
    os.makedirs(os.path.dirname(target_save_path), exist_ok=True)

    train_occam_model(
        model=current_model,
        data_dir=DATA_DIRECTORIES,
        num_epochs=500,
        batch_size=64,
        learning_rate=0.0001,
        save_path=target_save_path,
        val_split=0.2
    )
