import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import re
from pathlib import Path


class OccamInversionDataset(Dataset):
    """
    针对多样本目录结构定制的数据集。
    输入：inversion/both*.iter (选取序号最大的最终反演结果)
    目标：startup.iter (初始真实模型)
    """

    def __init__(
        self,
        root_dir,
        is_log=True,
        preload_to_memory=True,
        depth_rows=20,
        output_depth_rows=None,
        source_depth_edges_m=None,
        target_depth_edges_m=None,
    ):
        super().__init__()
        self.root_dir = Path(root_dir)
        self.is_log = is_log
        self.samples = []
        self.preload_to_memory = preload_to_memory
        if not 1 <= depth_rows <= 20:
            raise ValueError("depth_rows must be between 1 and 20")
        self.depth_rows = depth_rows
        self.output_depth_rows = output_depth_rows or depth_rows
        self.source_depth_edges_m = (
            np.asarray(source_depth_edges_m, dtype=np.float64)
            if source_depth_edges_m is not None else None
        )
        self.target_depth_edges_m = (
            np.asarray(target_depth_edges_m, dtype=np.float64)
            if target_depth_edges_m is not None else None
        )
        if (self.source_depth_edges_m is None) != (self.target_depth_edges_m is None):
            raise ValueError("source_depth_edges_m and target_depth_edges_m must be provided together")
        if self.source_depth_edges_m is not None:
            if len(self.source_depth_edges_m) != 21:
                raise ValueError("source_depth_edges_m must contain 21 edges for the stored 20 rows")
            if len(self.target_depth_edges_m) != 21:
                raise ValueError("target_depth_edges_m must contain 21 edges for the network 20 rows")
            if np.any(np.diff(self.source_depth_edges_m) <= 0) or np.any(np.diff(self.target_depth_edges_m) <= 0):
                raise ValueError("depth edges must be strictly increasing")
            if self.target_depth_edges_m[0] < self.source_depth_edges_m[0] or self.target_depth_edges_m[-1] > self.source_depth_edges_m[-1]:
                raise ValueError("target depth interval must lie inside the source depth interval")
        self.cached_data = {}

        # 编译正则表达式，用于匹配 both00.iter, both12.iter 并提取其中的数字
        self.iter_pattern = re.compile(r'both(\d+)\.iter$')

        self._build_dataset()
        
        if self.preload_to_memory and len(self.samples) > 0:
            self._preload_all_data()

    def _build_dataset(self):
        """遍历根目录，寻找所有合法的数据对"""
        sample_dirs = sorted([d for d in self.root_dir.glob("sample_*") if d.is_dir()])

        for sample_dir in sample_dirs:
            # 1. 确定目标文件路径 (startup.iter)
            target_path = sample_dir / "startup.iter"

            inv_dir = sample_dir / "inversion"
            if not inv_dir.exists() or not target_path.exists():
                print(f"跳过不完整的样本: {sample_dir.name}")
                continue

            iter_files = list(inv_dir.glob("both*.iter"))
            if not iter_files:
                print(f"未在 {sample_dir.name}/inversion 中找到 both*.iter 文件")
                continue

            max_file = None
            max_idx = -1

            for f in iter_files:
                match = self.iter_pattern.search(f.name)
                if match:
                    idx = int(match.group(1))
                    if idx > max_idx:
                        max_idx = idx
                        max_file = f

            # 如果成功找到有效的文件对，加入数据列表
            if max_file is not None:
                self.samples.append({
                    'input': str(max_file),
                    'target': str(target_path),
                    'sample_name': sample_dir.name
                })

        print(f"数据集构建完成，成功加载 {len(self.samples)} 个有效样本。")

    def _preload_all_data(self):
        """将所有数据预加载到内存中（极大减少I/O开销，提升GPU利用率）"""
        print(f"正在预加载 {len(self.samples)} 个样本到内存...")
        for idx in range(len(self.samples)):
            sample = self.samples[idx]
            x = self._read_iter_1280(sample['input'])
            y = self._read_iter_1280(sample['target'])
            self.cached_data[idx] = (x, y)
        print(f"数据预加载完成，缓存了 {len(self.cached_data)} 个样本")

    def _read_iter_1280(self, file_path):
        """解析 iter 文件并严格截取前 1280 个参数转换为二维张量"""
        nParams = []
        reading_params = False
        param_count = 0

        with open(file_path, 'r') as fid:
            for line in fid:
                line = line.strip()
                if reading_params:
                    values = [float(x) for x in line.split()]
                    nParams.extend(values)
                    if len(nParams) >= param_count:
                        break
                    continue

                if ':' in line:
                    parts = line.split(':', 1)
                    sCode = parts[0].strip().lower()
                    sValue = parts[1].split('!')[0].split('%')[0].strip()

                    if sCode in ['no. parms', 'param count']:
                        param_count = int(sValue)
                        reading_params = True

        params_1280 = np.array(nParams[:1280], dtype=np.float32)

        if not self.is_log:
            params_1280 = 10.0 ** params_1280

        grid_2d = params_1280.reshape(20, 64)
        if self.source_depth_edges_m is not None:
            grid_2d = self._resample_depth_conservative(grid_2d)
        else:
            grid_2d = grid_2d[:self.depth_rows, :]
        tensor_data = torch.from_numpy(grid_2d).unsqueeze(0)
        if self.output_depth_rows != self.depth_rows:
            tensor_data = torch.nn.functional.interpolate(
                tensor_data.unsqueeze(0),
                size=(self.output_depth_rows, 64),
                mode="bilinear",
                align_corners=True,
            ).squeeze(0)

        return tensor_data

    def _resample_depth_conservative(self, grid_2d):
        """Thickness-weighted remapping in log10 resistivity space."""
        source_edges = self.source_depth_edges_m
        target_edges = self.target_depth_edges_m
        output = np.empty((20, grid_2d.shape[1]), dtype=np.float32)
        for target_index, (top, bottom) in enumerate(zip(target_edges[:-1], target_edges[1:])):
            overlap = np.maximum(
                0.0,
                np.minimum(source_edges[1:], bottom) - np.maximum(source_edges[:-1], top),
            )
            weight_sum = float(overlap.sum())
            if weight_sum <= 0:
                raise ValueError(f"target layer {target_index} has no overlap with source grid")
            output[target_index] = np.average(grid_2d, axis=0, weights=overlap)
        return output

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if self.preload_to_memory and idx in self.cached_data:
            return self.cached_data[idx]
        
        # 否则从磁盘读取（fallback）
        sample = self.samples[idx]
        x = self._read_iter_1280(sample['input'])
        y = self._read_iter_1280(sample['target'])

        return x, y


# ================= 数据加载器使用示例 =================
if __name__ == '__main__':
    project_root = Path(__file__).resolve().parent.parent
    data_dir = str(project_root / "data" / "auto_training_data")

    dataset = OccamInversionDataset(root_dir=data_dir, is_log=True)

    dataloader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=4)

    for batch_idx, (inputs, targets) in enumerate(dataloader):
        print(f"批次 {batch_idx}:")
        print(f"  输入张量形状 (Batch, Channel, Height, Width): {inputs.shape}")
        print(f"  目标张量形状 (Batch, Channel, Height, Width): {targets.shape}")

        break
