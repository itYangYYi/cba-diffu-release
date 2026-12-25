"""
自动生成训练数据集

直接调用 gen_fwd_files.py 和 run_occam2D_inversion.py 中的核心函数
支持多进程并行生成
"""

import os
import sys
import numpy as np
import torch
from sklearn.cluster import KMeans
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import subprocess
import time
import random
import shutil
from typing import Tuple, List, Dict, Optional
import datetime
import re
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端保存图像
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.interpolate import griddata
from concurrent.futures import ProcessPoolExecutor, as_completed

# 直接调用现有的Occam2D脚本中的函数
from occam2d_forward import run_occam2d_forward
from gen_fwd_files import Occam2DMTGenerator
from run_occam2D_inversion import (
    parse_fwd_file, create_data_files, create_startup_files, run_inversion,
    find_latest_iter_files
)
import plot2DMT_fwd
import plot2DMT_iter


def plot_fwd_pseudosection(fwd_file_path: str, output_path: str):
    """
    绘制正演数据的拟断面图并保存
    
    参数:
        fwd_file_path: 正演文件路径
        output_path: 输出图像路径
    """
    site_names, offsets, frequencies, data_df = plot2DMT_fwd.read_fwd_data(fwd_file_path)
    n_sites = len(site_names)
    n_freqs = len(frequencies)
    
    fig, axes = plt.subplots(4, 1, figsize=(12, 10))
    fig.suptitle(f'MT正演拟断面图 - {Path(fwd_file_path).name}', fontsize=14, y=0.98)
    
    te_rho_data = np.full((n_freqs, n_sites), np.nan)
    tm_rho_data = np.full((n_freqs, n_sites), np.nan)
    te_phase_data = np.full((n_freqs, n_sites), np.nan)
    tm_phase_data = np.full((n_freqs, n_sites), np.nan)
    
    for site_idx in range(n_sites):
        site_data = data_df[data_df['SITE'] == (site_idx + 1)].copy()
        for freq_num in range(1, n_freqs + 1):
            freq_data = site_data[site_data['FREQ'] == freq_num]
            
            te_rho_row = freq_data[freq_data['TYPE'] == 1]
            if not te_rho_row.empty:
                te_rho_data[freq_num - 1, site_idx] = te_rho_row['DATUM'].values[0]
            
            te_phase_row = freq_data[freq_data['TYPE'] == 2]
            if not te_phase_row.empty:
                te_phase_data[freq_num - 1, site_idx] = te_phase_row['DATUM'].values[0]
            
            tm_rho_row = freq_data[freq_data['TYPE'] == 5]
            if not tm_rho_row.empty:
                tm_rho_data[freq_num - 1, site_idx] = tm_rho_row['DATUM'].values[0]
            
            tm_phase_row = freq_data[freq_data['TYPE'] == 6]
            if not tm_phase_row.empty:
                tm_phase_data[freq_num - 1, site_idx] = tm_phase_row['DATUM'].values[0]
    
    x_min, x_max = min(offsets), max(offsets)
    y_min, y_max = min(frequencies), max(frequencies)
    xi = np.linspace(x_min, x_max, 500)
    yi = np.linspace(y_min, y_max, 500)
    XI, YI = np.meshgrid(xi, yi)
    X, Y = np.meshgrid(offsets, frequencies)
    
    def interpolate_data(data):
        points = []
        values = []
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                if not np.isnan(data[i, j]):
                    points.append([X[i, j], Y[i, j]])
                    values.append(data[i, j])
        
        if not points:
            return np.full((500, 500), np.nan)
        
        return griddata(points, values, (XI, YI), method='linear', fill_value=np.nan)
    
    te_rho_interp = interpolate_data(te_rho_data)
    tm_rho_interp = interpolate_data(tm_rho_data)
    te_phase_interp = interpolate_data(te_phase_data)
    tm_phase_interp = interpolate_data(tm_phase_data)
    
    im1 = axes[0].pcolormesh(XI / 1000, YI, te_rho_interp, shading='auto', cmap='jet')
    axes[0].set_yscale('log')
    axes[0].set_ylabel('频率 (Hz)', fontsize=10)
    axes[0].set_title('TE模式视电阻率', fontsize=12, fontweight='bold')
    plt.colorbar(im1, ax=axes[0], label='视电阻率 (Ω·m)')
    
    im2 = axes[1].pcolormesh(XI / 1000, YI, tm_rho_interp, shading='auto', cmap='jet')
    axes[1].set_yscale('log')
    axes[1].set_ylabel('频率 (Hz)', fontsize=10)
    axes[1].set_title('TM模式视电阻率', fontsize=12, fontweight='bold')
    plt.colorbar(im2, ax=axes[1], label='视电阻率 (Ω·m)')
    
    im3 = axes[2].pcolormesh(XI / 1000, YI, te_phase_interp, shading='auto', cmap='viridis')
    axes[2].set_yscale('log')
    axes[2].set_ylabel('频率 (Hz)', fontsize=10)
    axes[2].set_title('TE模式相位', fontsize=12, fontweight='bold')
    plt.colorbar(im3, ax=axes[2], label='相位 (°)')
    
    im4 = axes[3].pcolormesh(XI / 1000, YI, tm_phase_interp, shading='auto', cmap='viridis')
    axes[3].set_yscale('log')
    axes[3].set_ylabel('频率 (Hz)', fontsize=10)
    axes[3].set_xlabel('偏移量 (km)', fontsize=10)
    axes[3].set_title('TM模式相位', fontsize=12, fontweight='bold')
    plt.colorbar(im4, ax=axes[3], label='相位 (°)')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close('all')
    
    return True


class AutoDatasetGenerator:
    """
    自动生成训练数据集
    
    使用 gen_fwd_files.py 和 run_occam2D_inversion.py 中的核心函数
    """
    
    def __init__(self,
                 occam2d_path: str = "Occam2d.exe",
                 template_dir: str = "test1",
                 output_dir: str = "./auto_generated_data",
                 n_samples: int = 100,
                 overwrite: bool = True):
        """
        初始化
        """
        self.occam2d_path = os.path.abspath(occam2d_path)
        self.template_dir = Path(template_dir)
        self.output_dir = Path(output_dir).absolute()
        self.n_samples = n_samples
        self.overwrite = overwrite
        
        if not os.path.exists(self.occam2d_path):
            print(f"警告: Occam2D不存在于 {self.occam2d_path}")
        
        # 导入统一坐标配置模块
        import coordinate_config as coord
        
        self.num_layers = coord.NUM_LAYERS
        self.bottom_diffusion = coord.BOTTOM_DIFFUSION
        self.standard_layers = self.num_layers - self.bottom_diffusion
        self.horizontal_blocks = coord.HORIZONTAL_BLOCKS
        self.core_spacing = coord.CORE_SPACING_M
        
        self.param_count = self._calculate_param_count()
        
        # 检查模板文件
        self.mesh_template = self.template_dir / "occam.mesh"
        self.model_template = self.template_dir / "occam.model"
        self.startup_template = self.template_dir / "startup.iter"
        self.fwd_template = self.template_dir / "Fwd_test.fwd"
        
        if not all(f.exists() for f in [self.mesh_template, self.model_template, self.startup_template]):
            print(f"错误: 模板文件不存在")
            print(f"  检查: {self.mesh_template}, {self.model_template}, {self.startup_template}")
            # 设置默认值避免AttributeError
            self.param_count = 1421
            self.cols_per_line = 5
            self.startup_lines = []
            self.mesh_content = ""
            self.model_content = ""
            return
        
        # 读取模板文件
        with open(self.mesh_template, 'r') as f:
            self.mesh_content = f.read()
        with open(self.model_template, 'r') as f:
            self.model_content = f.read()
        with open(self.startup_template, 'r') as f:
            self.startup_lines = f.readlines()
        
        # 解析startup模板格式
        self.param_count, self.cols_per_line = self._parse_startup_format()
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"初始化完成:")
        print(f"  输出目录: {self.output_dir}")
        print(f"  样本数量: {n_samples}")
        print(f"  参数数量: {self.param_count}")
    
    def _calculate_param_count(self):
        """计算参数总数"""
        standard = self.standard_layers * self.horizontal_blocks
        bottom_configs = [33, 33, 18, 18, 10, 10, 6, 4, 3, 3, 3]
        bottom = sum(bottom_configs[:self.bottom_diffusion])
        return standard + bottom
    
    def _parse_startup_format(self):
        """解析startup文件的格式"""
        param_count = 0
        cols_per_line = 8
        
        for line in self.startup_lines:
            if "Param Count:" in line:
                try:
                    param_count = int(line.split(':')[1].strip())
                except (ValueError, IndexError):
                    pass
            elif not line.strip().startswith('!') and not 'Format' in line and not 'Description' in line and \
                 not 'Model File' in line and not 'Data File' in line and not 'Date/Time' in line and \
                 not 'Iterations' in line and not 'Target' in line and not 'Roughness' in line and \
                 not 'Diagonal' in line and not 'Modify' in line and not 'Stepsize' in line and \
                 not 'Debug' in line and not 'Iteration' in line and not 'Lagrange' in line and \
                 not 'Roughness Value' in line and not 'Misfit' in line:
                values = line.split()
                if len(values) > 0 and all(-10 < float(v) < 10 for v in values):
                    cols_per_line = len(values)
        
        return param_count, cols_per_line
    
    def generate_random_resistivity_map(self) -> np.ndarray:
        """生成随机电阻率分布图（可变数量聚类分割 + 弹性排斥）。

        实际逻辑见模块级 `_generate_random_resistivity_map`，单进程路径与并行 worker 共用。
        """
        return _generate_random_resistivity_map(
            self.num_layers, self.standard_layers, self.horizontal_blocks
        )
    
    def resistivity_map_to_flat_array(self, resistivity_map: np.ndarray) -> np.ndarray:
        """将2D电阻率图转换为1D数组"""
        flat_params = []
        
        for layer_idx in range(self.standard_layers):
            for block_idx in range(self.horizontal_blocks):
                flat_params.append(resistivity_map[layer_idx, block_idx])
        
        bottom_configs = [
            ([5] + [4] * 31 + [5], 33),
            ([5] + [4] * 31 + [5], 33),
            ([5, 4] + [8] * 15 + [5], 18),
            ([5, 4] + [8] * 15 + [5], 18),
            ([5, 12] + [16] * 7 + [5], 10),
            ([5, 12] + [16] * 7 + [5], 10),
            ([5, 28] + [32] * 3 + [5], 6),
            ([5, 60, 64, 5], 4),
            ([5, 124, 5], 3),
            ([5, 124, 5], 3),
            ([5, 124, 5], 3),
        ]
        
        layer_idx = self.standard_layers
        for config_idx in range(self.bottom_diffusion):
            if config_idx >= len(bottom_configs):
                break
            block_sizes = bottom_configs[config_idx][0]
            for size_idx, block_size in enumerate(block_sizes):
                if layer_idx < self.num_layers:
                    rho_val = resistivity_map[layer_idx, size_idx]
                    flat_params.append(rho_val)
            layer_idx += 1
        
        return np.array(flat_params[:self.param_count], dtype=np.float32)
    
    def write_startup_file(self, rho_values: np.ndarray) -> str:
        """写入startup文件"""
        now = datetime.datetime.now().strftime("%a %b %d %H:%M:%S %Y")
        param_count = len(rho_values)
        
        lines = []
        for line in self.startup_lines:
            if "Param Count:" in line:
                lines.append(line)
                break
            elif "Date/Time:" in line:
                lines.append(f"Date/Time: {now}\n")
            elif "Iterations to run:" in line:
                # 将迭代次数从20改为50，确保反演充分收敛
                lines.append(line.replace("20", "50"))
            elif "Target Misfit:" in line:
                # 保持目标misfit为1.0不变
                # 注意：Occam2D程序在达到目标misfit时会停止，这是程序的内置行为
                lines.append(line)
            else:
                lines.append(line)
        
        i = 0
        while i < len(rho_values):
            line_vals = rho_values[i:i+self.cols_per_line]
            line = ''.join([f"   {v:.6f}" for v in line_vals]) + '\n'
            lines.append(line)
            i += self.cols_per_line
        
        return ''.join(lines)
    
    def generate_sample(self, sample_idx: int) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
        """生成单个样本"""
        sample_dir = (self.output_dir / f"sample_{sample_idx:04d}").absolute()
        inversion_dir = sample_dir / "inversion"
        
        if sample_dir.exists() and not self.overwrite:
            return None
        
        if sample_dir.exists():
            shutil.rmtree(sample_dir)
        sample_dir.mkdir(parents=True)
        inversion_dir.mkdir(parents=True)
        
        print(f"\n  生成样本 {sample_idx}...")
        
        try:
            # 1. 复制模板文件
            shutil.copy(self.mesh_template, sample_dir / "occam.mesh")
            shutil.copy(self.model_template, sample_dir / "occam.model")
            
            resistivity_map = self.generate_random_resistivity_map()
            rho_values = self.resistivity_map_to_flat_array(resistivity_map)
            
            startup_content = self.write_startup_file(rho_values)
            with open(sample_dir / "startup.iter", 'w') as f:
                f.write(startup_content)
            
            n_low = np.sum(resistivity_map < 1.0)
            n_high = np.sum(resistivity_map > 2.0)
            print(f"    背景: {resistivity_map[0,0]:.2f}, 低阻块: {n_low}, 高阻块: {n_high}")
            
            # 4. 生成数据文件 mysurvey.dat - 使用 gen_fwd_files.py 中的函数
            print(f"    生成数据文件...")
            sites = [f"S{(i - 5) * 10}" for i in range(11)]  # S-50, S-40, ..., S50
            offsets = [(i - 5) * 10000 for i in range(11)]  # -50000, -40000, ..., 50000
            frequencies = [10 ** (np.log10(0.001) + i * (np.log10(1.0) - np.log10(0.001)) / 15) for i in range(16)]
            
            # 使用 Occam2DMTGenerator 的方法生成数据文件
            generator = Occam2DMTGenerator.__new__(Occam2DMTGenerator)
            generator.generate_data_file(str(sample_dir / "mysurvey.dat"), sites, offsets, frequencies)
            
            print(f"    运行正演...")
            
            original_dir = os.getcwd()
            os.chdir(sample_dir)
            
            return_code, stdout, stderr = run_occam2d_forward(
                str(self.occam2d_path),
                "startup.iter",
                "Fwd_test"
            )
            
            os.chdir(original_dir)
            
            fwd_file = sample_dir / "Fwd_test.fwd"
            if return_code != 0 or not fwd_file.exists():
                print(f"    正演失败 (返回码: {return_code})")
                with open(sample_dir / "fwd_debug.log", 'w') as f:
                    f.write(stdout + "\n" + stderr)
                return None
            
            print(f"    正演成功")
            
            print(f"    保存正演图像...")
            try:
                plot_fwd_pseudosection(str(fwd_file), str(sample_dir / "fwd_pseudosection.png"))
                print(f"    正演拟断面图已保存")
            except Exception as e:
                print(f"    保存正演拟断面图时出错: {e}")
            
            print(f"    保存正演模型图...")
            try:
                fig_fwd_model, ax_fwd = plot2DMT_iter.plot_iter(str(sample_dir / "startup.iter"), cmin=0, cmax=4)
                plt.figure(fig_fwd_model.number)
                plt.savefig(sample_dir / "fwd_model.png", dpi=150, bbox_inches='tight')
                plt.close('all')
                print(f"    正演模型图已保存: {sample_dir / 'fwd_model.png'}")
            except Exception as e:
                print(f"    保存正演模型图时出错: {e}")
            
            print(f"    运行反演...")
            
            shutil.copy(sample_dir / "occam.mesh", inversion_dir / "occam.mesh")
            shutil.copy(sample_dir / "occam.model", inversion_dir / "occam.model")
            shutil.copy(fwd_file, inversion_dir / "Fwd_test.fwd")
            shutil.copy(sample_dir / "startup.iter", inversion_dir / "startup.iter")
            
            header, data_lines = parse_fwd_file(str(inversion_dir / "Fwd_test.fwd"))
            
            data_lines_with_noise = []
            for line in data_lines:
                if line.strip() and not line.startswith('SITE'):
                    parts = line.split()
                    if len(parts) >= 5:
                        try:
                            datum = float(parts[3])
                            error = float(parts[4])
                            noise = np.random.normal(0, 0.05 * abs(datum) if abs(datum) > 0 else 0.05)
                            noisy_datum = datum + noise
                            parts[3] = f"{noisy_datum:.6f}"
                            noisy_error = error + abs(noise)
                            parts[4] = f"{noisy_error:.6f}"
                            new_line = '  '.join(parts) + '\n'
                            data_lines_with_noise.append(new_line)
                            continue
                        except (ValueError, IndexError):
                            pass
                data_lines_with_noise.append(line)
            
            create_data_files(header, data_lines_with_noise, str(inversion_dir), ['both'])
            
            create_startup_files(str(inversion_dir / "startup.iter"), str(inversion_dir), ['both'])
            
            # 运行反演 - 禁用提前终止，让反演运行完整的50次迭代以充分收敛
            # 目标misfit设为50（实际能达到的值），避免提前终止导致背景不一致
            success, mode_times = run_inversion(str(inversion_dir), ['both'])
            
            # 查找最新的迭代文件（使用find_latest_iter_files获取最终结果）
            latest_files = find_latest_iter_files(str(inversion_dir), ['both'])
            
            if not success or 'both' not in latest_files:
                print(f"    反演失败")
                return None
            
            iter_file = Path(latest_files['both'])
            print(f"    使用iter文件: {iter_file.name}")
            
            print(f"    保存反演图像...")
            try:
                fig_iter, ax_iter = plot2DMT_iter.plot_iter(str(iter_file), cmin=0, cmax=4)
                plt.figure(fig_iter.number)
                plt.savefig(inversion_dir / "inv_model.png", dpi=150, bbox_inches='tight')
                plt.close('all')
                print(f"    反演图像已保存: {inversion_dir / 'inv_model.png'}")
            except Exception as e:
                print(f"    保存反演图像时出错: {e}")
            
            # 9. 检查是否Misfit Value > 10（收敛不佳）- 已禁用
            # has_poor_misfit = self.check_divergence_problems(sample_dir)
            # 
            # if has_poor_misfit:
            #     print(f"    检测到Misfit Value > 10，删除样本")
            #     # 删除样本目录
            #     shutil.rmtree(sample_dir)
            #     # 返回特殊标记：第4个元素为True表示Misfit Value > 10需过滤
            #     return (None, None, -1.0, True)
            
            inv_model, rms = self.parse_iter_file(iter_file)
            
            if inv_model is None:
                print(f"    无法解析反演结果")
                return None
            
            # 11. 格式化 - 保存为2D格式
            # 输入: startup.iter前1280个参数 -> (20, 64)
            # 标签: both20.iter前1280个参数 -> (20, 64)
            
            target_pixels = 20 * 64  # 1280
            
            startup_params = self.resistivity_map_to_flat_array(resistivity_map)
            input_2d = np.zeros((20, 64), dtype=np.float32)
            input_2d.flat[:len(startup_params[:target_pixels])] = startup_params[:target_pixels]
            
            label_2d = np.zeros((20, 64), dtype=np.float32)
            if inv_model is not None and len(inv_model) > 0:
                label_2d.flat[:min(len(inv_model), target_pixels)] = inv_model[:target_pixels]
            
            np.save(sample_dir / "input.npy", input_2d)  # (20, 64)
            np.save(sample_dir / "target.npy", label_2d)  # (20, 64)
            
            rms_value = rms if rms is not None else -1.0
            print(f"    成功! RMS: {rms_value:.4f}, 输入: {input_2d.shape}, 标签: {label_2d.shape}")
            
            return input_2d, label_2d, rms_value, False
            
        except Exception as e:
            print(f"    错误: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def parse_fwd_file(self, fwd_file: Path) -> Optional[Dict[str, np.ndarray]]:
        """解析fwd文件"""
        if not fwd_file.exists():
            return None
        
        with open(fwd_file, 'r') as f:
            lines = f.readlines()
        
        te_rho, tm_rho, te_phase, tm_phase = [], [], [], []
        
        for line in lines:
            parts = line.split()
            if len(parts) >= 5:
                try:
                    dtype = int(parts[2])
                    datum = float(parts[3])
                    if dtype == 1:
                        te_rho.append(datum)
                    elif dtype == 2:
                        te_phase.append(datum)
                    elif dtype == 5:
                        tm_rho.append(datum)
                    elif dtype == 6:
                        tm_phase.append(datum)
                except (ValueError, IndexError):
                    continue
        
        return {
            'TE_rho': np.array(te_rho),
            'TM_rho': np.array(tm_rho),
            'TE_phase': np.array(te_phase),
            'TM_phase': np.array(tm_phase)
        }
    
    def parse_iter_file(self, iter_file: Path) -> Tuple[Optional[np.ndarray], Optional[float]]:
        """解析iter文件"""
        if not iter_file.exists():
            return None, None
        
        with open(iter_file, 'r') as f:
            lines = f.readlines()
        
        param_count = 0
        rms = None
        
        for line in lines:
            line_stripped = line.strip()
            if 'Param Count:' in line_stripped:
                try:
                    param_count = int(line_stripped.split(':')[1].strip())
                except (ValueError, IndexError):
                    pass
            elif 'Misfit Value:' in line_stripped:
                try:
                    rms = float(line_stripped.split(':')[1].strip())
                except (ValueError, IndexError):
                    pass
        
        reading = False
        params = []
        for line in lines:
            if 'Param Count:' in line:
                reading = True
                continue
            if reading:
                values = [float(x) for x in line.split()]
                params.extend(values)
                if len(params) >= param_count:
                    break
        
        params_arr = np.array(params[:param_count]) if params else None
        return params_arr, rms
    
    def check_divergence_problems(self, sample_dir: Path) -> bool:
        """检查样本是否应该被删除（基于最后一次迭代的Misfit Value）
        
        参数:
            sample_dir: 样本目录路径
            
        返回:
            True if sample should be deleted (Misfit Value > 5), False otherwise

        # 检查反演目录中的迭代文件
        inversion_dir = sample_dir / "inversion"
        
        if not inversion_dir.exists():
            return False
        
        iter_files = list(inversion_dir.glob("*.iter"))
        
        if not iter_files:
            return False
        
        # 找到迭代号最大的文件（最后一次迭代）
        max_iter = -1
        last_iter_file = None
        
        for f in iter_files:
            # 从文件名提取迭代号，如 both20.iter -> 20
            filename = f.name
            if filename.startswith('both') and filename.endswith('.iter'):
                try:
                    iter_num = int(filename[4:-5])  # 去掉"both"和".iter"
                    if iter_num > max_iter:
                        max_iter = iter_num
                        last_iter_file = f
                except ValueError:
                    continue
        
        if last_iter_file is None:
            return False
        
        # 解析最后一次迭代的Misfit Value
        try:
            with open(last_iter_file, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
                
            # 查找 "Misfit Value:" 行 - 已禁用删除样本功能
            # for line in content.split('\n'):
            #     if 'Misfit Value:' in line:
            #         try:
            #             misfit_value = float(line.split(':')[1].strip())
            #             print(f"    最后一次迭代 Misfit Value: {misfit_value:.4f}")
            #             if misfit_value > 5:
            #                 print(f"    Misfit Value > 5，删除样本")
            #                 return True
            #             return False
            #         except (ValueError, IndexError):
            #             pass
        except Exception as e:
            print(f"    读取迭代文件失败: {e}")
        
        return False
    """
    def generate_dataset(self, progress_interval: int = 10) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """生成完整数据集
        
        不再自动过滤Misfit Value > 5的样本，
        所有生成的样本都会被保留
        """
        print("=" * 60)
        print(f"开始自动生成数据集 ({self.n_samples} 样本)")
        #print("注意: Misfit Value > 5的样本会被自动过滤并重新生成")
        print("=" * 60)
        
        inputs_list = []
        targets_list = []
        rms_list = []
        
        success = 0
        failed = 0
        divergence_count = 0
        total_attempts = 0
        start_time = time.time()
        
        # 使用while循环直到生成足够数量的有效样本
        sample_idx = 0  # 样本索引（用于目录命名）
        
        while success < self.n_samples:
            current_sample_idx = sample_idx
            
            result = self.generate_sample(current_sample_idx)
            
            total_attempts += 1
            
            # 已禁用Misfit Value过滤，不再检查 result[3] 是否为 True
            # 原逻辑：如果 result[3] is True，表示Misfit Value > 10的样本已被删除
            # 现在所有样本都会被保留
            
            if result is not None:
                inputs_list.append(result[0])
                targets_list.append(result[1])
                rms_list.append(result[2])
                success += 1
                sample_idx += 1  # 成功生成后递增索引
            else:
                failed += 1
                sample_idx += 1  # 失败后也递增索引
            
            if success > 0 and success % progress_interval == 0:
                elapsed = time.time() - start_time
                rate = success / elapsed if elapsed > 0 else 0
                remaining = (self.n_samples - success) / rate if rate > 0 else 0
                rms_avg = np.mean(rms_list) if rms_list else 0
                print(f"\n进度: {success}/{self.n_samples} | 成功: {success} | "
                      f"过滤: {divergence_count} | 失败: {failed} | "
                      f"平均RMS: {rms_avg:.4f} | 耗时: {elapsed:.1f}s | 预计剩余: {remaining:.1f}s")
        
        elapsed = time.time() - start_time
        print("\n" + "=" * 60)
        print(f"生成完成! 成功: {success}, 过滤: {divergence_count}, 失败: {failed}")
        print(f"总尝试次数: {total_attempts}, 总耗时: {elapsed:.1f}s")
        print("=" * 60)
        
        if len(inputs_list) > 0:
            inputs_arr = np.array(inputs_list)
            targets_arr = np.array(targets_list)
            rms_arr = np.array(rms_list, dtype=np.float32)
            
            np.save(self.output_dir / "targets.npy", targets_arr)  # (N, 20, 64)
            np.save(self.output_dir / "rms.npy", rms_arr)

            print(f"\n数据已保存至: {self.output_dir}")
            print(f"  inputs: {inputs_arr.shape} (N, 20, 64)")
            print(f"  targets: {targets_arr.shape} (N, 20, 64)")
            print(f"  rms: {rms_arr.shape}, 平均值: {rms_arr.mean():.4f}, 范围: [{rms_arr.min():.4f}, {rms_arr.max():.4f}]")
            
            return inputs_arr, targets_arr, rms_arr
        
        return np.array([]), np.array([]), np.array([])

    def generate_dataset_parallel(self, max_workers: int = 4, progress_interval: int = 10) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """使用进程池并行生成数据集
        
        参数:
            max_workers: 最大并行进程数 (建议2-4，过多可能导致内存不足)
            progress_interval: 进度报告间隔
        """
        print("=" * 60)
        print(f"开始并行生成数据集 ({self.n_samples} 样本, {max_workers} 进程)")
        print("=" * 60)
        
        inputs_list = []
        targets_list = []
        rms_list = []
        
        success = 0
        failed = 0
        completed = 0
        start_time = time.time()
        
        import os
        base_dir = os.path.dirname(os.path.abspath(__file__))
        config = {
            'occam2d_path': str(self.occam2d_path),
            'mesh_template': str(self.mesh_template),
            'model_template': str(self.model_template),
            'startup_template': str(self.startup_template),
            'param_count': self.param_count,
            'cols_per_line': self.cols_per_line,
            'num_layers': self.num_layers,
            'standard_layers': self.standard_layers,
            'horizontal_blocks': self.horizontal_blocks,
            'bottom_diffusion': self.bottom_diffusion,
            'output_dir': str(self.output_dir)
        }
        
        with ProcessPoolExecutor(max_workers=max_workers, initializer=_init_worker, initargs=(config,)) as executor:
            futures = {
                executor.submit(_generate_sample_worker, (i, config)): i 
                for i in range(self.n_samples)
            }
            
            for future in as_completed(futures):
                sample_idx = futures[future]
                completed += 1
                
                try:
                    result = future.result()
                    if result is not None:
                        inputs_list.append(result[0])
                        targets_list.append(result[1])
                        rms_list.append(result[2])
                        success += 1
                    else:
                        failed += 1
                except Exception as e:
                    print(f"  样本 {sample_idx} 生成异常: {e}")
                    failed += 1
                
                if completed % progress_interval == 0:
                    elapsed = time.time() - start_time
                    rate = completed / elapsed if elapsed > 0 else 0
                    remaining = (self.n_samples - completed) / rate if rate > 0 else 0
                    rms_avg = np.mean(rms_list) if rms_list else 0
                    print(f"\n进度: {completed}/{self.n_samples} | 成功: {success} | 失败: {failed} | "
                          f"平均RMS: {rms_avg:.4f} | 耗时: {elapsed:.1f}s | 预计剩余: {remaining:.1f}s")
        
        elapsed = time.time() - start_time
        print("\n" + "=" * 60)
        print(f"生成完成! 成功: {success}, 失败: {failed}, 总耗时: {elapsed:.1f}s")
        print(f"平均每个样本: {elapsed/self.n_samples:.1f}s, 理论加速比: {max_workers}x")
        print("=" * 60)
        
        if len(inputs_list) > 0:
            inputs_arr = np.array(inputs_list)
            targets_arr = np.array(targets_list)
            rms_arr = np.array(rms_list, dtype=np.float32)
            
            np.save(self.output_dir / "inputs.npy", inputs_arr)
            np.save(self.output_dir / "targets.npy", targets_arr)
            np.save(self.output_dir / "rms.npy", rms_arr)
            
            print(f"\n数据已保存至: {self.output_dir}")
            print(f"  inputs: {inputs_arr.shape} (N, 20, 64)")
            print(f"  targets: {targets_arr.shape} (N, 20, 64)")
            print(f"  rms: {rms_arr.shape}, 平均值: {rms_arr.mean():.4f}")
            
            return inputs_arr, targets_arr, rms_arr
        
        return np.array([]), np.array([]), np.array([])

# 全局配置（用于进程池worker）
_GLOBAL_CONFIG = {}

def _init_worker(config_dict):
    """初始化worker全局配置，并禁用 OpenMP / MKL 嵌套线程（防止与 ProcessPoolExecutor 冲突）"""
    import os
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['NUMEXPR_NUM_THREADS'] = '1'
    global _GLOBAL_CONFIG
    _GLOBAL_CONFIG = config_dict

def _generate_sample_worker(args: Tuple) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    """worker函数：生成单个样本（用于进程池）
    
    参数:
        args: (sample_idx, config_dict) 元组
    """
    sample_idx, config = args
    
    occam2d_path = config['occam2d_path']
    mesh_template = config['mesh_template']
    model_template = config['model_template']
    startup_template = config['startup_template']
    param_count = config['param_count']
    cols_per_line = config['cols_per_line']
    num_layers = config['num_layers']
    standard_layers = config['standard_layers']
    horizontal_blocks = config['horizontal_blocks']
    bottom_diffusion = config['bottom_diffusion']
    output_dir = config['output_dir']
    
    import tempfile
    import shutil as shutil_local
    
    temp_output_dir = Path(tempfile.mkdtemp(prefix=f"occam_sample_{sample_idx}_"))
    
    try:
        sample_dir = temp_output_dir / f"sample_{sample_idx:04d}"
        inversion_dir = sample_dir / "inversion"
        sample_dir.mkdir(parents=True)
        inversion_dir.mkdir(parents=True)
        
        # 复制模板文件
        shutil_local.copy(mesh_template, sample_dir / "occam.mesh")
        shutil_local.copy(model_template, sample_dir / "occam.model")
        
        resistivity_map = _generate_random_resistivity_map(
            num_layers, standard_layers, horizontal_blocks
        )
        rho_values = _resistivity_map_to_flat_array(
            resistivity_map, param_count, standard_layers, 
            horizontal_blocks, bottom_diffusion, num_layers
        )
        
        now = datetime.datetime.now().strftime("%a %b %d %H:%M:%S %Y")
        
        # 读取模板文件直接修改 - 使用config中的绝对路径
        with open(mesh_template, 'r') as f:
            mesh_content = f.read()
        with open(model_template, 'r') as f:
            model_content = f.read()
        
        # 使用config中的startup模板绝对路径
        with open(startup_template, 'r') as f:
            template_lines = f.readlines()
        
        lines = []
        for line in template_lines:
            if "Param Count:" in line:
                lines.append(f"Param Count: {param_count}\n")
                break
            elif "Date/Time:" in line:
                lines.append(f"Date/Time: {now}\n")
            elif "Iterations to run:" in line:
                # 将迭代次数从20改为50，确保反演充分收敛
                lines.append(line.replace("20", "50"))
            elif "Target Misfit:" in line:
                # 保持目标misfit为1.0不变
                # 注意：Occam2D程序在达到目标misfit时会停止，这是程序的内置行为
                lines.append(line)
            else:
                lines.append(line)
        
        i = 0
        while i < len(rho_values):
            line_vals = rho_values[i:i+cols_per_line]
            line = ''.join([f"   {v:.6f}" for v in line_vals]) + '\n'
            lines.append(line)
            i += cols_per_line
        
        startup_text = ''.join(lines)
        with open(sample_dir / "startup.iter", 'w') as f:
            f.write(startup_text)
        
        sites = [f"S{(i - 5) * 10}" for i in range(11)]
        offsets = [(i - 5) * 10000 for i in range(11)]
        frequencies = [10 ** (np.log10(0.001) + i * (np.log10(1.0) - np.log10(0.001)) / 15) for i in range(16)]
        
        generator = Occam2DMTGenerator.__new__(Occam2DMTGenerator)
        generator.generate_data_file(str(sample_dir / "mysurvey.dat"), sites, offsets, frequencies)
        
        original_dir = os.getcwd()
        os.chdir(sample_dir)
        
        return_code, stdout, stderr = run_occam2d_forward(occam2d_path, "startup.iter", "Fwd_test")
        
        os.chdir(original_dir)
        
        fwd_file = sample_dir / "Fwd_test.fwd"
        if return_code != 0 or not fwd_file.exists():
            return None
        
        try:
            plot_fwd_pseudosection(str(fwd_file), str(sample_dir / "fwd_pseudosection.png"))
            fig_fwd_model, _ = plot2DMT_iter.plot_iter(str(sample_dir / "startup.iter"), cmin=0, cmax=4)
            plt.figure(fig_fwd_model.number)
            plt.savefig(sample_dir / "fwd_model.png", dpi=150, bbox_inches='tight')
            plt.close('all')
        except Exception as e:
            print(f"    跳过正演图像保存: {e}")
        
        shutil_local.copy(sample_dir / "occam.mesh", inversion_dir / "occam.mesh")
        shutil_local.copy(sample_dir / "occam.model", inversion_dir / "occam.model")
        shutil_local.copy(fwd_file, inversion_dir / "Fwd_test.fwd")
        shutil_local.copy(sample_dir / "startup.iter", inversion_dir / "startup.iter")
        
        header, data_lines = parse_fwd_file(str(inversion_dir / "Fwd_test.fwd"))
        data_lines_with_noise = []
        for line in data_lines:
            if line.strip() and not line.startswith('SITE'):
                parts = line.split()
                if len(parts) >= 5:
                    try:
                        datum = float(parts[3])
                        error = float(parts[4])
                        noise = np.random.normal(0, 0.05 * abs(datum) if abs(datum) > 0 else 0.05)
                        noisy_datum = datum + noise
                        parts[3] = f"{noisy_datum:.6f}"
                        parts[4] = f"{error + abs(noise):.6f}"
                        data_lines_with_noise.append('  '.join(parts) + '\n')
                        continue
                    except (ValueError, IndexError):
                        pass
            data_lines_with_noise.append(line)
        create_data_files(header, data_lines_with_noise, str(inversion_dir), ['both'])
        create_startup_files(str(inversion_dir / "startup.iter"), str(inversion_dir), ['both'])
        
        # 运行反演 - 禁用提前终止，让反演运行完整的50次迭代以充分收敛
        # 目标misfit设为50（实际能达到的值），避免提前终止导致背景不一致
        success, mode_times = run_inversion(str(inversion_dir), ['both'])
        latest_files = find_latest_iter_files(str(inversion_dir), ['both'])
        
        if not success or 'both' not in latest_files:
            return None
        
        iter_file = Path(latest_files['both'])
        
        try:
            fig_iter, _ = plot2DMT_iter.plot_iter(str(iter_file), cmin=0, cmax=4)
            plt.figure(fig_iter.number)
            plt.savefig(inversion_dir / "inv_model.png", dpi=150, bbox_inches='tight')
            plt.close('all')
        except Exception as e:
            print(f"    跳过反演图像保存: {e}")
        
        inv_model, rms = _parse_iter_file(iter_file)
        
        if inv_model is None:
            return None
        
        # 格式化数据
        # 输入 (反演结果): both*.iter前1280个参数 -> (20, 64)
        # 目标 (原始正演模型): startup.iter前1280个参数 -> (20, 64)
        
        target_pixels = 20 * 64  # 1280
        
        input_2d = np.zeros((20, 64), dtype=np.float32)
        if inv_model is not None and len(inv_model) > 0:
            input_2d.flat[:min(len(inv_model), target_pixels)] = inv_model[:target_pixels]
        
        # 从startup获取目标参数 (原始正演模型)
        startup_params = _resistivity_map_to_flat_array(
            resistivity_map, param_count, standard_layers, 
            horizontal_blocks, bottom_diffusion, num_layers
        )
        label_2d = np.zeros((20, 64), dtype=np.float32)
        label_2d.flat[:len(startup_params[:target_pixels])] = startup_params[:target_pixels]
        
        final_sample_dir = Path(output_dir) / f"sample_{sample_idx:04d}"
        final_inversion_dir = final_sample_dir / "inversion"
        
        if final_sample_dir.exists():
            shutil_local.rmtree(final_sample_dir)
        shutil_local.copytree(sample_dir, final_sample_dir)
        
        np.save(final_sample_dir / "input.npy", input_2d)
        np.save(final_sample_dir / "target.npy", label_2d)
        
        return input_2d, label_2d, rms if rms is not None else -1.0
        
    except Exception as e:
        print(f"  样本 {sample_idx} 错误: {e}")
        return None
    finally:
        if temp_output_dir.exists():
            shutil_local.rmtree(temp_output_dir)


def _build_irregular_parent_mask(H, W):
    """构造不规则母体 V_big，返回 (H, W) bool mask、中心、尺寸与方向标记。

    70% 概率生成横向扁平大异常体（板状/透镜状），对应 MT 横向分辨率更高的特点。
    母体需足够大，使 K-Means 三等分后每个子块仍具有地球物理意义上的可探测尺寸。

    地球物理尺寸约束（H=20, W=64，约等于 4km×64km 剖面）：
      横向：rx ≥ 14，子块宽 ≥ 9 格（≥ 9 km）
      纵向：ry ≥ 4，子块高 ≥ 4 格（≥ 2 km）
    """
    surface_buffer = 1
    bottom_buffer = 1
    side_buffer = max(2, W // 16)
    expand_factor = 1.20
    safe_rx_max = int((W - 2 * side_buffer) / (2 * expand_factor)) - 1  # ≈22 for W=64

    horizontal_bias = random.random() < 0.80

    if horizontal_bias:
        # 横向：长而厚（ry≥5 避免过薄），rx 进一步加大保证横长比
        base_rx_min = max(16, W // 4)           # ≥16 for W=64，更长
        base_rx_max = safe_rx_max               # ≈22
        base_ry_min = 5                         # 纵向至少5格，避免过薄
        base_ry_max = min(7, (H - surface_buffer - bottom_buffer) // 2)  # 最多7
    else:
        base_rx_min = max(8, W // 8)
        base_rx_max = max(base_rx_min + 2, int(W * 0.30))
        base_ry_min = max(5, (H - surface_buffer - bottom_buffer) // 4)
        base_ry_max = max(base_ry_min + 1, int((H - surface_buffer - bottom_buffer) * 0.45))

    base_rx = random.randint(base_rx_min, min(base_rx_max, safe_rx_max))
    base_ry = random.randint(base_ry_min, base_ry_max)

    expand_rx = int(base_rx * expand_factor) + 1
    expand_ry = int(base_ry * expand_factor) + 1

    cx_min = side_buffer + expand_rx
    cx_max = W - 1 - side_buffer - expand_rx
    cy_min = surface_buffer + expand_ry
    cy_max = H - 1 - bottom_buffer - expand_ry
    if cx_min >= cx_max or cy_min >= cy_max:
        base_rx = max(12, (W - 2 * side_buffer) // 4)
        base_ry = 4
        expand_rx = int(base_rx * expand_factor) + 1
        expand_ry = int(base_ry * expand_factor) + 1
        cx_min = side_buffer + expand_rx
        cx_max = max(cx_min + 1, W - 1 - side_buffer - expand_rx)
        cy_min = surface_buffer + expand_ry
        cy_max = max(cy_min + 1, H - 1 - bottom_buffer - expand_ry)

    cx = random.randint(cx_min, cx_max)
    cy = random.randint(cy_min, cy_max)

    # 横向异常体使用更小的谐波振幅，避免垂直方向过度扰动破坏扁平形态
    n_harmonics = random.randint(3, 6)
    amp_lo = 0.08 if horizontal_bias else 0.12
    amp_hi = 0.22 if horizontal_bias else 0.35
    amp_limit = 0.35 if horizontal_bias else 0.55
    harmonics = []
    for _ in range(n_harmonics):
        amp = random.uniform(amp_lo, amp_hi)
        freq = random.randint(2, 7)
        phase = random.uniform(0, 2 * np.pi)
        harmonics.append((amp, freq, phase))
    total_amp = sum(h[0] for h in harmonics)
    if total_amp > amp_limit:
        scale = amp_limit / total_amp
        harmonics = [(a * scale, f, p) for (a, f, p) in harmonics]

    # 栅格化 mask
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    dy = (yy - cy) / float(base_ry)
    dx = (xx - cx) / float(base_rx)
    theta = np.arctan2(dy, dx)
    r_bound = np.ones_like(theta)
    for amp, freq, phase in harmonics:
        r_bound += amp * np.sin(freq * theta + phase)
    r_bound = np.maximum(r_bound, 0.35)
    r_actual_sq = dx * dx + dy * dy
    mask = r_actual_sq <= (r_bound * r_bound)
    return mask, cy, cx, base_rx, base_ry, horizontal_bias


def _generate_random_resistivity_map(num_layers, standard_layers, horizontal_blocks) -> np.ndarray:
    """生成随机电阻率分布图（重试包装，确保连通簇数恰好为 3）。"""
    from scipy.ndimage import label as _sclabel
    last = None
    for _ in range(8):
        rmap = _generate_random_resistivity_map_once(
            num_layers, standard_layers, horizontal_blocks
        )
        last = rmap
        mask = np.abs(rmap - 2.0) > 0.01
        _, nblobs = _sclabel(mask)
        if nblobs == 3:
            return rmap
    return last if last is not None else np.full(
        (num_layers, horizontal_blocks), 2.0
    )


def _generate_random_resistivity_map_once(num_layers, standard_layers, horizontal_blocks) -> np.ndarray:
    """生成随机电阻率分布图。

    核心设计：
      1. 母体：横向偏置 80%，rx≥16, ry∈[5,7]，长大于宽且不过薄
      2. 三种子非共线播撒：母体内 0°/120°/240°(±随机抖动)三个角度上各放一颗，
         保证 Voronoi 切割面在不同方向上相交，三条边界两两不平行
      3. 强谐波坐标扭曲：子像素分配时把每个格点的位置加上 sin/cos 复合噪声
         (幅度 ~1 格)，Voronoi 边界自然崎岖，不再是直线
      4. 放射平移：每子体沿"母体形心→自身形心"方向整数平移 3~5 格
         + ±1 格垂向抖动；先大簇后小簇着色 + 占位掩码 → 严格无重叠不缩放
    """
    background_rho = 2.0
    resistivity_map = np.full((num_layers, horizontal_blocks), background_rho, dtype=np.float32)
    H = standard_layers
    W = horizontal_blocks

    if H < 10 or W < 20:
        return resistivity_map

    K = 3

    mask, cy, cx, base_rx, base_ry, horizontal_bias = _build_irregular_parent_mask(H, W)
    if mask.sum() < K * 45:
        return resistivity_map

    cell_coords = np.argwhere(mask)  # (N, 2): row, col

    base_angle = random.uniform(0.0, 2 * np.pi)
    angle_jitter_max = 0.45                          # ±26°
    seed_r_frac_lo, seed_r_frac_hi = 0.32, 0.68      # 距中心 32~68% 半轴
    seeds = []
    for k in range(K):
        ang = base_angle + k * (2 * np.pi / 3) + random.uniform(-angle_jitter_max, angle_jitter_max)
        r_frac = random.uniform(seed_r_frac_lo, seed_r_frac_hi)
        sr = float(cy) + r_frac * float(base_ry) * np.sin(ang)
        sc = float(cx) + r_frac * float(base_rx) * np.cos(ang)
        seeds.append([sr, sc])
    seeds = np.array(seeds, dtype=np.float64)         # (K, 2): row, col

    # 3. 谐波坐标扭曲（让 Voronoi 边界从直线变成蜿蜒曲线）
    pts_r = cell_coords[:, 0].astype(np.float64)
    pts_c = cell_coords[:, 1].astype(np.float64)

    distort_amp = 1.0                                 # ~1 格
    f_r1 = random.uniform(0.30, 0.70)
    f_r2 = random.uniform(0.80, 1.40)
    f_c1 = random.uniform(0.30, 0.70)
    f_c2 = random.uniform(0.80, 1.40)
    p_r1 = random.uniform(0, 2 * np.pi)
    p_r2 = random.uniform(0, 2 * np.pi)
    p_c1 = random.uniform(0, 2 * np.pi)
    p_c2 = random.uniform(0, 2 * np.pi)
    nr = distort_amp * (np.sin(pts_c * f_c1 + p_r1) + 0.45 * np.cos(pts_c * f_c2 + p_r2))
    nc = distort_amp * (np.sin(pts_r * f_r1 + p_c1) + 0.45 * np.cos(pts_r * f_r2 + p_c2))
    distorted = np.column_stack([pts_r + nr, pts_c + nc])

    # 4. 在扭曲坐标系中对每个格点找最近种子
    dists = np.sqrt(((distorted[:, np.newaxis, :] - seeds[np.newaxis, :, :]) ** 2).sum(axis=2))
    labels_pts = np.argmin(dists, axis=1).astype(np.int32)

    # 检查每簇至少有最少像素，否则放弃
    sizes = [int((labels_pts == i).sum()) for i in range(K)]
    if min(sizes) < 12:
        return resistivity_map

    parent_centroid = cell_coords.mean(axis=0)        # (row_c, col_c)
    offsets = []
    for i in range(K):
        cluster_pts = cell_coords[labels_pts == i]
        if len(cluster_pts) == 0:
            offsets.append((0, 0))
            continue
        cluster_centroid = cluster_pts.mean(axis=0)
        direction = cluster_centroid - parent_centroid
        n = float(np.linalg.norm(direction))
        if n < 1e-3:
            ang = random.uniform(0, 2 * np.pi)
            direction = np.array([np.sin(ang), np.cos(ang)])
        else:
            direction = direction / n
        move_dist = random.uniform(3.0, 5.0)
        dr = direction[0] * move_dist + random.uniform(-1.0, 1.0)
        dc = direction[1] * move_dist + random.uniform(-1.0, 1.0)
        offsets.append((dr, dc))

    src_label_map = np.full((H, W), -1, dtype=np.int32)
    src_label_map[cell_coords[:, 0], cell_coords[:, 1]] = labels_pts

    final_label = np.full((H, W), -1, dtype=np.int32)
    assigned = np.zeros((H, W), dtype=bool)
    oy_g, ox_g = np.mgrid[0:H, 0:W]

    paint_order = sorted(range(K), key=lambda i: -sizes[i])  # 大→小
    for i in paint_order:
        dr, dc = offsets[i]
        src_r = oy_g - dr
        src_c = ox_g - dc
        fr = np.floor(src_r).astype(int)
        fc = np.floor(src_c).astype(int)
        claimed = np.zeros((H, W), dtype=bool)
        for ddr in (0, 1):
            for ddc in (0, 1):
                sr = fr + ddr
                sc = fc + ddc
                in_bounds = (sr >= 0) & (sr < H) & (sc >= 0) & (sc < W)
                sr_c = np.clip(sr, 0, H - 1)
                sc_c = np.clip(sc, 0, W - 1)
                claimed |= in_bounds & (src_label_map[sr_c, sc_c] == i)
        to_set = claimed & (~assigned)
        final_label[to_set] = i
        assigned |= to_set

    cluster_rhos = []
    if random.random() < 0.80:
        if random.random() < 0.50:
            base = random.uniform(-1.0, 1.2)
            cluster_rhos = [float(np.clip(base + random.uniform(-0.4, 0.4), -1.0, 1.8)) for _ in range(K)]
        else:
            base = random.uniform(2.5, 4.0)
            cluster_rhos = [float(np.clip(base + random.uniform(-0.4, 0.4), 2.2, 4.0)) for _ in range(K)]
    else:
        for _ in range(K):
            cluster_rhos.append(random.choice([random.uniform(-1.0, 1.5), random.uniform(2.5, 4.0)]))
    cluster_rhos = [
        float(np.clip(v + (0.20 if v > 2.0 else -0.20), -1.0, 4.0))
        if abs(v - background_rho) < 0.10 else float(v)
        for v in cluster_rhos
    ]

    out = np.full((H, W), background_rho, dtype=np.float32)
    for i in range(K):
        out[final_label == i] = cluster_rhos[i]

    resistivity_map[:H, :W] = out
    return resistivity_map


def _resistivity_map_to_flat_array(resistivity_map, param_count, standard_layers, horizontal_blocks, bottom_diffusion, num_layers) -> np.ndarray:
    """将2D电阻率图转换为1D数组"""
    flat_params = []
    
    for layer_idx in range(standard_layers):
        for block_idx in range(horizontal_blocks):
            flat_params.append(resistivity_map[layer_idx, block_idx])
    
    bottom_configs = [
        ([5] + [4] * 31 + [5], 33),
        ([5] + [4] * 31 + [5], 33),
        ([5, 4] + [8] * 15 + [5], 18),
        ([5, 4] + [8] * 15 + [5], 18),
        ([5, 12] + [16] * 7 + [5], 10),
        ([5, 12] + [16] * 7 + [5], 10),
        ([5, 28] + [32] * 3 + [5], 6),
        ([5, 60, 64, 5], 4),
        ([5, 124, 5], 3),
        ([5, 124, 5], 3),
        ([5, 124, 5], 3),
    ]
    
    layer_idx = standard_layers
    for config_idx in range(bottom_diffusion):
        if config_idx >= len(bottom_configs):
            break
        block_sizes = bottom_configs[config_idx][0]
        for size_idx, block_size in enumerate(block_sizes):
            if layer_idx < num_layers:
                rho_val = resistivity_map[layer_idx, size_idx]
                flat_params.append(rho_val)
        layer_idx += 1
    
    return np.array(flat_params[:param_count], dtype=np.float32)


def _parse_fwd_file(fwd_file: Path) -> Optional[Dict[str, np.ndarray]]:
    """解析fwd文件"""
    if not fwd_file.exists():
        return None
    
    with open(fwd_file, 'r') as f:
        lines = f.readlines()
    
    te_rho, tm_rho, te_phase, tm_phase = [], [], [], []
    
    for line in lines:
        parts = line.split()
        if len(parts) >= 5:
            try:
                dtype = int(parts[2])
                datum = float(parts[3])
                if dtype == 1:
                    te_rho.append(datum)
                elif dtype == 2:
                    te_phase.append(datum)
                elif dtype == 5:
                    tm_rho.append(datum)
                elif dtype == 6:
                    tm_phase.append(datum)
            except (ValueError, IndexError):
                continue
    
    return {
        'TE_rho': np.array(te_rho),
        'TM_rho': np.array(tm_rho),
        'TE_phase': np.array(te_phase),
        'TM_phase': np.array(tm_phase)
    }


def _parse_iter_file(iter_file: Path) -> Tuple[Optional[np.ndarray], Optional[float]]:
    """解析iter文件"""
    if not iter_file.exists():
        return None, None
    
    with open(iter_file, 'r') as f:
        lines = f.readlines()
    
    param_count = 0
    rms = None
    
    for line in lines:
        line_stripped = line.strip()
        if 'Param Count:' in line_stripped:
            try:
                param_ount = int(line_stripped.split(':')[1].strip())
            except (ValueError, IndexError):
                pass
        elif 'Misfit Value:' in line_stripped:
            try:
                rms = float(line_stripped.split(':')[1].strip())
            except (ValueError, IndexError):
                pass
    
    reading = False
    params = []
    for line in lines:
        if 'Param Count:' in line:
            reading = True
            continue
        if reading:
            values = [float(x) for x in line.split()]
            params.extend(values)
            if len(params) >= param_count:
                break
    
    params_arr = np.array(params[:param_count]) if params else None
    return params_arr, rms


def main():
    """主函数"""
    print("=" * 60)
    print("自动生成MT训练数据集")
    print("=" * 60)
    
    occam_path = "Occam2d.exe"
    if not os.path.exists(occam_path):
        print(f"错误: Occam2d.exe 不存在!")
        return
    
    generator = AutoDatasetGenerator(
        occam2d_path=occam_path,
        template_dir="test1",
        output_dir="./auto_training_data",
        n_samples=1000,
        overwrite=True
    )


    inputs, targets, rms = generator.generate_dataset_parallel(max_workers=4, progress_interval=5)
    
    if len(inputs) > 0:
        print("\n创建DataLoader测试...")
        
        class SimpleDataset(Dataset):
            def __init__(self, inputs, targets, rms):
                self.inputs = torch.from_numpy(inputs)
                self.targets = torch.from_numpy(targets)
                self.rms = torch.from_numpy(rms)
            
            def __len__(self):
                return len(self.inputs)
            
            def __getitem__(self, idx):
                return self.inputs[idx], self.targets[idx], self.rms[idx]
        
        dataset = SimpleDataset(inputs, targets, rms)
        loader = DataLoader(dataset, batch_size=4, shuffle=True)
        
        batch = next(iter(loader))
        print(f"  批次输入形状: {batch[0].shape}")
        print(f"  批次目标形状: {batch[1].shape}")
        print(f"  批次RMS形状: {batch[2].shape}")


if __name__ == "__main__":
    main()
