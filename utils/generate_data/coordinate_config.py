"""
Occam2DMT 统一坐标配置模块

本模块提供项目中所有坐标系统的统一配置，确保不同文件之间使用一致的坐标定义。

坐标系统约定：
- 内部计算使用 米 (m) 作为单位
- 绘图显示使用 千米 (km) 作为单位
- 网格坐标使用 块(block) 索引

作者: Occam2DMT Team
版本: 1.0.0
"""

import numpy as np
from typing import List, Tuple

# Canonical network/Occam depth convention. The leading 20 inversion layers
# map one-to-one to network rows, each exactly 2 km thick (0--40 km).
MODEL_LAYER_THICKNESS_M = 2000
NETWORK_DEPTH_ROWS = 20
NETWORK_DEPTH_M = MODEL_LAYER_THICKNESS_M * NETWORK_DEPTH_ROWS

# ==================== 站点配置 ====================
NUM_SITES = 11  # 站点数量
OFFSET_START_M = -50000  # 起始偏移量 (米)
OFFSET_END_M = 50000  # 结束偏移量 (米)
OFFSET_STEP_M = 10000  # 站点间距 (米)


def generate_offsets(num_sites: int = NUM_SITES, 
                      start_offset: float = OFFSET_START_M, 
                      end_offset: float = OFFSET_END_M) -> List[float]:
    """
    生成等间距的偏移量列表
    
    参数:
        num_sites: 站点数量
        start_offset: 起始偏移量 (米)
        end_offset: 结束偏移量 (米)
    
    返回:
        偏移量列表 (米)
    """
    if num_sites == 1:
        return [start_offset]
    step = (end_offset - start_offset) / (num_sites - 1)
    return [start_offset + i * step for i in range(num_sites)]


def generate_site_names(offsets: List[float]) -> List[str]:
    """
    根据偏移量生成站点名称
    
    参数:
        offsets: 偏移量列表 (米)
    
    返回:
        站点名称列表 (如 S-50, S-40, ..., S50)
    """
    sites = []
    for offset in offsets:
        site_name = f"S{offset / 1000:.0f}"
        sites.append(site_name)
    return sites


# ==================== 频率配置 ====================
NUM_FREQS = 16  # 频率数量
FREQ_START = 1.0  # 起始频率 (Hz)
FREQ_END = 0.001  # 结束频率 (Hz)


def generate_frequencies(num_freqs: int = NUM_FREQS,
                         start_freq: float = FREQ_START,
                         end_freq: float = FREQ_END) -> List[float]:
    """
    生成对数分布的频率列表
    
    参数:
        num_freqs: 频率数量
        start_freq: 起始频率 (Hz)
        end_freq: 结束频率 (Hz)
    
    返回:
        频率列表 (Hz)
    """
    if num_freqs == 1:
        return [start_freq]
    log_start = np.log10(start_freq)
    log_end = np.log10(end_freq)
    log_step = (log_end - log_start) / (num_freqs - 1)
    return [10 ** (log_start + i * log_step) for i in range(num_freqs)]


# ==================== Startup文件参数配置 ====================
ITERATIONS_TO_RUN = 50  # 迭代次数
TARGET_MISFIT = 1.0  # 目标拟合差
DEBUG_LEVEL = 1  # 调试级别


# ==================== 网格配置 ====================
NUM_LAYERS = 31  # 总层数
BOTTOM_DIFFUSION = 11  # 底部扩散层数
STANDARD_LAYERS = NUM_LAYERS - BOTTOM_DIFFUSION  # 标准层数 (核心区)
HORIZONTAL_BLOCKS = 64  # 横向块数

# Mesh文件参数 (Occam2D网格)
HORIZONTAL_NODES = 135  # 横向网格数
VERTICAL_NODES = 52  # 深度网格数

# 核心区网格间距 (米)
# 注意：Occam2D 中核心区间距为 2 * core_spacing_input
# 这里直接定义最终使用的间距值
CORE_SPACING_M = 1000  # 核心区网格间距 (米)

LEFT_DIFFUSION = 5  # 左侧扩散块数
RIGHT_DIFFUSION = 5  # 右侧扩散块数

CORE_BLOCKS = HORIZONTAL_BLOCKS - 2  # 核心区横向块数 (减去左右边界)
CORE_WIDTH_M = CORE_BLOCKS * CORE_SPACING_M  # 核心区宽度 (米)
CORE_HEIGHT_M = STANDARD_LAYERS * MODEL_LAYER_THICKNESS_M  # 核心区高度 (米)


# ==================== 坐标转换函数 ====================
def m_to_km(value_m: float) -> float:
    """米转换为千米"""
    return value_m / 1000.0


def km_to_m(value_km: float) -> float:
    """千米转换为米"""
    return value_km * 1000.0


def offsets_m_to_km(offsets_m: List[float]) -> List[float]:
    """将偏移量列表从米转换为千米"""
    return [m_to_km(offset) for offset in offsets_m]


def offsets_km_to_m(offsets_km: List[float]) -> List[float]:
    """将偏移量列表从千米转换为米"""
    return [km_to_m(offset) for offset in offsets_km]


def block_to_m(block_idx: int, spacing_m: float = CORE_SPACING_M) -> float:
    """网格块索引转换为米坐标 (从中心开始)"""
    return (block_idx - CORE_BLOCKS / 2) * spacing_m


def m_to_block(x_m: float, spacing_m: float = CORE_SPACING_M) -> int:
    """米坐标转换为网格块索引"""
    return int(round(x_m / spacing_m + CORE_BLOCKS / 2))


def layer_to_depth(layer_idx: int, spacing_m: float = MODEL_LAYER_THICKNESS_M) -> float:
    """层索引转换为深度 (米，从地面开始)"""
    return layer_idx * spacing_m


def depth_to_layer(depth_m: float, spacing_m: float = MODEL_LAYER_THICKNESS_M) -> int:
    """深度转换为层索引"""
    return int(round(depth_m / spacing_m))


# ==================== 便捷函数 ====================
def get_default_sites_and_offsets() -> Tuple[List[str], List[float]]:
    """
    获取默认的站点名称和偏移量
    
    返回:
        (站点名称列表, 偏移量列表(米))
    """
    offsets = generate_offsets()
    sites = generate_site_names(offsets)
    return sites, offsets


def get_default_frequencies() -> List[float]:
    """获取默认的频率列表"""
    return generate_frequencies()


# ==================== 绘图配置 ====================
# 绘图时默认使用的单位
PLOT_UNIT = 'km'  # 绘图显示单位
PLOT_UNIT_LABEL = 'km'  # 绘图标签单位
PLOT_OFFSET_LABEL = '偏移量 (km)'
PLOT_DEPTH_LABEL = '深度 (km)'
PLOT_DISTANCE_LABEL = '距离 (km)'


# ==================== 导出统一接口 ====================
__all__ = [
    'ITERATIONS_TO_RUN', 'TARGET_MISFIT', 'DEBUG_LEVEL',
    'NUM_SITES', 'OFFSET_START_M', 'OFFSET_END_M', 'OFFSET_STEP_M',
    'generate_offsets', 'generate_site_names',
    'NUM_FREQS', 'FREQ_START', 'FREQ_END', 'generate_frequencies',
    'NUM_LAYERS', 'BOTTOM_DIFFUSION', 'STANDARD_LAYERS', 'HORIZONTAL_BLOCKS',
    'HORIZONTAL_NODES', 'VERTICAL_NODES',
    'CORE_SPACING_M', 'MODEL_LAYER_THICKNESS_M', 'NETWORK_DEPTH_ROWS', 'NETWORK_DEPTH_M',
    'LEFT_DIFFUSION', 'RIGHT_DIFFUSION',
    'CORE_BLOCKS', 'CORE_WIDTH_M', 'CORE_HEIGHT_M',
    # 坐标转换
    'm_to_km', 'km_to_m', 'offsets_m_to_km', 'offsets_km_to_m',
    'block_to_m', 'm_to_block', 'layer_to_depth', 'depth_to_layer',
    'get_default_sites_and_offsets', 'get_default_frequencies',
    'PLOT_UNIT', 'PLOT_UNIT_LABEL', 'PLOT_OFFSET_LABEL', 
    'PLOT_DEPTH_LABEL', 'PLOT_DISTANCE_LABEL',
]
