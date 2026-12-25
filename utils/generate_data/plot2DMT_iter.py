#!/usr/bin/env python3
"""
plot2DMT_iter.py - 改进版本，处理参数数量不匹配的情况
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import os
import re
from pathlib import Path

# 导入统一坐标配置模块
import coordinate_config as coord

import matplotlib
from scipy.interpolate import griddata

try:
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号
    print("中文字体设置成功")
except:
    print("警告: 中文字体设置失败，可能需要安装中文字体包")


def readITER(iter_file):
    """读取Occam2DMT迭代文件"""
    stIter = {
        'nMisfit': 1000.0,
        'nRoughness': 0.0
    }

    with open(iter_file, 'r') as fid:
        lines = fid.readlines()

    nParams = []
    reading_params = False
    param_count = 0

    for line in lines:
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
            sValue = parts[1].split('!')[0].split('%')[0].strip() if '!' in parts[1] or '%' in parts[1] else parts[
                1].strip()

            if sCode in ['no. parms', 'param count']:
                stIter['nParams'] = int(sValue)
                param_count = stIter['nParams']
                reading_params = True
            elif sCode == 'format':
                stIter['sFormat'] = sValue
            elif sCode == 'description':
                stIter['sDesc'] = sValue
            elif sCode == 'model file':
                stIter['sModelFile'] = sValue
            elif sCode == 'data file':
                stIter['sDataFile'] = sValue
            elif sCode == 'date/time':
                stIter['sDateTime'] = sValue
            elif sCode in ['max iter', 'iterations to run']:
                stIter['nIterToRun'] = float(sValue)
            elif sCode in ['req tol', 'target misfit']:
                stIter['nTargetMisfit'] = float(sValue)
            elif sCode in ['iruf', 'roughness type']:
                stIter['nRoughnessType'] = float(sValue)
            elif sCode == 'iteration':
                stIter['nIteration'] = float(sValue)
            elif sCode in ['pmu', 'lagrange value']:
                stIter['nLagrange'] = float(sValue)
            elif sCode in ['rlast', 'roughness value']:
                stIter['nRoughness'] = float(sValue)
            elif sCode in ['tlast', 'misfit value']:
                stIter['nMisfit'] = float(sValue)

    if len(nParams) != param_count:
        print(f"警告: 期望 {param_count} 个参数，实际读取 {len(nParams)} 个")

    return stIter, np.array(nParams)


def readMODEL(mod_file):
    """读取Occam2DMT模型文件"""
    result = {}

    with open(mod_file, 'r') as fid:
        lines = fid.readlines()

    for i, line in enumerate(lines):
        if 'MESH FILE:' in line:
            result['mshfile'] = line.split(':', 1)[1].strip()
        elif 'BINDING OFFSET:' in line:
            result['bndofs'] = float(line.split(':', 1)[1].strip())
        elif 'NUM LAYERS:' in line:
            result['nlayer'] = int(line.split(':', 1)[1].strip())
            break

    result['irz'] = []
    result['nrcol'] = []
    result['columns'] = []

    line_idx = i + 1
    for layer in range(result['nlayer']):
        parts = lines[line_idx].split()
        result['irz'].append(int(parts[0]))
        result['nrcol'].append(int(parts[1]))
        line_idx += 1

        col_line = lines[line_idx]
        columns = [int(x) for x in col_line.split()]
        result['columns'].append(columns)
        line_idx += 1

    return result


def readMESH(msh_file):
    """
    读取Occam2DMT网格文件

    参数:
        msh_file: 网格文件路径

    返回:
        包含网格信息的字典
    """
    result = {}

    with open(msh_file, 'r') as fid:
        lines = [line.strip() for line in fid.readlines()]

    print(f"正在解析网格文件: {msh_file}")
    print(f"文件总行数: {len(lines)}")

    print("文件前10行内容:")
    for i, line in enumerate(lines[:10]):
        print(f"行 {i}: '{line}'")

    line_idx = 0

    if line_idx < len(lines):
        result['mshdesc'] = lines[line_idx]
        line_idx += 1
        print(f"网格描述: {result['mshdesc']}")

    int_params = []
    while line_idx < len(lines) and len(int_params) < 6:
        line = lines[line_idx]
        parts = line.split()
        valid_ints = []
        for part in parts:
            try:
                valid_ints.append(int(part))
            except ValueError:
                try:
                    valid_ints.append(int(float(part)))
                except ValueError:
                    break

        if len(valid_ints) > 0:
            int_params.extend(valid_ints)
            print(f"在第 {line_idx} 行找到整数参数: {valid_ints}")

        line_idx += 1

    if len(int_params) < 6:
        print(f"警告: 只找到 {len(int_params)} 个整数参数，期望至少6个")
        while len(int_params) < 6:
            int_params.append(0)

    result['idx'] = int_params[0]
    result['nodey'] = int_params[1]
    result['nodez'] = int_params[2]
    result['nres'] = int_params[3]
    result['nfre'] = int_params[4]
    result['nexec'] = int_params[5]

    print(f"关键参数: idx={result['idx']}, nodey={result['nodey']}, nodez={result['nodez']}, "
          f"nres={result['nres']}, nfre={result['nfre']}, nexec={result['nexec']}")

    if result['nres'] > 0:
        result['fixres'] = []
        while line_idx < len(lines) and len(result['fixres']) < result['nres']:
            line = lines[line_idx]
            parts = line.split()
            for part in parts:
                try:
                    result['fixres'].append(float(part))
                    if len(result['fixres']) >= result['nres']:
                        break
                except ValueError:
                    continue
            line_idx += 1
        print(f"固定电阻率: {result['fixres']}")
    else:
        result['fixres'] = []

    if result['nfre'] > 0:
        result['freqs'] = []
        while line_idx < len(lines) and len(result['freqs']) < result['nfre']:
            line = lines[line_idx]
            parts = line.split()
            for part in parts:
                try:
                    result['freqs'].append(float(part))
                    if len(result['freqs']) >= result['nfre']:
                        break
                except ValueError:
                    continue
            line_idx += 1
        print(f"频率: {result['freqs']}")
    else:
        result['freqs'] = []

    result['meshy'] = []
    while line_idx < len(lines) and len(result['meshy']) < result['nodey'] - 1:
        line = lines[line_idx]
        parts = line.split()
        for part in parts:
            try:
                result['meshy'].append(float(part))
                if len(result['meshy']) >= result['nodey'] - 1:
                    break
            except ValueError:
                continue
        line_idx += 1
    print(f"水平网格尺寸: 找到 {len(result['meshy'])} 个值，期望 {result['nodey'] - 1} 个")

    result['meshz'] = []
    while line_idx < len(lines) and len(result['meshz']) < result['nodez'] - 1:
        line = lines[line_idx]
        parts = line.split()
        for part in parts:
            try:
                result['meshz'].append(float(part))
                if len(result['meshz']) >= result['nodez'] - 1:
                    break
            except ValueError:
                continue
        line_idx += 1
    print(f"垂直网格尺寸: 找到 {len(result['meshz'])} 个值，期望 {result['nodez'] - 1} 个")

    if line_idx < len(lines):
        try:
            result['nrc'] = int(lines[line_idx])
            line_idx += 1
            if result['nrc'] > 0:
                result['nrl'] = []
                while line_idx < len(lines) and len(result['nrl']) < result['nrc']:
                    line = lines[line_idx]
                    parts = line.split()
                    for part in parts:
                        try:
                            result['nrl'].append(int(part))
                            if len(result['nrl']) >= result['nrc']:
                                break
                        except ValueError:
                            continue
                    line_idx += 1
                print(f"站点信息: nrc={result['nrc']}, nrl={result['nrl']}")
        except ValueError:
            result['nrc'] = 0
            result['nrl'] = []

    result['mshres'] = []
    for i in range(line_idx, len(lines)):
        if lines[i]:
            clean_line = lines[i].replace(' ', '')
            result['mshres'].extend(list(clean_line))

    expected_count = 4 * (result['nodez'] - 1) * (result['nodey'] - 1)
    if len(result['mshres']) != expected_count:
        print(f"警告: 电阻率标签数量不匹配: 期望 {expected_count}, 实际 {len(result['mshres'])}")

    if result['mshres']:
        n_cols = result['nodey'] - 1
        n_rows = 4 * (result['nodez'] - 1)
        if len(result['mshres']) >= n_cols * n_rows:
            result['mshres'] = np.array(result['mshres'][:n_cols * n_rows]).reshape(n_cols, n_rows)
            print(f"电阻率标签形状: {result['mshres'].shape}")
        else:
            print(f"错误: 电阻率标签数量不足，无法重塑为 ({n_cols}, {n_rows})")
            result['mshres'] = None
    else:
        result['mshres'] = None

    print("网格文件解析完成")
    return result


def assembleREG(nlayer, nrcol, columns, irz, mshres, sumy, sumz):
    """构建正则化网格"""
    REGY = []
    REGZ = []
    freebrick = []

    z_start = 0
    brick_count = 0

    for layer in range(nlayer):
        layer_height = sumz[z_start + irz[layer]] - sumz[z_start]

        y_start = 0
        for col in range(nrcol[layer]):
            col_width = sumy[y_start + abs(columns[layer][col])] - sumy[y_start]

            y_coords = [sumy[y_start], sumy[y_start + abs(columns[layer][col])],
                        sumy[y_start + abs(columns[layer][col])], sumy[y_start]]
            z_coords = [sumz[z_start], sumz[z_start],
                        sumz[z_start + irz[layer]], sumz[z_start + irz[layer]]]

            REGY.append(y_coords)
            REGZ.append(z_coords)
            freebrick.append(brick_count)
            brick_count += 1

            y_start += abs(columns[layer][col])

        z_start += irz[layer]

    REGY = np.array(REGY).T
    REGZ = np.array(REGZ).T

    return REGY, REGZ, freebrick, [], []


def plot_mesh(ax, stMesh, sumy, sumz):
    """
    绘制有限元网格

    参数:
        ax: matplotlib轴对象
        stMesh: 网格数据
        sumy: 累积y坐标
        sumz: 累积z坐标

    返回:
        mesh_lines: 网格线对象列表
    """
    mesh_lines = []

    for i in range(len(sumz)):
        y_line = [sumy[0], sumy[-1]]
        z_line = [sumz[i], sumz[i]]
        line, = ax.plot(y_line, z_line, 'k-', linewidth=0.5, alpha=0.7)
        mesh_lines.append(line)

    for i in range(len(sumy)):
        y_line = [sumy[i], sumy[i]]
        z_line = [sumz[0], sumz[-1]]
        line, = ax.plot(y_line, z_line, 'k-', linewidth=0.5, alpha=0.7)
        mesh_lines.append(line)

    return mesh_lines


def readDATA(datfile):
    """
    读取Occam2DMT数据文件

    参数:
        datfile: 数据文件路径

    返回:
        包含数据信息的字典
    """
    result = {}

    with open(datfile, 'r') as fid:
        lines = [line.strip() for line in fid.readlines()]

    print(f"正在解析数据文件: {datfile}")

    line_idx = 0

    if line_idx < len(lines):
        result['datfrm'] = lines[line_idx].split(':', 1)[1].strip()
        line_idx += 1

    if line_idx < len(lines):
        result['datdes'] = lines[line_idx].split(':', 1)[1].strip()
        line_idx += 1

    if line_idx < len(lines) and 'SITES:' in lines[line_idx]:
        result['nsites'] = int(lines[line_idx].split(':', 1)[1].strip())
        line_idx += 1

    result['sites'] = []
    for i in range(result['nsites']):
        if line_idx < len(lines):
            result['sites'].append(lines[line_idx].strip())
            line_idx += 1

    while line_idx < len(lines) and 'OFFSETS' not in lines[line_idx].upper():
        line_idx += 1

    if line_idx < len(lines) and 'OFFSETS' in lines[line_idx].upper():
        line_idx += 1
        result['offsts'] = []
        while line_idx < len(lines) and len(result['offsts']) < result['nsites']:
            parts = lines[line_idx].split()
            for part in parts:
                try:
                    result['offsts'].append(float(part))
                    if len(result['offsts']) >= result['nsites']:
                        break
                except ValueError:
                    continue
            line_idx += 1

    print(f"找到 {result['nsites']} 个站点")
    print(f"站点名称: {result['sites']}")
    print(f"站点偏移: {result['offsts']}")

    return result


def plot2DMT_iter(iter_file=None, plot_log=True, caxis=[0, 4], x0=0, show_mesh=False, show_core=True):
    """绘制Occam2DMT迭代文件的电阻率图像
    默认使用固定颜色范围 [0, 4]，对应 log10(电阻率) 1-10000 Ω·m
    """
    if iter_file is not None and os.path.exists(iter_file):
        print(f"使用指定的迭代文件: {iter_file}")
    else:
        # 否则在当前目录查找
        iter_files = list(Path('.').glob('*.iter'))
        if not iter_files:
            raise FileNotFoundError("未找到.iter文件")
        iter_file = str(iter_files[0])
        print(f"使用当前目录的迭代文件: {iter_file}")

    # 读取迭代文件
    stIter, nParamValues = readITER(iter_file)
    iter_path = Path(iter_file).parent

    print(f"迭代 {stIter.get('nIteration', 'N/A')}, RMS: {stIter.get('nMisfit', 'N/A')}")
    print(f"参数总数: {len(nParamValues)}")

    model_file = iter_path / stIter['sModelFile']
    if not model_file.exists():
        model_file = Path(stIter['sModelFile'])
        if not model_file.exists():
            raise FileNotFoundError(f"找不到模型文件: {stIter['sModelFile']}")

    stModel = readMODEL(model_file)
    print(f"模型层数: {stModel['nlayer']}")

    mesh_file = iter_path / stModel['mshfile']
    if not mesh_file.exists():
        mesh_file = Path(stModel['mshfile'])
        if not mesh_file.exists():
            raise FileNotFoundError(f"找不到网格文件: {stModel['mshfile']}")

    stMesh = readMESH(mesh_file)
    print(f"网格尺寸: {stMesh['nodey']} x {stMesh['nodez']}")

    # 计算累积网格坐标
    sumy = np.cumsum([0] + stMesh['meshy'])
    sumz = np.cumsum([0] + stMesh['meshz'])

    temp = stModel['bndofs'] - sumy[stModel['columns'][0][0]]
    sumy = sumy + temp - x0
    sumy = sumy / 1000  # 转换为km
    sumz = sumz / 1000  # 转换为km

    REGY, REGZ, freebrick, seabrick, fixedbrick = assembleREG(
        stModel['nlayer'], stModel['nrcol'], stModel['columns'],
        stModel['irz'], stMesh.get('mshres'), sumy, sumz
    )

    print(f"自由块数量: {len(freebrick)}")
    print(f"参数数量: {len(nParamValues)}")

    print("\n========== 网格一致性检查 ==========")
    print(f"迭代文件: {iter_file}")
    print(f"网格文件: {mesh_file}")
    
    expected_params = stModel['nlayer'] * stModel['nrcol']
    print(f"模型层数: {stModel['nlayer']}")
    print(f"列数 (nrcol): {stModel['nrcol']}")
    print(f"期望参数数量 (层数 x 列数): {expected_params}")
    
    mesh_nodes_y = stMesh.get('nodey', 0)
    mesh_nodes_z = stMesh.get('nodez', 0)
    print(f"网格节点数 (Y x Z): {mesh_nodes_y} x {mesh_nodes_z}")
    
    actual_freeblocks = len(freebrick)
    print(f"实际自由块数量: {actual_freeblocks}")
    
    grid_match = True
    if actual_freeblocks != expected_params:
        print(f"WARNING: Free block count ({actual_freeblocks}) does not match expected params ({expected_params})!")
        grid_match = False
    
    if mesh_nodes_y * mesh_nodes_z != actual_freeblocks:
        print(f"WARNING: Grid nodes ({mesh_nodes_y} x {mesh_nodes_z} = {mesh_nodes_y * mesh_nodes_z}) does not match free block count ({actual_freeblocks})!")
        grid_match = False
    
    if grid_match:
        print("PASS: Grid consistency check passed")
    else:
        print("FAIL: Grid consistency check failed - iteration data may be distorted")
    print("========================================\n")

    if len(freebrick) != len(nParamValues):
        if len(freebrick) < len(nParamValues):
            print(f"警告: 自由块数量 ({len(freebrick)}) < 参数数量 ({len(nParamValues)})")
            print("这可能是因为包含静态偏移参数。将截断参数列表。")
            nParamValues = nParamValues[:len(freebrick)]
        else:
            print(f"警告: 自由块数量 ({len(freebrick)}) > 参数数量 ({len(nParamValues)})")
            print("这可能表示网格文件与迭代文件不匹配。")
            # 用NaN填充缺少的参数
            extended_params = np.full(len(freebrick), np.nan)
            extended_params[:len(nParamValues)] = nParamValues
            nParamValues = extended_params

    try:
        data_file = iter_path / stIter['sDataFile']
        if not data_file.exists():
            data_file = Path(stIter['sDataFile'])
            if not data_file.exists():
                print(f"警告: 找不到数据文件: {stIter['sDataFile']}")
                data_info = None
            else:
                data_info = readDATA(str(data_file))
        else:
            data_info = readDATA(str(data_file))
    except Exception as e:
        print(f"读取数据文件时出错: {e}")
        data_info = None

    fig, ax = plt.subplots(figsize=(12, 8))
    plt.subplots_adjust(bottom=0.1)

    if plot_log:
        resistivity_values = nParamValues
        cmap = 'jet_r'
        norm = None
    else:
        resistivity_values = 10.0 ** nParamValues
        cmap = 'jet_r'
        norm = colors.LogNorm()

    from matplotlib.collections import PolyCollection
    polygons = []
    values = []

    for i, brick_idx in enumerate(freebrick):
        if brick_idx < REGY.shape[1]:
            x = REGY[:, brick_idx]
            y = REGZ[:, brick_idx]
            polygon = np.column_stack([x, y])
            polygons.append(polygon)

            if i < len(resistivity_values):
                values.append(resistivity_values[i])
            else:
                values.append(np.nan)

    if polygons:
        collection = PolyCollection(polygons, array=np.array(values),
                                    cmap=cmap, norm=norm, edgecolor='none')
        ax.add_collection(collection)

        cbar = plt.colorbar(collection, ax=ax)
        if plot_log:
            cbar.set_label('Log10 Resistivity (Ω·m)')
        else:
            cbar.set_label('Resistivity (Ω·m)')

        if caxis is not None:
            collection.set_clim(caxis[0], caxis[1])

    ax.set_xlabel('Horizontal Position (km)')
    ax.set_ylabel('Depth (km)')
    title = f'Occam2DMT Model - Iteration {stIter.get("nIteration", "N/A")}'
    if 'nMisfit' in stIter:
        title += f'\nRMS Misfit = {stIter["nMisfit"]:.3g}'
    ax.set_title(title, y=+1.1, verticalalignment='top', clip_on=False)
    fig.canvas.manager.set_window_title(iter_file)

    if REGY.size > 0 and REGZ.size > 0:
        x_min, x_max = np.min(REGY), np.max(REGY)
        y_min, y_max = np.min(REGZ), np.max(REGZ)
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_max, y_min)


    # 保存原始坐标轴范围 - 确保在设置完图形范围后保存
    original_xlim = ax.get_xlim()
    original_ylim = ax.get_ylim()

    print(f"全区范围: x={original_xlim}, y={original_ylim}")

    core_gap = 1000

    def calculate_core_region():
        y_spacings = np.diff(sumy)
        y_unique_spacings = np.unique(y_spacings)

        y_spacing_counts = {}
        for spacing in y_spacings:
            y_spacing_counts[spacing] = y_spacing_counts.get(spacing, 0) + 1

        y_core_spacing = max(y_spacing_counts, key=y_spacing_counts.get)
        core_gap = y_core_spacing

        y_core_start = 0
        y_core_end = len(y_spacings)

        for i, spacing in enumerate(y_spacings):
            if abs(spacing - y_core_spacing) < 1e-6:  # 考虑浮点误差
                y_core_start = i
                break

        for i in range(len(y_spacings) - 1, -1, -1):
            if abs(y_spacings[i] - y_core_spacing) < 1e-6:  # 考虑浮点误差
                y_core_end = i + 1
                break

        z_spacings = np.diff(sumz)
        z_unique_spacings = np.unique(z_spacings)

        z_spacing_counts = {}
        for spacing in z_spacings:
            z_spacing_counts[spacing] = z_spacing_counts.get(spacing, 0) + 1

        z_core_spacing = max(z_spacing_counts, key=z_spacing_counts.get)

        z_core_start = 0
        z_core_end = len(z_spacings)

        for i, spacing in enumerate(z_spacings):
            if abs(spacing - z_core_spacing) < 1e-6:  # 考虑浮点误差
                z_core_start = i
                break

        for i in range(len(z_spacings) - 1, -1, -1):
            if abs(z_spacings[i] - z_core_spacing) < 1e-6:  # 考虑浮点误差
                z_core_end = i + 1
                break

        # 获取对应的坐标范围(通过等间隔判断)
        # core_xlim = (sumy[y_core_start], sumy[y_core_end])
        # core_ylim = (sumz[z_core_end], sumz[z_core_start])

        # 获取对应的坐标范围(通过固定去除左右下五格)
        core_xlim = (sumy[5], sumy[-6])
        core_ylim = (sumz[-5], sumz[0])

        print(f"横向核心区域: 索引 {y_core_start}-{y_core_end}, 间距 {y_core_spacing:.2f} km")
        print(f"深度核心区域: 索引 {z_core_start}-{z_core_end}, 间距 {z_core_spacing:.2f} km")

        return core_xlim, core_ylim

    core_xlim, core_ylim = calculate_core_region()
    # 如果默认显示核心区域，则设置坐标轴范围
    if show_core:
        ax.set_xlim(core_xlim)
        ax.set_ylim(core_ylim[0], core_ylim[1])
        core_region_visible = True
        print("默认显示核心区域")
    else:
        core_region_visible = False

    site_markers = []
    site_texts = []
    if data_info is not None:
        site_x = [(offset - x0) / 1000.0 for offset in data_info['offsts']]

        site_y = [0] * len(site_x)

        for i, (x, y) in enumerate(zip(site_x, site_y)):
            # 计算倒三角形的高度（以数据坐标为单位）
            triangle_height = 1  # 可以根据需要调整这个值

            triangle_x = [x - triangle_height / 2, x, x + triangle_height / 2, x - triangle_height / 2]
            triangle_y = [y - triangle_height, y, y - triangle_height, y - triangle_height]

            marker = ax.fill(triangle_x, triangle_y, color='black',
                             edgecolor='black', linewidth=1, zorder=10, clip_on=False)
            site_markers.append(marker)

            text = ax.text(x, y - 3 * triangle_height - 1, data_info['sites'][i],
                           fontsize=16, ha='center', va='top',
                           color='black', weight='bold', zorder=10, clip_on=False)
            site_texts.append(text)

        print(f"已显示 {len(site_x)} 个站点位置")

    mesh_lines = []
    mesh_visible = show_mesh
    if show_mesh:
        mesh_lines = plot_mesh(ax, stMesh, sumy, sumz)
        print("Mesh网格已显示")

    interpolated = False
    original_collection = collection  # 保存原始图像集合

    def interpolate_model():
        points = []
        values_list = []  # 重命名变量避免冲突

        for i, polygon in enumerate(polygons):
            center_x = np.mean(polygon[:, 0])
            center_y = np.mean(polygon[:, 1])
            points.append([center_x, center_y])

            if i < len(resistivity_values):
                values_list.append(resistivity_values[i])
            else:
                values_list.append(np.nan)  # 如果索引超出范围，使用NaN

        points = np.array(points)
        values_list = np.array(values_list)

        # 移除NaN值
        valid_indices = ~np.isnan(values_list)
        points = points[valid_indices]
        values_list = values_list[valid_indices]

        if len(points) == 0:
            print("没有有效的数据点进行插值")
            return None

        x_min, x_max = np.min(points[:, 0]), np.max(points[:, 0])
        y_min, y_max = np.min(points[:, 1]), np.max(points[:, 1])

        x_padding = (x_max - x_min) * 0.05
        y_padding = (y_max - y_min) * 0.05

        x_min -= x_padding
        x_max += x_padding
        y_min -= y_padding
        y_max += y_padding

        print(f"插值网格范围: x=[{x_min:.2f}, {x_max:.2f}], y=[{y_min:.2f}, {y_max:.2f}]")
        print(
            f"数据点范围: x=[{np.min(points[:, 0]):.2f}, {np.max(points[:, 0]):.2f}], y=[{np.min(points[:, 1]):.2f}, {np.max(points[:, 1]):.2f}]")

        grid_x, grid_y = np.mgrid[x_min:x_max:1000j, y_min:y_max:1000j]

        try:
            grid_z = griddata(points, values_list, (grid_x, grid_y), method='linear', fill_value=np.nan)
            print(f"插值结果范围: [{np.nanmin(grid_z):.2f}, {np.nanmax(grid_z):.2f}]")
            return grid_x, grid_y, grid_z
        except Exception as e:
            print(f"插值过程中出错: {e}")
            return None

    def plot_interpolated():
        result = interpolate_model()
        if result is None:
            return None

        grid_x, grid_y, grid_z = result

        if plot_log:
            im = ax.pcolormesh(grid_x, grid_y, grid_z,
                               cmap='jet_r', shading='auto', zorder=1)
        else:
            im = ax.pcolormesh(grid_x, grid_y, 10.0 ** grid_z,
                               cmap='jet_r', shading='auto', norm=colors.LogNorm(), zorder=1)

        if caxis is not None:
            im.set_clim(caxis[0], caxis[1])
        else:
            im.set_clim(collection.get_clim())

        return im

    interp_image = None

    from matplotlib.widgets import Button

    ax_mesh_button = plt.axes([0.80, 0.02, 0.08, 0.04])
    mesh_button = Button(ax_mesh_button, '显示网格' if not mesh_visible else '隐藏网格')

    def toggle_mesh(event):
        nonlocal mesh_lines, mesh_visible

        if mesh_visible:  # 如果网格当前可见，则隐藏
            if mesh_lines:
                for line in mesh_lines:
                    line.set_visible(False)
            mesh_visible = False
            mesh_button.label.set_text('显示网格')
        else:  # 如果网格当前不可见，则显示
            if not mesh_lines:  # 如果还没有创建网格线
                mesh_lines = plot_mesh(ax, stMesh, sumy, sumz)
            else:  # 如果已经创建了网格线，只是设置为可见
                for line in mesh_lines:
                    line.set_visible(True)
            mesh_visible = True
            mesh_button.label.set_text('隐藏网格')


        plt.draw()

    mesh_button.on_clicked(toggle_mesh)

    ax_core_button = plt.axes([0.90, 0.02, 0.08, 0.04])
    core_button = Button(ax_core_button, '核心区域' if not core_region_visible else '全部区域')

    def toggle_core_region(event):
        nonlocal core_region_visible

        if core_region_visible:  # 如果当前显示核心区域，则恢复全部区域
            ax.set_xlim(original_xlim)
            ax.set_ylim(original_ylim)
            core_region_visible = False
            core_button.label.set_text('核心区域')
        else:  # 如果当前显示全部区域，则切换到核心区域
            ax.set_xlim(core_xlim)
            ax.set_ylim(core_ylim)
            core_region_visible = True
            core_button.label.set_text('全部区域')

        plt.draw()

    core_button.on_clicked(toggle_core_region)

    ax_interp_button = plt.axes([0.70, 0.02, 0.08, 0.04])
    interp_button = Button(ax_interp_button, '插值显示' if not interpolated else '原始显示')

    def toggle_interpolation(event):
        nonlocal interpolated, interp_image, collection

        if interpolated:  # 如果当前是插值显示，则切换回原始显示
            if interp_image is not None:
                interp_image.remove()  # 移除插值图像
                interp_image = None

            collection.set_visible(True)
            interpolated = False
            interp_button.label.set_text('插值显示')
            print("切换到原始显示")
        else:  # 如果当前是原始显示，则切换到插值显示
            collection.set_visible(False)

            interp_image = plot_interpolated()
            if interp_image is not None:
                if caxis is not None:
                    interp_image.set_clim(caxis[0], caxis[1])

                # # 添加颜色条（如果还没有）
                # if not hasattr(ax, 'colorbar_added'):
                #     plt.colorbar(interp_image, ax=ax)
                #     ax.colorbar_added = True

            interpolated = True
            interp_button.label.set_text('原始显示')
            print("切换到插值显示")

        plt.draw()

    interp_button.on_clicked(toggle_interpolation)

    return fig, ax


def plot_iter(input_iter_file=None, cmin=0, cmax=4):
    """主函数
    
    Args:
        input_iter_file: 迭代文件路径
        cmin: 颜色轴最小值 (Log10电阻率)，默认为0
        cmax: 颜色轴最大值 (Log10电阻率)，默认为4
    """
    import argparse
    import tkinter as tk
    from tkinter import filedialog

    parser = argparse.ArgumentParser(description='绘制Occam2DMT迭代文件的电阻率图像')
    parser.add_argument('iter_file', nargs='?', help='迭代文件路径 (.iter)')
    parser.add_argument('--linear', action='store_true', help='使用线性颜色尺度')
    parser.add_argument('--cmin', type=float, help='颜色轴最小值')
    parser.add_argument('--cmax', type=float, help='颜色轴最大值')
    parser.add_argument('--x0', type=float, default=0, help='x轴偏移量')
    parser.add_argument('--mesh', action='store_true', help='初始显示mesh网格')
    parser.add_argument('--core', action='store_true', help='初始显示核心区域')  # 添加这个参数

    # Library calls must not consume the parent application's CLI arguments.
    args = parser.parse_args([] if input_iter_file is not None else None)

    args.iter_file = input_iter_file
    
    # 注意：cmin默认为0，cmax默认为4，用于保持与生成训练数据时的一致性
    if cmin is not None or cmax is not None:
        if cmin is not None:
            args.cmin = cmin
        if cmax is not None:
            args.cmax = cmax
    
    if args.cmin is None:
        args.cmin = 0
    if args.cmax is None:
        args.cmax = 4

    iter_file = args.iter_file

    if iter_file is None:
        print("未指定迭代文件，打开文件选择对话框...")
        root = tk.Tk()
        root.withdraw()  # 隐藏主窗口

        file_types = [
            ("Iteration files", "*.iter"),
            ("All files", "*.*")
        ]

        iter_file = filedialog.askopenfilename(
            title="选择OCCAM迭代文件",
            filetypes=file_types
        )

        root.destroy()

        if not iter_file:
            print("用户取消了文件选择")
            return 1

    caxis = None
    if args.cmin is not None and args.cmax is not None:
        caxis = [args.cmin, args.cmax]

    try:
        fig, ax = plot2DMT_iter(
            iter_file=iter_file,  # 使用选择的文件路径
            plot_log=not args.linear,
            caxis=caxis,
            x0=args.x0,
            show_mesh=args.mesh  # 添加mesh显示选项
        )
        if __name__ == '__main__':
            plt.show()
        else:
            plt.show(block=False)
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return fig, ax


if __name__ == '__main__':
    import sys

    sys.exit(plot_iter()) # 不给实参时打开UI界面用户自己选
    # sys.exit(plot_iter("inversion/both07.iter"))
