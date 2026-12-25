import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.widgets as widgets
import numpy as np
import os
from glob import glob
import tkinter as tk
from tkinter.simpledialog import askstring
from matplotlib.colors import ListedColormap
from matplotlib.collections import PatchCollection
from scipy.interpolate import griddata
from matplotlib.widgets import CheckButtons, Button  # 导入交互控件
import pandas as pd

# 导入统一坐标配置模块
import coordinate_config as coord

plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei', 'SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.facecolor'] = 'white'
# plt.rcParams['widgets.buttonspad'] = 0.05


def flip_cmap(cmap_name='viridis'):
    """反转颜色表并显式命名（修复from_list问题）"""
    cmap_obj = plt.cm.get_cmap(cmap_name)
    # 2. 提取有效颜色数组（确保是(256,4)的RGBA数组）
    cmap_colors = cmap_obj.colors
    flipped_colors = np.flipud(cmap_colors).astype(np.float32)  # 转为float32，避免类型错误
    # 4. 显式命名颜色表（关键：避免默认的"from_list"）
    flipped_cmap = ListedColormap(flipped_colors, name='flipped_viridis')  # 显式命名
    return flipped_cmap

# -------------------------- 1. 复刻MATLAB readITER.m --------------------------
def readITER(sFile):
    """完全复刻MATLAB readITER.m：解析.iter文件，返回结构体+参数值"""
    stIter = {
        'sFormat': '', 'sDesc': '', 'sModelFile': '', 'sDataFile': '', 'sDateTime': '',
        'nIterToRun': 0, 'nTargetMisfit': 0.0, 'nRoughnessType': 0, 'bDiagPenalties': False,
        'DebugLevel': 0, 'nIteration': 0, 'nLagrange': 0.0, 'nRoughness': 0.0, 'nMisfit': 1000.0,
        'bReachedMisfit': False, 'sModifyRoughness': '', 'nParams': 0
    }
    nParams = []

    fid = open(sFile, 'r', encoding='utf-8')
    while True:
        line = fid.readline()
        if not line:
            break
        sCode, sValue = line.split(':', 1) if ':' in line else ('', '')
        sCode = sCode.strip().lower()
        sValue = sValue.split('!')[0].split('%')[0].strip()  # 去除注释

        if sCode == 'format':
            stIter['sFormat'] = sValue
        elif sCode in ['description']:
            stIter['sDesc'] = sValue
        elif sCode == 'model file':
            stIter['sModelFile'] = sValue
        elif sCode == 'data file':
            stIter['sDataFile'] = sValue
        elif sCode == 'date/time':
            stIter['sDateTime'] = sValue
        elif sCode in ['max iter', 'iterations to run']:
            stIter['nIterToRun'] = int(sValue) if sValue else 0
        elif sCode in ['req tol', 'target misfit']:
            stIter['nTargetMisfit'] = float(sValue) if sValue else 0.0
        elif sCode in ['iruf', 'roughness type']:
            val = int(sValue) if sValue else 0
            stIter['nRoughnessType'] = abs(val)
            stIter['bDiagPenalties'] = val < 0
        elif sCode == 'diagonal penalties':
            stIter['bDiagPenalties'] = int(sValue) != 0 if sValue else False
            if stIter['nRoughnessType'] != 0:
                stIter['nRoughnessType'] = abs(stIter['nRoughnessType'])
        elif sCode == 'debug level':
            stIter['DebugLevel'] = int(sValue) if sValue else 0
        elif sCode == 'iteration':
            stIter['nIteration'] = int(sValue) if sValue else 0
        elif sCode in ['pmu', 'lagrange value']:
            stIter['nLagrange'] = float(sValue) if sValue else 0.0
        elif sCode in ['rlast', 'roughness value']:
            stIter['nRoughness'] = float(sValue) if sValue else 0.0
        elif sCode in ['tlast', 'misfit value']:
            stIter['nMisfit'] = float(sValue) if sValue else 1000.0
        elif sCode in ['ifftol', 'misfit reached']:
            stIter['bReachedMisfit'] = int(sValue) != 0 if sValue else False
        elif sCode == 'modify roughness':
            stIter['sModifyRoughness'] = sValue
        elif sCode in ['no. parms', 'param count']:
            stIter['nParams'] = int(sValue) if sValue else 0
            while len(nParams) < stIter['nParams']:
                param_line = fid.readline().strip()
                if not param_line:
                    break
                nParams.extend(map(float, param_line.split()))
            break  # 参数后无头部信息
    fid.close()

    stIter['nParamsValues'] = nParams[:stIter['nParams']]  # 截断到参数数
    return stIter, stIter['nParamsValues']


# -------------------------- 2. 复刻MATLAB readMODEL.m --------------------------
def readMODEL(modfile):
    """完全复刻MATLAB readMODEL.m：解析.model文件，返回所有字段"""
    out = {
        'fidmod': None, 'modfrm': '', 'modnam': '', 'moddes': '', 'mshfile': '', 'mshtyp': '',
        'stcfile': '', 'prjfile': '', 'bndofs': 0.0, 'nlayer': 0, 'irz': [], 'nrcol': [],
        'columns': [], 'nexep': 0, 'l1': [], 'c1': [], 'l2': [], 'c2': [], 'pen': []
    }
    out['fidmod'] = open(modfile, 'r', encoding='utf-8')

    line = out['fidmod'].readline()
    out['modfrm'] = line.split(':', 1)[1].strip() if ':' in line else ''
    line = out['fidmod'].readline()
    out['modnam'] = line.split(':', 1)[1].strip() if ':' in line else ''
    line = out['fidmod'].readline()
    out['moddes'] = line.split(':', 1)[1].strip() if ':' in line else ''
    line = out['fidmod'].readline()
    out['mshfile'] = line.split(':', 1)[1].strip() if ':' in line else ''
    line = out['fidmod'].readline()
    out['mshtyp'] = line.split(':', 1)[1].strip() if ':' in line else ''
    line = out['fidmod'].readline()
    out['stcfile'] = line.split(':', 1)[1].strip() if ':' in line else ''
    line = out['fidmod'].readline()
    out['prjfile'] = line.split(':', 1)[1].strip() if ':' in line else ''
    line = out['fidmod'].readline()
    out['bndofs'] = float(line.split(':', 1)[1].strip()) if ':' in line else 0.0
    line = out['fidmod'].readline()
    out['nlayer'] = int(line.split(':', 1)[1].strip()) if ':' in line else 0

    out['columns'] = np.full((out['nlayer'], 1000), np.nan)  # 动态列数，用NaN填充空值
    for i in range(out['nlayer']):
        irz_nrcol = out['fidmod'].readline().strip().split()
        while len(irz_nrcol) < 2:  # 处理空行
            irz_nrcol = out['fidmod'].readline().strip().split()
        out['irz'].append(int(irz_nrcol[0]))
        nrcol = int(irz_nrcol[1])
        out['nrcol'].append(nrcol)
        cols = out['fidmod'].readline().strip().split()
        while len(cols) < nrcol:  # 处理多行columns
            cols.extend(out['fidmod'].readline().strip().split())
        out['columns'][i, :nrcol] = list(map(int, cols[:nrcol]))

    line = out['fidmod'].readline()
    while not line.strip():  # 跳过空行
        line = out['fidmod'].readline()
    out['nexep'] = int(line.strip().split()[-1]) if line.strip() else 0
    if out['nexep'] != 0:
        if out['nexep'] < 0:  # 新版异常值格式（blk1, blk2, pen）
            out['nexep'] = -out['nexep']
            for _ in range(out['nexep']):
                excp = out['fidmod'].readline().strip().split()
                while len(excp) < 3:
                    excp = out['fidmod'].readline().strip().split()
                out['l1'].append(np.nan)
                out['l2'].append(np.nan)
                out['c1'].append(int(excp[0]))
                out['c2'].append(int(excp[1]))
                out['pen'].append(float(excp[2]))
        else:
            for _ in range(out['nexep']):
                excp = out['fidmod'].readline().strip().split()
                while len(excp) < 5:
                    excp = out['fidmod'].readline().strip().split()
                out['l1'].append(int(excp[0]))
                out['c1'].append(int(excp[1]))
                out['l2'].append(int(excp[2]))
                out['c2'].append(int(excp[3]))
                out['pen'].append(float(excp[4]))
    else:
        out['l1'] = [np.nan]
        out['l2'] = [np.nan]
        out['c1'] = [np.nan]
        out['c2'] = [np.nan]
        out['pen'] = [np.nan]

    out['fidmod'].close()
    return (out['fidmod'], out['modfrm'], out['modnam'], out['moddes'], out['mshfile'], out['mshtyp'],
            out['stcfile'], out['prjfile'], out['bndofs'], out['nlayer'], out['irz'], out['nrcol'],
            out['columns'], out['nexep'], out['l1'], out['c1'], out['l2'], out['c2'], out['pen'])


# -------------------------- 3. 复刻MATLAB readMESH.m --------------------------
def readMESH(mshfile):
    """完全复刻MATLAB readMESH.m：解析.mesh文件，返回FE网格信息"""
    out = {
        'fidmsh': None, 'mshdesc': '', 'idx': 0, 'nodey': 0, 'nodez': 0, 'nres': 0, 'nfre': 0,
        'nexec': 0, 'fixres': [], 'freqs': [], 'meshy': [], 'meshz': [], 'nrc': 0, 'nrl': [], 'mshres': []
    }
    out['fidmsh'] = open(mshfile, 'r', encoding='utf-8')

    out['mshdesc'] = out['fidmsh'].readline().strip()
    header_nums = []
    while len(header_nums) < 6:
        header_line = out['fidmsh'].readline().strip()
        if header_line:
            header_nums.extend(map(int, header_line.split()))
    out['idx'] = header_nums[0]
    out['nodey'] = header_nums[1]
    out['nodez'] = header_nums[2]
    out['nres'] = header_nums[3]
    out['nfre'] = header_nums[4]
    out['nexec'] = header_nums[5]

    if out['nres'] > 0 and out['nres'] <= 35:
        while len(out['fixres']) < out['nres']:
            fix_line = out['fidmsh'].readline().strip()
            if fix_line:
                out['fixres'].extend(map(float, fix_line.split()))
    else:
        out['fixres'] = [np.nan]

    if out['nfre'] > 0:
        while len(out['freqs']) < out['nfre']:
            freq_line = out['fidmsh'].readline().strip()
            if freq_line:
                out['freqs'].extend(map(float, freq_line.split()))
    else:
        out['freqs'] = [np.nan]

    n_meshy = out['nodey'] - 1
    while len(out['meshy']) < n_meshy:
        meshy_line = out['fidmsh'].readline().strip()
        if meshy_line:
            out['meshy'].extend(map(float, meshy_line.split()))
    n_meshz = out['nodez'] - 1
    while len(out['meshz']) < n_meshz:
        meshz_line = out['fidmsh'].readline().strip()
        if meshz_line:
            out['meshz'].extend(map(float, meshz_line.split()))

    nrc_line = out['fidmsh'].readline().strip()
    while not nrc_line:
        nrc_line = out['fidmsh'].readline().strip()
    out['nrc'] = int(nrc_line) if nrc_line else 0
    if out['nrc'] > 0:
        while len(out['nrl']) < out['nrc']:
            nrl_line = out['fidmsh'].readline().strip()
            if nrl_line:
                out['nrl'].extend(map(int, nrl_line.split()))
    else:
        out['nrl'] = [np.nan]

    mshres_count = 4 * (out['nodez'] - 1) * (out['nodey'] - 1)
    out['mshres'] = []
    while len(out['mshres']) < mshres_count:
        mshres_line = out['fidmsh'].readline().strip()
        if mshres_line:
            out['mshres'].extend(list(mshres_line.replace(' ', '')))  # 去除空格
    out['mshres'] = np.array(out['mshres']).reshape(4*(out['nodez']-1), out['nodey']-1)

    out['fidmsh'].close()
    return (out['fidmsh'], out['mshdesc'], out['idx'], out['nodey'], out['nodez'], out['nres'], out['nfre'],
            out['nexec'], out['fixres'], out['freqs'], out['meshy'], out['meshz'], out['nrc'], out['nrl'], out['mshres'])


# -------------------------- 4. 复刻MATLAB readDATA.m --------------------------
def readDATA(datfile):
    """完全复刻MATLAB readDATA.m：解析.data/.fwd文件，返回测站/频率/数据"""
    out = {
        'datfrm': '', 'datdes': '', 'nsites': 0, 'sites': [], 'offsts': [], 'nfre': 0,
        'freqs': [], 'ndblks': 0, 'DATA': []
    }
    fid = open(datfile, 'r', encoding='utf-8')

    line = fid.readline()
    out['datfrm'] = line.split(':', 1)[1].strip() if ':' in line else ''
    line = fid.readline()
    out['datdes'] = line.split(':', 1)[1].strip() if ':' in line else ''

    line = fid.readline()
    while not line.strip().startswith('SITES:'):
        line = fid.readline()
    out['nsites'] = int(line.strip().split()[1]) if line.strip() else 0
    for _ in range(out['nsites']):
        site_line = fid.readline().strip()
        while not site_line:
            site_line = fid.readline().strip()
        out['sites'].append(site_line)

    line = fid.readline()
    while not line.strip().startswith('OFFSETS (M):'):
        line = fid.readline()
    while len(out['offsts']) < out['nsites']:
        offs_line = fid.readline().strip()
        if offs_line:
            out['offsts'].extend(map(float, offs_line.split()))

    line = fid.readline()
    while not line.strip().startswith('FREQUENCIES:'):
        line = fid.readline()
    out['nfre'] = int(line.strip().split()[1]) if line.strip() else 0
    while len(out['freqs']) < out['nfre']:
        freq_line = fid.readline().strip()
        if freq_line:
            freq_vals = [float(val.replace('E-0', 'e-')) for val in freq_line.split()]
            out['freqs'].extend(freq_vals)

    line = fid.readline()
    while not line.strip().startswith('DATA BLOCKS:'):
        line = fid.readline()
    out['ndblks'] = int(line.strip().split()[2]) if line.strip() else 0
    line = fid.readline()  # 跳过表头（SITE FREQ TYPE DATUM ERROR）
    while len(out['DATA']) < out['ndblks']:
        data_line = fid.readline().strip()
        if data_line:
            parts = list(map(float, data_line.split()))
            out['DATA'].append(parts[:5])  # 取前5列（SITE FREQ TYPE DATUM ERROR）

    fid.close()
    out['DATA'] = np.array(out['DATA'])
    return (out['datfrm'], out['datdes'], out['nsites'], out['sites'], out['offsts'], out['nfre'],
            out['freqs'], out['ndblks'], out['DATA'])


# -------------------------- 5. 复刻MATLAB辅助子函数 --------------------------
def makeELEMENTS(sumy, sumz, mshres):
    """修复索引超出边界：彻底改用0-based顶点索引"""
    nx = len(sumy) - 1  # 水平Mesh块数 = 水平边界数-1（sumy: 0~nx，共nx+1个）
    ny = len(sumz) - 1  # 垂直Mesh块数 = 垂直边界数-1（sumz: 0~ny，共ny+1个）
    if nx <= 0 or ny <= 0:
        raise ValueError(f"水平/垂直块数错误（nx={nx}, ny={ny}），请检查sumy/sumz输入")

    E1 = np.tile([0, 1, 1, 0], (nx, 1)).T  # 形状：(4, nx)，列数=水平块数
    E2 = np.tile(np.arange(nx), (4, 1))  # 形状：(4, nx)，与E1完全匹配
    Y_idx = E1 + E2  # 形状：(4, nx)
    Y_idx = np.tile(Y_idx, (1, ny))  # 扩展到所有垂直块 → 形状：(4, nx*ny)

    Z1 = np.tile([1, 1, 0, 0], (ny, 1)).T  # 形状：(4, ny)，行数=4个顶点，列数=垂直块数
    Z2 = np.tile(np.arange(ny), (4, 1))  # 形状：(4, ny)，与Z1完全匹配
    Z_idx = Z1 + Z2  # 形状：(4, ny)
    Z_idx = np.tile(Z_idx, (nx, 1))  # 扩展到所有水平块 → 形状：(nx*4, ny)
    Z_idx = Z_idx.reshape(4, nx*ny)  # 最终形状：(4, nx*ny)，与Y_idx对齐

    # 4. 映射到实际坐标（0-based索引，最大值=nx/ny，不超出sumy/sumz范围）
    YY = sumy[Y_idx]  # Y_idx最大值=nx ≤ len(sumy)-1（sumy长度=nx+1）
    ZZ = sumz[Z_idx]  # Z_idx最大值=ny ≤ len(sumz)-1（sumz长度=ny+1）

    temp = mshres[2::4, :].flatten()  # 提取每个Mesh块第3个子单元（0-based索引2）
    temp = np.array([ord(c) for c in temp])
    I_num = (temp >= 48) & (temp <= 57)
    temp[I_num] -= 48  # 数字字符→数值
    I_alpha = (temp >= 65) & (temp <= 89)
    temp[I_alpha] -= 55  # 大写字母→数值（A=36）
    I_sea = (temp == 90)  # 'Z'表示海层
    temp[I_sea] = 999
    I_free = (temp == 63)  # '?'表示自由参数
    temp[I_free] = 63
    restri = temp  # 形状：(nx*ny,)

    # 6. 三角形单元处理（修正索引，避免超出）
    I_tri, J_tri = np.where((mshres[0::4, :] != mshres[1::4, :]) |
                             (mshres[0::4, :] != mshres[2::4, :]) |
                             (mshres[0::4, :] != mshres[3::4, :]))
    if len(I_tri) > 0:
        TRIEL = nx * J_tri + I_tri  # 三角形单元在restri中的索引（0-based）
        INDX = np.ones(nx*ny, dtype=bool)
        INDX[TRIEL] = False  # 排除矩形单元，后续用三角形单元替代

        mYY = (YY[0, TRIEL] + YY[1, TRIEL]) / 2
        YYT1 = np.vstack([YY[0, TRIEL], YY[1, TRIEL], mYY, YY[0, TRIEL]])
        YYT2 = np.vstack([YY[1, TRIEL], YY[2, TRIEL], mYY, YY[1, TRIEL]])
        YYT3 = np.vstack([YY[2, TRIEL], YY[3, TRIEL], mYY, YY[2, TRIEL]])
        YYT4 = np.vstack([YY[3, TRIEL], YY[0, TRIEL], mYY, YY[3, TRIEL]])
        YY = np.hstack([YY[:, INDX], YYT1, YYT2, YYT3, YYT4])

        mZZ = (ZZ[0, TRIEL] + ZZ[2, TRIEL]) / 2
        ZZT1 = np.vstack([ZZ[0, TRIEL], ZZ[1, TRIEL], mZZ, ZZ[0, TRIEL]])
        ZZT2 = np.vstack([ZZ[1, TRIEL], ZZ[2, TRIEL], mZZ, ZZ[1, TRIEL]])
        ZZT3 = np.vstack([ZZ[2, TRIEL], ZZ[3, TRIEL], mZZ, ZZ[2, TRIEL]])
        ZZT4 = np.vstack([ZZ[3, TRIEL], ZZ[0, TRIEL], mZZ, ZZ[3, TRIEL]])
        ZZ = np.hstack([ZZ[:, INDX], ZZT1, ZZT2, ZZT3, ZZT4])

        temp2 = mshres.reshape(4*ny, nx)
        tri_restri = []
        for i in range(4):
            tri_restri.append(temp2[i::4, :].flatten()[TRIEL])
        tri_restri = np.concatenate(tri_restri)
        restri = np.hstack([restri[INDX], tri_restri])

    return YY, ZZ, restri


def meshlines(sumy, sumz):
    """复刻MATLAB meshlines.m：生成FE网格线坐标"""
    lsumy = len(sumy)
    lsumz = len(sumz)
    YLy = np.vstack([sumy[0]*np.ones(lsumz), sumy[-1]*np.ones(lsumz)]).T.flatten()
    YLz = np.vstack([sumz, sumz]).T.flatten()
    ZLy = np.vstack([sumy, sumy]).T.flatten()
    ZLz = np.vstack([sumz[0]*np.ones(lsumy), sumz[-1]*np.ones(lsumy)]).T.flatten()
    return YLy, YLz, ZLy, ZLz


def assembleREG(nlayer, nrcol, columns, irz, mshres, sumy, sumz):
    """复刻MATLAB assembleREG.m：构建正则化网格，识别自由块/固定块/海块"""
    # 生成REGY（水平坐标）
    REGY = []
    for i in range(nlayer):
        cols = columns[i, ~np.isnan(columns[i])].astype(int)
        sumcols = np.hstack([0, np.cumsum(cols)]) + 1
        regy = sumy[sumcols - 1]  # Python索引从0开始
        E1 = np.tile([[1], [2], [2], [1]], (1, len(cols)))
        E2 = np.tile(np.arange(1, len(cols)+1), (4, 1))
        Y_idx = E1 + E2 - 1
        REGY.append(regy[Y_idx - 1])
    REGY = np.hstack(REGY)

    # 生成REGZ（垂直坐标）
    regz = sumz[np.hstack([0, np.cumsum(irz)])]
    Z_idx = np.tile([[1], [1], [2], [2]], (1, nlayer)) + np.tile(np.arange(nlayer), (4, 1))
    Z2 = []
    for i in range(nlayer):
        Z2.append(np.tile(Z_idx[:, i], (1, nrcol[i])))
    Z2 = np.hstack(Z2)
    REGZ = regz[Z2 - 1]

    freebrick = []
    seabrick = []
    fixedbrick = []
    inz1 = 1
    ibrknum = 0
    for i in range(nlayer):
        inz2 = inz1 + irz[i] - 1
        iny1 = 1
        for j in range(nrcol[i]):
            ibrknum += 1
            iny2 = iny1 + abs(int(columns[i, j])) - 1
            isfree = 0
            issea = 0
            isfix = 0
            for ii in range(inz1, inz2+1):
                for jj in range(iny1, iny2+1):
                    # mshres(4*(ii-1)+3, jj) → 第ii层第jj列的第3个子单元（MATLAB索引）
                    msh_val = mshres[4*(ii-1)+2, jj-1]  # Python索引：行-1，列-1
                    if msh_val == '?':
                        isfree = 1
                        break
                    elif msh_val == 'Z':
                        issea = 1
                    elif msh_val not in ['?', 'Z']:
                        isfix = 1
                if isfree == 1:
                    freebrick.append(ibrknum)
                    break
            if isfree != 1 and issea == 1:
                seabrick.append(ibrknum)
            elif isfree != 1 and isfix == 1:
                fixedbrick.append(ibrknum)
            iny1 = iny2 + 1
        inz1 = inz2 + 1

    freebrick = freebrick if freebrick else [np.nan]
    seabrick = seabrick if seabrick else [np.nan]
    fixedbrick = fixedbrick if fixedbrick else [np.nan]
    return REGY, REGZ, np.array(freebrick), np.array(seabrick), np.array(fixedbrick)


def getStackedFig(nSize=None):
    """复刻MATLAB getStackedFig.m：生成堆叠窗口"""
    plt.draw()  # 刷新现有窗口
    nScrn = plt.get_current_fig_manager().window.geometry().split('+')
    if len(nScrn) >= 3:
        scrn_left = int(nScrn[1])
        scrn_top = int(nScrn[2])
        scrn_width = int(nScrn[0].split('x')[0])
        scrn_height = int(nScrn[0].split('x')[1])
    else:
        scrn_left = 10
        scrn_top = 10
        scrn_width = 1200
        scrn_height = 800

    current_fig = plt.gcf() if plt.get_fignums() else None
    if current_fig:
        pos = current_fig.get_position()
        nPos = [pos.x0*scrn_width, pos.y0*scrn_height, pos.width*scrn_width, pos.height*scrn_height]
        nPos[0] += 22  # 右移
        nPos[1] -= 22  # 下移
    else:
        nPos = [10, 10, 800, 600]

    hfig = plt.figure()
    if nSize:
        nPos[2], nPos[3] = nSize
    else:
        nPos[2], nPos[3] = 800, 600

    # 调整窗口位置（避免超出屏幕）
    if nPos[0] + nPos[2] > scrn_width:
        nPos[0] = 10
        nPos[1] = 10
    if nPos[1] < 0:
        nPos[1] = scrn_height - nPos[3]

    hfig.set_position([nPos[0]/scrn_width, nPos[1]/scrn_height, nPos[2]/scrn_width, nPos[3]/scrn_height])
    return hfig


def err_log(x, y, yerr, ll='XLOG', lims=None, bAllowNeg=False):
    """复刻MATLAB err_log.m：生成对数坐标误差棒"""
    n = len(x)
    xb = np.zeros((6, n))
    yb = np.zeros((6, n))
    barsize = 0.0075

    if ll == 'XLOG' and lims:
        dx = np.log10(lims[1]/lims[0]) * barsize
        xb[2, :] = np.log10(x)
        xb[3, :] = xb[2, :]
        xb[0, :] = xb[2, :] - dx
        xb[1, :] = xb[2, :] + dx
        xb[4, :] = xb[2, :] - dx
        xb[5, :] = xb[2, :] + dx
        xb = 10 ** xb
    else:
        dx = (lims[1]-lims[0])*barsize if lims else 0.01*np.mean(x)
        xb[2, :] = x
        xb[3, :] = xb[2, :]
        xb[0, :] = xb[2, :] - dx
        xb[1, :] = xb[2, :] + dx
        xb[4, :] = xb[2, :] - dx
        xb[5, :] = xb[2, :] + dx

    yb[0, :] = y - yerr
    yb[1, :] = y - yerr
    yb[2, :] = y - yerr
    yb[3, :] = y + yerr
    yb[4, :] = y + yerr
    yb[5, :] = y + yerr

    # 避免负数值
    if not bAllowNeg and lims:
        yb[yb < lims[2]/10] = lims[2]/10

    return xb, yb


def plotOccam2DMT(varargin):
    """完全复刻MATLAB plotOccam2DMT.m：电阻率模型可视化+交互菜单"""
    # -------------------------- 1. 初始化参数（复刻MATLAB默认值）--------------------------
    plt_log = 'on'
    plt_cntr = 'off'
    plot_center = []
    plt_caxis = []
    plt_sitescenter = 'off'
    plot_prej = 'off'
    plot_zero = 0.0
    exceptioncolor = 'w-'
    x0 = 0.0
    plt_axes = []
    hfigure = []
    sIterFile = ''

    # -------------------------- 2. 解析输入参数（复刻MATLAB varargin处理）--------------------------
    if len(varargin) >= 1:
        sIterFile = varargin[0]
        for i in range(1, len(varargin), 2):
            if i+1 >= len(varargin):
                break
            str_param = varargin[i].lower()
            val_param = varargin[i+1]
            if str_param == 'plotcenter':
                plt_cntr = 'on'
                plot_center = val_param
            elif str_param == 'plotlog':
                plt_log = val_param
            elif str_param == 'x0':
                x0 = val_param
            elif str_param == 'caxis':
                plt_caxis = val_param
            elif str_param == 'sitectr':
                plt_sitescenter = val_param
            elif str_param in ['axes', 'axis']:
                plt_axes = val_param
            elif str_param == 'useprejudicefile':
                plot_prej = 'on'
            elif str_param == 'usefigure':
                hfigure = val_param

    # -------------------------- 3. 获取迭代文件（复刻MATLAB文件选择逻辑）--------------------------
    if not sIterFile or not os.path.exists(sIterFile):
        if sIterFile == 'lastiter':
            # 查找最新迭代文件
            iter_files = glob('*.iter') + glob('ITER*')
            if iter_files:
                iter_files.sort(key=lambda x: os.path.getmtime(x), reverse=True)
                sIterFile = iter_files[0]
        else:
            root = tk.Tk()
            root.withdraw()
            from tkinter.filedialog import askopenfilename
            sIterFile = askopenfilename(
                title='Select OCCAM iteration file to plot:',
                filetypes=[('Iteration files', '*.iter'), ('All files', '*.*')]
            )
            if not sIterFile:
                return

    sIterPath, sFX = os.path.split(sIterFile)
    sF, sX = sFX.split(".")
    sIterFileFull = os.path.join(sIterPath, sF + "." + sX)

    # -------------------------- 4. 读取迭代/模型/网格/数据文件 --------------------------
    stIter, nParamValues = readITER(sIterFileFull)
    model_file = os.path.join(sIterPath, stIter['sModelFile']) if sIterPath else stIter['sModelFile']
    _, _, _, _, _, _, _, prjfile, bndofs, nlayer, irz, nrcol, columns, nexep, l1, c1, l2, c2, pen = readMODEL(model_file)
    mesh_file = os.path.join(sIterPath, stIter['sModelFile'].replace('.model', '.mesh')) if sIterPath else stIter['sModelFile'].replace('.model', '.mesh')
    _, _, _, nodey, nodez, nres, _, _, fixres, _, meshy, meshz, _, _, mshres = readMESH(mesh_file)
    data_file = os.path.join(sIterPath, stIter['sDataFile']) if sIterPath else stIter['sDataFile']
    _, datdes, nsites, sites, offsts, nfre, freqs, _, DATA = readDATA(data_file)

    # -------------------------- 5. 处理Prejudice文件（复刻MATLAB逻辑）--------------------------
    if plot_prej == 'on' and prjfile != 'none' and os.path.exists(prjfile):
        fid_prj = open(prjfile, 'r', encoding='utf-8')
        line = fid_prj.readline()
        if 'OCCAM2MTPREJ_2.0' in line:
            line = fid_prj.readline()
            nprej = int(line.split(':', 1)[1].strip())
            prej = np.zeros((nprej, 3))
            for i in range(nprej):
                prej[i] = list(map(float, fid_prj.readline().strip().split()))
            nParamValues = np.full(len(nParamValues), np.nan)
            for i in range(nprej):
                nParamValues[int(prej[i, 0])-1] = prej[i, 1]  # 1-based→0-based
        fid_prj.close()

    # -------------------------- 6. 计算FE网格坐标（复刻MATLAB makeELEMENTS）--------------------------
    sumy = np.cumsum([0.0] + meshy)
    sumz = np.cumsum([0.0] + meshz)
    # 调整水平坐标（绑定偏移量）
    temp = bndofs - sumy[int(columns[0, 0])]  # columns[0,0]是第一层第一个模型块的Mesh数
    sumy += temp
    sumy = (sumy - x0 - plot_zero) / 1000
    sumz = sumz / 1000
    offsts = (np.array(offsts) - plot_zero) / 1000
    x0 /= 1000

    # 生成FE单元坐标
    YY, ZZ, restri = makeELEMENTS(sumy, sumz, mshres)
    ZZ = -ZZ  # 反转z轴（MATLAB逻辑）

    YLy, YLz, ZLy, ZLz = meshlines(sumy, sumz)

    # -------------------------- 7. 构建正则化网格（复刻MATLAB assembleREG）--------------------------
    REGY, REGZ, freebrick, seabrick, fixedbrick = assembleREG(nlayer, nrcol, columns, irz, mshres, sumy, sumz)
    if len(freebrick) != len(nParamValues) and not np.isnan(freebrick).all():
        if len(freebrick) < len(nParamValues):
            print(f"警告：模型块数{len(freebrick)} < 电阻率数{len(nParamValues)}，忽略多余参数（可能是静态偏移）")
            nParamValues = nParamValues[:len(freebrick)]
        else:
            print(f"错误：模型块数{len(freebrick)} != 电阻率数{len(nParamValues)}")
            return


    # -------------------------- 8. 创建画布（复刻MATLAB窗口大小逻辑）--------------------------
    if not plt_axes:
        if not hfigure:
            h_mod = plt.figure()
            mng = plt.get_current_fig_manager()
            try:
                mng.window.attributes('-zoomed', True)
            except AttributeError:
                try:
                    mng.window.showMaximized()
                except:
                    print("提示：当前环境不支持窗口最大化，将使用默认大小")
            if datdes:
                h_mod.canvas.set_window_title(f"{sF + sX} ({datdes})")
            else:
                h_mod.canvas.set_window_title(sF + sX)
        else:
            h_mod = hfigure
            plt.figure(h_mod)
            plt.clf()


        # -------------------------- 9. 用交互控件替代菜单（复刻原功能）--------------------------
        plt.subplots_adjust(left=0.15, bottom=0.1)  # 关键修复：增加bottom=0.1，预留底部按钮空间
        # 明确主图轴的位置（避免与控件重叠）
        ax_main = plt.axes([0.15, 0.1, 0.8, 0.8])  # [左, 下, 宽, 高]：左15%，下10%，宽80%，高80%

        # -------------------------- 补充：绘制电阻率模型并存储UserData --------------------------
        patches_list = []
        valid_indices = []
        if REGY.shape[0] == 4 and REGZ.shape[0] == 4:  # 仅当网格结构正确时绘制
            for i in range(REGY.shape[1]):
                y_coords = REGY[:, i]
                z_coords = REGZ[:, i]
                if len(y_coords) == 4 and len(z_coords) == 4 and not (
                        np.any(np.isnan(y_coords)) or np.any(np.isnan(z_coords))):
                    polygon = patches.Polygon(
                        np.column_stack((y_coords, z_coords)),
                        closed=True,
                        edgecolor='none',
                        label='model_brick'
                    )
                    patches_list.append(polygon)
                    valid_indices.append(i)

            if patches_list:
                valid_params = np.array(nParamValues)[valid_indices] if len(nParamValues) >= len(
                    valid_indices) else np.array(nParamValues)
                cmap = plt.cm.viridis if plt_log == 'on' else plt.cm.gray
                norm = plt.Normalize(np.min(valid_params), np.max(valid_params)) if (
                            not plt_caxis and len(valid_params) > 0) else plt.Normalize(plt_caxis[0], plt_caxis[
                    1]) if plt_caxis else plt.Normalize()
                p = PatchCollection(patches_list, cmap=cmap, norm=norm, alpha=0.8)
                p.set_array(valid_params)
                ax_main.add_collection(p)
                cbar = plt.colorbar(p, ax=ax_main)
                cbar.set_label('电阻率 (Ω·m)')
                ax_main.set_xlabel('水平距离 (km)')
                ax_main.set_ylabel('深度 (km)')
                ax_main.set_title(f'迭代 {stIter["nIteration"]} 电阻率模型')
                ax_main.autoscale()
        else:
            print("警告：REGY/REGZ结构异常，未绘制模型图形")

        if not hasattr(h_mod, 'UserData'):
            h_mod.UserData = {}

        # 存储基础数据（即使无有效模型块，也保留原始数据用于调试）
        h_mod.UserData = {
            'REGY': REGY,
            'REGZ': REGZ,
            'nParamValues': np.array(nParamValues),
            'sumy': sumy,
            'sumz': sumz,
            'freebrick': freebrick,
            # 有效模型块数据（可选）
            'valid_indices': valid_indices,
            'valid_params': np.array(nParamValues)[valid_indices] if valid_indices else np.array([])
        }

        if not h_mod.UserData:
            print("警告：UserData存储失败，可能是数据初始化错误")
        else:
            print(f"UserData存储成功，包含{len(h_mod.UserData)}个字段")

        ax_check = plt.axes([0.02, 0.3, 0.12, 0.6])  # 位置：[左, 下, 宽, 高]

        # 3. 定义需要控制的元素标签（与原菜单对应）
        labels = [
            'FE Mesh',
            'Regularization Grid Edge',
            'Model Brick Numbers',
            'Model Penalty Exceptions',
            'Axis Equal'  # 合并Axis的Equal/Normal为一个复选框（勾选=Equal，不勾选=Normal）
        ]
        initial_states = [False, False, False, False, False]

        check = CheckButtons(ax_check, labels, initial_states)

        # 4. 底部按钮位置（保持原坐标，现在位于主图下方的预留区域）
        button_positions = [
            [0.2, 0.02, 0.15, 0.04],  # 下2%
            [0.38, 0.02, 0.12, 0.04],
            [0.53, 0.02, 0.18, 0.04],
            [0.74, 0.02, 0.15, 0.04],
            [0.2, 0.07, 0.12, 0.04],  # 下7%
        ]

        # 5. 定义复选框回调函数（替代原菜单的On/Off逻辑）
        def check_callback(label):
            idx = labels.index(label)
            if label == 'FE Mesh':
                mesh_lines = plt.findobj(lambda x: hasattr(x, 'get_label') and x.get_label() == 'h_mesh')
                for line in mesh_lines:
                    line.set_visible(not line.get_visible())  # 切换可见性

            elif label == 'Regularization Grid Edge':
                reg_objs = plt.findobj(lambda x: hasattr(x, 'get_label') and x.get_label() == 'h_reg')
                for obj in reg_objs:
                    current_color = obj.get_edgecolor()
                    obj.set_edgecolor('blue' if current_color in ['none', ''] else 'none')

            elif label == 'Model Brick Numbers':
                brk_texts = plt.findobj(lambda x: hasattr(x, 'get_label') and x.get_label() == 'h_brknum')
                for text in brk_texts:
                    text.set_visible(not text.get_visible())  # 切换可见性

            elif label == 'Model Penalty Exceptions':
                excep_objs = plt.findobj(lambda x: hasattr(x, 'get_label') and x.get_label() == 'h_excep')
                for obj in excep_objs:
                    obj.set_visible(not obj.get_visible())

            elif label == 'Axis Equal':
                ax_main.axis('equal' if not ax_main.get_aspect() == 'equal' else 'normal')

            plt.draw()  # 刷新图形

        check.on_clicked(check_callback)

        # 6. 创建按钮控件（用于触发Plot类功能，放置在底部）
        button_positions = [
            [0.2, 0.02, 0.15, 0.04],  # Plot Another Iteration
            [0.38, 0.02, 0.12, 0.04],  # MT Responses
            [0.53, 0.02, 0.18, 0.04],  # Misfit & Roughness
            [0.74, 0.02, 0.15, 0.04],  # Pseudosections
            [0.2, 0.07, 0.12, 0.04],  # Profile
        ]
        button_labels = [
            'Another Iteration',
            'MT Responses',
            'Misfit & Roughness',
            'Pseudosections',
            'Profile'
        ]

        # 7. 定义按钮回调函数（替代原Plots菜单功能）
        def button_callback(event, func):
            func()  # 执行对应功能函数

        def new_iter_cb():
            current_axis = ax_main.get_xlim() + ax_main.get_ylim()
            plotOccam2DMT('', 'usefigure', h_mod)
            ax_main.set_xlim(current_axis[:2])
            ax_main.set_ylim(current_axis[2:])

        resp_name = f"RESP{stIter['nIteration']:02d}.resp" if sF[:4].upper() == 'ITER' else f"{sF}.resp"

        def resp_cb():
            plotOccam2DMTResponse(resp_name, data_file)

        def misfit_cb():
            plotOccamIterMisfit(sIterFileFull)

        def pseudo_cb():
            plotOccam2DMTPseudo(sIterFileFull)

        def profile_cb():
            ExtractOccam2DMTProfile(h_mod)

        # 绑定按钮与回调（按顺序对应）
        button_funcs = [new_iter_cb, resp_cb, misfit_cb, pseudo_cb, profile_cb]
        for i, (pos, label, func) in enumerate(zip(button_positions, button_labels, button_funcs)):
            ax_btn = plt.axes(pos)
            btn = Button(ax_btn, label)
            btn.on_clicked(lambda event, f=func: button_callback(event, f))

        if prjfile != 'none' and os.path.exists(prjfile):
            def prej_cb():
                plotOccam2DMT(sIterFileFull, 'useprejudicefile', 'on')

            ax_prej = plt.axes([0.38, 0.07, 0.2, 0.04])
            btn_prej = Button(ax_prej, f'Prejudice Model: {os.path.basename(prjfile)}')
            btn_prej.on_clicked(lambda event, f=prej_cb: button_callback(event, f))

    # -------------------------- 10. 绘制正则化网格（复刻MATLAB patch逻辑）--------------------------
    ax = plt.gca() if not plt_axes else plt_axes
    # -------------------------- 关键：修正REGZ维度 --------------------------
    # 已知REGY是4×1421，REGZ是1×5684=4×1421，重新reshape为4×1421
    if REGZ.shape[0] == 1:
        REGZ = REGZ.reshape(4, REGY.shape[1])  # 1×5684 → 4×1421

    # -------------------------- 绘制自由块（修正后） --------------------------
    valid_fb_idx = freebrick[~np.isnan(freebrick)].astype(int) - 1  # 1→0-based
    valid_fb_idx = valid_fb_idx[(valid_fb_idx >= 0) & (valid_fb_idx < REGY.shape[1])]
    h_reg = None  # 初始化h_reg，避免后续未定义错误
    if len(valid_fb_idx) == 0:
        print("警告：无有效自由块")
    else:
        # 提取有效坐标和电阻率值
        regy_coords = REGY[:, valid_fb_idx]  # 4×M
        regz_coords = REGZ[:, valid_fb_idx]  # 4×M
        if plt_log == 'on':
            rho_values = np.array(nParamValues)[valid_fb_idx]
        else:
            rho_values = 10 ** np.array(nParamValues)[valid_fb_idx]

        rect_list = []
        for i in range(len(valid_fb_idx)):
            x_left = regy_coords[0, i]
            x_right = regy_coords[1, i]
            y_top = regz_coords[0, i]
            y_bottom = regz_coords[2, i]
            width = x_right - x_left
            height = y_bottom - y_top

            rect = patches.Rectangle(
                xy=(x_left, y_top),
                width=width,
                height=height,
                facecolor='none',
                edgecolor='none',
                alpha=0.9
            )
            rect_list.append(rect)

        # 关键修改1：用flip_cmap的显式颜色表，替代plt.cm.viridis_r
        h_reg = PatchCollection(rect_list, cmap=flip_cmap('viridis'), alpha=0.9)
        h_reg.set_array(rho_values)  # 关联电阻率数据（必须保留）

        if len(plt_caxis) == 2:
            h_reg.set_clim(plt_caxis)
        else:
            min_rho = max(np.log10(1 / 3) if plt_log == 'on' else 1 / 3, rho_values.min())
            h_reg.set_clim([min_rho, rho_values.max()])

        ax.add_collection(h_reg)
        h_reg.set_label('h_reg')
        h_reg.set_edgecolor('none')
        h_reg.set_linewidth(2)

    if not plt_axes and plot_prej == 'off':
        title_str = f"{datdes} {sIterFileFull}: RMS Misfit = {stIter['nMisfit']:.3g}, Roughness = {stIter['nRoughness']:.3g}"
        ax.set_title(title_str, fontsize=12, fontweight='bold')
        # 删除这行：plt.set_cmap(flip_cmap('viridis'))  # 全局设置多余，避免冲突
    elif plot_prej == 'on':
        ax.set_title(f"Prejudice Model: {prjfile}", fontsize=12, fontweight='bold')
        # 删除这行：plt.set_cmap(flip_cmap('viridis'))  # 全局设置多余，避免冲突

    ax.invert_yaxis()  # 反转y轴（地表在上）
    ax.set_xlabel('Horizontal Position (km)', fontsize=11)
    ax.set_ylabel('Depth (km)', fontsize=11)
    ax.grid(False)

    if plt_cntr == 'on' and len(plot_center) == 4:
        ax.set_xlim(plot_center[:2])
        ax.set_ylim(plot_center[2:])
    if len(plt_caxis) == 2:
        plt.clim(plt_caxis[0], plt_caxis[1])  # 设置颜色最小值和最大值
    else:
        current_image = plt.gci()  # 获取当前活跃的图像对象
        if current_image is None:
            # 极端情况：无图像对象，跳过调整（避免错误）
            pass
        else:
            cax = current_image.get_clim()  # 返回元组 (当前最小值, 当前最大值)
            if plt_log == 'on':
                new_vmin = max(np.log10(1 / 3), cax[0])
            else:
                new_vmin = max(1 / 3, cax[0])
            plt.clim(new_vmin, cax[1])

    # -------------------------- 11. 绘制模型块编号（修正版）--------------------------
    if not plt_axes:
        # 1. 生成模型块编号（1到有效自由块数量）
        valid_indices = freebrick[~np.isnan(freebrick)].astype(int) - 1  # 有效0-based索引
        brknum = [str(i + 1) for i in range(len(valid_indices))]  # 编号从1开始

        # 2. 计算每个自由块的中心坐标（REGY/REGZ是4×N，取均值为中心）
        reg_centers_x = np.mean(REGY[:, valid_indices], axis=0)  # 水平中心（shape=(M,)，M为有效块数）
        reg_centers_y = np.mean(REGZ[:, valid_indices], axis=0)  # 垂直中心（shape=(M,)）

        h_brknum = []  # 用列表存储所有文本对象，便于后续控制
        for x, y, num in zip(reg_centers_x, reg_centers_y, brknum):
            text_obj = ax.text(
                x, y, num,
                fontsize=8, ha='center', va='center',  # ha=水平居中，va=垂直居中
                label='h_brknum'  # 用label标记，替代tag
            )
            text_obj.set_visible(False)  # 默认隐藏
            h_brknum.append(text_obj)  # 存入列表

    # -------------------------- 12. 绘制颜色条（修正版）--------------------------
    if not plt_axes and 'h_reg' in locals() and h_reg is not None:
        # h_reg的cmap已为显式命名的'flipped_viridis'，可正常创建颜色条
        cb = plt.colorbar(h_reg, ax=ax)
        ylabel_text = 'Log10 Resistivity (Ω·m)' if plt_log == 'on' else 'Resistivity (Ω·m)'
        cb_ylabel = cb.ax.set_ylabel(ylabel_text)
        cb_ylabel.set_fontsize(11)

    # -------------------------- 13. 绘制海层/空气层（复刻MATLAB patch逻辑）--------------------------
    I_sea = restri == 999
    if np.any(I_sea):
        seatri = np.array([[0.7, 0.7, 0.7]])  # 灰色
        h_sea = ax.patch(YY[:, I_sea], ZZ[:, I_sea], seatri, edgecolor='none')
        h_sea.set_alpha(0.8)

    I_air = restri == 0
    if np.any(I_air):
        airtri = np.array([[0.5, 0.5, 0.5]])  # 深灰色
        h_air = ax.patch(YY[:, I_air], ZZ[:, I_air], airtri, edgecolor='none')
        h_air.set_alpha(0.8)

    for i in range(nres):
        I_fix = restri == (i+1)  # 固定电阻率对应1~nres
        if np.any(I_fix):
            h_fixelmts = ax.patch(YY[:, I_fix], ZZ[:, I_fix], np.log10(fixres[i]), edgecolor='none')
            h_fixelmts.set_alpha(0.9)

    # -------------------------- 14. 绘制测站（复刻MATLAB text+scatter逻辑）--------------------------
    h_sites = []
    h_sitesnames = []
    if nsites > 0:
        # 匹配测站对应的Mesh位置
        sumy_km = sumy * 1000  # 转换为m（原代码单位可能是km，此处统一为m）
        for i in range(nsites):
            temp = np.abs(sumy_km + x0 * 1000 - offsts[i] * 1000)
            I = np.argmin(temp)  # I是水平方向的网格索引
            ysite = sumy[I]  # 测站的水平位置（对应网格位置）

            # -------------------------- 关键修改：处理空数组，避免np.max报错 --------------------------
            J1 = 0  # 初始化J1，默认值为0
            if I > 0:
                z_indices_j1 = np.where(mshres[::4, I - 1] == 'Z')[0]
                # 2. 若找到有效索引，取最大值；否则保持默认0
                if len(z_indices_j1) > 0:
                    J1 = np.max(z_indices_j1)

            J4 = 0  # 初始化J4，默认值为0
            if I > 0:
                z_indices_j4 = np.where(mshres[3::4, I - 1] == 'Z')[0]
                # 2. 若找到有效索引，取最大值；否则保持默认0
                if len(z_indices_j4) > 0:
                    J4 = np.max(z_indices_j4)

            if J1 > J4:
                zsite = sumz[J1]
            else:
                # 若J1无效（0），取sumz[1]避免索引0可能的异常；否则取J1+1
                zsite = sumz[J1 + 1] if J1 > 0 else sumz[1] if len(sumz) > 1 else 0.0

            h_site = ax.scatter(ysite, zsite, s=150, c='red', marker='D', zorder=5)
            h_sites.append(h_site)

            h_sitename = ax.text(ysite, 0.0, sites[i], ha='center', va='top', fontsize=10, zorder=6)
            h_sitesnames.append(h_sitename)

    if plt_sitescenter == 'on' and nsites > 0:
        site_min = np.min(offsts)
        site_max = np.max(offsts)
        site_rng = site_max - site_min
        ax.set_xlim([site_min - 0.2 * site_rng, site_max + 0.2 * site_rng])
        # 设置y轴范围：从地表（0）到最大20或测站范围（取较大值，避免范围过小）
        ax.set_ylim([0, max(20, site_rng)])

    # -------------------------- 15. 绘制FE网格线（复刻MATLAB plot逻辑）--------------------------
    h_mesh = ax.plot(YLy, YLz, 'k-', ZLy, ZLz, 'k-', label='h_mesh')  # tag→label
    plt.setp(h_mesh, visible=False)  # 保持默认隐藏，与原逻辑一致

    # -------------------------- 16. 绘制模型异常值（Penalty Exceptions）--------------------------
    h_excep = []
    if nexep > 0:
        for i in range(nexep):
            # 匹配异常值对应的模型块
            if np.isnan(l1[i]):
                br1 = freebrick[int(c1[i])-1]
                br2 = freebrick[int(c2[i])-1]
            else:
                br1 = np.sum(nrcol[:int(l1[i])-1]) + int(c1[i])
                br2 = np.sum(nrcol[:int(l2[i])-1]) + int(c2[i])
            # 找到模型块坐标
            br1_idx = np.where(freebrick == br1)[0][0] if br1 in freebrick else 0
            br2_idx = np.where(freebrick == br2)[0][0] if br2 in freebrick else 0
            br1_coords = [REGY[:, br1_idx].min(), REGZ[:, br1_idx].min(), REGY[:, br1_idx].max(), REGZ[:, br1_idx].max()]
            br2_coords = [REGY[:, br2_idx].min(), REGZ[:, br2_idx].min(), REGY[:, br2_idx].max(), REGZ[:, br2_idx].max()]
            if br1_coords[2] == br2_coords[0] and br1_coords[3] == br2_coords[3]:  # 水平相邻
                ypts = [br1_coords[2], br1_coords[2]]
                zpts = [br1_coords[1], br1_coords[3]]
            elif br1_coords[3] == br2_coords[1] and br1_coords[2] == br2_coords[2]:  # 垂直相邻
                ypts = [br1_coords[0], br1_coords[2]]
                zpts = [br1_coords[3], br1_coords[3]]
            else:  # 对角相邻
                ypts = [(br1_coords[0]+br1_coords[2])/2, (br2_coords[0]+br2_coords[2])/2]
                zpts = [(br1_coords[1]+br1_coords[3])/2, (br2_coords[1]+br2_coords[3])/2]
            h_excep_line = ax.plot(ypts, zpts, exceptioncolor, linewidth=1, tag='h_excep')
            plt.setp(h_excep_line, visible=False)
            h_excep.extend(h_excep_line)

    # -------------------------- 17. 存储UserData（供剖面提取）--------------------------
    D = {
        'REGRHO': np.full(REGY.shape[1], np.nan),
        'REGY': REGY[:2, :],  # 水平边界
        'REGZ': REGZ[[0, 2], :],  # 垂直边界
        'MESHY': sumy,
        'MESHZ': sumz
    }
    # 填充有效电阻率数据（保持原逻辑不变）
    valid_fb_idx = freebrick[~np.isnan(freebrick)].astype(int) - 1
    D['REGRHO'][valid_fb_idx] = np.array(nParamValues)[~np.isnan(freebrick)]

    h_mod.canvas.set_window_title(f"{sF + sX} ({datdes})")

    # -------------------------- 关键修改：绑定数据到当前图形对象 --------------------------
    # 1. 获取当前图形对象（plt.gcf() = get current figure）
    current_fig = plt.gcf()
    # 2. 给图形对象添加自定义属性（如"user_data"），存储字典D
    current_fig.user_data = D

    # -------------------------- 18. 显示图像 --------------------------
    plt.tight_layout()
    plt.show()


def plotOccamIterMisfit(sFullFile):
    """完全复刻MATLAB plotOccamIterMisfit.m：迭代拟合差分析"""
    # -------------------------- 1. 解析迭代文件路径 --------------------------
    sPath, sName, sExt = os.path.split(sFullFile)
    # 提取最后一个迭代号（如ITER20.iter→20）
    ilast = int(''.join(filter(str.isdigit, sName[-4:])))  # 兼容2位/4位迭代号

    # -------------------------- 2. 读取所有迭代文件的misfit和roughness --------------------------
    misfit = np.zeros(ilast)
    roughness = np.zeros(ilast)
    for i in range(1, ilast+1):
        # 生成迭代文件名（如ITER01.iter）
        sIterFile = f"{sName[:-2]}{i:02d}{sExt}" if len(sName[-2:]) == 2 else f"{sName[:-4]}{i:04d}{sExt}"
        sIterFull = os.path.join(sPath, sIterFile)
        if os.path.exists(sIterFull):
            stIter, _ = readITER(sIterFull)
            misfit[i-1] = stIter['nMisfit']
            roughness[i-1] = stIter['nRoughness']

    # -------------------------- 3. 绘制迭代分析图（3个子图）--------------------------
    fig1 = plt.figure(figsize=(15, 12))
    # 子图1：Misfit vs 迭代次数
    ax1 = fig1.add_subplot(3, 1, 1)
    ax1.plot(range(1, ilast+1), misfit, '.-', color='darkred', linewidth=2, markersize=6)
    ax1.set_xlabel('Iteration Number', fontsize=11)
    ax1.set_ylabel('RMS Misfit', fontsize=11)
    ax1.set_title('RMS Misfit vs Iteration', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)

    # 子图2：Roughness vs 迭代次数
    ax2 = fig1.add_subplot(3, 1, 2)
    ax2.plot(range(1, ilast+1), roughness, '.-', color='darkblue', linewidth=2, markersize=6)
    ax2.set_xlabel('Iteration Number', fontsize=11)
    ax2.set_ylabel('Model Roughness', fontsize=11)
    ax2.set_title('Model Roughness vs Iteration', fontsize=12, fontweight='bold')
    ax2.set_yscale('log')  # 粗糙度对数刻度
    ax2.grid(True, alpha=0.3)

    ax3 = fig1.add_subplot(3, 1, 3)
    scatter = ax3.scatter(roughness, misfit, c=range(1, ilast+1), cmap='viridis', s=80, alpha=0.8)
    ax3.set_xlabel('Model Roughness', fontsize=11)
    ax3.set_ylabel('RMS Misfit', fontsize=11)
    ax3.set_title('RMS Misfit vs Model Roughness', fontsize=12, fontweight='bold')
    ax3.set_xscale('log')
    ax3.grid(True, alpha=0.3)
    cb = fig1.colorbar(scatter, ax=ax3)
    cb.set_label('Iteration Number', fontsize=10)

    # -------------------------- 4. 读取LogFile.logfile（复刻MATLAB逻辑）--------------------------
    lfile = 'LogFile.logfile'
    if not os.path.exists(lfile):
        plt.show()
        return

    fid = open(lfile, 'r', encoding='utf-8')
    stOCC = []  # 对应MATLAB的stOCC结构体数组
    misfit_buf = []
    mu_buf = []
    iter_current = 1  # 当前迭代号

    while True:
        line = fid.readline()
        if not line:  # 对应MATLAB的line==-1
            break

        # 遇到ITERATION行：保存上一迭代数据，更新当前迭代号
        if 'ITERATION' in line:
            # 保存上一迭代（若有数据）
            if misfit_buf and mu_buf:
                stOCC.append({'misfit': np.array(misfit_buf), 'mu': np.array(mu_buf)})
            # 提取当前迭代号（MATLAB: iter = sscanf(line,' ** ITERATION      %i   **')）
            import re
            iter_match = re.search(r'ITERATION\s+(\d+)\s+', line)
            if iter_match:
                iter_current = int(iter_match.group(1))
            misfit_buf = []
            mu_buf = []

        elif 'TOFMU' in line:
            # MATLAB: temp = sscanf(line,' TOFMU: MISFIT =   %g  AMU =   %g')
            tofmu_match = re.search(r'TOFMU: MISFIT =\s+(\S+)\s+AMU =\s+(\S+)', line)
            if tofmu_match:
                misfit_val = float(tofmu_match.group(1))
                mu_val = float(tofmu_match.group(2))
                misfit_buf.append(misfit_val)
                mu_buf.append(mu_val)

    # 保存最后一个迭代的数据
    if misfit_buf and mu_buf:
        stOCC.append({'misfit': np.array(misfit_buf), 'mu': np.array(mu_buf)})
    fid.close()

    # -------------------------- 5. 绘制Misfit vs Lagrange multiplier（复刻MATLAB逻辑）--------------------------
    fig2 = plt.figure(figsize=(12, 8))
    ax4 = fig2.add_subplot(111)

    # 每个迭代绘制一条曲线（按mu排序）
    for i in range(len(stOCC)):
        mu = stOCC[i]['mu']
        misfit = stOCC[i]['misfit']
        # 复刻MATLAB [y isort] = sort(stOCC(i).mu); plot(mu(isort), misfit(isort))
        isort = np.argsort(mu)
        ax4.plot(mu[isort], misfit[isort], '.-', linewidth=2, markersize=6, label=f'Iteration {i + 1}')

    ax4.set_xlabel('Mu (Lagrange Multiplier)', fontsize=11)
    ax4.set_ylabel('Misfit', fontsize=11)
    ax4.set_title('Misfit vs Lagrange multiplier for Occam2DMT iterations', fontsize=12, fontweight='bold')
    ax4.legend(title='Iteration', fontsize=10, title_fontsize=10)
    ax4.grid(True, alpha=0.3)
    ax4.set_xscale('log')  # Mu常用对数刻度（复刻MATLAB默认逻辑）

    plt.tight_layout()
    plt.show()


def ExtractOccam2DMTProfile(h_mod):
    if not hasattr(h_mod, 'UserData') or not h_mod.UserData:
        raise ValueError("错误：未找到模型数据（UserData为空）")
    data = h_mod.UserData
    regy = data.get('REGY', np.array([]))
    regz = data.get('REGZ', np.array([]))
    if regy.size == 0 or regz.size == 0:
        raise ValueError("错误：UserData中REGY/REGZ数据为空")
        return
    D = h_mod.UserData
    REGRHO = D['REGRHO']
    REGY = D['REGY']  # 水平边界：REGY(1,:)=左，REGY(2,:)=右
    REGZ = D['REGZ']  # 垂直边界：REGZ(1,:)=上，REGZ(2,:)=下
    MESHY = D['MESHY']
    MESHZ = D['MESHZ']

    # -------------------------- 2. 弹出输入框（复刻MATLAB inputdlg）--------------------------
    root = tk.Tk()
    root.withdraw()
    y_input = askstring(
        title='Profile Extractor',
        prompt='Input single y ( y0 ) or range ( y0:dy:y1) in km'
    )
    if not y_input or y_input.strip() == '':
        return

    # -------------------------- 3. 解析y输入（复刻MATLAB eval(y)）--------------------------
    try:
        if ':' in y_input:
            parts = y_input.strip().split(':')
            if len(parts) == 3:
                y0 = float(parts[0])
                dy = float(parts[1])
                y1 = float(parts[2])
                y = np.arange(y0, y1 + dy/2, dy)  # 包含终点
            else:
                print("错误：范围格式应为 y0:dy:y1（如0:1:10）")
                return
        else:
            y = np.array([float(y_input.strip())])
    except Exception as e:
        print(f"错误：输入解析失败：{e}")
        return
    ny = len(y)

    # -------------------------- 4. 提取并绘制剖面（复刻MATLAB逻辑）--------------------------
    fig_profile = plt.figure(figsize=(12, 10))
    ax_profile = fig_profile.add_subplot(111)

    # 定义颜色循环（与MATLAB一致：蓝→绿→红→青→品红→黄→黑，然后虚线、点线）
    cc = [
        'b-', 'g-', 'r-', 'c-', 'm-', 'y-', 'k-',
        'b:', 'g:', 'r:', 'c:', 'm:', 'y:', 'k:',
        'b-.', 'g-.', 'r-.', 'c-.', 'm-.', 'y-.', 'k-.'
    ]
    hl = []  # 图例句柄

    for i in range(ny):
        yi = y[i]
        ii = np.where((REGY[0, :] <= yi) & (REGY[1, :] >= yi))[0]
        if len(ii) == 0:
            print(f"警告：y={yi}km 超出模型水平范围")
            continue

        rho_vals = 10 ** REGRHO[ii]  # 从log10转换为原始电阻率
        z_top = REGZ[0, ii]          # 层顶部深度
        z_bottom = REGZ[1, ii]       # 层底部深度

        for j in range(len(ii)):
            line = ax_profile.semilogx(
                [rho_vals[j], rho_vals[j]],
                [z_top[j], z_bottom[j]],
                cc[i % len(cc)],
                linewidth=2
            )
            if j == 0:  # 只取第一个线段的句柄用于图例
                hl.append(line[0])

        if len(ii) > 1:
            ax_profile.semilogx(
                [rho_vals[:-1], rho_vals[1:]],
                [z_bottom[:-1], z_top[1:]],
                cc[i % len(cc)],
                linewidth=2
            )

    # -------------------------- 5. 设置剖面图像属性（与MATLAB一致）--------------------------
    ax_profile.set_xlabel('Resistivity (ohm-m)', fontsize=12)
    ax_profile.set_ylabel('Depth (km)', fontsize=12)
    ax_profile.set_title('Vertical Resistivity Profiles', fontsize=14, fontweight='bold')
    ax_profile.invert_yaxis()  # 深度向上为正（复刻MATLAB axis ij）
    ax_profile.grid(True, alpha=0.3)

    # 添加图例（对应每个y值）
    if hl:
        legend_labels = [f'y = {yi:.2f} km' for yi in y]
        ax_profile.legend(hl, legend_labels, fontsize=10, loc='best')

    # -------------------------- 6. 可选：绘制积分电阻剖面（复刻MATLAB注释部分）--------------------------
    # 若需要启用，取消注释下方代码
    # fig_integral = plt.figure(figsize=(12, 10))
    # ax_integral = fig_integral.add_subplot(111)
    # for i in range(ny):
    #     yi = y[i]
    #     ii = np.where((REGY[0, :] <= yi) & (REGY[1, :] >= yi))[0]
    #     if len(ii) == 0:
    #         continue
    #     # 计算积分电阻（单位：ohm，深度转换为米）
    #     rho_vals = 10 ** REGRHO[ii]
    #     z_thickness = np.abs(z_bottom - z_top) * 1000  # km→m
    #     integral_res = np.cumsum(rho_vals * z_thickness)
    #     z_mid = (z_top + z_bottom) / 2  # 层中点深度
    #     # 绘制积分电阻
    #     ax_integral.semilogx(integral_res, z_mid, cc[i % len(cc)], linewidth=2, label=f'y = {yi:.2f} km')
    # ax_integral.set_xlabel('Integrated Resistance (ohm)', fontsize=12)
    # ax_integral.set_ylabel('Depth (km)', fontsize=12)
    # ax_integral.set_title('Integrated Resistance Profiles', fontsize=14, fontweight='bold')
    # ax_integral.invert_yaxis()
    # ax_integral.legend(fontsize=10)
    # ax_integral.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def plotOccam2DMTPseudo(varargin):
    """完全复刻MATLAB plotOccam2DMTPseudo.m：TE/TM拟断面图"""
    # -------------------------- 1. 解析输入参数（复刻MATLAB varargin）--------------------------
    useperiods = 'yes'
    usesitepos = 'yes'
    posoffset = []
    lomit = 'yes'
    rholims = []
    phslims = []
    reslims = [-5, 5]  # 残差默认范围

    # 输入参数处理（优先用户输入，否则弹窗选择）
    sIterFile = ''
    if len(varargin) >= 1 and os.path.exists(varargin[0]):
        sIterFile = varargin[0]
    else:
        root = tk.Tk()
        root.withdraw()
        from tkinter.filedialog import askopenfilename
        sIterFile = askopenfilename(
            title='Select Iteration File:',
            filetypes=[('Iteration files', '*.iter'), ('All files', '*.*')]
        )
        if not sIterFile:
            return

    # -------------------------- 2. 读取.iter/.data/.resp文件 --------------------------
    stIter, _ = readITER(sIterFile)
    sPath, sName, sExt = os.path.split(sIterFile)
    data_file = os.path.join(sPath, stIter['sDataFile'])
    if sName[:4].upper() == 'ITER':
        resp_file = os.path.join(sPath, f"RESP{sName[-2:]}.resp")
    else:
        resp_file = os.path.join(sPath, f"{sName}.resp")
    if not os.path.exists(resp_file):
        print(f"错误：响应文件{resp_file}不存在")
        return

    _, datdes, nsites, sites, offsts, nfre, freqs, _, DATA = readDATA(data_file)
    resp_data = []
    with open(resp_file, 'r', encoding='utf-8') as f:
        for line in f:
            parts = list(map(float, line.strip().split()))
            if len(parts) >= 6:
                resp_data.append({
                    'site': int(parts[0]), 'freq': int(parts[1]), 'type': int(parts[2]),
                    'data': parts[3], 'resp': parts[4], 'residual': parts[5]
                })
    resp_df = pd.DataFrame(resp_data)  # 用pandas便于筛选（兼容Python3.6）

    # -------------------------- 3. 初始化数据矩阵（与MATLAB一致，NaN填充空值）--------------------------
    DTMr = np.full((nfre + 1, nsites + 1), np.nan)  # TM视电阻率（数据）
    DTMp = np.full_like(DTMr, np.nan)              # TM相位（数据）
    RTMr = np.full_like(DTMr, np.nan)              # TM视电阻率（响应）
    RTMp = np.full_like(DTMr, np.nan)              # TM相位（响应）
    MTMr = np.full_like(DTMr, np.nan)              # TM视电阻率（模型）
    MTMp = np.full_like(DTMr, np.nan)              # TM相位（模型）
    DTEr = np.full_like(DTMr, np.nan)
    DTEp = np.full_like(DTMr, np.nan)
    RTEr = np.full_like(DTMr, np.nan)
    RTEp = np.full_like(DTMr, np.nan)
    MTEr = np.full_like(DTMr, np.nan)
    MTEp = np.full_like(DTMr, np.nan)

    freqs = np.append(freqs, freqs[-1])
    offsts = np.append(offsts, offsts[-1])

    # -------------------------- 4. 填充数据（按TE/TM模式筛选）--------------------------
    for site in range(1, nsites + 1):
        resp_site = resp_df[resp_df['site'] == site]
        # 筛选该测站的观测误差（用于过滤坏数据）
        data_site_err = DATA[DATA[:, 0] == site, 4]  # DATA第5列是ERROR

        tm_rho_resp = resp_site[resp_site['type'] == 5]
        if len(tm_rho_resp) > 0:
            for _, row in tm_rho_resp.iterrows():
                freq_idx = int(row['freq']) - 1  # 1-based→0-based
                site_idx = site - 1
                if lomit == 'yes' and data_site_err[freq_idx] >= 999:
                    continue
                DTMr[freq_idx, site_idx] = row['data']
                MTMr[freq_idx, site_idx] = row['resp']
                RTMr[freq_idx, site_idx] = row['residual']
        tm_phi_resp = resp_site[resp_site['type'] == 6]
        if len(tm_phi_resp) > 0:
            for _, row in tm_phi_resp.iterrows():
                freq_idx = int(row['freq']) - 1
                site_idx = site - 1
                if lomit == 'yes' and data_site_err[freq_idx] >= 999:
                    continue
                DTMp[freq_idx, site_idx] = row['data']
                MTMp[freq_idx, site_idx] = row['resp']
                RTMp[freq_idx, site_idx] = row['residual']

        te_rho_resp = resp_site[resp_site['type'] == 1]
        if len(te_rho_resp) > 0:
            for _, row in te_rho_resp.iterrows():
                freq_idx = int(row['freq']) - 1
                site_idx = site - 1
                if lomit == 'yes' and data_site_err[freq_idx] >= 999:
                    continue
                DTEr[freq_idx, site_idx] = row['data']
                MTEr[freq_idx, site_idx] = row['resp']
                RTEr[freq_idx, site_idx] = row['residual']
        te_phi_resp = resp_site[resp_site['type'] == 2]
        if len(te_phi_resp) > 0:
            for _, row in te_phi_resp.iterrows():
                freq_idx = int(row['freq']) - 1
                site_idx = site - 1
                if lomit == 'yes' and data_site_err[freq_idx] >= 999:
                    continue
                DTEp[freq_idx, site_idx] = row['data']
                MTEp[freq_idx, site_idx] = row['resp']
                RTEp[freq_idx, site_idx] = row['residual']

    # -------------------------- 5. 绘制拟断面图（2×3子图，复刻MATLAB plot2Dpseudo2x3cols）--------------------------
    if useperiods == 'yes':
        y_pos = np.log10(1 / freqs)  # 周期（log10）
        y_label = 'log$_{10}$ Period (s)'
    else:
        y_pos = np.log10(freqs)      # 频率（log10）
        y_label = 'log$_{10}$ Frequency (Hz)'

    if usesitepos == 'yes':
        x_pos = offsts / 1000  # 测站位置（km）
        if posoffset:
            x_pos += posoffset
        x_label = 'Position (km)'
    else:
        x_pos = np.arange(1, nsites + 2)  # 测站编号
        x_label = 'Site #'

    # 定义标题
    dtit_tm = 'TM Data'
    dtit_te = 'TE Data'
    mtit = 'Model'
    rtit = 'Residual'

    # -------------------------- 5.1 绘制TM模式拟断面 --------------------------
    if not np.all(np.isnan(DTMr)) and not np.all(np.isnan(DTMp)):
        plot_2x3_pseudo(x_pos, y_pos, DTMr, DTMp, MTMr, MTMp, RTMr, RTMp,
                        x_label, y_label, dtit_tm, mtit, rtit, rholims, phslims, reslims)

    # -------------------------- 5.2 绘制TE模式拟断面 --------------------------
    if not np.all(np.isnan(DTEr)) and not np.all(np.isnan(DTEp)):
        plot_2x3_pseudo(x_pos, y_pos, DTEr, DTEp, MTEr, MTEp, RTEr, RTEp,
                        x_label, y_label, dtit_te, mtit, rtit, rholims, phslims, reslims)


def plot_2x3_pseudo(x_pos, y_pos, D_rho, D_phi, M_rho, M_phi, R_rho, R_phi,
                    x_label, y_label, dtit, mtit, rtit, rholims, phslims, reslims):
    """复刻MATLAB plot2Dpseudo2x3cols.m：绘制2×3拟断面子图"""
    fig = plt.figure(figsize=(18, 12))
    plt.colormap(plt.cm.flipud(plt.cm.viridis))

    # -------------------------- 子图1：数据视电阻率 --------------------------
    ax1 = fig.add_subplot(2, 3, 1)
    im1 = ax1.pcolor(x_pos, y_pos, D_rho, shading='flat')
    ax1.set_xlabel(x_label, fontsize=11)
    ax1.set_ylabel(y_label, fontsize=11)
    ax1.set_title(dtit, fontsize=12, fontweight='bold')
    plt.colorbar(im1, ax=ax1)
    ax1.invert_yaxis()  # 周期从大到小（复刻MATLAB逻辑）

    # -------------------------- 子图2：模型视电阻率 --------------------------
    ax2 = fig.add_subplot(2, 3, 2)
    im2 = ax2.pcolor(x_pos, y_pos, M_rho, shading='flat')
    ax2.set_xlabel(x_label, fontsize=11)
    ax2.set_ylabel(y_label, fontsize=11)
    ax2.set_title(mtit, fontsize=12, fontweight='bold')
    plt.colorbar(im2, ax=ax2)
    ax2.invert_yaxis()

    if not rholims:
        d_lims = ax1.get_position().get_points()
        m_lims = ax2.get_position().get_points()
        rholims = [min(d_lims[0, 1], m_lims[0, 1]), max(d_lims[1, 1], m_lims[1, 1])]
    ax1.set_clim(rholims)
    ax2.set_clim(rholims)

    # -------------------------- 子图3：视电阻率残差 --------------------------
    ax3 = fig.add_subplot(2, 3, 3)
    im3 = ax3.pcolor(x_pos, y_pos, R_rho, shading='flat', cmap=plt.cm.RdBu_r)
    ax3.set_xlabel(x_label, fontsize=11)
    ax3.set_ylabel(y_label, fontsize=11)
    ax3.set_title(rtit, fontsize=12, fontweight='bold')
    ax3.set_clim(reslims)
    plt.colorbar(im3, ax=ax3)
    ax3.invert_yaxis()

    # -------------------------- 子图4：数据相位 --------------------------
    ax4 = fig.add_subplot(2, 3, 4)
    im4 = ax4.pcolor(x_pos, y_pos, D_phi, shading='flat', cmap=plt.cm.jet)
    ax4.set_xlabel(x_label, fontsize=11)
    ax4.set_ylabel(y_label, fontsize=11)
    ax4.set_title('Phase', fontsize=12, fontweight='bold')
    plt.colorbar(im4, ax=ax4)
    ax4.invert_yaxis()

    # -------------------------- 子图5：模型相位 --------------------------
    ax5 = fig.add_subplot(2, 3, 5)
    im5 = ax5.pcolor(x_pos, y_pos, M_phi, shading='flat', cmap=plt.cm.jet)
    ax5.set_xlabel(x_label, fontsize=11)
    ax5.set_ylabel(y_label, fontsize=11)
    plt.colorbar(im5, ax=ax5)
    ax5.invert_yaxis()

    if not phslims:
        d_phi_lims = ax4.get_position().get_points()
        m_phi_lims = ax5.get_position().get_points()
        phslims = [min(d_phi_lims[0, 1], m_phi_lims[0, 1]), max(d_phi_lims[1, 1], m_phi_lims[1, 1])]
    ax4.set_clim(phslims)
    ax5.set_clim(phslims)

    # -------------------------- 子图6：相位残差 --------------------------
    ax6 = fig.add_subplot(2, 3, 6)
    im6 = ax6.pcolor(x_pos, y_pos, R_phi, shading='flat', cmap=plt.cm.RdBu_r)
    ax6.set_xlabel(x_label, fontsize=11)
    ax6.set_ylabel(y_label, fontsize=11)
    ax6.set_clim(reslims)
    plt.colorbar(im6, ax=ax6)
    ax6.invert_yaxis()

    plt.tight_layout()
    plt.show()


def plotOccam2DMTResponse(varargin):
    """完全复刻MATLAB plotOccam2DMTResponse.m：单测站数据-响应对比"""
    # -------------------------- 1. 读取响应文件（复刻MATLAB逻辑）--------------------------
    RESP = []
    if len(varargin) >= 1 and os.path.exists(varargin[0]):
        resp_file = varargin[0]
        with open(resp_file, 'r', encoding='utf-8') as f:
            for line in f:
                RESP.append(list(map(float, line.strip().split())))
        RESP = np.array(RESP)
    else:
        root = tk.Tk()
        root.withdraw()
        from tkinter.filedialog import askopenfilename
        resp_file = askopenfilename(title='Select OCCAM2DMT Model Response File:')
        if not resp_file:
            return
        with open(resp_file, 'r', encoding='utf-8') as f:
            for line in f:
                RESP.append(list(map(float, line.strip().split())))
        RESP = np.array(RESP)

    # -------------------------- 2. 读取数据文件 --------------------------
    data_file = ''
    if len(varargin) >= 2 and os.path.exists(varargin[1]):
        data_file = varargin[1]
    else:
        root = tk.Tk()
        root.withdraw()
        from tkinter.filedialog import askopenfilename
        data_file = askopenfilename(title='Select OCCAM DATA file to plot:')
        if not data_file:
            return

    _, datdes, nsites, sites, offsts, nfre, freqs, _, DATA = readDATA(data_file)
    freqs = np.array(freqs)
    periods = 1 / freqs  # 周期（s）

    # -------------------------- 3. 创建总窗口（复刻MATLAB多窗口逻辑）--------------------------
    h_all = plt.figure(figsize=(nsites * 2, 8))
    h_all.canvas.set_window_title('All Sites Response Comparison')
    h_all_resid = plt.figure(figsize=(nsites * 2, 8))
    h_all_resid.canvas.set_window_title('All Sites Residuals')

    # -------------------------- 4. 遍历每个测站绘制 --------------------------
    hlast = None  # 用于堆叠窗口
    for site in range(1, nsites + 1):
        site_data = DATA[DATA[:, 0] == site, :]
        site_resp = RESP[RESP[:, 0] == site, :]
        if len(site_data) == 0 or len(site_resp) == 0:
            continue

        # -------------------------- 4.1 提取TE/TM数据（复刻MATLAB逻辑）--------------------------
        iTMr = site_data[:, 2] == 5
        DTMr = np.column_stack([10 ** site_data[iTMr, 3], site_data[iTMr, 4]])  # 数据（ρ，误差）
        TTMr = periods[site_data[iTMr, 1].astype(int) - 1]  # 周期
        DTMr[:, 1] = DTMr[:, 1] * DTMr[:, 0] / 0.434  # 误差转换（log→线性）

        iTMp = site_data[:, 2] == 6
        DTMp = site_data[iTMp, 3:5]  # 相位（数据，误差）
        TTMp = periods[site_data[iTMp, 1].astype(int) - 1]

        iTEr = site_data[:, 2] == 1
        DTEr = np.column_stack([10 ** site_data[iTEr, 3], site_data[iTEr, 4]])
        TTEr = periods[site_data[iTEr, 1].astype(int) - 1]
        DTEr[:, 1] = DTEr[:, 1] * DTEr[:, 0] / 0.434

        iTEp = site_data[:, 2] == 2
        DTEp = site_data[iTEp, 3:5]
        TTEp = periods[site_data[iTEp, 1].astype(int) - 1]

        iTMr_resp = site_resp[:, 2] == 5
        RTMr = 10 ** site_resp[iTMr_resp, 4]  # 模型视电阻率
        TMRres = site_resp[iTMr_resp, 5]      # 视电阻率残差

        iTMp_resp = site_resp[:, 2] == 6
        RTMp = site_resp[iTMp_resp, 4]        # 模型相位
        TMPres = site_resp[iTMp_resp, 5]      # 相位残差

        iTEr_resp = site_resp[:, 2] == 1
        RTEr = 10 ** site_resp[iTEr_resp, 4]
        TERres = site_resp[iTEr_resp, 5]

        iTEp_resp = site_resp[:, 2] == 2
        RTEp = site_resp[iTEp_resp, 4]
        TEPres = site_resp[iTEp_resp, 5]

        # -------------------------- 4.2 绘制单个测站窗口（复刻MATLAB getStackedFig）--------------------------
        if hlast is not None:
            plt.figure(hlast)
        hlast = getStackedFig(nSize=(800, 600))
        plt.figure(hlast)
        plt.clf()

        # 子图1：视电阻率（双对数坐标）
        ax_rho = plt.subplot(2, 1, 1)
        if len(DTMr) > 0:
            xb, yb = err_log(TTMr, DTMr[:, 0], DTMr[:, 1], 'XLOG', lims=[TTMr.min()/2, TTMr.max()*2, 0.1, 1e5])
            ax_rho.loglog(xb, yb, 'r-', linewidth=1)
            ax_rho.loglog(TTMr, DTMr[:, 0], 'rx', markersize=6, label='TM Data')
        if len(DTEr) > 0:
            xb, yb = err_log(TTEr, DTEr[:, 0], DTEr[:, 1], 'XLOG', lims=[TTEr.min()/2, TTEr.max()*2, 0.1, 1e5])
            ax_rho.loglog(xb, yb, 'g-', linewidth=1)
            ax_rho.loglog(TTEr, DTEr[:, 0], 'go', markersize=6, label='TE Data')
        if len(RTMr) > 0:
            ax_rho.loglog(TTMr, RTMr, 'r-', linewidth=2, label='TM Model')
        if len(RTEr) > 0:
            ax_rho.loglog(TTEr, RTEr, 'g-', linewidth=2, label='TE Model')
        ax_rho.set_xlabel('Period (s)', fontsize=11)
        ax_rho.set_ylabel('Apparent Resistivity (Ω·m)', fontsize=11)
        ax_rho.set_title(f'{sites[site-1]} - Apparent Resistivity', fontsize=12, fontweight='bold')
        ax_rho.legend(fontsize=10)
        ax_rho.grid(True, alpha=0.3)

        # 子图2：相位（半对数坐标）
        ax_phi = plt.subplot(2, 1, 2)
        if len(DTMp) > 0:
            xb, yb = err_log(TTMp, DTMp[:, 0], DTMp[:, 1], 'XLOG', lims=[TTMp.min()/2, TTMp.max()*2, -20, 110])
            ax_phi.semilogx(xb, yb, 'r-', linewidth=1)
            ax_phi.semilogx(TTMp, DTMp[:, 0], 'rx', markersize=6, label='TM Data')
        if len(DTEp) > 0:
            xb, yb = err_log(TTEp, DTEp[:, 0], DTEp[:, 1], 'XLOG', lims=[TTEp.min()/2, TTEp.max()*2, -20, 110])
            ax_phi.semilogx(xb, yb, 'g-', linewidth=1)
            ax_phi.semilogx(TTEp, DTEp[:, 0], 'go', markersize=6, label='TE Data')
        if len(RTMp) > 0:
            ax_phi.semilogx(TTMp, RTMp, 'r-', linewidth=2, label='TM Model')
        if len(RTEp) > 0:
            ax_phi.semilogx(TTEp, RTEp, 'g-', linewidth=2, label='TE Model')
        ax_phi.set_xlabel('Period (s)', fontsize=11)
        ax_phi.set_ylabel('Phase (°)', fontsize=11)
        ax_phi.set_title(f'{sites[site-1]} - Phase', fontsize=12, fontweight='bold')
        ax_phi.legend(fontsize=10)
        ax_phi.grid(True, alpha=0.3)
        ax_phi.set_yticks([0, 30, 60, 90])  # 相位刻度与MATLAB一致

        # -------------------------- 4.3 绘制综合图（所有测站）--------------------------
        plt.figure(h_all)
        ax_all_rho = plt.subplot(2, nsites, site) if site <= nsites//2 else plt.subplot(2, nsites, site + nsites//2)
        if len(DTMr) > 0:
            ax_all_rho.loglog(TTMr, DTMr[:, 0], 'rx', markersize=4)
            ax_all_rho.loglog(TTMr, RTMr, 'r-', linewidth=1.5)
        if len(DTEr) > 0:
            ax_all_rho.loglog(TTEr, DTEr[:, 0], 'go', markersize=4)
            ax_all_rho.loglog(TTEr, RTEr, 'g-', linewidth=1.5)
        ax_all_rho.set_title(sites[site-1], fontsize=9)
        ax_all_rho.grid(True, alpha=0.3)
        if site == 1:
            ax_all_rho.set_ylabel('Apparent Resistivity (Ω·m)', fontsize=10)

        plt.figure(h_all_resid)
        ax_all_res = plt.subplot(2, nsites, site) if site <= nsites//2 else plt.subplot(2, nsites, site + nsites//2)
        if len(TMRres) > 0:
            ax_all_res.semilogx(TTMr, TMRres, 'r.-', markersize=4, linewidth=1)
        if len(TERres) > 0:
            ax_all_res.semilogx(TTEr, TERres, 'g.-', markersize=4, linewidth=1)
        ax_all_res.set_title(sites[site-1], fontsize=9)
        ax_all_res.grid(True, alpha=0.3)
        ax_all_res.set_ylim(-5, 5)
        if site == 1:
            ax_all_res.set_ylabel('Normalized Residual', fontsize=10)

    # -------------------------- 5. 显示所有窗口 --------------------------
    plt.figure(h_all)
    plt.suptitle('All Sites Apparent Resistivity Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])  # 留出标题空间

    plt.figure(h_all_resid)
    plt.suptitle('All Sites Residuals', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    plt.show()


if __name__ == "__main__":
    # -------------------------- 1. 复刻plotOccam2DMT.m调用（示例）--------------------------
    plotOccam2DMT("startup.iter")
    # 方式2：显示最后一个迭代
    # plotOccam2DMT("lastiter")
    # 方式3：带参数（如指定caxis）
    # plotOccam2DMT("startup.iter", "caxis", [0, 4])

    # -------------------------- 2. 复刻plotOccamIterMisfit.m调用 --------------------------
    # plotOccamIterMisfit("startup.iter")

    # -------------------------- 3. 复刻ExtractOccam2DMTProfile.m调用（需先运行plotOccam2DMT）--------------------------
    # 先运行plotOccam2DMT，再调用：
    # if plt.get_fignums():
    #     ExtractOccam2DMTProfile(plt.gcf())

    # -------------------------- 4. 复刻plotOccam2DMTPseudo.m调用 --------------------------
    # plotOccam2DMTPseudo("startup.iter")

    # -------------------------- 5. 复刻plotOccam2DMTResponse.m调用 --------------------------
    # plotOccam2DMTResponse("RESP01.resp", "Fwd_test.fwd")
