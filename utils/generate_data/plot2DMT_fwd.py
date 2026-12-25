import os

import matplotlib.pyplot as plt
import matplotlib.widgets as widgets
import pandas as pd
import numpy as np
from matplotlib.gridspec import GridSpec
import tkinter as tk
from tkinter import filedialog

# 导入统一坐标配置模块
import coordinate_config as coord


# -------------------------- 全局中文显示设置（解决中文乱码）--------------------------
plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei', 'SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示为方块的问题


def read_fwd_data(fwd_file_path):
    """数据解析函数（不变，确保正确读取点位、偏移量、频率和数据）"""
    site_names = []       # 点位名称（M50、M40...）
    offsets = []          # 点位偏移量（单位：m）
    frequencies = []      # 频率列表（单位：Hz）
    data_list = []        # 数据行（SITE, FREQ, TYPE, DATUM, ERROR）

    with open(fwd_file_path, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f if line.strip()]
        line_idx = 0
        n_lines = len(lines)

        while line_idx < n_lines:
            if lines[line_idx].startswith('SITES:'):
                n_sites = int(lines[line_idx].split()[1])
                line_idx += 1
                site_names = lines[line_idx:line_idx + n_sites]
                line_idx += n_sites
                break
            line_idx += 1

        while line_idx < n_lines:
            if lines[line_idx].startswith('OFFSETS (M):'):
                line_idx += 1
                while len(offsets) < n_sites:
                    offsets.extend(map(float, lines[line_idx].split()))
                    line_idx += 1
                break
            line_idx += 1

        while line_idx < n_lines:
            if lines[line_idx].startswith('FREQUENCIES:'):
                n_freqs = int(lines[line_idx].split()[1])
                line_idx += 1
                while len(frequencies) < n_freqs:
                    freq_vals = [float(val.replace('E-0', 'e-')) for val in lines[line_idx].split()]
                    frequencies.extend(freq_vals)
                    line_idx += 1
                break
            line_idx += 1

        while line_idx < n_lines:
            if lines[line_idx].startswith('DATA BLOCKS:'):
                line_idx += 1
                if 'SITE' in lines[line_idx]:
                    line_idx += 1
                while line_idx < n_lines and not lines[line_idx].startswith('FORMAT'):
                    parts = lines[line_idx].split()
                    if len(parts) == 5:
                        site = int(parts[0])
                        freq = int(parts[1])
                        type_ = int(parts[2])
                        datum = float(parts[3])
                        error = float(parts[4])
                        data_list.append([site, freq, type_, datum, error])
                    line_idx += 1
                break
            line_idx += 1

    data_df = pd.DataFrame(
        data_list,
        columns=['SITE', 'FREQ', 'TYPE', 'DATUM', 'ERROR']
    )

    return site_names, offsets, frequencies, data_df


def plot_fwd_interactive(fwd_file_path=None):
    """交互式绘图：仅保留「点位分布图」和「点击联动的曲线」，模式用复选框选择"""
    if fwd_file_path is None:
        root = tk.Tk()
        root.withdraw()  # 隐藏主窗口

        fwd_file_path = filedialog.askopenfilename(
            title="选择FWD文件",
            filetypes=[("FWD files", "*.fwd"), ("All files", "*.*")]
        )

        root.destroy()

        if not fwd_file_path:
            print("未选择文件，程序退出")
            return

    site_names, offsets, frequencies, data_df = read_fwd_data(fwd_file_path)
    n_sites = len(site_names)
    
    offsets_km = [offset / 1000.0 for offset in offsets]
    n_freqs = len(frequencies)
    selected_site = [site_names[0]]  # 存储当前选中的点位（初始为第一个）

    fig = plt.figure(figsize=(15, 10))
    fig.canvas.manager.set_window_title(f"MT正演数据查看 - {os.path.abspath(fwd_file_path)}")
    gs = GridSpec(
        nrows=2, ncols=3,  # 2行3列：左1列点位图，中2列曲线，右0.8列复选框
        height_ratios=[1, 1],  # 上下两行等高（视电阻率、相位曲线各占1行）
        width_ratios=[2, 2, 0.8],  # 列宽比例：点位图1，曲线2，复选框0.8
        hspace=0.3, wspace=0.4  # 间距调整，避免拥挤
    )

    ax_site_pos = fig.add_subplot(gs[0, 0:2])  # 点位分布图（左列，占2行）
    ax_rho = fig.add_subplot(gs[1, 0])         # 视电阻率曲线（右上，中列）
    ax_phase = fig.add_subplot(gs[1, 1])       # 相位曲线（右下，中列）
    ax_checkbox = fig.add_subplot(gs[0, 2])    # 模式复选框（右上，右列）

    # -------------------------- 3. 绘制点位分布图（核心交互区域）--------------------------
    initial_colors = ['red'] + ['darkblue'] * (n_sites - 1)

    site_scatter = ax_site_pos.scatter(
        offsets_km, [0] * n_sites,  # x=偏移量(km)，y固定为0（便于观察横向分布）
        s=180, c=initial_colors, alpha=0.8,
        picker=True, pickradius=12  # 点击检测（半径12像素，提高灵敏度）
    )

    # 标注点位名称（散点上方，避免遮挡）
    site_annotations = []  # 存储所有文本标注对象
    for i, (name, x) in enumerate(zip(site_names, offsets_km)):
        color = 'red' if i == 0 else 'black'  # 第一个点位名称用红色，其他用黑色
        annotation = ax_site_pos.annotate(
            name, (x, 0),
            xytext=(0, 12), textcoords='offset points',
            ha='center', va='bottom', fontsize=10, fontweight='bold',
            color=color  # 设置文本颜色
        )
        site_annotations.append(annotation)

    ax_site_pos.set_xlabel('偏移量 (km)', fontsize=12)
    ax_site_pos.set_ylabel('点位位置', fontsize=12)
    ax_site_pos.set_title('MT点位分布（点击点位查看曲线）', fontsize=13, fontweight='bold', pad=20)
    ax_site_pos.grid(True, alpha=0.3, linestyle='--')
    ax_site_pos.set_ylim(-6, 6)  # 限制y轴范围(km)，突出横向分布

    # -------------------------- 4. 模式复选框（勾选显示对应模式）--------------------------
    mode_labels = ['TE模式', 'TM模式']  # 复选框选项
    check_buttons = widgets.CheckButtons(
        ax=ax_checkbox,
        labels=mode_labels,
        actives=[True, True]  # 初始默认勾选两种模式
    )
    ax_checkbox.set_title('选择显示模式', fontsize=12, pad=15)  # 复选框标题
    ax_checkbox.tick_params(axis='both', which='both', bottom=False, left=False, labelbottom=False, labelleft=False)  # 隐藏坐标轴刻度

    # -------------------------- 新增：拟断面图按钮 --------------------------
    from matplotlib.widgets import Button
    ax_button = fig.add_axes([0.72, 0.1, 0.12, 0.05])  # 按钮位置 [left, bottom, width, height]
    pseudosection_button = Button(ax_button, '绘制拟断面图', color='lightblue', hovercolor='lightgreen')

    def plot_pseudosection(event):
        """绘制拟断面图函数"""
        fig_ps = plt.figure(figsize=(12, 10))
        fig_ps.canvas.manager.set_window_title(f"MT拟断面图 - {os.path.basename(fwd_file_path)}")

        ax_te_rho = fig_ps.add_subplot(4, 1, 1)  # TE视电阻率
        ax_tm_rho = fig_ps.add_subplot(4, 1, 2)  # TM视电阻率
        ax_te_phase = fig_ps.add_subplot(4, 1, 3)  # TE相位
        ax_tm_phase = fig_ps.add_subplot(4, 1, 4)  # TM相位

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

        x_min, x_max = min(offsets_km), max(offsets_km)
        y_min, y_max = min(frequencies), max(frequencies)

        xi = np.linspace(x_min, x_max, 1000)
        yi = np.linspace(y_min, y_max, 1000)
        XI, YI = np.meshgrid(xi, yi)

        X, Y = np.meshgrid(offsets_km, frequencies)

        def interpolate_data(data, method='linear'):
            """对数据进行插值"""
            from scipy.interpolate import griddata

            points = []
            values = []
            for i in range(data.shape[0]):
                for j in range(data.shape[1]):
                    if not np.isnan(data[i, j]):
                        points.append([X[i, j], Y[i, j]])
                        values.append(data[i, j])

            if not points:  # 如果没有有效数据点
                return np.full((100, 100), np.nan)

            return griddata(points, values, (XI, YI), method=method, fill_value=np.nan)

        te_rho_interp = interpolate_data(te_rho_data)
        tm_rho_interp = interpolate_data(tm_rho_data)
        te_phase_interp = interpolate_data(te_phase_data)
        tm_phase_interp = interpolate_data(tm_phase_data)

        im1 = ax_te_rho.pcolormesh(XI, YI, te_rho_interp, shading='auto', cmap='jet')
        ax_te_rho.set_yscale('log')
        ax_te_rho.set_ylabel('频率 (Hz)', fontsize=10)
        ax_te_rho.set_title('TE模式视电阻率拟断面图', fontsize=12, fontweight='bold')
        plt.colorbar(im1, ax=ax_te_rho, label='视电阻率 (Ω·m)')

        im2 = ax_tm_rho.pcolormesh(XI, YI, tm_rho_interp, shading='auto', cmap='jet')
        ax_tm_rho.set_yscale('log')
        ax_tm_rho.set_ylabel('频率 (Hz)', fontsize=10)
        ax_tm_rho.set_title('TM模式视电阻率拟断面图', fontsize=12, fontweight='bold')
        plt.colorbar(im2, ax=ax_tm_rho, label='视电阻率 (Ω·m)')

        im3 = ax_te_phase.pcolormesh(XI, YI, te_phase_interp, shading='auto', cmap='viridis')
        ax_te_phase.set_yscale('log')
        ax_te_phase.set_ylabel('频率 (Hz)', fontsize=10)
        ax_te_phase.set_title('TE模式相位拟断面图', fontsize=12, fontweight='bold')
        plt.colorbar(im3, ax=ax_te_phase, label='相位 (°)')

        im4 = ax_tm_phase.pcolormesh(XI, YI, tm_phase_interp, shading='auto', cmap='viridis')
        ax_tm_phase.set_yscale('log')
        ax_tm_phase.set_ylabel('频率 (Hz)', fontsize=10)
        ax_tm_phase.set_xlabel('偏移量 (km)', fontsize=10)
        ax_tm_phase.set_title('TM模式相位拟断面图', fontsize=12, fontweight='bold')
        plt.colorbar(im4, ax=ax_tm_phase, label='相位 (°)')

        plt.tight_layout()
        plt.show()

    pseudosection_button.on_clicked(plot_pseudosection)

    # -------------------------- 5. 曲线更新函数（核心逻辑）--------------------------
    def update_plots(target_site, checked_modes):
        """
        更新曲线：根据选中的点位和勾选的模式绘制曲线
        target_site：选中的点位名称
        checked_modes：勾选的模式列表（如['TE模式', 'TM模式']）
        """
        site_idx = site_names.index(target_site)
        site_data = data_df[data_df['SITE'] == (site_idx + 1)].copy()

        te_rho, te_rho_err, te_phase, te_phase_err = [], [], [], []
        tm_rho, tm_rho_err, tm_phase, tm_phase_err = [], [], [], []

        # 按频率顺序提取数据（FREQ是1-based，对应频率列表顺序）
        for freq_num in range(1, n_freqs + 1):
            freq_data = site_data[site_data['FREQ'] == freq_num]
            te_rho_row = freq_data[freq_data['TYPE'] == 1]
            te_rho.append(te_rho_row['DATUM'].values[0] if not te_rho_row.empty else np.nan)
            te_rho_err.append(te_rho_row['ERROR'].values[0] if not te_rho_row.empty else np.nan)
            te_phase_row = freq_data[freq_data['TYPE'] == 2]
            te_phase.append(te_phase_row['DATUM'].values[0] if not te_phase_row.empty else np.nan)
            te_phase_err.append(te_phase_row['ERROR'].values[0] if not te_phase_row.empty else np.nan)
            tm_rho_row = freq_data[freq_data['TYPE'] == 5]
            tm_rho.append(tm_rho_row['DATUM'].values[0] if not tm_rho_row.empty else np.nan)
            tm_rho_err.append(tm_rho_row['ERROR'].values[0] if not tm_rho_row.empty else np.nan)
            tm_phase_row = freq_data[freq_data['TYPE'] == 6]
            tm_phase.append(tm_phase_row['DATUM'].values[0] if not tm_phase_row.empty else np.nan)
            tm_phase_err.append(tm_phase_row['ERROR'].values[0] if not tm_phase_row.empty else np.nan)

        # -------------------------- 5.1 更新视电阻率曲线 --------------------------
        ax_rho.clear()
        ax_rho.set_xscale('log')  # 频率轴对数刻度（MT数据标准）
        ax_rho.set_xlabel('频率 (Hz)', fontsize=12)
        ax_rho.set_ylabel('视电阻率 (Ω·m)', fontsize=12)
        ax_rho.set_title(f'{target_site} 视电阻率曲线', fontsize=13, fontweight='bold', pad=15)
        ax_rho.grid(True, alpha=0.3, linestyle='--')

        if 'TE模式' in checked_modes:
            ax_rho.errorbar(
                frequencies, te_rho, yerr=te_rho_err,
                label='TE模式', fmt='-o', color='#D62728', capsize=4, markersize=5, linewidth=1.5
            )
        if 'TM模式' in checked_modes:
            ax_rho.errorbar(
                frequencies, tm_rho, yerr=tm_rho_err,
                label='TM模式', fmt='-s', color='#2CA02C', capsize=4, markersize=5, linewidth=1.5
            )
        if checked_modes:  # 有勾选模式才显示图例
            ax_rho.legend(fontsize=11, loc='best')

        # -------------------------- 5.2 更新相位曲线 --------------------------
        ax_phase.clear()
        ax_phase.set_xscale('log')
        ax_phase.set_xlabel('频率 (Hz)', fontsize=12)
        ax_phase.set_ylabel('相位 (°)', fontsize=12)
        ax_phase.set_title(f'{target_site} 相位曲线', fontsize=13, fontweight='bold', pad=15)
        ax_phase.grid(True, alpha=0.3, linestyle='--')

        if 'TE模式' in checked_modes:
            ax_phase.errorbar(
                frequencies, te_phase, yerr=te_phase_err,
                label='TE模式', fmt='-o', color='#D62728', capsize=4, markersize=5, linewidth=1.5
            )
        if 'TM模式' in checked_modes:
            ax_phase.errorbar(
                frequencies, tm_phase, yerr=tm_phase_err,
                label='TM模式', fmt='-s', color='#2CA02C', capsize=4, markersize=5, linewidth=1.5
            )
        if checked_modes:  # 有勾选模式才显示图例
            ax_phase.legend(fontsize=11, loc='best')

        ax_rho.invert_xaxis()
        ax_phase.invert_xaxis()

        # 刷新画布（避免残留旧曲线）
        fig.canvas.draw_idle()

    # -------------------------- 6. 绑定交互事件 --------------------------
    def on_pick(event):
        if event.artist == site_scatter:
            picked_idx = event.ind[0]
            target_site = site_names[picked_idx]
            selected_site[0] = target_site  # 更新当前选中点位

            new_colors = ['darkblue'] * n_sites
            new_colors[picked_idx] = 'red'
            site_scatter.set_color(new_colors)

            for i, annotation in enumerate(site_annotations):
                annotation.set_color('red' if i == picked_idx else 'black')

            checked_modes = [mode_labels[i] for i, active in enumerate(check_buttons.get_status()) if active]
            update_plots(target_site, checked_modes)

            fig.canvas.draw_idle()

    def on_checkbox_click(label):
        checked_modes = [mode_labels[i] for i, active in enumerate(check_buttons.get_status()) if active]
        update_plots(selected_site[0], checked_modes)

    fig.canvas.mpl_connect('pick_event', on_pick)
    check_buttons.on_clicked(on_checkbox_click)

    # -------------------------- 7. 初始绘制（默认第一个点位+两种模式）--------------------------
    initial_modes = [mode_labels[i] for i, active in enumerate(check_buttons.get_status()) if active]
    update_plots(selected_site[0], initial_modes)

    # 调整整体布局，避免标题/标签被截断
    plt.tight_layout()

    plt.subplots_adjust(right=0.82)  # 为右侧按钮区域留出空间

    plt.show()


# -------------------------- 主函数入口 --------------------------
if __name__ == "__main__":
    # # 替换为你的Fwd_test.fwd.txt文件路径（相对路径或绝对路径）
    # FWD_FILE_PATH = r"Fwd_test.fwd"
    # # 调用交互式绘图函数
    # plot_fwd_interactive(FWD_FILE_PATH)

    plot_fwd_interactive()
