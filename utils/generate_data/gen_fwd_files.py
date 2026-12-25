import tkinter as tk
from tkinter import ttk
import datetime
import random
import math
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon
from matplotlib.colors import LogNorm
import matplotlib.cm as cm
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np

import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

# 导入统一坐标配置模块
import coordinate_config as coord


class ResistivityEditor:
    def __init__(self, parent, num_layers, horizontal_blocks, param_count,
                 left_diffusion=coord.LEFT_DIFFUSION, right_diffusion=coord.RIGHT_DIFFUSION, 
                 bottom_diffusion=coord.BOTTOM_DIFFUSION,
                 horizontal_nodes=coord.HORIZONTAL_NODES, vertical_nodes=coord.VERTICAL_NODES, 
                 core_spacing=coord.CORE_SPACING_M):
        self.parent = parent
        self.num_layers = num_layers
        self.horizontal_blocks = horizontal_blocks
        self.param_count = param_count

        self.horizontal_nodes = horizontal_nodes
        self.vertical_nodes = vertical_nodes

        self.left_diffusion = left_diffusion
        self.right_diffusion = right_diffusion
        self.bottom_diffusion = bottom_diffusion

        self.core_layers = num_layers - bottom_diffusion  # 核心区层数
        # self.core_blocks = horizontal_blocks - left_diffusion - right_diffusion  # 核心区横向块数
        self.core_blocks = horizontal_blocks - 1 - 1  # 核心区横向块数

        self.core_spacing = 2 * core_spacing

        self.core_width_m = self.core_blocks * 2 * core_spacing  # 核心区宽度（米）
        self.core_height_m = self.core_layers * 2 * core_spacing  # 核心区高度（米）

        self.window = tk.Toplevel(parent)
        self.window.title("电阻率分布设置")
        self.window.geometry("1200x800")

        self.resistivity_matrix = np.full((num_layers, horizontal_blocks), 2.0)
        self.current_region_id = 1

        self.regions = []
        self.current_points = []  # 用于多边形绘制
        self.drawing_rect = False
        self.drawing_poly = False
        self.drawing_interface = False

        self.im = None
        self.cbar = None

        self.table_entries = []

        self.create_widgets()

    def finish_rect_drawing(self, x_min, x_max, y_min, y_max):
        """完成矩形绘制"""
        self.regions.append({
            "type": "rect",
            "coords": (x_min, x_max, y_min, y_max)
        })

        self.add_empty_row()

        self.update_resistivity_from_table()

    def finish_polygon(self):
        """完成多边形绘制 - 核心区坐标映射到完整矩阵"""
        if len(self.current_points) < 3:
            return

        # 闭合多边形 (使用核心区坐标)
        closed_points_core = self.current_points.copy()
        closed_points_core.append(closed_points_core[0])

        # 映射到完整矩阵坐标
        closed_points_full = [(x + 1, y) for (x, y) in closed_points_core]

        # 绘制闭合多边形 (在核心区坐标中)
        poly = Polygon(closed_points_core, fill=False, edgecolor='red', linewidth=2)
        self.ax1.add_patch(poly)
        self.canvas1.draw()

        # 存储区域信息 (使用完整矩阵坐标)
        self.regions.append({
            "type": "poly",
            "coords": closed_points_full
        })

        print(f"多边形区域已保存，核心区点: {len(closed_points_core)}，完整矩阵点: {len(closed_points_full)}")

        self.add_empty_row()

        self.update_resistivity_from_table()

        self.drawing_poly = False
        self.current_points = []

    def create_editable_table(self, parent):
        """创建可编辑的表格"""
        table_frame = ttk.Frame(parent)
        table_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        headers = ["区域编号", "电阻率(Ω·m)", "相位(°)"]
        for i, header in enumerate(headers):
            label = ttk.Label(table_frame, text=header, borderwidth=1, relief="solid")
            label.grid(row=0, column=i, sticky="nsew", padx=1, pady=1)

        scrollbar = ttk.Scrollbar(table_frame)
        scrollbar.grid(row=1, column=3, sticky="ns", rowspan=10)

        canvas = tk.Canvas(table_frame, yscrollcommand=scrollbar.set)
        canvas.grid(row=1, column=0, columnspan=3, sticky="nsew", rowspan=10)
        scrollbar.config(command=canvas.yview)

        self.table_inner_frame = ttk.Frame(canvas)
        canvas.create_window((0, 0), window=self.table_inner_frame, anchor="nw")

        table_frame.rowconfigure(1, weight=1)
        for i in range(3):
            table_frame.columnconfigure(i, weight=1)

        if not hasattr(self, 'table_entries'):
            self.table_entries = []

        self.add_table_row("1", "100", "45")

        def configure_scroll_region(event):
            canvas.configure(scrollregion=canvas.bbox("all"))

        self.table_inner_frame.bind("<Configure>", configure_scroll_region)

        # # 添加新行按钮
        # add_row_btn = ttk.Button(table_frame, text="添加行", command=self.add_empty_row)
        # add_row_btn.grid(row=11, column=0, columnspan=3, pady=5)

        update_btn = ttk.Button(table_frame, text="更新电阻率", command=self.update_resistivity_from_table)
        update_btn.grid(row=11, column=0, columnspan=3, pady=5)

    def on_resistivity_changed(self, *args):
        """当电阻率值发生变化时自动更新图像"""
        # 延迟一点时间再更新，避免频繁更新
        if hasattr(self, '_update_timer'):
            self.window.after_cancel(self._update_timer)

        self._update_timer = self.window.after(500, self.update_resistivity_from_table)  # 500ms延迟

    def update_resistivity_from_table(self):
        """根据表格数据更新电阻率分布"""
        print("开始更新电阻率分布...")

        table_data = self.get_table_data()
        print(f"表格数据: {table_data}")
        print(f"已存储的区域数量: {len(self.regions)}")

        self.resistivity_matrix = np.full((self.num_layers, self.horizontal_blocks), 2.0)

        for i, (region_id, resistivity_str, phase_str) in enumerate(table_data):
            if resistivity_str:  # 如果电阻率值不为空
                try:
                    resistivity = float(resistivity_str)
                    log_resistivity = np.log10(resistivity)

                    print(f"处理区域 {region_id}, 电阻率: {resistivity}, log10: {log_resistivity}")

                    if region_id == "1":
                        self.resistivity_matrix[:, :] = log_resistivity
                        print("应用背景电阻率")
                    elif i - 1 < len(self.regions):
                        region = self.regions[i - 1]
                        print(f"应用区域 {region_id} 的电阻率，区域类型: {region['type']}")
                        self.apply_region_resistivity(region, log_resistivity)

                except ValueError:
                    print(f"无效的电阻率值: {resistivity_str}")

        self.update_plot()
        print("电阻率分布更新完成")

    def apply_region_resistivity(self, region, log_resistivity):
        """根据区域信息应用电阻率值"""
        if region["type"] == "rect":
            x_min, x_max, y_min, y_max = region["coords"]
            # print(f"应用矩形电阻率: x=[{x_min}, {x_max}], y=[{y_min}, {y_max}]")
            for i in range(max(0, y_min), min(self.num_layers, y_max + 1)):
                for j in range(max(0, x_min), min(self.horizontal_blocks, x_max + 1)):
                    self.resistivity_matrix[i, j] = log_resistivity

        elif region["type"] == "poly":
            from matplotlib.path import Path
            poly_path = Path(region["coords"])

            # print(f"应用多边形电阻率，路径包含 {len(region['coords'])} 个点")

            for i in range(self.num_layers):
                for j in range(self.horizontal_blocks):

                    if poly_path.contains_point((j + 0.5, i + 0.5)):
                        self.resistivity_matrix[i, j] = log_resistivity


        elif region["type"] == "interface":
            y = region["coords"][0]
            for i in range(y, self.num_layers):
                for j in range(self.horizontal_blocks):
                    self.resistivity_matrix[i, j] = log_resistivity

    def add_table_row(self, region_id, resistivity, phase):
        """添加一行到表格"""
        row = len(self.table_entries)

        id_label = ttk.Label(self.table_inner_frame, text=region_id)
        id_label.grid(row=row, column=0, sticky="nsew", padx=1, pady=1)

        resistivity_var = tk.StringVar(value=resistivity)
        resistivity_entry = ttk.Entry(self.table_inner_frame, textvariable=resistivity_var)
        resistivity_entry.grid(row=row, column=1, sticky="nsew", padx=1, pady=1)

        phase_var = tk.StringVar(value=phase)
        phase_entry = ttk.Entry(self.table_inner_frame, textvariable=phase_var)
        phase_entry.grid(row=row, column=2, sticky="nsew", padx=1, pady=1)

        self.table_entries.append({
            "id": id_label,
            "resistivity": resistivity_entry,
            "phase": phase_entry,
            "resistivity_var": resistivity_var,  # 保存变量引用
            "phase_var": phase_var  # 保存变量引用
        })

        if resistivity:  # 只有默认行才立即绑定
            resistivity_var.trace("w", lambda *args, var=resistivity_var: self.on_resistivity_changed(var))

        if not resistivity:  # 空行
            resistivity_var.trace("w", lambda *args, var=resistivity_var: self.on_resistivity_changed(var))

    def add_empty_row(self):
        """添加空行"""
        new_id = str(len(self.table_entries) + 1)
        self.add_table_row(new_id, "", "")

    def get_table_data(self):
        """获取表格数据"""
        data = []
        if hasattr(self, 'table_entries') and self.table_entries:
            for entry in self.table_entries:
                region_id = entry["id"].cget("text")
                resistivity = entry["resistivity"].get()
                phase = entry["phase"].get()
                data.append((region_id, resistivity, phase))
        return data

    # def verify_coordinate_system(self):
    #     """验证坐标系统是否正确"""
    #     print("坐标系统验证:")
    #     print(f"  电阻率矩阵形状: {self.resistivity_matrix.shape}")
    #     print(f"  显示范围: x=[0, {self.horizontal_blocks}], y=[{self.num_layers}, 0]")
    #     print(f"  矩阵索引: 行0对应顶部，行{self.num_layers - 1}对应底部")
    #     print(f"  显示设置: origin='upper' (深度向下增加)")
    #
    #     # 创建一个测试点来验证坐标对应
    #     test_x, test_y = 10, 10
    #     if test_x < self.horizontal_blocks and test_y < self.num_layers:
    #         test_value = self.resistivity_matrix[test_y, test_x]
    #         print(f"  测试点 ({test_x}, {test_y}) 的电阻率: {10 ** test_value:.1f} Ω·m")

    def create_widgets(self):
        fig_frame1 = ttk.Frame(self.window)
        fig_frame1.place(relx=0, rely=0, relwidth=0.7, relheight=0.8)

        self.fig1 = Figure(figsize=(8, 6), dpi=100)
        self.ax1 = self.fig1.add_subplot(111)
        self.canvas1 = FigureCanvasTkAgg(self.fig1, fig_frame1)
        self.canvas1.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.update_plot()

        # # 验证坐标系统

        print(f"核心区范围: 横向 {self.core_blocks} 块, 深度 {self.core_layers} 层")
        print(f"完整矩阵范围: 横向 {self.horizontal_blocks} 块, 深度 {self.num_layers} 层")

        self.window.after(100, self.update_resistivity_from_table)  # 延迟100ms确保表格已创建

        self.canvas1.mpl_connect('button_press_event', self.on_click)
        self.canvas1.mpl_connect('motion_notify_event', self.on_motion)

        control_frame = ttk.Frame(self.window)
        control_frame.place(relx=0, rely=0.8, relwidth=0.7, relheight=0.2)

        btn1 = ttk.Button(control_frame, text="绘制矩形区域", command=self.start_rect_drawing)
        btn1.pack(side=tk.LEFT, padx=5, pady=5)

        btn2 = ttk.Button(control_frame, text="绘制多边形区域", command=self.start_poly_drawing)
        btn2.pack(side=tk.LEFT, padx=5, pady=5)

        # btn3 = ttk.Button(control_frame, text="层面分界", command=self.start_interface_drawing)

        list_frame = ttk.Frame(self.window)
        list_frame.place(relx=0.7, rely=0, relwidth=0.3, relheight=0.8)

        self.create_editable_table(list_frame)

        done_frame = ttk.Frame(self.window)
        done_frame.place(relx=0.7, rely=0.8, relwidth=0.3, relheight=0.2)

        done_btn = ttk.Button(done_frame, text="建模完成", command=self.finish_modeling)
        done_btn.pack(expand=True, padx=20, pady=20)

        self.canvas1.mpl_connect('button_press_event', self.on_click)
        self.canvas1.mpl_connect('motion_notify_event', self.on_motion)
        self.canvas1.mpl_connect('button_release_event', self.on_release)  # 新增

        self.canvas1.mpl_connect('key_press_event', self.on_key_press)

    def on_key_press(self, event):
        """处理键盘事件"""
        if event.key == 'enter' and self.drawing_poly and len(self.current_points) >= 3:
            self.finish_polygon()

    def on_release(self, event):
        """处理鼠标释放事件"""
        if event.button == 3:  # 右键
            if self.drawing_poly and len(self.current_points) >= 3:
                self.finish_polygon()
        # 注意：双击事件需要在 button_press_event 中检测


    def update_resistivity_for_polygon(self):
        """更新多边形区域的电阻率"""
        table_data = self.get_table_data()
        if table_data:
            last_row = table_data[-1]
            if last_row[1]:  # 如果用户已经输入了电阻率值
                resistivity = float(last_row[1])
                log_resistivity = np.log10(resistivity)

                from matplotlib.path import Path
                poly_path = Path(self.current_points)

                for i in range(self.num_layers):
                    for j in range(self.horizontal_blocks):
                        if poly_path.contains_point((j + 0.5, i + 0.5)):
                            self.resistivity_matrix[i, j] = log_resistivity

                self.update_plot()

    def update_plot(self):
        """更新电阻率分布图"""
        if self.im is None:
            self.ax1.clear()

            # 只显示核心区
            # core_matrix = self.resistivity_matrix[:self.core_layers,
            #               self.left_diffusion:self.left_diffusion + self.core_blocks]
            core_matrix = self.resistivity_matrix[:self.core_layers,
                          1:1 + self.core_blocks]

            # 绘制电阻率分布 - 使用米坐标
            self.im = self.ax1.imshow(
                10 ** core_matrix,  # 转换为实际电阻率值
                cmap='jet',
                norm=LogNorm(vmin=1, vmax=10000),
                aspect='auto',
                origin='upper',  # 深度向下增加
                extent=[-self.core_width_m / 2, self.core_width_m / 2, self.core_height_m, 0]  # 修改为米坐标，x轴中心为0
            )

            self.cbar = self.fig1.colorbar(self.im, ax=self.ax1)
            self.cbar.set_label('电阻率 (Ω·m)')

            self.ax1.set_xlabel('水平位置 (核心区块索引)')
            self.ax1.set_ylabel('深度 (核心区层索引)')
            self.ax1.set_title('电阻率分布 - 核心区')

            for i in range(self.core_blocks + 1):
                x = -self.core_width_m / 2 + i * self.core_spacing
                self.ax1.axvline(x=x, color='black', linewidth=0.5, alpha=0.3)

            for j in range(self.core_layers + 1):
                y = j * self.core_spacing
                self.ax1.axhline(y=y, color='black', linewidth=0.5, alpha=0.3)

        else:
            core_matrix = self.resistivity_matrix[:self.core_layers,
                          1:1 + self.core_blocks]
            self.im.set_data(10 ** core_matrix)
            self.im.set_clim(vmin=1, vmax=10000)

            # 更新显示范围为米坐标
            self.im.set_extent([-self.core_width_m / 2, self.core_width_m / 2, self.core_height_m, 0])

            self.cbar.update_normal(self.im)

        self.canvas1.draw()

    # 修改坐标转换相关的辅助方法
    def core_to_meters(self, x_core, y_core):
        """将核心区坐标转换为米坐标"""
        x_m = (x_core - self.core_blocks / 2) * self.core_spacing  # x中心为0
        y_m = y_core * self.core_spacing  # y从顶部开始
        return x_m, y_m

    def meters_to_core(self, x_m, y_m):
        """将米坐标转换为核心区坐标"""
        x_core = x_m / self.core_spacing + self.core_blocks / 2
        y_core = y_m / self.core_spacing
        return int(x_core), int(y_core)

    def start_rect_drawing(self):
        """开始绘制矩形区域"""
        self.drawing_rect = True
        self.drawing_poly = False
        self.drawing_interface = False
        self.current_points = []

    def start_poly_drawing(self):
        """开始绘制多边形区域"""
        self.drawing_rect = False
        self.drawing_poly = True
        self.drawing_interface = False
        self.current_points = []

        self.ax1.set_title('电阻率分布 - 绘制多边形 (右键或Enter结束)')
        self.canvas1.draw()
        print("开始绘制多边形，点击添加点，右键或Enter结束")

    # def start_interface_drawing(self):
    #     """开始绘制层面分界"""
    #     self.drawing_rect = False
    #     self.drawing_poly = False
    #     self.drawing_interface = True
    #     self.current_points = []

    def get_snapped_coordinates(self, x_m, y_m):
        """将米坐标吸附到最近的模块中心"""
        x_index = round((x_m + self.core_width_m / 2) / self.core_spacing)
        y_index = round(y_m / self.core_spacing)

        # 确保索引在有效范围内
        x_index = max(0, min(self.core_blocks - 1, x_index))
        y_index = max(0, min(self.core_layers - 1, y_index))

        # 计算吸附后的米坐标（模块左上角）
        x_snapped = -self.core_width_m / 2 + (x_index) * self.core_spacing
        y_snapped = (y_index) * self.core_spacing

        return x_snapped, y_snapped, x_index, y_index

    def on_click(self, event):
        """处理鼠标点击事件 - 核心区坐标映射到完整矩阵"""
        if event.inaxes != self.ax1:
            return

        if hasattr(event, 'dblclick') and event.dblclick:
            if self.drawing_poly and len(self.current_points) >= 3:
                self.finish_polygon()
                return

        # 获取米坐标并进行吸附
        x_m, y_m = event.xdata, event.ydata
        x_snapped, y_snapped, x_index, y_index = self.get_snapped_coordinates(x_m, y_m)

        # 使用吸附后的坐标
        x_core, y_core = x_index, y_index

        print(f"点击位置: 原始({x_m:.1f}, {y_m:.1f}) -> 吸附({x_snapped:.1f}, {y_snapped:.1f}) -> 核心区({x_core}, {y_core})")

        if self.drawing_rect:
            if len(self.current_points) == 0:
                self.current_points = [(x_core, y_core)]
                self.rect_start_core = (x_core, y_core)
                self.rect_start_m = (x_snapped, y_snapped)  # 保存吸附后的米坐标用于显示
                print(f"矩形起点: 核心区({x_core}, {y_core}), 米坐标({x_snapped:.1f}, {y_snapped:.1f})")

                self.draw_snap_marker(x_snapped, y_snapped)
            else:
                x1, y1 = self.rect_start_core
                x2, y2 = x_core, y_core

                # 确保坐标顺序正确
                x_min_core, x_max_core = min(x1, x2), max(x1, x2)
                y_min_core, y_max_core = min(y1, y2), max(y1, y2)

                # 映射到完整矩阵坐标
                x_min_full = x_min_core + 1
                x_max_full = x_max_core + 1
                y_min_full = y_min_core
                y_max_full = y_max_core

                print(f"矩形区域 (核心区): x=[{x_min_core}, {x_max_core}], y=[{y_min_core}, {y_max_core}]")
                print(f"矩形区域 (完整矩阵): x=[{x_min_full}, {x_max_full}], y=[{y_min_full}, {y_max_full}]")

                # # 绘制矩形 - 使用米坐标
                # x1_m, y1_m = self.core_to_meters(x_min_core, y_min_core)
                # x2_m, y2_m = self.core_to_meters(x_max_core, y_max_core)
                # width_m = x2_m - x1_m
                # height_m = y2_m - y1_m

                # 绘制矩形 - 使用吸附后的米坐标
                x1_m, y1_m = self.core_to_meters(x_min_core, y_min_core)
                x2_m, y2_m = self.core_to_meters(x_max_core, y_max_core)
                width_m = x2_m - x1_m
                height_m = y2_m - y1_m

                if hasattr(self, 'temp_rect') and self.temp_rect:
                    self.temp_rect.remove()
                    self.temp_rect = None

                rect = Rectangle((x1_m, y1_m), width_m, height_m,
                                 fill=False, edgecolor='red', linewidth=2)
                self.ax1.add_patch(rect)
                self.canvas1.draw()

                self.clear_snap_markers()

                self.canvas1.draw()

                # 完成矩形绘制 (使用完整矩阵坐标)
                self.finish_rect_drawing(x_min_full, x_max_full - 1, y_min_full, y_max_full - 1)

                self.drawing_rect = False
                self.current_points = []
                # if hasattr(self, 'temp_rect') and self.temp_rect:
                #     self.temp_rect.remove()
                #     self.temp_rect = None

        elif self.drawing_poly:
            # 多边形绘制：每次点击添加一个点 (使用核心区坐标，但显示用米坐标)
            self.current_points.append((x_core, y_core))

            print(f"多边形点 {len(self.current_points)}: 核心区({x_core}, {y_core}), 米坐标({x_snapped:.1f}, {y_snapped:.1f})")

            if hasattr(self, 'temp_poly_points'):
                for artist in self.temp_poly_points:
                    artist.remove()
            if hasattr(self, 'temp_poly_lines'):
                for artist in self.temp_poly_lines:
                    artist.remove()

            self.temp_poly_points = []
            self.temp_poly_lines = []

            # 绘制所有点 - 使用吸附后的米坐标
            for point in self.current_points:
                x_m_point, y_m_point = self.core_to_meters(point[0], point[1])
                point_artist = self.ax1.plot(x_m_point, y_m_point, 'ro', markersize=4)[0]
                self.temp_poly_points.append(point_artist)

            # 如果有点，绘制连线 - 使用吸附后的米坐标
            if len(self.current_points) > 1:
                points_m = []
                for point in self.current_points:
                    x_m_point, y_m_point = self.core_to_meters(point[0], point[1])
                    points_m.append((x_m_point, y_m_point))
                points_array = np.array(points_m)
                line_artist = self.ax1.plot(points_array[:, 0], points_array[:, 1], 'r-', linewidth=1)[0]
                self.temp_poly_lines.append(line_artist)

            self.draw_snap_marker(x_snapped, y_snapped)

            self.canvas1.draw()

    def on_motion(self, event):
        """处理鼠标移动事件（用于实时显示矩形）- 带吸附预览"""
        if self.drawing_rect and len(self.current_points) == 1 and event.inaxes == self.ax1:
            if hasattr(self, 'temp_rect') and self.temp_rect:
                self.temp_rect.remove()

            # 获取起点和当前点的米坐标，并进行吸附
            x1_m, y1_m = self.rect_start_m
            x2_m, y2_m = event.xdata, event.ydata
            x2_snapped, y2_snapped, _, _ = self.get_snapped_coordinates(x2_m, y2_m)

            x_min_m, x_max_m = min(x1_m, x2_snapped), max(x1_m, x2_snapped)
            y_min_m, y_max_m = min(y1_m, y2_snapped), max(y1_m, y2_snapped)
            width_m = x_max_m - x_min_m
            height_m = y_max_m - y_min_m

            self.temp_rect = Rectangle((x_min_m, y_min_m), width_m, height_m,
                                       fill=False, edgecolor='red', linewidth=2, linestyle='--')
            self.ax1.add_patch(self.temp_rect)

            self.draw_snap_preview(x2_snapped, y2_snapped)

            self.canvas1.draw()

    def draw_snap_marker(self, x, y):
        """绘制吸附点标记"""
        self.clear_snap_markers()

        self.snap_marker1 = self.ax1.axvline(x=x, color='yellow', linewidth=1, alpha=0.7)
        self.snap_marker2 = self.ax1.axhline(y=y, color='yellow', linewidth=1, alpha=0.7)

        self.snap_marker3 = self.ax1.plot(x, y, 'yo', markersize=6, alpha=0.7)[0]

    def draw_snap_preview(self, x, y):
        """绘制吸附预览（鼠标移动时）"""
        self.clear_snap_preview()

        self.snap_preview1 = self.ax1.axvline(x=x, color='cyan', linewidth=1, alpha=0.5, linestyle=':')
        self.snap_preview2 = self.ax1.axhline(y=y, color='cyan', linewidth=1, alpha=0.5, linestyle=':')

    def clear_snap_markers(self):
        """清除吸附标记"""
        if hasattr(self, 'snap_marker1') and self.snap_marker1:
            self.snap_marker1.remove()
            self.snap_marker1 = None
        if hasattr(self, 'snap_marker2') and self.snap_marker2:
            self.snap_marker2.remove()
            self.snap_marker2 = None
        if hasattr(self, 'snap_marker3') and self.snap_marker3:
            self.snap_marker3.remove()
            self.snap_marker3 = None

    def clear_snap_preview(self):
        """清除吸附预览"""
        if hasattr(self, 'snap_preview1') and self.snap_preview1:
            self.snap_preview1.remove()
            self.snap_preview1 = None
        if hasattr(self, 'snap_preview2') and self.snap_preview2:
            self.snap_preview2.remove()
            self.snap_preview2 = None

    def add_new_region(self):
        """添加新区域到列表"""
        self.add_empty_row()

    def update_resistivity_for_region(self, x_min, x_max, y_min, y_max):
        """更新矩形区域的电阻率"""
        table_data = self.get_table_data()
        if table_data:
            last_row = table_data[-1]
            if last_row[1]:  # 如果用户已经输入了电阻率值
                resistivity = float(last_row[1])
                log_resistivity = np.log10(resistivity)

                for i in range(max(0, y_min), min(self.num_layers, y_max + 1)):
                    for j in range(max(0, x_min), min(self.horizontal_blocks, x_max + 1)):
                        self.resistivity_matrix[i, j] = log_resistivity

                self.update_plot()

    def update_resistivity_for_interface(self, depth):
        """更新层面分界以下的电阻率"""
        table_data = self.get_table_data()
        if table_data:
            last_row = table_data[-1]
            if last_row[1]:  # 如果用户已经输入了电阻率值
                resistivity = float(last_row[1])
                log_resistivity = np.log10(resistivity)

                for i in range(depth, self.num_layers):
                    for j in range(self.horizontal_blocks):
                        self.resistivity_matrix[i, j] = log_resistivity

                self.update_plot()

    def verify_resistivity_mapping(self):
        """验证电阻率映射是否正确"""
        if hasattr(self, 'final_resistivity'):
            print("电阻率映射验证:")
            print(f"  电阻率值数量: {len(self.final_resistivity)}")
            print(f"  电阻率范围: {np.min(self.final_resistivity):.3f} - {np.max(self.final_resistivity):.3f} (log10)")
            print(
                f"  对应实际电阻率范围: {10 ** np.min(self.final_resistivity):.1f} - {10 ** np.max(self.final_resistivity):.1f} Ω·m")

            if np.any(np.isnan(self.final_resistivity)):
                print("  警告: 发现NaN值")
            if np.any(np.isinf(self.final_resistivity)):
                print("  警告: 发现无限值")

            return True
        else:
            print("  错误: 未找到电阻率值")
            return False

    def finish_modeling(self):
        """完成建模，返回电阻率值"""
        self.final_resistivity = self.resistivity_matrix.flatten()
        print(f"电阻率矩阵形状: {self.resistivity_matrix.shape}")
        print(f"展开后电阻率值数量: {len(self.final_resistivity)}")
        print(f"电阻率值范围: {np.min(self.final_resistivity):.2f} - {np.max(self.final_resistivity):.2f} (log10)")

        self.verify_resistivity_mapping()
        self.window.destroy()

    def get_resistivity_values(self):
        """获取电阻率值"""
        return self.final_resistivity


class Occam2DMTGenerator:
    def __init__(self, root):
        self.root = root
        self.root.title("Occam2DMT 文件生成器")
        self.root.geometry("300x800")

        self.update_timer = None

        self.horizontal_nodes_var = tk.StringVar()
        self.vertical_nodes_var = tk.StringVar()

        main_frame = ttk.Frame(root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)

        self.create_startup_section(main_frame)

        self.create_model_section(main_frame)

        self.create_mesh_section(main_frame)

        self.create_data_section(main_frame)

        generate_btn = ttk.Button(main_frame, text="生成所有文件", command=self.generate_all_files)
        generate_btn.grid(row=8, column=0, columnspan=2, pady=20)

        self.status_label = ttk.Label(main_frame, text="准备生成文件...")
        self.status_label.grid(row=9, column=0, columnspan=2)

    def calculate_mesh_dimensions(self):
        """根据Model参数计算横向和深度网格数"""
        try:
            num_layers = int(self.num_layers_var.get())
            left_diffusion = int(self.left_diffusion_var.get())
            right_diffusion = int(self.right_diffusion_var.get())
            bottom_diffusion = int(self.bottom_diffusion_var.get())
            horizontal_blocks = int(self.horizontal_blocks_var.get())

            horizontal_nodes = left_diffusion + right_diffusion + (horizontal_blocks - 2) * 2 + 1

            vertical_nodes = (num_layers - bottom_diffusion) * 2 + bottom_diffusion + 1

            return horizontal_nodes, vertical_nodes
        except:
            return 135, 52

    def update_mesh_dimensions(self):
        """更新网格数显示"""
        horizontal_nodes, vertical_nodes = self.calculate_mesh_dimensions()
        self.horizontal_nodes_var.set(str(horizontal_nodes))
        self.vertical_nodes_var.set(str(vertical_nodes))

    def schedule_mesh_update(self):
        """延迟更新网格数"""
        if self.update_timer:
            self.root.after_cancel(self.update_timer)

        self.update_timer = self.root.after(500, self.update_mesh_dimensions)

    def create_startup_section(self, parent):
        startup_frame = ttk.LabelFrame(parent, text="Startup文件参数 (区域A)", padding="10")
        startup_frame.grid(row=0, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        startup_frame.columnconfigure(1, weight=1)

        ttk.Label(startup_frame, text="Iterations to run:").grid(row=0, column=0, sticky=tk.W, pady=2)
        self.iterations_var = tk.StringVar(value=str(coord.ITERATIONS_TO_RUN))
        ttk.Entry(startup_frame, textvariable=self.iterations_var, width=10).grid(row=0, column=1, sticky=tk.W, pady=2)

        ttk.Label(startup_frame, text="Target Misfit:").grid(row=1, column=0, sticky=tk.W, pady=2)
        self.target_misfit_var = tk.StringVar(value=str(coord.TARGET_MISFIT))
        ttk.Entry(startup_frame, textvariable=self.target_misfit_var, width=10).grid(row=1, column=1, sticky=tk.W,
                                                                                     pady=2)

        ttk.Label(startup_frame, text="Debug Level:").grid(row=2, column=0, sticky=tk.W, pady=2)
        self.debug_level_var = tk.StringVar(value=str(coord.DEBUG_LEVEL))
        ttk.Entry(startup_frame, textvariable=self.debug_level_var, width=10).grid(row=2, column=1, sticky=tk.W, pady=2)

    def create_model_section(self, parent):
        model_frame = ttk.LabelFrame(parent, text="Model文件参数 (区域B)", padding="10")
        model_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        model_frame.columnconfigure(1, weight=1)

        ttk.Label(model_frame, text="NUM LAYERS:").grid(row=0, column=0, sticky=tk.W, pady=2)
        self.num_layers_var = tk.StringVar(value=str(coord.NUM_LAYERS))
        num_layers_entry = ttk.Entry(model_frame, textvariable=self.num_layers_var, width=10)
        num_layers_entry.grid(row=0, column=1, sticky=tk.W, pady=2)
        num_layers_entry.bind('<KeyRelease>', lambda e: self.schedule_mesh_update())

        ttk.Label(model_frame, text="扩散网格数左:").grid(row=1, column=0, sticky=tk.W, pady=2)
        self.left_diffusion_var = tk.StringVar(value=str(coord.LEFT_DIFFUSION))
        left_diffusion_entry = ttk.Entry(model_frame, textvariable=self.left_diffusion_var, width=10)
        left_diffusion_entry.grid(row=1, column=1, sticky=tk.W, pady=2)
        left_diffusion_entry.bind('<KeyRelease>', lambda e: self.schedule_mesh_update())

        ttk.Label(model_frame, text="扩散网格数右:").grid(row=2, column=0, sticky=tk.W, pady=2)
        self.right_diffusion_var = tk.StringVar(value=str(coord.RIGHT_DIFFUSION))
        right_diffusion_entry = ttk.Entry(model_frame, textvariable=self.right_diffusion_var, width=10)
        right_diffusion_entry.grid(row=2, column=1, sticky=tk.W, pady=2)
        right_diffusion_entry.bind('<KeyRelease>', lambda e: self.schedule_mesh_update())

        ttk.Label(model_frame, text="下扩散网格数:").grid(row=3, column=0, sticky=tk.W, pady=2)
        self.bottom_diffusion_var = tk.StringVar(value=str(coord.BOTTOM_DIFFUSION))
        bottom_diffusion_entry = ttk.Entry(model_frame, textvariable=self.bottom_diffusion_var, width=10)
        bottom_diffusion_entry.grid(row=3, column=1, sticky=tk.W, pady=2)
        bottom_diffusion_entry.bind('<KeyRelease>', lambda e: self.schedule_mesh_update())

        ttk.Label(model_frame, text="横向模块数:").grid(row=4, column=0, sticky=tk.W, pady=2)
        self.horizontal_blocks_var = tk.StringVar(value=str(coord.HORIZONTAL_BLOCKS))
        horizontal_blocks_entry = ttk.Entry(model_frame, textvariable=self.horizontal_blocks_var, width=10)
        horizontal_blocks_entry.grid(row=4, column=1, sticky=tk.W, pady=2)
        horizontal_blocks_entry.bind('<KeyRelease>', lambda e: self.schedule_mesh_update())

        self.update_mesh_dimensions()

    def create_mesh_section(self, parent):
        mesh_frame = ttk.LabelFrame(parent, text="Mesh文件参数 (区域C)", padding="10")
        mesh_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        mesh_frame.columnconfigure(1, weight=1)

        # # 横向网格数
        # ttk.Label(mesh_frame, text="横向网格数:").grid(row=0, column=0, sticky=tk.W, pady=2)
        # self.horizontal_nodes_var = tk.StringVar(value="135")
        # ttk.Entry(mesh_frame, textvariable=self.horizontal_nodes_var, width=10).grid(row=0, column=1, sticky=tk.W,
        #                                                                              pady=2)
        #
        # # 深度网格数
        # ttk.Label(mesh_frame, text="深度网格数:").grid(row=1, column=0, sticky=tk.W, pady=2)
        # self.vertical_nodes_var = tk.StringVar(value="52")
        # ttk.Entry(mesh_frame, textvariable=self.vertical_nodes_var, width=10).grid(row=1, column=1, sticky=tk.W, pady=2)

        ttk.Label(mesh_frame, text="横向网格数:").grid(row=0, column=0, sticky=tk.W, pady=2)
        self.horizontal_nodes_var = tk.StringVar(value=str(coord.HORIZONTAL_NODES))
        ttk.Label(mesh_frame, textvariable=self.horizontal_nodes_var, width=10,
                  background="white", relief="sunken").grid(row=0, column=1, sticky=tk.W, pady=2)

        ttk.Label(mesh_frame, text="深度网格数:").grid(row=1, column=0, sticky=tk.W, pady=2)
        self.vertical_nodes_var = tk.StringVar(value=str(coord.VERTICAL_NODES))
        ttk.Label(mesh_frame, textvariable=self.vertical_nodes_var, width=10,
                  background="white", relief="sunken").grid(row=1, column=1, sticky=tk.W, pady=2)

        ttk.Label(mesh_frame, text="核心区网格间距:").grid(row=2, column=0, sticky=tk.W, pady=2)
        self.core_spacing_var = tk.StringVar(value=str(coord.CORE_SPACING_M))
        ttk.Entry(mesh_frame, textvariable=self.core_spacing_var, width=10).grid(row=2, column=1, sticky=tk.W, pady=2)

    def create_data_section(self, parent):
        data_frame = ttk.LabelFrame(parent, text="Data文件参数 (区域D)", padding="10")
        data_frame.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        data_frame.columnconfigure(1, weight=1)

        ttk.Label(data_frame, text="采集站数量:").grid(row=0, column=0, sticky=tk.W, pady=2)
        self.num_sites_var = tk.StringVar(value=str(coord.NUM_SITES))
        ttk.Entry(data_frame, textvariable=self.num_sites_var, width=10).grid(row=0, column=1, sticky=tk.W, pady=2)

        ttk.Label(data_frame, text="起始offset:").grid(row=1, column=0, sticky=tk.W, pady=2)
        self.start_offset_var = tk.StringVar(value=str(coord.OFFSET_START_M))
        ttk.Entry(data_frame, textvariable=self.start_offset_var, width=10).grid(row=1, column=1, sticky=tk.W, pady=2)

        ttk.Label(data_frame, text="结束offset:").grid(row=2, column=0, sticky=tk.W, pady=2)
        self.end_offset_var = tk.StringVar(value=str(coord.OFFSET_END_M))
        ttk.Entry(data_frame, textvariable=self.end_offset_var, width=10).grid(row=2, column=1, sticky=tk.W, pady=2)

        ttk.Label(data_frame, text="频点数:").grid(row=3, column=0, sticky=tk.W, pady=2)
        self.num_freqs_var = tk.StringVar(value=str(coord.NUM_FREQS))
        ttk.Entry(data_frame, textvariable=self.num_freqs_var, width=10).grid(row=3, column=1, sticky=tk.W, pady=2)

        ttk.Label(data_frame, text="起始频点:").grid(row=4, column=0, sticky=tk.W, pady=2)
        self.start_freq_var = tk.StringVar(value=str(coord.FREQ_START))
        ttk.Entry(data_frame, textvariable=self.start_freq_var, width=10).grid(row=4, column=1, sticky=tk.W, pady=2)

        ttk.Label(data_frame, text="结束频点:").grid(row=5, column=0, sticky=tk.W, pady=2)
        self.end_freq_var = tk.StringVar(value=str(coord.FREQ_END))
        ttk.Entry(data_frame, textvariable=self.end_freq_var, width=10).grid(row=5, column=1, sticky=tk.W, pady=2)

    def calculate_param_count(self):
        """计算模型参数总数"""
        try:
            num_layers = int(self.num_layers_var.get())
            bottom_diffusion = int(self.bottom_diffusion_var.get())
            horizontal_blocks = int(self.horizontal_blocks_var.get())

            standard_layers = num_layers - bottom_diffusion
            standard_blocks = standard_layers * horizontal_blocks

            # 定义底部层的配置：每层的块数
            bottom_layer_configs = [
                33,  # 第1层底部扩散层
                33,  # 第2层底部扩散层
                18,  # 第3层底部扩散层
                18,  # 第4层底部扩散层
                10,  # 第5层底部扩散层
                10,  # 第6层底部扩散层
                6,  # 第7层底部扩散层
                4,  # 第8层底部扩散层
                3,  # 第9层底部扩散层
                3,  # 第10层底部扩散层
                3  # 第11层底部扩散层
            ]

            # 如果用户设置的底部层数超过预定义配置，用最后一个配置填充
            if bottom_diffusion > len(bottom_layer_configs):
                bottom_blocks = sum(bottom_layer_configs) + (bottom_diffusion - len(bottom_layer_configs)) * \
                                bottom_layer_configs[-1]
            else:
                bottom_blocks = sum(bottom_layer_configs[:bottom_diffusion])

            total_blocks = standard_blocks + bottom_blocks
            return total_blocks
        except Exception as e:
            print(f"计算参数总数时出错: {e}")
            return 1421  # 默认值

    def calculate_binding_offset(self, col_widths, left_diffusion):
        """计算BINDING OFFSET"""
        total_width = sum(col_widths)
        left_edge = -total_width / 2

        left_cumulative = sum(col_widths[:left_diffusion])

        # BINDING OFFSET = 左边累计宽度 + 左边界坐标
        binding_offset = left_edge + left_cumulative
        return binding_offset

    def generate_all_files(self):
        try:
            self.status_label.config(text="正在生成文件...")
            self.root.update()

            iterations = int(self.iterations_var.get())
            target_misfit = float(self.target_misfit_var.get())
            debug_level = int(self.debug_level_var.get())
            num_layers = int(self.num_layers_var.get())
            left_diffusion = int(self.left_diffusion_var.get())
            right_diffusion = int(self.right_diffusion_var.get())
            bottom_diffusion = int(self.bottom_diffusion_var.get())
            horizontal_blocks = int(self.horizontal_blocks_var.get())
            horizontal_nodes = int(self.horizontal_nodes_var.get())
            vertical_nodes = int(self.vertical_nodes_var.get())
            core_spacing = float(self.core_spacing_var.get())
            num_sites = int(self.num_sites_var.get())
            start_offset = float(self.start_offset_var.get())
            end_offset = float(self.end_offset_var.get())
            num_freqs = int(self.num_freqs_var.get())
            start_freq = float(self.start_freq_var.get())
            end_freq = float(self.end_freq_var.get())

            param_count = self.calculate_param_count()

            resistivity_editor = ResistivityEditor(
                self.root, num_layers, horizontal_blocks, param_count,
                left_diffusion, right_diffusion, bottom_diffusion,
                horizontal_nodes, vertical_nodes, core_spacing  # 添加core_spacing参数
            )
            self.root.wait_window(resistivity_editor.window)

            if hasattr(resistivity_editor, 'final_resistivity'):
                resistivity_values = resistivity_editor.get_resistivity_values()
                print(f"从编辑器获取电阻率值数量: {len(resistivity_values)}")
            else:
                print("使用默认电阻率值")
                resistivity_values = None

            sites = self.generate_sites(num_sites, start_offset, end_offset)
            offsets = self.generate_offsets(num_sites, start_offset, end_offset)
            frequencies = self.generate_frequencies(num_freqs, start_freq, end_freq)

            # 生成col_widths用于计算BINDING OFFSET
            col_widths = self.calculate_col_widths(horizontal_nodes - 1, core_spacing)
            binding_offset = self.calculate_binding_offset(col_widths, left_diffusion)

            self.generate_startup_file("startup.iter", "occam.model", "mysurvey.dat",
                                       param_count, iterations, target_misfit, debug_level,
                                       resistivity_values)  # 确保传递这个参数
            self.generate_model_file("occam.model", "occam.mesh", num_layers, binding_offset,
                                     left_diffusion, right_diffusion, bottom_diffusion, horizontal_blocks)
            self.generate_mesh_file("occam.mesh", horizontal_nodes, vertical_nodes, 0, core_spacing)
            self.generate_data_file("mysurvey.dat", sites, offsets, frequencies)

            self.status_label.config(text="所有文件生成完成！")

        except Exception as e:
            self.status_label.config(text=f"生成文件时出错: {str(e)}")
            import traceback
            traceback.print_exc()  # 打印详细错误信息

    def generate_sites(self, num_sites, start_offset, end_offset):
        """生成站点名称"""
        sites = []
        offsets = self.generate_offsets(num_sites, start_offset, end_offset)
        for offset in offsets:
            site_name = f"S{offset / 1000:.0f}"
            sites.append(site_name)
        return sites

    def generate_offsets(self, num_sites, start_offset, end_offset):
        """生成等间距的偏移量"""
        if num_sites == 1:
            return [start_offset]
        step = (end_offset - start_offset) / (num_sites - 1)
        return [start_offset + i * step for i in range(num_sites)]

    def generate_frequencies(self, num_freqs, start_freq, end_freq):
        """生成对数分布的频率"""
        if num_freqs == 1:
            return [start_freq]
        log_start = math.log10(start_freq)
        log_end = math.log10(end_freq)
        log_step = (log_end - log_start) / (num_freqs - 1)
        frequencies = [10 ** (log_start + i * log_step) for i in range(num_freqs)]
        return frequencies

    def calculate_col_widths(self, num_hori_blocks, side_length):
        """计算水平网格宽度（用于BINDING OFFSET计算）"""
        log_increase = [115.44 * side_length, 53.58 * side_length, 24.87 * side_length,
                        11.54 * side_length, 5.36 * side_length, 2.49 * side_length, 1.15 * side_length]

        front_cols = log_increase
        back_cols = log_increase[::-1]

        middle_cols_length = num_hori_blocks - len(front_cols) - len(back_cols)
        middle_cols = [side_length] * max(middle_cols_length, 0)

        if num_hori_blocks <= len(front_cols):
            col_widths = front_cols[:num_hori_blocks]
        elif num_hori_blocks <= len(front_cols) + len(back_cols):
            col_widths = front_cols + back_cols[:num_hori_blocks - len(front_cols)]
        else:
            col_widths = front_cols + middle_cols + back_cols

        return col_widths

    def generate_startup_file(self, filename, model_file, data_file, param_count,
                              iterations=50, target_misfit=1.0, debug_level=1,
                              resistivity_values=None):
        """生成Startup文件"""
        now = datetime.datetime.now().strftime("%a %b %d %H:%M:%S %Y")
        with open(filename, 'w') as f:
            f.write(f"Format: OCCAMITER_FLEX\n")
            f.write(f"Description: Auto-generated startup file\n")
            f.write(f"Model File: {model_file}\n")
            f.write(f"Data File: {data_file}\n")
            f.write(f"Date/Time: {now}\n")
            f.write(f"Iterations to run: {iterations}\n")
            f.write(f"Target Misfit: {target_misfit}\n")
            f.write(f"Roughness Type: 1\n")
            f.write(f"Diagonal Penalties: 0\n")
            f.write(f"!Modify Roughness: 0, 0, 0, 0, 1.0     ! No roughness modification\n")
            f.write(f"Stepsize Cut Count: 8\n")
            f.write(f"!Model Limits: min,max\n")
            f.write(f"!Model Value Steps: 0.1\n")
            f.write(f"Debug Level: {debug_level}\n")
            f.write(f"Iteration: 0\n")
            f.write(f"Lagrange Value: 5.000000\n")
            f.write(f"Roughness Value: 0.1000000E+11\n")
            f.write(f"Misfit Value: 1000.000\n")
            f.write(f"Misfit Reached: 0\n")
            f.write(f"Param Count: {param_count}\n")

            if resistivity_values is not None and len(resistivity_values) >= param_count:
                values_to_use = resistivity_values[:param_count]
                print(f"使用用户设置的电阻率值，数量: {len(values_to_use)}")
            else:
                values_to_use = np.full(param_count, 2.0)  # 默认2.0 (100 Ω·m)
                print(f"使用默认电阻率值，数量: {len(values_to_use)}")

            i = 0
            for value in values_to_use:
                f.write(f"   {value:.6f}")  # 使用更多小数位确保精度
                i += 1
                if i % 8 == 0:
                    f.write("\n")

            if i % 8 != 0:
                f.write("\n")

            print(f"成功写入 {i} 个电阻率值到 {filename}")

    def generate_model_file(self, filename, mesh_file, num_layers=31, binding_offset=-63640.0,
                            left_diffusion=5, right_diffusion=5, bottom_diffusion=11, horizontal_blocks=64):
        """生成Model文件"""
        with open(filename, 'w') as f:
            f.write("{:<18}{}\n".format("FORMAT:", "OCCAM2MTMOD_1.0"))
            f.write("{:<18}{}\n".format("MODEL NAME:", "Auto-generated model"))
            f.write("{:<18}{}\n".format("DESCRIPTION:", "2D MT model"))
            f.write("{:<18}{}\n".format("MESH FILE:", mesh_file))
            f.write("{:<18}{}\n".format("MESH TYPE:", "PW2D"))
            f.write("{:<18}{}\n".format("STATICS FILE:", "none"))
            f.write("{:<18}{}\n".format("PREJUDICE FILE:", "none"))
            f.write("{:<18}{:.1f}\n".format("BINDING OFFSET:", binding_offset))
            f.write("{:<18}{}\n".format("NUM LAYERS:", num_layers))

            standard_layers = num_layers - bottom_diffusion
            standard_layer_line1 = f"2 {horizontal_blocks}"
            middle_blocks = " ".join(["2"] * (horizontal_blocks - 2))
            standard_layer_line2 = f"{left_diffusion} {middle_blocks} {right_diffusion}"

            for _ in range(standard_layers):
                f.write(f"{standard_layer_line1}\n")
                f.write(f"{standard_layer_line2}\n")

            # 定义底部层的配置：每层的块数和对应的网格聚合数
            bottom_layer_configs = [
                (33, [5] + [4] * 31 + [5]),  # 1 33 -> 5 4 4 ... 4 5 (31个4)
                (33, [5] + [4] * 31 + [5]),  # 1 33 -> 5 4 4 ... 4 5 (31个4)
                (18, [5, 4] + [8] * 15 + [5]),  # 1 18 -> 5 4 8 8 ... 8 5 (15个8)
                (18, [5, 4] + [8] * 15 + [5]),  # 1 18 -> 5 4 8 8 ... 8 5 (15个8)
                (10, [5, 12] + [16] * 7 + [5]),  # 1 10 -> 5 12 16 16 ... 16 5 (7个16)
                (10, [5, 12] + [16] * 7 + [5]),  # 1 10 -> 5 12 16 16 ... 16 5 (7个16)
                (6, [5, 28] + [32] * 3 + [5]),  # 1 6 -> 5 28 32 32 32 5 (3个32)
                (4, [5, 60, 64, 5]),  # 1 4 -> 5 60 64 5
                (3, [5, 124, 5]),  # 1 3 -> 5 124 5
                (3, [5, 124, 5]),  # 1 3 -> 5 124 5
                (3, [5, 124, 5])  # 1 3 -> 5 124 5
            ]

            # 如果用户设置的底部层数超过预定义配置，用最后一个配置填充
            for i in range(bottom_diffusion):
                if i < len(bottom_layer_configs):
                    blocks, block_sizes = bottom_layer_configs[i]
                else:
                    blocks, block_sizes = bottom_layer_configs[-1]

                f.write(f"1 {blocks}\n")

                block_sizes_str = " ".join(str(size) for size in block_sizes)
                f.write(f"{block_sizes_str}\n")

            f.write("NUMBER EXCEPTIONS 0\n")

    def generate_mesh_file(self, filename, hori_nodes=135, vert_nodes=52, fixed_resistivities=0, side_length=1000.0):
        """生成Mesh文件"""
        num_hori_blocks = hori_nodes - 1
        num_vert_layers = vert_nodes - 1

        with open(filename, 'w') as f:
            f.write("Mesh for Halfspace.dat generated by UIMesh.m\n")
            f.write(f"0 {hori_nodes} {vert_nodes} 0 0 2\n")

            col_widths = self.calculate_col_widths(num_hori_blocks, side_length)

            f.write(' '.join(f"{w:.1f}" for w in col_widths[0:2]) + '\n')
            i = 0
            for w in col_widths[2:num_hori_blocks - 2]:
                f.write(f"{w:.1f} ")
                i += 1
                if (i % 5 == 0):
                    f.write("\n")
            f.write(' '.join(f"{w:.1f}" for w in col_widths[num_hori_blocks - 2:num_hori_blocks]) + '\n')

            bottom_log_increase = [2 * side_length, 2 * side_length, 3 * side_length, 4 * side_length,
                                   5 * side_length, 6 * side_length, 7 * side_length, 8 * side_length,
                                   14 * side_length, 30 * side_length, 60 * side_length]
            base_height = side_length
            back_layers = bottom_log_increase
            front_layers_length = num_vert_layers - len(back_layers)
            front_layers = [base_height] * max(front_layers_length, 0)

            if num_vert_layers <= len(back_layers):
                layer_heights = back_layers[:num_vert_layers]
            else:
                layer_heights = front_layers + back_layers

            j = 0
            for h in layer_heights[:num_vert_layers - 1]:
                f.write(f"{h:.1f} ")
                j += 1
                if (j % 5 == 0):
                    f.write("\n")
            f.write(f"{layer_heights[num_vert_layers - 1]:.1f}\n")

            f.write("0\n")

            for _ in range(num_vert_layers):
                f.write('?' * num_hori_blocks + '\n')
                f.write('?' * num_hori_blocks + '\n')
                f.write('?' * num_hori_blocks + '\n')
                f.write('?' * num_hori_blocks + '\n')

    def generate_data_file(self, filename, sites, offsets, frequencies, data_types=[1, 2, 5, 6]):
        """生成Data文件"""
        num_sites = len(sites)
        num_freqs = len(frequencies)
        num_data_per_site_freq = len(data_types)
        total_data = num_sites * num_freqs * num_data_per_site_freq

        with open(filename, 'w') as f:
            f.write("{:<18}{}\n".format("FORMAT:", "OCCAM2MTDATA_1.0"))
            f.write("{:<18}{}\n".format("DESCRIPTION:", "Sites for resolution test setup"))
            f.write("{:<18}{}\n".format("SITES:", num_sites))

            for site in sites:
                f.write(f"{site:<8}\n")

            f.write("{:<18}\n".format("OFFSETS (M):"))
            for offset in offsets:
                f.write(f"{offset:>17.1f}\n")

            f.write("{:<18}{}\n".format("FREQUENCIES:", num_freqs))
            for freq in frequencies:
                f.write(f"{freq:>17.6f}\n")

            f.write("{:<18}{}\n".format("DATA BLOCKS:", total_data))
            f.write("{:4s} {:4s} {:4s} {:8s} {:8s}\n".format("SITE", "FREQ", "TYPE", "DATUM", "ERR"))

            import random
            for site_idx, _ in enumerate(sites, 1):
                for freq_idx, freq in enumerate(frequencies, 1):
                    for dtype in data_types:
                        if dtype in [1, 5]:
                            datum = 2
                            error = 0.01
                        elif dtype in [2, 6]:
                            datum = 45
                            error = 0.1
                        else:
                            datum = 0.0
                            error = 0.01
                        f.write("{:4d} {:4d} {:4d} {:8.4f} {:8.4f}\n".format(
                            site_idx, freq_idx, dtype, datum, error
                        ))


if __name__ == "__main__":
    root = tk.Tk()
    app = Occam2DMTGenerator(root)
    root.mainloop()
