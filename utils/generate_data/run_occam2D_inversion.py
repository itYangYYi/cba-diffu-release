import os
import shutil
import subprocess
import threading
import time
import tkinter as tk
from tkinter import simpledialog, messagebox
import glob
import re
import matplotlib.pyplot as plt
import sys
from plot2DMT_iter import plot_iter
import matplotlib
matplotlib.use('TkAgg')  # 使用TkAgg后端，支持多个独立窗口


def get_inversion_settings():
    """创建自定义居中对话框获取用户输入的反演文件夹名称和模式选择"""
    root = tk.Tk()
    root.title("反演设置")

    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()

    dialog_width = 450
    dialog_height = 250

    x_pos = (screen_width - dialog_width) // 2
    y_pos = (screen_height - dialog_height) // 2

    root.geometry(f"{dialog_width}x{dialog_height}+{x_pos}+{y_pos}")
    root.resizable(False, False)  # 禁止调整大小

    label = tk.Label(root, text="请输入反演文件存储名:", font=("Arial", 12))
    label.pack(pady=10)

    entry_var = tk.StringVar(value="inversion")
    entry = tk.Entry(root, textvariable=entry_var, font=("Arial", 12), width=30)
    entry.pack(pady=5)
    entry.select_range(0, tk.END)  # 选中所有文本，方便用户直接输入
    entry.focus()  # 聚焦到输入框

    mode_label = tk.Label(root, text="选择反演模式:", font=("Arial", 12))
    mode_label.pack(pady=(15, 5))

    mode_frame = tk.Frame(root)
    mode_frame.pack(pady=5)

    modes_var = {
        'both': tk.BooleanVar(value=True),
        'TE': tk.BooleanVar(value=False),
        'TM': tk.BooleanVar(value=False),
        'ALL': tk.BooleanVar(value=False)
    }

    both_cb = tk.Checkbutton(mode_frame, text="both", variable=modes_var['both'], font=("Arial", 10))
    both_cb.grid(row=0, column=0, padx=10, sticky='w')

    te_cb = tk.Checkbutton(mode_frame, text="TE", variable=modes_var['TE'], font=("Arial", 10))
    te_cb.grid(row=0, column=1, padx=10, sticky='w')

    tm_cb = tk.Checkbutton(mode_frame, text="TM", variable=modes_var['TM'], font=("Arial", 10))
    tm_cb.grid(row=0, column=2, padx=10, sticky='w')

    all_cb = tk.Checkbutton(mode_frame, text="ALL", variable=modes_var['ALL'], font=("Arial", 10))
    all_cb.grid(row=0, column=3, padx=10, sticky='w')

    def update_all_mode(*args):
        if modes_var['ALL'].get():
            modes_var['both'].set(True)
            modes_var['TE'].set(True)
            modes_var['TM'].set(True)
        else:
            pass

    def update_individual_modes(*args):
        all_checked = modes_var['both'].get() and modes_var['TE'].get() and modes_var['TM'].get()
        modes_var['ALL'].set(all_checked)

    modes_var['ALL'].trace('w', update_all_mode)
    modes_var['both'].trace('w', update_individual_modes)
    modes_var['TE'].trace('w', update_individual_modes)
    modes_var['TM'].trace('w', update_individual_modes)

    result = [None, None]  # 使用列表以便在嵌套函数中修改

    def on_ok():
        folder_name = entry_var.get().strip()
        if folder_name == "":
            folder_name = "inversion"

        selected_modes = []
        if modes_var['both'].get():
            selected_modes.append('both')
        if modes_var['TE'].get():
            selected_modes.append('TE')
        if modes_var['TM'].get():
            selected_modes.append('TM')

        if not selected_modes:
            selected_modes = ['both', 'TE', 'TM']

        result[0] = folder_name
        result[1] = selected_modes
        root.destroy()

    def on_cancel():
        result[0] = "inversion"
        result[1] = ['both', 'TE', 'TM']  # 默认所有模式
        root.destroy()

    button_frame = tk.Frame(root)
    button_frame.pack(pady=15)

    ok_button = tk.Button(button_frame, text="确定", command=on_ok, width=10)
    ok_button.pack(side=tk.LEFT, padx=10)

    cancel_button = tk.Button(button_frame, text="取消", command=on_cancel, width=10)
    cancel_button.pack(side=tk.LEFT, padx=10)

    root.bind('<Return>', lambda event: on_ok())
    root.bind('<Escape>', lambda event: on_cancel())

    root.mainloop()

    return result[0], result[1]


def create_inversion_directory(folder_name):
    """创建反演文件夹"""
    inversion_dir = folder_name
    if os.path.exists(inversion_dir):
        shutil.rmtree(inversion_dir)
    os.makedirs(inversion_dir)
    return inversion_dir


def copy_required_files(output_dir):
    """复制反演所需的额外文件到目标目录"""
    required_files = ["occam.mesh", "occam.model"]
    copied_files = []

    for file_name in required_files:
        if os.path.exists(file_name):
            shutil.copy2(file_name, os.path.join(output_dir, file_name))
            copied_files.append(file_name)
            print(f"  [OK] Copied: {file_name}")
        else:
            print(f"  [WARN] Required file not found: {file_name}")

    return copied_files


def parse_fwd_file(fwd_file_path):
    """解析正演数据文件"""
    with open(fwd_file_path, 'r') as f:
        content = f.readlines()

    data_start = 0
    for i, line in enumerate(content):
        if "SITE   FREQ   TYPE" in line:
            data_start = i
            break

    header = content[:data_start]
    data_lines = content[data_start:]

    return header, data_lines


def create_data_files(header, data_lines, output_dir, selected_modes):
    """创建数据文件，根据选择的模式创建对应的文件"""

    both_data = []
    te_data = []
    tm_data = []

    for line in data_lines:
        if "SITE" in line and "FREQ" in line and "TYPE" in line:
            both_data.append(line)
            te_data.append(line)
            tm_data.append(line)
        elif line.strip():  # 非空数据行
            both_data.append(line)
            parts = line.split()
            if len(parts) >= 3:
                data_type = int(parts[2])
                if data_type in [1, 2]:  # TE模式
                    te_data.append(line)
                elif data_type in [5, 6]:  # TM模式
                    tm_data.append(line)

    def update_data_blocks(header, data_count):
        new_header = []
        for line in header:
            if "DATA BLOCKS:" in line:
                parts = line.split(":")
                if len(parts) >= 2:
                    new_line = f"{parts[0]}:{parts[1].split()[0]}       {data_count}\n"
                    new_header.append(new_line)
                else:
                    new_header.append(line)
            else:
                new_header.append(line)
        return new_header

    created_files = []

    if 'both' in selected_modes:
        both_count = len(
            [line for line in both_data if line.strip() and not any(x in line for x in ["SITE", "FREQ", "TYPE"])])
        both_header = update_data_blocks(header, both_count)

        with open(os.path.join(output_dir, "both.dat"), 'w') as f:
            f.writelines(both_header)
            f.writelines(both_data)
        created_files.append("both.dat")
        print(f"  - both.dat: {both_count} 个数据点")

    if 'TE' in selected_modes:
        te_count = len(
            [line for line in te_data if line.strip() and not any(x in line for x in ["SITE", "FREQ", "TYPE"])])
        te_header = update_data_blocks(header, te_count)

        with open(os.path.join(output_dir, "TE.dat"), 'w') as f:
            f.writelines(te_header)
            f.writelines(te_data)
        created_files.append("TE.dat")
        print(f"  - TE.dat: {te_count} 个数据点")

    if 'TM' in selected_modes:
        tm_count = len(
            [line for line in tm_data if line.strip() and not any(x in line for x in ["SITE", "FREQ", "TYPE"])])
        tm_header = update_data_blocks(header, tm_count)

        with open(os.path.join(output_dir, "TM.dat"), 'w') as f:
            f.writelines(tm_header)
            f.writelines(tm_data)
        created_files.append("TM.dat")
        print(f"  - TM.dat: {tm_count} 个数据点")

    print(f"创建数据文件完成: {', '.join(created_files)}")


def parse_original_resistivity_format(startup_file_path):
    """解析原始启动文件的电阻率格式"""
    with open(startup_file_path, 'r') as f:
        content = f.read()

    lines = content.split('\n')
    param_start = -1
    for i, line in enumerate(lines):
        if "Param Count:" in line:
            param_start = i + 1
            break

    if param_start == -1:
        return None, 8  # 默认8列

    resistivity_lines = []
    cols_per_line = 8  # 默认值

    for i in range(param_start, min(param_start + 5, len(lines))):
        if lines[i].strip():
            resistivity_lines.append(lines[i])
            values = lines[i].split()
            if len(values) > 0:
                cols_per_line = len(values)
                break

    return resistivity_lines, cols_per_line


def create_startup_files(startup_file_path, output_dir, selected_modes):
    """创建启动文件，根据选择的模式创建对应的文件，保持原始电阻率格式"""
    with open(startup_file_path, 'r') as f:
        content = f.read()

    original_resistivity, cols_per_line = parse_original_resistivity_format(startup_file_path)

    lines = content.split('\n')
    param_count = 0
    for line in lines:
        if "Param Count:" in line:
            try:
                param_count = int(line.split(":")[1].strip())
                break
            except:
                pass

    if param_count == 0:
        param_count = content.count("2.000000") + content.count("0.698970") + content.count("4.000000")

    print(f"检测到参数数量: {param_count}, 每行 {cols_per_line} 列")

    full_resistivity = ""
    lines_needed = (param_count + cols_per_line - 1) // cols_per_line  # 向上取整

    for i in range(lines_needed):
        values_in_line = min(cols_per_line, param_count - i * cols_per_line)
        line_values = ["2.000000"] * values_in_line

        line = "   " + "   ".join(line_values)
        if i < lines_needed - 1:
            line += "\n"
        full_resistivity += line

    param_start = -1
    for i, line in enumerate(lines):
        if "Param Count:" in line:
            param_start = i
            break

    if param_start != -1:
        header = '\n'.join(lines[:param_start + 1]) + '\n'
    else:
        header = content

    configs = []
    if 'both' in selected_modes:
        configs.append(("startup_both.iter", "both.dat"))
    if 'TE' in selected_modes:
        configs.append(("startup_TE.iter", "TE.dat"))
    if 'TM' in selected_modes:
        configs.append(("startup_TM.iter", "TM.dat"))

    for startup_name, data_file in configs:
        new_content = header.replace("Data File: mysurvey.dat", f"Data File: {data_file}")
        new_content += full_resistivity

        with open(os.path.join(output_dir, startup_name), 'w') as f:
            f.write(new_content)

    created_files = [startup_name for startup_name, _ in configs]
    print(f"创建启动文件完成: {', '.join(created_files)}")


def format_time(seconds):
    """格式化时间显示"""
    if seconds < 60:
        return f"{seconds:.2f}秒"
    elif seconds < 3600:
        minutes = seconds // 60
        seconds = seconds % 60
        return f"{int(minutes)}分{seconds:.2f}秒"
    else:
        hours = seconds // 3600
        minutes = (seconds % 3600) // 60
        seconds = seconds % 60
        return f"{int(hours)}时{int(minutes)}分{seconds:.2f}秒"


def run_inversion(output_dir, selected_modes):
    """运行反演命令，使用与标准脚本相同的命令格式，并计时"""


    script_dir = os.path.dirname(os.path.abspath(__file__))

    occam2d_path = os.path.join(script_dir, "occam2d")
    if os.name == 'nt' and not occam2d_path.endswith('.exe'):
        occam2d_path += '.exe'

    if not os.path.exists(occam2d_path):
        import shutil
        if shutil.which("occam2d"):
            occam2d_path = "occam2d"
        else:
            print(f"错误: 找不到occam2d可执行文件: {occam2d_path}")
            print("请确保occam2d在脚本同一目录中或在系统PATH中")
            return False, {}

    # # 根据选择的模式构建命令
    # commands = []
    # if 'both' in selected_modes:
    #     commands.append(("both", f"{occam2d_path} startup_both.iter both > both.log"))
    # if 'TE' in selected_modes:
    #     commands.append(("TE", f"{occam2d_path} startup_TE.iter TE > TE.log"))
    # if 'TM' in selected_modes:
    #     commands.append(("TM", f"{occam2d_path} startup_TM.iter TM > TM.log"))

    commands = []
    if 'both' in selected_modes:
        commands.append(("both", f"{occam2d_path} startup_both.iter both"))
    if 'TE' in selected_modes:
        commands.append(("TE", f"{occam2d_path} startup_TE.iter TE"))
    if 'TM' in selected_modes:
        commands.append(("TM", f"{occam2d_path} startup_TM.iter TM"))

    print(f"开始运行反演 ({', '.join(selected_modes)} 模式)...")

    original_dir = os.getcwd()
    os.chdir(output_dir)

    mode_times = {}
    total_start_time = time.time()

    try:
        for mode, cmd in commands:
            print(f"\n运行 {mode} 模式: {cmd}")
            mode_start_time = time.time()

            # try:
            #     # 直接执行完整命令，实时显示输出
            #     process = subprocess.Popen(
            #         cmd,
            #         shell=True,
            #         stdout=subprocess.PIPE,  # 捕获标准输出
            #         stderr=subprocess.STDOUT,  # 将标准错误重定向到标准输出
            #         universal_newlines=True,  # 以文本模式读取输出
            #         bufsize=1  # 行缓冲
            #     )
            #
            #     # 实时读取并打印输出
            #     for line in iter(process.stdout.readline, ''):
            #         print(line, end='')  # 实时打印到控制台
            #
            #     process.stdout.close()
            #     process.wait()  # 等待命令完成

            try:
                log_file_path = f"{mode}.log"
                print(f"日志文件路径: {log_file_path}")
                with open(log_file_path, 'w') as log_file:
                    process = subprocess.Popen(
                        cmd,
                        shell=True,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        universal_newlines=True,
                        bufsize=1
                    )

                    for line in process.stdout:
                        log_file.write(line)
                        log_file.flush()
                        print(line, end='')

                    process.wait()

                mode_end_time = time.time()
                mode_time = mode_end_time - mode_start_time
                mode_times[mode] = mode_time

                if process.returncode == 0:
                    print(f"  [OK] {mode} mode completed - Time: {format_time(mode_time)}")
                else:
                    print(f"  [FAIL] {mode} mode failed (return code: {process.returncode}) - Time: {format_time(mode_time)}")
            except Exception as e:
                mode_end_time = time.time()
                mode_time = mode_end_time - mode_start_time
                mode_times[mode] = mode_time
                print(f"  [ERROR] {mode} mode error: {e} - Time: {format_time(mode_time)}")

        total_end_time = time.time()
        total_time = total_end_time - total_start_time

        print(f"\n{'=' * 50}")
        print(f"所有模式反演完成!")
        print(f"总用时: {format_time(total_time)}")
        print(f"各模式用时详情:")
        for mode, mode_time in mode_times.items():
            print(f"  - {mode} 模式: {format_time(mode_time)}")
        print(f"{'=' * 50}")

        return True, mode_times

    finally:
        os.chdir(original_dir)


def find_latest_iter_files(inversion_dir, selected_modes):
    """查找最新的iter文件"""
    patterns = {}
    if 'both' in selected_modes:
        patterns['both'] = os.path.join(inversion_dir, 'both*.iter')
    if 'TE' in selected_modes:
        patterns['TE'] = os.path.join(inversion_dir, 'TE*.iter')
    if 'TM' in selected_modes:
        patterns['TM'] = os.path.join(inversion_dir, 'TM*.iter')

    latest_files = {}

    for mode, pattern in patterns.items():
        files = glob.glob(pattern)
        if not files:
            print(f"警告: 未找到 {mode} 模式的iter文件")
            continue

        # 提取迭代号并找到最大的
        max_iter = -1
        latest_file = None

        for file in files:
            match = re.search(r'(\d+)\.iter$', file)
            if match:
                iter_num = int(match.group(1))
                if iter_num > max_iter:
                    max_iter = iter_num
                    latest_file = file

        if latest_file:
            latest_files[mode] = latest_file
            print(f"找到 {mode} 模式最新文件: {os.path.basename(latest_file)} (迭代 {max_iter})")

    return latest_files


def plot_results(inversion_dir, latest_files):
    """绘制反演结果 - 使用顺序但非阻塞的方式显示多个图形"""
    # if not PLOT_AVAILABLE:
    #     print("警告: 绘图模块不可用，跳过绘图")
    #     return

    if not latest_files:
        print("警告: 未找到任何iter文件，无法绘图")
        return

    print("开始绘制反演结果...")

    figures = []

    for i, (mode, iter_file) in enumerate(latest_files.items()):
        print(f"绘制 {mode} 模式结果...")

        fig, ax = plot_iter(iter_file)

        fig.canvas.manager.set_window_title(f"{mode} Mode - Occam2DMT Result")

        figures.append(fig)

        plt.pause(0.5)


    print("所有图形已创建，请查看弹出的窗口")
    print("注意: 关闭所有图形窗口后程序将继续执行")

    try:
        plt.show(block=True)
    except Exception as e:
        print(f"显示图形时出错: {e}")

    print("图形显示已完成")


def check_existing_results_by_mode(inversion_dir, selected_modes):
    """按模式检查是否存在已有的反演结果"""
    if not os.path.exists(inversion_dir):
        return {mode: False for mode in selected_modes}, "文件夹不存在"

    existing_modes = {}
    all_messages = []

    for mode in selected_modes:
        log_file = os.path.join(inversion_dir, f"{mode}.log")
        iter_pattern = os.path.join(inversion_dir, f"{mode}*.iter")
        iter_files = glob.glob(iter_pattern)

        log_exists = os.path.exists(log_file) and os.path.getsize(log_file) > 0
        iter_exists = len(iter_files) > 0

        if log_exists and iter_exists:
            # 提取最新的迭代文件
            max_iter = -1
            latest_file = None
            for file in iter_files:
                match = re.search(r'(\d+)\.iter$', file)
                if match:
                    iter_num = int(match.group(1))
                    if iter_num > max_iter:
                        max_iter = iter_num
                        latest_file = file

            if latest_file:
                existing_modes[mode] = True
                all_messages.append(f"{mode}模式: 已存在 (迭代{max_iter})")
            else:
                existing_modes[mode] = False
                all_messages.append(f"{mode}模式: 日志存在但无有效迭代文件")
        else:
            existing_modes[mode] = False
            if log_exists and not iter_exists:
                all_messages.append(f"{mode}模式: 日志存在但无迭代文件")
            elif not log_exists and iter_exists:
                all_messages.append(f"{mode}模式: 迭代文件存在但无日志")
            else:
                all_messages.append(f"{mode}模式: 无结果")

    message = "\n".join(all_messages)
    return existing_modes, message


def main():
    """主函数"""
    print("开始准备Occam2D反演...")

    root = tk.Tk()
    root.withdraw()  # 隐藏主窗口

    from tkinter import filedialog
    workspace_dir = filedialog.askdirectory(
        title="请选择工区文件夹",
        initialdir=os.getcwd()
    )

    root.destroy()

    if not workspace_dir:
        print("用户取消选择工区，程序退出")
        return

    original_workspace = os.getcwd()
    os.chdir(workspace_dir)
    print(f"已选择工区: {workspace_dir}")

    folder_name, selected_modes = get_inversion_settings()
    print(f"使用反演文件夹: {folder_name}")
    print(f"选择的反演模式: {', '.join(selected_modes)}")

    fwd_file = "Fwd_test.fwd"
    startup_file = "startup.iter"

    if not os.path.exists(fwd_file):
        print(f"错误: 在工区目录中找不到正演数据文件 {fwd_file}")
        os.chdir(original_workspace)
        return
    if not os.path.exists(startup_file):
        print(f"错误: 在工区目录中找不到启动文件 {startup_file}")
        os.chdir(original_workspace)
        return

    if not os.path.exists(folder_name):
        inversion_dir = create_inversion_directory(folder_name)
        print(f"创建反演目录: {inversion_dir}")
    else:
        inversion_dir = folder_name
        print(f"使用现有目录: {inversion_dir}")

    existing_modes, result_msg = check_existing_results_by_mode(inversion_dir, selected_modes)

    modes_to_run = []
    modes_to_skip = []

    for mode in selected_modes:
        if existing_modes.get(mode, False):
            modes_to_skip.append(mode)
        else:
            modes_to_run.append(mode)

    print(f"\n检查结果:")
    print(result_msg)
    print(f"\n需要运行的模式: {', '.join(modes_to_run) if modes_to_run else '无'}")
    print(f"跳过运行的模式: {', '.join(modes_to_skip) if modes_to_skip else '无'}")

    # # 如果所有模式都已存在，询问用户是否重新运行
    # if not modes_to_run and modes_to_skip:
    #     root = tk.Tk()
    #     root.withdraw()
    #     rerun_choice = messagebox.askyesno(
    #         "所有模式已存在",
    #         f"所有选择的反演模式都已存在结果。\n\n是否重新运行所有模式？\n(选择'否'将直接使用现有结果)"
    #     )
    #     root.destroy()
    #
    #     if rerun_choice:
    #         modes_to_run = selected_modes.copy()
    #         modes_to_skip = []
    #         print("用户选择重新运行所有模式")
    #     else:
    #         print("用户选择使用现有结果，跳过所有反演计算")

    print("\n检查必需文件...")
    required_files = ["occam.mesh", "occam.model"]
    need_copy = False
    for file_name in required_files:
        target_path = os.path.join(inversion_dir, file_name)
        if not os.path.exists(target_path):
            need_copy = True
            break

    if need_copy:
        print("复制必需文件...")
        copied_files = copy_required_files(inversion_dir)
    else:
        print("必需文件已存在，跳过复制")

    data_files_exist = all(
        os.path.exists(os.path.join(inversion_dir, f"{mode}.dat"))
        for mode in modes_to_run
    )

    if not data_files_exist and modes_to_run:
        # 处理数据文件（为所有选择模式创建，包括跳过的，因为绘图需要）
        print("处理正演数据文件...")
        header, data_lines = parse_fwd_file(fwd_file)
        create_data_files(header, data_lines, inversion_dir, selected_modes)
    else:
        print("数据文件已存在，跳过创建")

    startup_files_exist = all(
        os.path.exists(os.path.join(inversion_dir, f"startup_{mode}.iter"))
        for mode in modes_to_run
    )

    if not startup_files_exist and modes_to_run:
        # 处理启动文件（为所有选择模式创建，包括跳过的，因为绘图需要）
        print("处理启动文件...")
        create_startup_files(startup_file, inversion_dir, selected_modes)
    else:
        print("启动文件已存在，跳过创建")

    if modes_to_run:
        success, mode_times = run_inversion(inversion_dir, modes_to_run)

        if success:
            print(f"\n反演完成！所有反演文件已保存在: {inversion_dir}/")
        else:
            print(f"\n反演执行失败，请检查错误信息。")
    else:
        print("\n无需运行反演，所有选择模式已有结果")
        success = True

    if success:
        print("\n查找最新的反演结果文件...")
        latest_files = find_latest_iter_files(inversion_dir, selected_modes)

        # if latest_files:
        #     # 询问用户是否要绘制结果
        #     root = tk.Tk()
        #     root.withdraw()
        #     plot_choice = messagebox.askyesno("绘图选项", "是否要绘制反演结果图？")
        #     root.destroy()
        #
        #     if plot_choice:
        #         print("开始绘制反演结果...")
        #         plot_results(inversion_dir, latest_files)
        #     else:
        #         print("用户选择不绘制结果图。")
        # else:
        #     print("未找到可用的反演结果文件。")
        plot_results(inversion_dir, latest_files)
    else:
        print("\n反演执行失败，请检查错误信息。")

    os.chdir(original_workspace)
    print(f"已切换回原始工作目录: {original_workspace}")


if __name__ == "__main__":
    main()
