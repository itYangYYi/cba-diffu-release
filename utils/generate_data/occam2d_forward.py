import subprocess
import os
import sys
import plot2DMT_fwd
import plot2DMT_iter
import tkinter as tk
from tkinter import simpledialog, messagebox  # 新增导入

from gen_fwd_files import Occam2DMTGenerator


def run_occam2d_forward(occam2d_path, startup_file, output_prefix):
    """
    调用Occam2D执行正演计算
    :param occam2d_path: Occam2D可执行文件的完整路径（如Windows的.exe路径）
    :param startup_file: startup文件名（如"startup.iter"）
    :param output_prefix: 正演结果输出前缀（如"Fwd_test"）
    :return: 执行状态码（0=成功，非0=失败）和输出信息
    """
    # 构建命令列表（推荐用列表形式，避免shell注入风险，跨平台兼容）
    cmd = [
        occam2d_path,
        "-F",  # 正演模式参数
        startup_file,
        output_prefix
    ]

    try:
        print(f"开始执行Occam2D正演：{' '.join(cmd)}")
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,  # 捕获标准输出
            stderr=subprocess.PIPE,  # 捕获错误输出
            universal_newlines=True,  # 替换text=True，兼容Python 3.7以下版本
            encoding="utf-8",  # 编码（Windows可能需改为"gbk"）
            check=False  # 不自动抛出异常（手动处理返回码）
        )

        print("\n=== 正演执行完成 ===")
        print(f"状态码：{result.returncode}（0=成功，非0=失败）")
        print(f"\n标准输出：\n{result.stdout}")

        # 若有错误输出，打印警告
        if result.stderr:
            print(f"\n警告：错误输出\n{result.stderr}")

        return result.returncode, result.stdout, result.stderr

    except FileNotFoundError:
        print(f"错误：未找到Occam2D可执行文件！路径：{occam2d_path}")
        print("请检查：1. Occam2D已安装；2. 路径填写正确（含.exe后缀，如Windows下的occam2d.exe）")
        return -1, "", "Occam2D可执行文件未找到"
    except PermissionError:
        print(f"错误：无权限执行Occam2D！路径：{occam2d_path}")
        print("请检查文件权限（如Linux下chmod +x occam2d）")
        return -2, "", "无执行权限"
    except Exception as e:
        print(f"错误：执行Occam2D时发生异常：{str(e)}")
        return -3, "", f"异常：{str(e)}"


def create_project_folder():
    """创建工区文件夹"""
    root = tk.Tk()
    root.title("Occam2DMT 工区创建")

    window_width = 400
    window_height = 200
    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()
    x = (screen_width - window_width) // 2
    y = (screen_height - window_height) // 2
    root.geometry(f"{window_width}x{window_height}+{x}+{y}")

    tk.Label(root, text="请输入工区名称：", font=("Arial", 12)).pack(pady=20)

    entry_var = tk.StringVar()
    entry = tk.Entry(root, textvariable=entry_var, font=("Arial", 12), width=30)
    entry.pack(pady=10)
    entry.focus_set()

    result = [None]

    def on_ok():
        result[0] = entry_var.get()
        root.quit()
        root.destroy()

    def on_cancel():
        result[0] = None
        root.quit()
        root.destroy()

    button_frame = tk.Frame(root)
    button_frame.pack(pady=20)

    tk.Button(button_frame, text="确定", command=on_ok, width=10, font=("Arial", 10)).pack(side=tk.LEFT, padx=10)
    tk.Button(button_frame, text="取消", command=on_cancel, width=10, font=("Arial", 10)).pack(side=tk.LEFT, padx=10)

    root.bind('<Return>', lambda e: on_ok())

    root.mainloop()

    project_name = result[0]

    if project_name is None:
        if messagebox.askyesno("确认", "确定要退出程序吗？"):
            sys.exit(0)
        else:
            return create_project_folder()  # 递归调用重新创建对话框

    if not project_name.strip():
        messagebox.showerror("错误", "工区名称不能为空！")
        return create_project_folder()  # 递归调用重新创建对话框

    import re
    project_name = re.sub(r'[<>:"/\\|?*]', '_', project_name.strip())

    try:
        if not os.path.exists(project_name):
            os.makedirs(project_name)
            print(f"工区文件夹 '{project_name}' 创建成功")
        else:
            if not messagebox.askyesno("确认", f"工区 '{project_name}' 已存在，是否使用该文件夹？"):
                return create_project_folder()  # 递归调用重新创建对话框

        os.chdir(project_name)
        print(f"当前工作目录: {os.getcwd()}")

        return project_name

    except Exception as e:
        messagebox.showerror("错误", f"创建工区文件夹失败：{str(e)}")
        return create_project_folder()  # 递归调用重新创建对话框


# 主函数：生成文件 + 调用Occam2D正演
if __name__ == "__main__":
    project_name = create_project_folder()

    print(f"正在工区 '{project_name}' 中运行程序...")

    root = tk.Tk()
    root.title(f"Occam2DMT 文件生成器 - {project_name}")  # 在标题中显示工区名称
    app = Occam2DMTGenerator(root)
    root.mainloop()

    # -------------------------- 3. 调用Occam2D执行正演 --------------------------
    output_prefix = "Fwd_test"  # 正演结果输出前缀
    current_dir = os.getcwd()
    parent_dir = os.path.dirname(current_dir)
    # 构建Occam2d.exe的绝对路径
    occam2d_exe_path = os.path.join(parent_dir, "Occam2d.exe")
    if not os.path.exists(occam2d_exe_path):
        print(f"错误：找不到Occam2D可执行文件：{occam2d_exe_path}")
        import shutil

        occam2d_exe_path = shutil.which("occam2d") or shutil.which("Occam2d.exe")
        if occam2d_exe_path:
            print(f"在系统PATH中找到Occam2D: {occam2d_exe_path}")
        else:
            print("请确保Occam2D已正确安装并在系统PATH中")
            sys.exit(1)

    return_code, stdout, stderr = run_occam2d_forward(occam2d_exe_path,
                                                      "startup.iter", output_prefix)

    if return_code == 0:
        print(f"\n✅ 正演成功！结果文件以'{output_prefix}'为前缀生成在工区 '{project_name}' 中")

        try:
            plot2DMT_iter.plot_iter("startup.iter")
            plot2DMT_fwd.plot_fwd_interactive("Fwd_test.fwd")
        except Exception as e:
            print(f"绘图时出现错误：{e}")
    else:
        print(f"\n❌ 正演失败！状态码：{return_code}")
        sys.exit(return_code)  # 失败时退出程序（可选）
