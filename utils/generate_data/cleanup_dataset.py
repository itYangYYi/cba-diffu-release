"""
清理auto_training_data数据集，删除Misfit Value > 10的样本
直接从iter文件中读取Misfit Value（拟合误差），而不是rms.npy中的模型参数RMS
"""
import os
import numpy as np
import shutil
from pathlib import Path

def get_misfit_from_iter(sample_dir):
    """从iter文件读取Misfit Value"""
    inv_dir = sample_dir / 'inversion'
    if not inv_dir.exists():
        return None
    
    iter_files = list(inv_dir.glob('both*.iter'))
    if not iter_files:
        return None
    
    # 找到迭代号最大的文件（最后一次迭代）
    iter_files.sort()
    last_iter_file = iter_files[-1]
    
    try:
        with open(last_iter_file, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                if 'Misfit Value:' in line:
                    misfit = float(line.split(':')[1].strip())
                    return misfit
    except Exception as e:
        print(f'读取{last_iter_file}失败: {e}')
    
    return None

def cleanup_dataset():
    data_dir = Path('auto_training_data')
    rms_file = data_dir / 'rms.npy'
    inputs_file = data_dir / 'inputs.npy'

    targets_file = data_dir / 'targets.npy'
    
    data_files_exist = rms_file.exists() and inputs_file.exists() and targets_file.exists()
    
    sample_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir() and d.name.startswith('sample_')])
    
    print(f'=== 检查Misfit Value ===')
    print(f'样本目录数: {len(sample_dirs)}')
    
    # 如果数据文件存在则加载，否则设为None
    if data_files_exist:
        rms_all = np.load(rms_file)
        inputs_all = np.load(inputs_file)
        targets_all = np.load(targets_file)
        n_samples = len(rms_all)
        print(f'数据文件中的样本数: {n_samples}')
    else:
        print('数据文件不存在，将只清理目录')
        n_samples = len(sample_dirs)
        rms_all = None
        inputs_all = None
        targets_all = None
    
    # 因为数据文件中的索引0对应sample_dirs[0]，索引1对应sample_dirs[1]，以此类推
    misfit_list = []
    for i, sample_dir in enumerate(sample_dirs):
        if i >= n_samples:
            print(f'警告: 目录数量({len(sample_dirs)}) > 数据文件样本数({n_samples})，只处理前{n_samples}个')
            break
            
        misfit = get_misfit_from_iter(sample_dir)
        if misfit is not None:
            misfit_list.append((sample_dir.name, misfit, i))
            status = '需删除' if misfit > 10 else '有效'
            print(f'{sample_dir.name}: Misfit = {misfit:.2f} [{status}]')
    
    valid_info = [(name, misfit, idx) for name, misfit, idx in misfit_list if misfit <= 10]
    invalid_info = [(name, misfit, idx) for name, misfit, idx in misfit_list if misfit > 10]
    
    print(f'\n有效样本 (Misfit <= 10): {len(valid_info)}')
    print(f'无效样本 (Misfit > 10): {len(invalid_info)}')
    
    if not valid_info:
        print('没有有效样本！')
        for sample_dir in sample_dirs:
            shutil.rmtree(sample_dir)
        np.save(rms_file, np.array([]))
        np.save(inputs_file, np.array([]))
        np.save(targets_file, np.array([]))
        print('已删除所有样本')
        return
    
    for name, misfit, idx in invalid_info:
        sample_path = data_dir / name
        if sample_path.exists():
            print(f'删除目录: {name} (Misfit={misfit:.2f})')
            shutil.rmtree(sample_path)
    
    # 使用valid_info中的idx来过滤数据
    valid_indices = [info[2] for info in valid_info]
    
    print(f'\n=== 清理后 ===')
    print(f'保留样本数: {len(valid_indices)}')
    
    if data_files_exist:
        rms_filtered = rms_all[valid_indices]
        inputs_filtered = inputs_all[valid_indices]
        targets_filtered = targets_all[valid_indices]
        
        np.save(rms_file, rms_filtered)
        np.save(inputs_file, inputs_filtered)
        np.save(targets_file, targets_filtered)
        
        print(f'\n已更新 rms.npy, inputs.npy, targets.npy')
        print(f'新的RMS值: {rms_filtered}')
    else:
        print('\n数据文件不存在，跳过数据文件更新')

if __name__ == '__main__':
    cleanup_dataset()
