import os
import shutil
import numpy as np


def find_all_samples(source_dir: str) -> list:
    samples = []
    if not os.path.exists(source_dir):
        return samples
    
    for entry in os.scandir(source_dir):
        if entry.is_dir() and entry.name.startswith("sample_"):
            sample_dir = entry.path
            if os.path.exists(os.path.join(sample_dir, "input.npy")) and \
               os.path.exists(os.path.join(sample_dir, "target.npy")):
                samples.append(sample_dir)
    return samples


def copy_all_samples(source_samples: list, base_dir: str, output_dir: str = "auto_training_data") -> None:
    output_path = os.path.join(base_dir, output_dir)
    os.makedirs(output_path, exist_ok=True)
    
    for entry in os.scandir(output_path):
        if entry.is_dir() and entry.name.startswith("sample_"):
            shutil.rmtree(entry.path)
    
    source_samples.sort()
    
    for idx, sample_dir in enumerate(source_samples):
        new_sample_name = f"sample_{idx:04d}"
        new_sample_path = os.path.join(output_path, new_sample_name)
        shutil.copytree(sample_dir, new_sample_path)


def update_numpy_files(auto_training_dir: str) -> None:
    output_path = os.path.join(auto_training_dir)
    
    inputs_list = []
    targets_list = []
    rms_list = []
    
    sample_dirs = []
    if os.path.exists(output_path):
        for entry in os.scandir(output_path):
            if entry.is_dir() and entry.name.startswith("sample_"):
                sample_dirs.append(entry.path)
    
    sample_dirs.sort(key=lambda x: int(os.path.basename(x).replace("sample_", "")))
    
    for sample_dir in sample_dirs:
        input_file = os.path.join(sample_dir, "input.npy")
        target_file = os.path.join(sample_dir, "target.npy")
        
        if os.path.exists(input_file) and os.path.exists(target_file):
            input_data = np.load(input_file)
            target_data = np.load(target_file)
            
            inputs_list.append(input_data)
            targets_list.append(target_data)
            
            rms_file = os.path.join(sample_dir, "rms.npy")
            if os.path.exists(rms_file):
                rms_list.append(np.load(rms_file))
    
    if inputs_list:
        np.save(os.path.join(output_path, "inputs.npy"), np.array(inputs_list))
    if targets_list:
        np.save(os.path.join(output_path, "targets.npy"), np.array(targets_list))
    if rms_list:
        np.save(os.path.join(output_path, "rms.npy"), np.array(rms_list))
    else:
        np.save(os.path.join(output_path, "rms.npy"), np.zeros(len(targets_list)))


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 定义所有需要处理的源目录（排除 auto_training_data）
    source_dirs = [
        "auto_training_data19",
        "auto_training_data1188"
        "auto_training_data1243",
        "auto_training_data1485",
        "auto_training_data1662",
        "auto_training_data1740",
        "auto_training_data1789",
        "auto_training_data1931",
        "auto_training_data1984"
    ]
    
    all_samples = []
    for source_dir_name in source_dirs:
        source_dir = os.path.join(base_dir, source_dir_name)
        samples = find_all_samples(source_dir)
        all_samples.extend(samples)
        print(f"从 {source_dir_name} 找到 {len(samples)} 个样本")
    
    if not all_samples:
        print("未找到任何样本")
        return
    
    print(f"总共找到 {len(all_samples)} 个样本")
    copy_all_samples(all_samples, base_dir)
    update_numpy_files(os.path.join(base_dir, "auto_training_data"))


if __name__ == "__main__":
    main()
