# MIT License
# 
# Copyright (c) 2024 Yu Bao, Harbin Institute of Technology
# 
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
# 
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
# 
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import os
import sys
import numpy as np

# 检查依赖库
required_packages = {
    'matplotlib': 'matplotlib',
    'mne': 'mne',
    'scipy': 'scipy',
    'mne_icalabel': 'mne-icalabel'
}

missing_packages = []
for package, pip_name in required_packages.items():
    try:
        __import__(package)
    except ImportError:
        missing_packages.append(pip_name)

if missing_packages:
    print(f"缺少以下依赖库: {', '.join(missing_packages)}")
    print("请运行以下命令安装:")
    print(f"pip install {' '.join(missing_packages)}")
    sys.exit(1)

# 导入依赖库
try:
    import matplotlib.pyplot as plt
    import mne
    from mne.preprocessing import ICA
    from mne_icalabel import label_components
    from scipy.signal import find_peaks
except ImportError as e:
    print(f"导入依赖库失败: {e}")
    sys.exit(1)

# 自动创建figs文件夹
figs_dir = os.path.join(os.getcwd(), 'figs')
os.makedirs(figs_dir, exist_ok=True)

# montage.csv路径
montage_file = os.path.join(os.getcwd(), 'montage.csv')


def load_edf_files(directory):
    """加载EDF文件"""
    raw_list = []
    file_names = []

    if not os.path.exists(montage_file):
        print(f"错误: montage.csv 文件不存在: {montage_file}")
        return raw_list, file_names

    try:
        custom_montage = mne.channels.read_custom_montage(montage_file)
        for filename in os.listdir(directory):
            if filename.endswith(".edf"):
                file_path = os.path.join(directory, filename)
                print(f"正在加载: {filename}")
                raw = mne.io.read_raw_edf(file_path, preload=True)
                raw.set_montage(custom_montage)
                raw = raw.set_eeg_reference("average")
                raw_list.append(raw)
                file_names.append(filename)
                # 只处理一个文件
                break
    except Exception as e:
        print(f"加载EDF文件时出错: {e}")
    
    return raw_list, file_names


def preprocess_data(raw):
    """预处理数据，提取眨眼成分"""
    try:
        raw.filter(l_freq=1, h_freq=100)

        ica = ICA(n_components=30, random_state=97, max_iter="auto", method='infomax', fit_params=dict(extended=True))
        ica.fit(raw)

        ic_labels = label_components(raw, ica, method="iclabel")

        # 查找眨眼成分
        eyeblink_indices = [idx for idx, label in enumerate(ic_labels["labels"]) if label == "eye blink"]

        if not eyeblink_indices:
            print("未找到眨眼成分，尝试使用最高眨眼概率的成分")
            if "eye blink" in ic_labels["labels"]:
                eyeblink_index = ic_labels["labels"].index("eye blink")
                eyeblink_proba = ic_labels["y_pred_proba"][eyeblink_index]
                eyeblink_indices = [np.argmax(eyeblink_proba)]
            else:
                print("未检测到眨眼IC")
                return None

        # 获取眨眼成分
        eyeblink_components = ica.get_sources(raw)._data[eyeblink_indices]

        # 如果有多个眨眼成分，求和
        if len(eyeblink_indices) > 1:
            eyeblink_component = np.sum(eyeblink_components, axis=0)
        else:
            eyeblink_component = eyeblink_components[0]

        return eyeblink_component
        
    except Exception as e:
        print(f"预处理数据时出错: {e}")
        return None


def detect_blinks(eyeblink_component, sfreq, threshold=1.0):
    peaks, _ = find_peaks(eyeblink_component, height=threshold, distance=int(0.5 * sfreq), prominence=0.5,
                          width=int(0.1 * sfreq))
    return peaks


def calculate_blink_frequency(blinks, duration):
    # Calculate blinks per minute
    blinks_per_minute = len(blinks) / (duration / 60)
    return blinks_per_minute


def analyze_blink_frequency_by_phase(raw, file_name):
    eyeblink_component = preprocess_data(raw)
    if eyeblink_component is None:
        return None

    events = mne.find_events(raw, stim_channel='Trigger')
    read_blinks, imagine_blinks, rest_blinks = [], [], []

    for event in events:
        if event[2] == 65380:  # Start of reading phase
            start_time = event[0] / raw.info['sfreq']
            read_end = start_time + 5
            imagine_end = read_end + 3.3
            rest_end = imagine_end + 1.8

            read_blinks.extend(
                detect_blinks(eyeblink_component[int(start_time * raw.info['sfreq']):int(read_end * raw.info['sfreq'])],
                              raw.info['sfreq']))
            imagine_blinks.extend(detect_blinks(
                eyeblink_component[int(read_end * raw.info['sfreq']):int(imagine_end * raw.info['sfreq'])],
                raw.info['sfreq']))
            rest_blinks.extend(detect_blinks(
                eyeblink_component[int(imagine_end * raw.info['sfreq']):int(rest_end * raw.info['sfreq'])],
                raw.info['sfreq']))

    total_read_time = len(events) * 5 / 60
    total_imagine_time = len(events) * 3.3 / 60
    total_rest_time = len(events) * 1.8 / 60

    read_frequency = len(read_blinks) / total_read_time if total_read_time > 0 else 0
    imagine_frequency = len(imagine_blinks) / total_imagine_time if total_imagine_time > 0 else 0
    rest_frequency = len(rest_blinks) / total_rest_time if total_rest_time > 0 else 0

    print(f"File: {file_name}")
    print(f"Read Phase: {read_frequency:.2f} blinks/minute")
    print(f"Imagine Phase: {imagine_frequency:.2f} blinks/minute")
    print(f"Rest Phase: {rest_frequency:.2f} blinks/minute")

    return read_frequency, imagine_frequency, rest_frequency


def analyze_all_files(raw_list, file_names):
    all_frequencies = []
    for raw, file_name in zip(raw_list, file_names):
        frequencies = analyze_blink_frequency_by_phase(raw, file_name)
        if frequencies:
            all_frequencies.append(frequencies)

    return all_frequencies


def calculate_average_frequencies(all_frequencies):
    if not all_frequencies:
        return None

    avg_read = np.mean([f[0] for f in all_frequencies])
    avg_imagine = np.mean([f[1] for f in all_frequencies])
    avg_rest = np.mean([f[2] for f in all_frequencies])

    print("\nOverall Average Frequencies:")
    print(f"Read Phase: {avg_read:.2f} blinks/minute")
    print(f"Imagine Phase: {avg_imagine:.2f} blinks/minute")
    print(f"Rest Phase: {avg_rest:.2f} blinks/minute")

    return avg_read, avg_imagine, avg_rest


def visualize_average_frequencies(avg_frequencies):
    phases = ['Read', 'Imagine', 'Rest']
    plt.figure(figsize=(10, 6))
    plt.bar(phases, avg_frequencies)
    plt.ylabel('Average Blinks per Minute')
    plt.title('Average Eyeblink Frequency by Phase')
    for i, v in enumerate(avg_frequencies):
        plt.text(i, v, f'{v:.2f}', ha='center', va='bottom')
    plt.tight_layout()
    plt.savefig("average_eyeblink_frequency_by_phase.png")
    plt.show()


# Main execution
if __name__ == "__main__":
    chisco_dir = os.path.join(os.getcwd(), 'Chisco')
    # 只处理一个指定的edf文件
    edf_file = "sub-01_ses-01_task-imagine_run-01_eeg.edf"
    edf_path = os.path.join(chisco_dir, "sub-01", "ses-01", "eeg", edf_file)
    
    if not os.path.exists(edf_path):
        print(f"文件不存在: {edf_path}")
        print("请先下载 sub-01_ses-01_task-imagine_run-01_eeg.edf 文件")
        exit(1)
    
    print(f"处理文件: {edf_file}")
    raw_list, file_names = load_edf_files(os.path.dirname(edf_path))
    all_frequencies = analyze_all_files(raw_list, file_names)
    avg_frequencies = calculate_average_frequencies(all_frequencies)
    if avg_frequencies:
        # 保存到figs目录
        plt.switch_backend('Agg')
        phases = ['Read', 'Imagine', 'Rest']
        plt.figure(figsize=(10, 6))
        plt.bar(phases, avg_frequencies)
        plt.ylabel('Average Blinks per Minute')
        plt.title('Average Eyeblink Frequency by Phase')
        for i, v in enumerate(avg_frequencies):
            plt.text(i, v, f'{v:.2f}', ha='center', va='bottom')
        plt.tight_layout()
        plt.savefig(os.path.join(figs_dir, "average_eyeblink_frequency_by_phase.png"))
        print(f"图片已保存到: {os.path.join(figs_dir, 'average_eyeblink_frequency_by_phase.png')}")