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
import math

# 检查依赖库
required_packages = {
    'mne': 'mne',
    'numpy': 'numpy',
    'matplotlib': 'matplotlib'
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
    import mne
    import matplotlib.pyplot as plt
except ImportError as e:
    print(f"导入依赖库失败: {e}")
    sys.exit(1)

# 自动创建figs文件夹
figs_dir = os.path.join(os.getcwd(), 'figs')
os.makedirs(figs_dir, exist_ok=True)

# 适配预处理参数
subject_id = 'A'  # 如果你用的是--id A
method_str = 'undefined'  # 如果你用的是--method_str undefined

# 只处理一个fif文件，路径与preprocessing.py一致
fif_file = os.path.join(
    os.getcwd(), 'preprocess_output', f'{method_str}_{subject_id}', 'fif-epo',
    f'sub-01_ses-01_task-imagine_run-01_eeg_{subject_id}_{method_str}_imagine-epo.fif'
)

if not os.path.exists(fif_file):
    print(f"错误: {fif_file} 不存在")
    print("请先运行 preprocessing.py 生成预处理数据")
    exit(1)

try:
    # 读取Epochs对象
    print(f"正在读取文件: {fif_file}")
    epochs = mne.read_epochs(fif_file, verbose='ERROR')
    
    # bad channel处理（如有需要可自定义）
    C_channels = ['Cz', 'CCP2h', 'CP2', 'CPPz', 'CP1', 'CCP1h', 'FCC1h', 'FCCz', 'FCC2h']
    all_bads = set(epochs.info['bads'])
    epochs.info['bads'] = list(all_bads - set(C_channels))
    print(f"Bad channels list: {all_bads}")
    
    # 计算平均evoked
    imagine_evoked = epochs.average()
    
    # 绘制topomap
    times1 = np.arange(5.1, 5.7, 0.1)
    times2 = np.arange(5.8, 8.1, 0.6)
    times = np.concatenate((times1, times2), axis=0)
    print("正在生成topomap图...")
    time_topomap = imagine_evoked.plot_topomap(times, contours=10)
    time_topomap.savefig(os.path.join(figs_dir, 'imagine_time_topomap.png'))
    print(f"Topomap已保存到: {os.path.join(figs_dir, 'imagine_time_topomap.png')}")
    
    # 绘制ERP图
    print("正在生成ERP图...")
    erp_fig = imagine_evoked.plot()
    erp_fig.savefig(os.path.join(figs_dir, 'erp.png'))
    print(f"ERP图已保存到: {os.path.join(figs_dir, 'erp.png')}")
    
    print("分析完成！")
    
except Exception as e:
    print(f"处理文件时出错: {e}")
    exit(1)
