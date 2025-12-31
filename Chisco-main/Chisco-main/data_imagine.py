# MIT License
# 
# Copyright (c) 2024 Zihan Zhang, Yi Zhao, Harbin Institute of Technology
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
import pickle
import random
import numpy
import torch

# 检查依赖库
required_packages = {
    'numpy': 'numpy',
    'torch': 'torch',
    'transformers': 'transformers'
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
    from transformers import PreTrainedTokenizer
except ImportError as e:
    print(f"导入transformers失败: {e}")
    print("注意: transformers是可选的，如果不使用可以忽略此警告")

def get_imagine(sub: str, epoch: int):
    """获取指定被试和epoch的数据"""
    try:
        root_folder = os.getcwd()
        subject_id = 'A'  # 如果你用的是--id A
        method_str = 'undefined'  # 如果你用的是--method_str undefined
        # 文件名和preprocessing.py一致
        pkl_name = f"sub-01_ses-01_task-imagine_run-01_eeg_{subject_id}_{method_str}_imagine.pkl"
        paths = os.path.join(
            root_folder, "preprocess_output", f"{method_str}_{subject_id}", "pkl", pkl_name
        )
        if not os.path.exists(paths):
            print(f"文件不存在: {paths}")
            return list()
        with open(paths, "rb") as f:
            pickles = pickle.load(f)
        print(f"sub-{sub}, epoch-{epoch}, 样本数: {len(pickles)}")

        for idx, trial in enumerate(pickles):
            assert isinstance(trial['input_features'], numpy.ndarray)
            assert trial['input_features'].dtype == numpy.float64
            assert trial['input_features'].shape == (1, 125, 1651)
            input_features = trial['input_features'][0, :122, :]*1000000
            mean = numpy.absolute(numpy.mean(input_features, axis=1))
            stds = numpy.std(input_features, axis=1)
            assert isinstance(input_features, numpy.ndarray)
            assert input_features.dtype == numpy.float64
            assert input_features.shape == (122, 1651)
            assert (mean > 0).all() and (mean < 10000).all()
            assert (stds > 0).all() and (stds < 10000).all()
        return pickles
        
    except Exception as e:
        print(f"获取数据时出错: {e}")
        return list()

def get_dataset(sub: str):
    try:
        dsplit = {"input_features": [], "labels": []}
        subject_id = 'A'
        method_str = 'undefined'
        pkl_name = f"sub-01_ses-01_task-imagine_run-01_eeg_{subject_id}_{method_str}_imagine.pkl"
        paths = os.path.join(
            os.getcwd(), "preprocess_output", f"{method_str}_{subject_id}", "pkl", pkl_name
        )
        if not os.path.exists(paths):
            print(f"文件不存在: {paths}")
            return dsplit

        epochs = pickle.load(open(paths, "rb"))
        print("类型:", type(epochs))
        features = epochs.get_data()[:, :122, :] * 1e6  # (n_trials, n_channels, n_times)
        features = features.astype(numpy.float32)
        features = torch.tensor(features)
        if epochs.metadata is not None and 'Word' in epochs.metadata.columns:
            labels = [str(x).strip() for x in epochs.metadata['Word']]
        else:
            labels = [str(i) for i in range(features.shape[0])]
        dsplit["input_features"] = [f for f in features]
        dsplit["labels"] = labels
        return dsplit
    except Exception as e:
        print(f"获取数据集时出错: {e}")
        return {"input_features": [], "labels": []}

if __name__ == "__main__":
    # 示例：打印sub-01数据集大小
    d = get_dataset("01")
    print(f"sub-01 run-01 样本数: {len(d['input_features'])}")

with open("preprocess_output/undefined_A/pkl/sub-01_ses-01_task-imagine_run-01_eeg_A_undefined_imagine.pkl", "rb") as f:
    data = pickle.load(f)

print("类型:", type(data))
if isinstance(data, list):
    print("第一个元素类型:", type(data[0]))
    print("第一个元素 keys:", data[0].keys())
    print("第一个元素 input_features 类型:", type(data[0]['input_features']))
    if hasattr(data[0]['input_features'], 'shape'):
        print("input_features shape:", data[0]['input_features'].shape)
    else:
        print("input_features 不是 numpy 数组")