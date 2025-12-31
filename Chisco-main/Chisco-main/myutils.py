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

import numpy as np
from sklearn.cluster import KMeans
import sys

# 检查依赖库
for lib in ['numpy', 'sklearn']:
    try:
        __import__(lib)
    except ImportError:
        print(f"请先安装依赖库: {lib}")
        sys.exit(1)


def kmeans(embedding, k):
    """
    对嵌入向量进行K-means聚类

    参数:
    embedding: 待聚类的嵌入向量，numpy数组，形状为[n_samples, n_features]
    k: 聚类的类别数

    返回:
    centers: 聚类中心，numpy数组，形状为[k, n_features]
    pred: 每个样本的聚类结果，numpy数组，形状为[n_samples,]
    """
    kmeans = KMeans(n_clusters=k, random_state=0).fit(embedding)
    centers = kmeans.cluster_centers_
    pred = kmeans.labels_

    return centers, pred


def cosine_similarity(a, b):
    """
    计算两个向量的余弦相似度

    参数:
    a: 第一个向量，numpy数组
    b: 第二个向量，numpy数组

    返回:
    余弦相似度值
    """
    dot_product = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a == 0 or norm_b == 0:
        return 0

    return dot_product / (norm_a * norm_b)


def normalize_data(data):
    """
    对数据进行归一化处理

    参数:
    data: 待归一化的数据，numpy数组

    返回:
    归一化后的数据
    """
    mean = np.mean(data, axis=0)
    std = np.std(data, axis=0)

    # 避免除以零
    std = np.where(std == 0, 1, std)

    return (data - mean) / std


def split_data(data, labels, test_size=0.2, random_state=42):
    """
    将数据划分为训练集和测试集

    参数:
    data: 特征数据，numpy数组
    labels: 标签数据，numpy数组
    test_size: 测试集比例，浮点数
    random_state: 随机种子

    返回:
    X_train: 训练集特征
    X_test: 测试集特征
    y_train: 训练集标签
    y_test: 测试集标签
    """
    np.random.seed(random_state)
    indices = np.arange(len(data))
    np.random.shuffle(indices)

    split_idx = int(len(data) * (1 - test_size))
    train_indices = indices[:split_idx]
    test_indices = indices[split_idx:]

    X_train = data[train_indices]
    X_test = data[test_indices]
    y_train = labels[train_indices]
    y_test = labels[test_indices]

    return X_train, X_test, y_train, y_test