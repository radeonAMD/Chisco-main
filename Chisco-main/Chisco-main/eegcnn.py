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

import math  # 新增导入math模块
import sys

# 检查依赖库
for lib in ['torch']:
    try:
        __import__(lib)
    except ImportError:
        print(f"请先安装依赖库: {lib}")
        sys.exit(1)

import torch
import torch.nn as nn
import torch.nn.functional as F



class EEGcnn(nn.Module):
    def __init__(self, Chans=64, Samples=128,
                 dropoutRate=0.5, kernLength=64, F1=8,
                 D=2, F2=16, norm_rate=0.25, dropoutType='Dropout'):
        super(EEGcnn, self).__init__()

        self.Conv1 = nn.Conv2d(1, F1, (1, kernLength), padding=(0, kernLength // 2), bias=False)
        self.Bn1 = nn.BatchNorm2d(F1)
        self.Conv2 = nn.Conv2d(F1, F1 * D, (Chans, 1), groups=F1, bias=False)
        self.Bn2 = nn.BatchNorm2d(F1 * D)
        self.Pool1 = nn.AvgPool2d((1, 4))
        self.Dropout1 = nn.Dropout(dropoutRate)

        self.Conv3 = nn.Conv2d(F1 * D, F2, (1, 16), padding=(0, 8), bias=False)
        self.Bn3 = nn.BatchNorm2d(F2)
        self.Pool2 = nn.AvgPool2d((1, 8))
        self.Dropout2 = nn.Dropout(dropoutRate)

        self.outSize = Samples // 32

    def forward(self, x):
        # 自动升维到4D
        if x.dim() == 3:
            x = x.unsqueeze(1)
        x = self.Conv1(x)
        x = self.Bn1(x)
        x = self.Conv2(x)
        x = self.Bn2(x)
        x = F.elu(x)
        x = self.Pool1(x)
        x = self.Dropout1(x)
        x = self.Conv3(x)
        x = self.Bn3(x)
        x = F.elu(x)
        x = self.Pool2(x)
        x = self.Dropout2(x)
        # squeeze所有size=1的维度
        x = x.squeeze()
        return x


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))  # 这里用到math
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: [seq_len, batch_size, embedding_dim]
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)