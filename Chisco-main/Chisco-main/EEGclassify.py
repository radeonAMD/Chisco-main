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
import math
import json
import torch
import numpy
import pickle
import random
import argparse
import sys
from torch.utils.data import DataLoader, Dataset, Subset
from transformers import get_linear_schedule_with_warmup
from eegcnn import EEGcnn, PositionalEncoding
from data_imagine import get_dataset
from myutils import kmeans
from collections import defaultdict, Counter
from sklearn.metrics import f1_score

# 检查必要的依赖
try:
    import torch
    import numpy
    from sklearn.metrics import f1_score
    from sklearn.cluster import KMeans as kmeans
    from transformers import get_linear_schedule_with_warmup
except ImportError as e:
    print(f"缺少必要的依赖: {e}")
    print("请运行: pip install torch numpy scikit-learn transformers")
    exit(1)

# 检查数据文件是否存在
def check_data_files():
    """检查必要的数据文件是否存在"""
    root_folder = os.getcwd()
    required_files = [
        os.path.join(root_folder, "Chisco", "json", "textmaps.json"),
        os.path.join(root_folder, "Chisco", "textdataset", "split_data_1.xlsx")
    ]
    
    missing_files = []
    for file_path in required_files:
        if not os.path.exists(file_path):
            missing_files.append(file_path)
    
    if missing_files:
        print("缺少以下数据文件:")
        for file_path in missing_files:
            print(f"  - {file_path}")
        print("\n请确保已下载所有必要的数据文件。")
        return False
    
    return True

class EEGclassification(torch.nn.Module):
    def __init__(self, chans=122, timestamp=165, cls=3, dropout1=0.1, dropout2=0.1, layer=0, pooling=None, size1=8,
                 size2=8, feel1=125, feel2=25):
        super(EEGclassification, self).__init__()
        self.eegcnn = EEGcnn(
            Chans=chans,
            kernLength=feel1,
            F1=size1,
            D=size2,
            F2=size1 * size2,
            dropoutRate=dropout1,
            norm_rate=0.25,
            dropoutType='Dropout'
        )
        self.linear = None  # 动态初始化
        self.cls = cls
        self.layer = layer
        self.pooling = pooling
        if self.layer > 0:
            self.poscode = PositionalEncoding(size1 * size2, dropout=dropout2, max_len=timestamp)
            self.encoder = torch.nn.TransformerEncoder(
                torch.nn.TransformerEncoderLayer(d_model=size1 * size2, nhead=size1 * size2 // 8,
                                                 dim_feedforward=4 * size1 * size2, batch_first=True, dropout=dropout2),
                num_layers=self.layer)

    def forward(self, inputs: torch.Tensor, mask: torch.Tensor):
        hidden = self.eegcnn(inputs)
        print("hidden shape after eegcnn:", hidden.shape)
        # 自动 squeeze/reshape 到 3D
        while hidden.dim() > 3:
            if 1 in hidden.shape[1:-1]:
                hidden = hidden.squeeze()
            else:
                hidden = hidden.reshape(hidden.size(0), -1, hidden.size(-1))
                break
        if hidden.dim() == 2:
            hidden = hidden.unsqueeze(2)
        print("hidden shape before permute:", hidden.shape)
        # 自动 permute 到 [batch, seq_len, feature_dim]
        if hidden.shape[1] < hidden.shape[2]:
            hidden = hidden.permute(0, 2, 1)
        if self.layer > 0:
            hidden = self.poscode(hidden)
            hidden = self.encoder(hidden, src_key_padding_mask=(mask.bool() == False))
        if self.pooling is None:
            hidden = hidden.flatten(start_dim=1)
        elif self.pooling == "mean":
            hidden = torch.sum(hidden * mask.unsqueeze(dim=2), dim=1) / torch.sum(mask, dim=1).unsqueeze(dim=1)
        elif self.pooling == "sums":
            hidden = torch.sum(hidden * mask.unsqueeze(dim=2), dim=1)
        elif self.pooling == "tops":
            hidden = hidden[:, 0, :]
        if self.linear is None:
            self.linear = torch.nn.Linear(hidden.shape[1], self.cls).to(hidden.device)
        output = self.linear(hidden)
        return output


class ImagineDecodeDataset(Dataset):
    def __init__(self, istrain, rand_guess, subject, textmaps):
        self.input_features = []
        self.labels = []
        data = get_dataset(subject)
        inputs = data["input_features"]
        labels = data["labels"]
        print("the length of inputs is {}".format(len(inputs)))
        for index in range(len(inputs)):
            if ((index % 5 == 1) ^ istrain) and textmaps[labels[index]] >= 0:
                self.input_features.append(inputs[index])
                self.labels.append(textmaps[labels[index]])
        print(len(self.input_features), len(self.labels), index, len(inputs), len(labels), Counter(self.labels))
        if rand_guess == 1: random.shuffle(self.input_features)

    def __len__(self):
        return len(self.input_features)

    def __getitem__(self, idx):
        return self.input_features[idx], torch.tensor(self.labels[idx]), torch.ones(165)

    def sample_subset(self, subset_ratio):
        dataset_size = len(self.input_features)
        subset_size = int(dataset_size * subset_ratio)
        indices = list(range(dataset_size))
        random.shuffle(indices)
        sampled_indices = indices[:subset_size]
        self.input_features = [self.input_features[i] for i in sampled_indices]
        self.labels = [self.labels[i] for i in sampled_indices]


class ZucoDecodeDataset(Dataset):
    def __init__(self, istrain, rand_guess, textmaps, textlist):
        self.input_features = []
        self.labels = []
        self.length = []
        with open("zuco_dataset.pkl", "rb") as file:
            data = pickle.load(file)
        inputs = data[0]["input_features"] + data[1]["input_features"] + data[2]["input_features"]
        labels = data[0]["labels"] + data[1]["labels"] + data[2]["labels"]
        textdics = dict()
        for idx, i in enumerate(textlist): textdics[i] = idx
        for index in range(len(inputs)):
            if ((textdics[labels[index]] % 5 == 1) ^ istrain) and textmaps[labels[index]] >= 0:
                self.input_features.append(
                    inputs[index][:, :5000] if inputs[index].shape[1] >= 5000 else torch.nn.functional.pad(
                        inputs[index], (0, 5000 - inputs[index].shape[1])))
                self.length.append(torch.ones(500) if inputs[index].shape[1] >= 5000 else torch.cat(
                    [torch.ones(inputs[index].shape[1] // 10), torch.zeros(500 - inputs[index].shape[1] // 10)], dim=0))
                self.labels.append(textmaps[labels[index]])
                assert isinstance(self.input_features[-1], torch.Tensor) and self.input_features[-1].shape == (
                105, 5000)
                assert isinstance(self.length[-1], torch.Tensor) and self.length[-1].shape == (500,)
                assert isinstance(self.labels[-1], int)
            assert labels[index] in textmaps
            assert labels[index] in textdics
        print(len(self.input_features), len(self.labels), index, len(inputs), len(labels), Counter(self.labels))
        if rand_guess == 1: random.shuffle(self.input_features)

    def __len__(self):
        return len(self.input_features)

    def __getitem__(self, idx):
        return self.input_features[idx], torch.tensor(self.labels[idx]), self.length[idx]


parser = argparse.ArgumentParser()
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--lr1', type=float, default=1e-3)
parser.add_argument('--wd1', type=float, default=0.01)
parser.add_argument('--tau', type=float, default=0.0)
parser.add_argument('--warmup_ratio', type=float, default=0.1)
parser.add_argument('--epoch', type=int, default=10)
parser.add_argument('--batch', type=int, default=16)
parser.add_argument('--train_log', type=int, default=10)
parser.add_argument('--evals_log', type=int, default=100)
parser.add_argument('--checkpoint_log', type=int, default=100)
parser.add_argument('--checkpoint_path', type=str, default='checkpoint')
parser.add_argument('--chans', type=int, default=122)
parser.add_argument('--timestamp', type=int, default=165)
parser.add_argument('--pooling', type=str, default=None)
parser.add_argument('--size1', type=int, default=8)
parser.add_argument('--size2', type=int, default=8)
parser.add_argument('--feel1', type=int, default=125)
parser.add_argument('--feel2', type=int, default=25)
parser.add_argument('--cls', type=int, default=3)
parser.add_argument('--layer', type=int, default=0)
parser.add_argument('--dropout1', type=float, default=0.1)
parser.add_argument('--dropout2', type=float, default=0.1)
parser.add_argument('--sub', type=str, default='01')
parser.add_argument('--rand_guess', type=int,
                    default=0)  # Used to shuffle the correspondence between data input and labels to obtain random values
parser.add_argument('--dataset', type=str, default='imagine_decode')
parser.add_argument('--subset_ratio', type=float, default=1.0)

if __name__ == "__main__":
    # 检查数据文件
    if not check_data_files():
        print("请确保所有必要的数据文件都存在")
        sys.exit(1)
    
    # 解析参数
    args = parser.parse_args()
    print(args)

    # 设置随机种子
    seed = args.seed
    random.seed(seed)
    numpy.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # 创建模型前先加载数据集，检查标签最大值
    if args.dataset == "imagine_decode":
        try:
            root_folder = os.getcwd()
            textmaps_path = os.path.join(root_folder, "Chisco", "json", "textmaps.json")
            if not os.path.exists(textmaps_path):
                print(f"错误: textmaps.json 文件不存在: {textmaps_path}")
                sys.exit(1)
            with open(textmaps_path, "r", encoding='utf-8') as file:
                textmaps_data = json.load(file)
            textmaps = defaultdict(lambda: -1, textmaps_data)
            reversemaps = defaultdict(list)
            for i in textmaps: 
                reversemaps[textmaps[i]].append(i)
            for i in reversemaps: 
                print(i, len(reversemaps[i]), reversemaps[i])
            trainset = ImagineDecodeDataset(True, args.rand_guess, args.sub, textmaps)
            validset = ImagineDecodeDataset(False, False, args.sub, textmaps)
            if len(trainset) == 0 or len(validset) == 0:
                print("警告: 训练集或验证集为空")
                print("请确保已运行 preprocessing.py 生成预处理数据")
                sys.exit(1)
            trainset.sample_subset(args.subset_ratio)
            validset.sample_subset(args.subset_ratio)
            print(f"训练集大小: {len(trainset)}, 验证集大小: {len(validset)}")
            print(f"trainset[1] is {trainset[1]}")
            # 检查标签最大值
            all_labels = [l.item() if hasattr(l, 'item') else l for l in trainset.labels]
            max_label = max(all_labels)
            print(f"[标签检查] 训练集最大标签值: {max_label}, 当前cls参数: {args.cls}")
            args.cls = max_label + 1
            print(f"[自动修正] 已将cls参数自动设置为: {args.cls}")
        except Exception as e:
            print(f"加载数据集时出错: {e}")
            sys.exit(1)

    elif args.dataset == "zuco_decode":
        try:
            textlist = []
            textmaps = defaultdict(lambda: -1)
            with open(os.path.join(os.getcwd(), "zuco1.txt")) as file:
                textlist.extend([i.strip() for i in file.readlines()])
            with open(os.path.join(os.getcwd(), "zuco2.txt")) as file:
                textlist.extend([i.strip() for i in file.readlines()])
            with open(os.path.join(os.getcwd(), "zuco4.txt")) as file:
                textlist.extend([i.strip() for i in file.readlines()])
            with open("embeddingz.pkl", "rb") as file:
                embedding = pickle.load(file)
            print(len(textlist), numpy.array(embedding).shape)
            _, pred = kmeans(embedding, 20)
            pred = pred.tolist()
            for idx, i in enumerate(textlist): 
                textmaps[i] = pred[idx]
            trainset = ZucoDecodeDataset(istrain=True, rand_guess=args.rand_guess, textmaps=textmaps, textlist=textlist)
            validset = ZucoDecodeDataset(istrain=False, rand_guess=False, textmaps=textmaps, textlist=textlist)
        except Exception as e:
            print(f"加载zuco数据集时出错: {e}")
            sys.exit(1)
    else:
        print(f"不支持的数据集: {args.dataset}")
        sys.exit(1)

    # 创建数据加载器
    trainloader = DataLoader(trainset, batch_size=args.batch, shuffle=True)
    validloader = DataLoader(validset, batch_size=args.batch, shuffle=True)

    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    model = EEGclassification(
        chans=args.chans, timestamp=args.timestamp, cls=args.cls, dropout1=args.dropout1,
        dropout2=args.dropout2, layer=args.layer, pooling=args.pooling, size1=args.size1,
        size2=args.size2, feel1=args.feel1, feel2=args.feel2
    )
    model.to(device)

    # 设置损失函数和优化器
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr1, weight_decay=args.wd1)

    # 计算总训练步数和预热步数
    total_steps = len(trainloader) * args.epoch
    warmup_steps = int(total_steps * args.warmup_ratio)

    # 创建学习率调度器
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    # 创建检查点目录
    if not os.path.exists(args.checkpoint_path):
        os.makedirs(args.checkpoint_path)

    # 训练循环
    best_val_acc = 0.0
    global_step = 0

    print(f"开始训练，总epoch数: {args.epoch}")
    for epoch in range(args.epoch):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (inputs, labels, masks) in enumerate(trainloader):
            inputs = inputs.to(device)
            labels = labels.to(device)
            masks = masks.to(device)

            # 调整输入维度
            if args.dataset == "imagine_decode":
                inputs = inputs.permute(0, 2, 1)  # 从 [batch, chans, time] 变为 [batch, time, chans]
            else:
                inputs = inputs.permute(0, 2, 1)[:, :args.timestamp, :]  # 截取时间维度

            optimizer.zero_grad()

            # 前向传播
            outputs = model(inputs, masks)
            loss = criterion(outputs, labels)

            # 反向传播
            loss.backward()
            optimizer.step()
            scheduler.step()

            # 统计
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            global_step += 1

            # 打印训练日志
            if (batch_idx + 1) % args.train_log == 0:
                print(f'Epoch: {epoch + 1}/{args.epoch}, Batch: {batch_idx + 1}/{len(trainloader)}, '
                      f'Loss: {total_loss / (batch_idx + 1):.4f}, '
                      f'Train Acc: {100.0 * correct / total:.2f}%')

        # 验证
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        all_labels = []
        all_preds = []

        with torch.no_grad():
            for inputs, labels, masks in validloader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                masks = masks.to(device)

                # 调整输入维度
                if args.dataset == "imagine_decode":
                    inputs = inputs.permute(0, 2, 1)
                else:
                    inputs = inputs.permute(0, 2, 1)[:, :args.timestamp, :]

                outputs = model(inputs, masks)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(predicted.cpu().numpy())

        # 计算F1分数
        f1 = f1_score(all_labels, all_preds, average='weighted')

        # 打印验证结果
        val_acc = 100.0 * val_correct / val_total
        print(f'Epoch: {epoch + 1}/{args.epoch}, Val Loss: {val_loss / len(validloader):.4f}, '
              f'Val Acc: {val_acc:.2f}%, F1: {f1:.4f}')

        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
            }, os.path.join(args.checkpoint_path, f'best_model_{args.dataset}_{args.sub}.pt'))
            print(f'Saved best model at epoch {epoch + 1} with val acc: {val_acc:.2f}%')

        # 定期保存检查点
        if (epoch + 1) % args.checkpoint_log == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
            }, os.path.join(args.checkpoint_path, f'checkpoint_{args.dataset}_{args.sub}_epoch_{epoch + 1}.pt'))
            print(f'Saved checkpoint at epoch {epoch + 1}')

    print(f'Training completed. Best validation accuracy: {best_val_acc:.2f}%')