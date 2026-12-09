# Third-party license notices
#
# MIT License
#
# Copyright (c) 2023 dapowan
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import csv
import random
import torch
import math
import numpy as np
from torch.utils.data import Dataset


WINDOW_SIZE = 20
EMBEDDING_SIZE = 36
FEATURES = ("VOC", "Speed")
SUPERVISED_SPLITS = ("finetune", "val", "test")
SPLIT_FILES = {
    "pretrain": "train_pretrain_0.99_train_1Hz.csv",
    "pretrain_val": "train_pretrain_0.99_test_1Hz.csv",
    "finetune": "train_finetune_0.01_1Hz.csv",
    "val": "val_1Hz.csv",
    "test": "test_1Hz.csv",
}


def read_series(data_dir, split, columns):
    path = data_dir / SPLIT_FILES[split]
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(columns).difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path.name}: missing columns {', '.join(sorted(missing))}")
        try:
            data = np.array([[row[name] for name in columns] for row in reader], dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path.name}: expected numeric values in {columns}") from exc
    if len(data) < WINDOW_SIZE:
        raise ValueError(f"{path.name}: at least {WINDOW_SIZE} rows are required")
    if not np.isfinite(data).all():
        raise ValueError(f"{path.name}: found non-finite values in {columns}")
    return data


def read_features(data_dir, split):
    return read_series(data_dir, split, FEATURES) / np.array([2000, 23], dtype=np.float32)


def embedding_path(run_dir, split):
    return run_dir / f"MobiAir_0.4_36_{split}.npy"

def set_seeds(seed):
    "set random seeds"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def get_device(gpu):
    "get device (CPU or GPU)"
    if gpu is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device("cuda:" + gpu if torch.cuda.is_available() else "cpu")
    n_gpu = torch.cuda.device_count()
    print("%s (%d GPUs)" % (device, n_gpu))
    return device

def split_last(x, shape):
    "split the last dimension to given shape"
    shape = list(shape)
    assert shape.count(-1) <= 1
    if -1 in shape:
        shape[shape.index(-1)] = x.size(-1) // -np.prod(shape)
    return x.view(*x.size()[:-1], *shape)


def merge_last(x, n_dims):
    "merge the last n_dims to a dimension"
    s = x.size()
    assert n_dims > 1 and n_dims < len(s)
    return x.view(*s[:-n_dims], -1)

def span_mask(seq_len, max_gram=3, p=0.2, goal_num_predict=15):
    ngrams = np.arange(1, max_gram + 1, dtype=np.int64)
    pvals = p * np.power(1 - p, np.arange(max_gram))
    pvals /= pvals.sum(keepdims=True)
    mask_pos = set()
    while len(mask_pos) < goal_num_predict:
        n = np.random.choice(ngrams, p=pvals) #从ngram中随机选取1个元素（mask长度），每个元素选取的概率是pvals
        n = min(n, goal_num_predict - len(mask_pos))
        anchor = np.random.randint(seq_len)
        if anchor in mask_pos:
            continue
        for i in range(anchor, min(anchor + n, seq_len - 1)):
            mask_pos.add(i)
    return list(mask_pos)

def merge_dataset(data, label, mode='all'): #筛选出有label的数据
    index = np.zeros(data.shape[0], dtype=bool)
    label_new = []
    for i in range(label.shape[0]):
        if mode == 'all':
            count = 0
            for j in label[i,:,0]:
                if j > -1:
                    count += 1 
            if count == 20:
                index[i] = True
                label_new.append(label[i,:,:])                  
            # temp_label = np.unique(label[i])
            # if temp_label.size == 1:
            #     index[i] = True
            #     label_new.append(label[i, 0])
        elif mode == 'any':
            index[i] = True
            if np.any(label[i] > 0):
                temp_label = np.unique(label[i])
                if temp_label.size == 1:
                    label_new.append(temp_label[0])
                else:
                    label_new.append(temp_label[1])
            else:
                label_new.append(0)
        else:
            index[i] = ~index[i]
            label_new.append(label[i, 0])
    # print('Before Merge: %d, After Merge: %d' % (data.shape[0], np.sum(index)))
    return data[index], np.array(label_new)

def reshape_data(data, labels, merge):  
    labels = labels.reshape(labels.shape[0] * labels.shape[1], 1, labels.shape[2]).squeeze()
    data = data.reshape(data.shape[0] * data.shape[1], 1, data.shape[2]).squeeze()
    index = np.zeros(data.shape[0], dtype=bool)
    for i in range(labels.shape[0]):
        if (labels[i]>= 5).all() :
            index[i] = True
    data = data[index, ...]
    data = data[:data.shape[0]//merge*merge, :]
    data = np.expand_dims(data, axis=1).reshape(data.shape[0]//merge, merge, data.shape[1])
    return data

def reshape_label(labels, merge):
    labels = labels.reshape(labels.shape[0] * labels.shape[1], 1, labels.shape[2]).squeeze()
    index = np.zeros(labels.shape[0], dtype=bool)
    for i in range(labels.shape[0]):
        if (labels[i]>= 5).all():
            index[i] = True
    labels = labels[index, ...]
    labels = labels[:labels.shape[0]//merge*merge, :]
    labels = np.expand_dims(labels, axis=1).reshape(labels.shape[0]//merge, merge, labels.shape[1])
    # print(labels.shape)
    return labels

def prepare_pretrain_dataset(data, labels, training_rate, seed=None):
    set_seeds(seed)
    data_train, label_train, data_vali, label_vali, data_test, label_test = partition_and_reshape(data, labels, training_rate=training_rate, vali_rate=0.1)
    return data_train, data_vali

def prepare_regression_dataset(data, labels, label_index=0, training_rate=0.8, label_rate=1.0, change_shape=True
                               , merge=0, merge_mode='all', seed=None, balance=False):

    set_seeds(seed)
    data_train, label_train, data_vali, label_vali, data_test, label_test \
        = partition_and_reshape(data, labels, label_index=label_index, training_rate=training_rate, vali_rate=0.1
                                , change_shape=change_shape, merge=merge, merge_mode=merge_mode)
    # set_seeds(seed)
    # if balance:
    #     data_train_label, label_train_label, _, _ \
    #         = prepare_simple_dataset_balance(data_train, label_train, training_rate=label_rate)
    # else:
    #     data_train_label, label_train_label, _, _ \
    #         = prepare_simple_dataset(data_train, label_train, training_rate=label_rate)
    return data_train, label_train, data_vali, label_vali, data_test, label_test

def partition_and_reshape(data, labels, label_index=0, training_rate=0.0025, vali_rate=0.0025, change_shape=False, merge=0, merge_mode='all', shuffle=True):
    if change_shape: #需要考虑变更delta
        # data = reshape_data(data, labels, merge)
        labels = reshape_label(labels, merge)
    arr = np.arange(data.shape[0])
    if shuffle:
        np.random.shuffle(arr)
    data = data[arr]
    labels = labels[arr]
    # if change_shape and merge != 0:
    #     data, labels = merge_dataset(data, labels, mode=merge_mode)
    train_num = int(data.shape[0] * training_rate)
    vali_num = int(data.shape[0] * vali_rate)
    data_train = data[:train_num, ...]
    data_vali = data[train_num:train_num+vali_num, ...]
    # data_test = data[-2000:, ...]
    data_test = data[train_num+vali_num:, ...]
    # t = np.min(labels[:, :, label_index])
    label_train = labels[:train_num, ...,:]
    label_vali = labels[train_num:train_num+vali_num, ...,:]
    label_test = labels[train_num+vali_num:, ...,:]
    # if change_shape:
    #     data_train = reshape_data(data_train, merge)
    #     data_vali = reshape_data(data_vali, merge)
    #     data_test = reshape_data(data_test, merge)
    #     label_train = reshape_label(label_train, merge)
    #     label_vali = reshape_label(label_vali, merge)
    #     label_test = reshape_label(label_test, merge)
    # if change_shape and merge != 0:
    #     data_train, label_train = merge_dataset(data_train, label_train, mode=merge_mode)
    #     data_test, label_test = merge_dataset(data_test, label_test, mode=merge_mode)
    #     data_vali, label_vali = merge_dataset(data_vali, label_vali, mode=merge_mode)
    print('Train Size: %d, Vali Size: %d, Test Size: %d' % (data_train.shape[0], data_vali.shape[0], data_test.shape[0]))
    return data_train, label_train, data_vali, label_vali, data_test, label_test

def prepare_simple_dataset(data, labels, training_rate=0.2):
    arr = np.arange(data.shape[0])
    np.random.shuffle(arr)
    data = data[arr]
    labels = labels[arr]
    train_num = int(data.shape[0] * training_rate)
    data_train = data[:train_num, ...]
    data_test = data[train_num:, ...]
    t = np.min(labels)
    label_train = labels[:train_num] - t
    label_test = labels[train_num:] - t
    labels_unique = np.unique(labels)
    label_num = []
    for i in range(labels_unique.size):
        label_num.append(np.sum(labels == labels_unique[i]))
    print('Label Size: %d, Unlabel Size: %d. Label Distribution: %s'
          % (label_train.shape[0], label_test.shape[0], ', '.join(str(e) for e in label_num)))
    return data_train, label_train, data_test, label_test


def prepare_simple_dataset_balance(data, labels, training_rate=0.8):
    labels_unique = np.unique(labels)
    label_num = []
    for i in range(labels_unique.size):
        label_num.append(np.sum(labels == labels_unique[i]))
    train_num = min(min(label_num), int(data.shape[0] * training_rate / len(label_num))) #所使用label rate对应每种标签平均的出现次数，不得多于最少的标签的数量
    if train_num == min(label_num):
        print("Warning! You are using all of label %d." % label_num.index(train_num))
    index = np.zeros(data.shape[0], dtype=bool)
    for i in range(labels_unique.size):
        class_index = np.argwhere(labels == labels_unique[i])  #返回labels_unique[i]在所对应的labels的所有位置
        class_index = class_index.reshape(class_index.size)
        np.random.shuffle(class_index)
        temp = class_index[:train_num] #随机选择train_num个置为True，for循环保证所有标签类型都会出现在classifier训练数据中，且每种标签的数量在label rate限定范围内
        index[temp] = True 
    t = np.min(labels)
    data_train = data[index, ...]
    data_test = data[~index, ...]
    label_train = labels[index, ...] - t
    label_test = labels[~index, ...] - t
    print('Balance Label Size: %d, Unlabel Size: %d; Real Label Rate: %0.3f' % (label_train.shape[0], label_test.shape[0]
                                                               , label_train.shape[0] * 1.0 / labels.size))
    return data_train, label_train, data_test, label_test

class Pipeline():
    """ Pre-process Pipeline Class : callable """
    def __init__(self):
        super().__init__()

    def __call__(self, instance):
        raise NotImplementedError

class Preprocess4keep(Pipeline): 
    """ Pre-processing steps for pretraining transformer """
    def __init__(self, feature_len):
        super().__init__()
        self.feature_len = feature_len

    def __call__(self, instance):      
        instance_new = instance.copy()[:, :self.feature_len]
        return instance_new

class Preprocess4Mask: #最开始的数据预处理：构建掩码模型（MLM）
    """ Pre-processing steps for pretraining transformer """
    def __init__(self, mask_cfg):
        self.mask_ratio = mask_cfg.mask_ratio  # masking probability
        self.mask_alpha = mask_cfg.mask_alpha
        self.max_gram = mask_cfg.max_gram
        self.mask_prob = mask_cfg.mask_prob
        self.replace_prob = mask_cfg.replace_prob

    def gather(self, data, position1, position2):
        result = []
        for i in range(position1.shape[0]):
            result.append(data[position1[i], position2[i]])
        return np.array(result)

    def mask(self, data, position1, position2):
        for i in range(position1.shape[0]):
            data[position1[i], position2[i]] = np.zeros(position2[i].size)
        return data

    def replace(self, data, position1, position2):
        for i in range(position1.shape[0]):
            data[position1[i], position2[i]] = np.random.random(position2[i].size)
        return data

    def __call__(self, instance):
        shape = instance.shape
        # the number of prediction is sometimes less than max_pred when sequence is short
        n_pred = max(1, int(round(shape[0] * self.mask_ratio))) #至少mask一个
        # For masked Language Models
        mask_pos = span_mask(shape[0], self.max_gram,  goal_num_predict=n_pred)

        instance_mask = instance.copy()

        if isinstance(mask_pos, tuple): #待定
            mask_pos_index = mask_pos[0]
            if np.random.rand() < self.mask_prob:
                self.mask(instance_mask, mask_pos[0], mask_pos[1])
            elif np.random.rand() < self.replace_prob:
                self.replace(instance_mask, mask_pos[0], mask_pos[1])
        else:
            mask_pos_index = mask_pos
            if np.random.rand() < self.mask_prob:
                # instance_mask[mask_pos, 2:] = 5 * np.ones((len(mask_pos), shape[1]-2))
                instance_mask[mask_pos, 0] = np.zeros(len(mask_pos))
            elif np.random.rand() < self.replace_prob:
                # instance_mask[mask_pos, 2:] = 10/(1+math.exp(-0.5*(np.random.random((len(mask_pos), shape[1]-2)))))
                instance_mask[mask_pos, 0] = np.random.random(len(mask_pos))
        seq = instance[mask_pos_index, 0]
        return instance_mask, np.array(mask_pos_index), np.array(seq) #被mask后的数据，mask的位置，mask位置的数据

class IMUDataset(Dataset):
    """ Load sentence pair (sequential or random order) from corpus """
    def __init__(self, data, labels, pipeline=[]):
        super().__init__()
        self.pipeline = pipeline
        self.data = data
        self.labels = labels

    def __getitem__(self, index):
        instance = self.data[index]
        for proc in self.pipeline:
            instance = proc(instance)
        return torch.from_numpy(instance).float(), torch.from_numpy(np.array(self.labels[index])).long()

    def __len__(self):
        return len(self.data)

class TimeseriesDataset(torch.utils.data.Dataset):   
    def __init__(self, X, seq_len=1):
        self.X = X
        # self.y = y
        self.seq_len = seq_len

    def __len__(self):
        return self.X.__len__() - (self.seq_len-1)

    def __getitem__(self, index):
        # if index+self.seq_len > len(self.X):
        #     raise StopIteration
        #return (self.X[index:index+self.seq_len], self.y[index+self.seq_len-1])
        # print(self.X[index:index+self.seq_len])
        return self.X[index:index+self.seq_len]
    # , self.y[index:index+self.seq_len]

class MaskedWindowDataset(Dataset):
    """ Load sentence pair (sequential or random order) from corpus """
    def __init__(self, data, pipeline=[]):
        super().__init__()
        self.pipeline = pipeline
        self.data = data

    def __getitem__(self, index):
        instance = self.data[index]
        for proc in self.pipeline:
            instance = proc(instance)
        mask_seq, masked_pos, seq = instance
        return torch.from_numpy(mask_seq), torch.from_numpy(masked_pos).long(), torch.from_numpy(seq) #将数组array转换为张量tensor

    def __len__(self):
        return len(self.data)

def count_model_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
