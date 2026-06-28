'''
    代码模拟Transformer的词嵌入层 和 位置编码
'''
import torch
import torch.nn as nn   # neural network: 神经网络
import numpy as np
import math
import matplotlib.pyplot as plt

# todo 1:词嵌入层
class Embedding(nn.Module):
    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        # 参1 是词个数 参2 是词维度
        self.embd = nn.Embedding(vocab_size, d_model)
    def forward(self, x):
        # 将输入的单词索引映射为词向量 并乘一个系数进行缩放
        return self.embd(x) * math.sqrt(self.d_model)
# 测试词嵌入层
def dm_test_Embedding():
    vocab_size,d_model = 1000,512
    x = torch.tensor([
        [100, 2, 421, 300],
        [500, 888, 306, 509]
    ])
    embd = Embedding(vocab_size, d_model)
    result = embd(x)
    print(f'result: {result},result.shape:{result.shape}')
# todo 2:定义类(模拟位置编码层)
class PositionalEncoding(nn.Module):
    def __init__(self, d_model,dropout,max_len=60):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        # 定义pe，用于保存位置编码的结果
        pe = torch.zeros(max_len, d_model)
        # 定义1个位置列向量 范围是0~max_len-1
        # arrange 的作用就是生成一个等差数列的张量 参3是步长，没指定就默认是1，这就是相当于生成一个0到59的一个一维向量
        position = torch.arange(0, max_len).unsqueeze(1)
        # 定义一个变化矩阵 公式里的 1 / 10000^(2i / d_model)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # 将pe进行升维 并注册到缓冲区
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    def forward(self, x):
        # x是词向量
        # self.pe : 位置编码信息
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)
# 测试定义类(模拟位置编码层)
def ues_positional_encoding():
    vocab_size,d_model = 1000,512
    embdx = Embedding(vocab_size, d_model)
    x = torch.tensor([
        [100, 2, 421, 300],
        [500, 888, 306, 509]
    ])
    poe = PositionalEncoding(d_model,dropout=0.1)
    result = embdx(x)  # 输出：[2,4,512]
    # print(f'result: {result},result.shape:{result.shape}\n\n')
    positionx = poe(result)
    # print(f'ans:{ans},ans,shape:{ans.shape}')
    return positionx
if __name__ == '__main__':
    ues_positional_encoding()