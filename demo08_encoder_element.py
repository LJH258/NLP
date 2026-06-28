'''
    演示Transformer架构编码器 各个组件的效果
        多头注意力 + 残差连接 + 规范化层
        前馈全连接层 + 残差连接 + 规范化层
    上下三角矩阵
    np.triu(m,k):m表示1个矩阵，k表示对角线的起始位置  返回上三角矩阵
'''
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import copy
import matplotlib.pyplot as plt
from demo08_input import *
# todo 1:测试上三角矩阵
def dm01_test_triu():
    arr = [
        [1, 1, 1, 1, 1],
        [2, 2, 2, 2, 2],
        [3, 3, 3, 3, 3],
        [4, 4, 4, 4, 4],
        [5, 5, 5, 5, 5]
    ]
    arr = np.triu(arr,k=1)
    print(arr)
    print('-*-' * 10)
    arr = np.triu(arr,k=2)
    print(arr)
    print('-*-' * 10)
    arr = np.triu(arr, k=3)
    print(arr)
# todo 2：定义函数，进行注意力机制的计算
def attention(query,key,value,mask=None,dropout=None):
    '''
    :param query: 查询张量 [batch_size,seq_len,d_model]
    :param key: 箭张量 [batch_size,seq_len,d_model]
    :param value: 值张量 [batch_size,seq_len,d_model]
    :param mask: 掩码矩阵
    :param dropout: 随机失活
    :return:
    '''
    # 定义查询张量Q的特征维度d_k 其实就是单词维度
    d_k = query.size(-1)
    # ( Q * K^T ) / 根号d_k
    # key.transpose(-2, -1) 就是将k的[batch_size,seq_len,d_model] -> [batch_size,d_model,seq_len]
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    # 三维矩阵在做点积的时候，是后两维做
    # print(f'scores.shape: {scores.shape}') # [2,4,4]
    # 处理掩码
    if mask is not None:
        # 将scores中要遮挡的部分，设置为极小值，这样softmax之后那个概率就会接近0，就可以不让模型偷看后面的词
        scores = scores.masked_fill(mask == 0, -1e9)
    # 计算注意力权重
    # dim=-1表示对最后一个维度来做概率的预测
    p_attn = F.softmax(scores, dim=-1)
    if dropout is not None:
        p_attn = dropout(p_attn)
    # 计算最终的注意力加权求和  softmax（( Q * K^T ) / 根号d_k） * V
    result = torch.matmul(p_attn, value)
    return result,p_attn
# todo 3：测试注意力机制的计算
def use_attention():
    # 从词嵌入层和位置编码层将词向量拿过来
    positionx = ues_positional_encoding()
    print(f'positionx.shape:{positionx.shape}')
    query = key = value = positionx # 因为是自注意力机制，所有qkv都要一样
    # 如果没有掩码
    result1,p_attn = attention(query,key,value)
    print(f'result1: {result1},result1.shape:{result1.shape}')
    print(f'p_attn.shape:{p_attn.shape}')
# todo 4:定义一个克隆函数，表示克隆指定的模块N次
def clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])
# todo 5: 定义函数，实现多头注意力机制
class MultiHeadAttention(nn.Module):
    # 参1：词向量维度(512) 参2：多头数量 参3：随机失活概率
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()
        # 分头动作，简单来说就是去看这个embed_dim是否能被num_heads整除
        assert embed_dim % num_heads == 0
        # 计算每个头的词嵌入维度
        self.d_k = embed_dim // num_heads   # 512 / 8 = 64
        self.num_heads = num_heads          # 8
        # 定义4个线性层 前三个负责QKV的投影，最后一个负责输出多头注意力机制的结果
        self.linears = clones(nn.Linear(embed_dim, embed_dim), 4)
        # 定义随机失活层
        self.dropout = nn.Dropout(dropout)
        # 保存注意力权重
        self.attn = None
    def forward(self, query, key, value, mask=None):
        # 判断是否要掩码
        if mask is not None:
            mask = mask.unsqueeze(0) #掩码矩阵升维
        # 获取batch_size的批量大小
        self.batch = query.size(0)
        # 线性变化Q K V -> 用于多头注意力计算
        query,key,value = [
            model(x).view(self.batch,-1,self.num_heads, self.d_k).transpose(1, 2)
            for model ,x in zip(self.linears, (query, key, value))
        ]
        # 多头注意力计算
        # x: [2,8,4,64]
        x,self.attn = attention(query,key,value,mask=mask,dropout=self.dropout)
        # 将多头注意力结果合并
        # [2,8,4,64] - > [2,4,8,64] -> [2,4,512]
        attn_x = x.transpose(1, 2).contiguous().view(self.batch,-1,self.num_heads * self.d_k)
        # 通过最后一个线性层返回结果
        return self.linears[-1](attn_x)
# todo 6: 测试多头注意力机制
def use_multihead_attention():
    # 定义多头注意力机制对象
    my_attention = MultiHeadAttention(embed_dim=512, num_heads=8)
    # 获取位置编码
    positionx = ues_positional_encoding()
    # 定义QKV
    query = key = value = positionx
    # 创建掩码张量, 形状是: [batch_size, seq_len, seq_len]
    mask = torch.zeros(8, 4, 4)
    # 获取多头注意力机制的结果
    result = my_attention(query,key,value,mask)
    print(f'多头注意力层result: {result},result.shape:{result.shape}')  # [2,4,512]
    return result
# todo 7: 初始化前馈全连接层(它包含2个全连接层) -> 对注意力层的结果进一步加工(强化特征)
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        x = self.linear1(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return x
# todo 8:测试前馈全连接层
def use_feed_forward():
    # 创建前馈全连接层对象
    feedforward = FeedForward(d_model=512, d_ff=2048, dropout=0.1)
    # 获取多头注意力层的结果
    x = use_multihead_attention()
    # 将结果塞到前馈全连接层进行处理
    result = feedforward(x)
    print(f'前馈全连接层result: {result},result.shape:{result.shape}')
    return result
# todo 9:初始化规范化层 初始化规范化层(Layer Normalization), 用于对张量进行标准化处理, 让模型训练更稳定.
class LayerNorm(nn.Module):
    # 参1 词嵌入维度 参2：小常数，避免分母为0
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        # y = ax + b a是缩放系数  b是平移系数
        self.a = nn.Parameter(torch.ones(d_model))
        self.b = nn.Parameter(torch.zeros(d_model))
        self.eps = eps
    def forward(self,x):
        # 计算每一个词的最后一维（词向量）均值 比如[2,4,512] 表示有两个句子，每个句子四个词，每个词有512个维度，加起来算均值
        x_mean = x.mean(-1, keepdim=True) # keepdim表示计算之后维度不变   x_mean 是[2,4,1]
        # 计算每一个词的标准差
        x_std = x.std(-1, keepdim=True)
        # 标准化处理 ： （x-x_mean）/(x_std+eps) + b   加一个小系数是怕分母为0
        return self.a * (x - x_mean) / (x_std + self.eps)  + self.b
# todo 10:测试规范化层
def use_layer_norm():
    # 初始化对象和从前馈全连接层获取结果
    x = use_feed_forward()
    layer_norm = LayerNorm(512)
    result = layer_norm(x)
    print(f'规范化层result:{result},result.shape:{result.shape}')
    return result
if __name__ == '__main__':
    use_layer_norm()