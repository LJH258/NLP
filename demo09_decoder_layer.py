'''
    解码器层
    解码器层的三个子层：
        1：掩码多头注意力子层 + 残差连接 + 规范化层  用于自注意力
        2：多头注意力子层 + 残差连接 + 规范化层 用于 编码器-解码器 注意力
        3：前馈全连接子层 + 残差连接 + 规范化层
'''
from demo09_encoder import *
import copy
import math
# 定义解码器层
class DecoderLayer(nn.Module):
    def __init__(self,d_model,muti_attn,src_attn,feed_forward,dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.muti_attn = muti_attn
        self.src_attn = src_attn
        self.feed_forward = feed_forward
        self.dropout = nn.Dropout(dropout)
        # 克隆3个解码器子连接层
        self.sublayers = clones(SublayerConnection(d_model,dropout),3)
    def forward(self,x,encoder_output,source_mask,target_mask):
        '''
        :param x:
        :param encoder_output: 编码器的输出
        :param source_mask: 编码器-解码器 注意力的掩码
        :param target_mask: 自注意力掩码
        :return:
        '''
        # 自注意力
        x = self.sublayers[0](x,lambda x: self.muti_attn(x,x,x,target_mask))
        # 编码器-解码器 注意力
        x = self.sublayers[1](x,lambda x:self.src_attn(x,encoder_output,encoder_output,source_mask))
        x = self.sublayers[2](x,lambda x: self.feed_forward(x))
        return x
# 测试解码器层
def use_decoder_layer():
    # 定义解码器的输入
    y = torch.LongTensor([
        [1, 2, 3, 4],
        [5, 6, 7, 8]
    ])
    my_embd = Embedding(1000,512)
    embd_y = my_embd(y)
    my_position = PositionalEncoding(512,0.1)
    position_y = my_position(embd_y)
    muti_attn = MultiHeadAttention(512,8)
    src_attn = MultiHeadAttention(512,8)
    feed_forward = FeedForward(512,2048)
    decoder_layer = DecoderLayer(512,muti_attn,src_attn,feed_forward)
    # 获取编码器的输出
    encoder_output = use_encoder()
    # 定义掩码：
    source_mask = torch.zeros(8,4,4)
    target_mask = torch.zeros(8,4,4)
    result = decoder_layer(position_y,encoder_output,source_mask,target_mask)
    print(f'测试解码器层输出result:{result},result.shape:{result.shape}')
if __name__ == '__main__':
    use_decoder_layer()