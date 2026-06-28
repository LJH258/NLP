'''
    编码器层
    词嵌入层 + 位置编码 -> 多头注意力层 + 残差连接 + 规范化层 -> 前馈全连接层 + 残差连接 + 规范化层 -> 输出
'''
import copy

from demo08_input import *
from demo08_encoder_element import *
from demo09_encoder_sublayer import *
# todo 1:创建编码器层
class EncoderLayer(nn.Module):
    def __init__(self,d_model,muti_attn,feed_forward,dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.muti_attn = muti_attn
        self.feed_forward = feed_forward
        # 克隆两个编码器子连接层
        self.sublayers = clones(SublayerConnection(d_model, dropout=dropout),2)
    def forward(self,x,mask):
        # 将第一个子连接层的子层函数定义为多头注意力
        self.sublayers[0](x,lambda x:self.muti_attn(x,x,x,mask))
        # 将第二个子连接层的子层函数定义为前馈全连接层
        self.sublayers[1](x,lambda x:self.feed_forward(x))
        return x
# todo 2: 编码器层测试
def use_encoder_layer():
    # 准备数据 + 创建多头注意力对象 + 前馈全连接层
    x = ues_positional_encoding()
    muti_attn = MultiHeadAttention(512,8)
    feed_forward = FeedForward(512,2048)
    # 创建编码器层对象
    encoder_layer = EncoderLayer(512,muti_attn,feed_forward)
    # 创建掩码张量
    mask = torch.zeros(8,4,4)
    # 将结果塞给编码器层
    result = encoder_layer(x,mask)
    print(result)
if __name__ == '__main__':
    use_encoder_layer()