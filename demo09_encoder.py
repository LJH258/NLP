'''
    编码器
'''
import torch
from demo09_encoder_layer import *
class Encoder(nn.Module):
    # 参1 ：编码器层 参2：N个编码器层来组成这个编码器
    def __init__(self,layer,N):
        super().__init__()
        # 定义N个编码器对象
        self.layers = clones(layer,N)
        # 定义一个最终的规范化层
        self.norm = LayerNorm(layer.d_model)
    def forward(self,x,mask):
        for layer in self.layers:
            x = layer(x,mask)
        return self.norm(x)
# 测试编码器
def use_encoder():
    x = ues_positional_encoding()
    muti_attn = MultiHeadAttention(512,8)
    feed_forward = FeedForward(512,2048)
    encoderLayer = EncoderLayer(512,muti_attn, feed_forward)
    encoder = Encoder(encoderLayer,3)
    mask = torch.zeros(8,4,4)
    encoder_output = encoder(x,mask)
    return encoder_output # 作为编码器的输出，塞入解码器中
if __name__ == '__main__':
    use_encoder()