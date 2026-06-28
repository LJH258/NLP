'''
    解码器
    6层解码器层
'''
from demo09_decoder_layer import *
# 定义解码器对象
class Decoder(nn.Module):
    def __init__(self,decoder_layer,N):
        super().__init__()
        # 定义N个解码器层
        self.layers = clones(decoder_layer,N)
        # 定义一个最终的规范化层
        self.norm = LayerNorm(decoder_layer.d_model)
    def forward(self,x,encoder_output,source_mask,target_mask):
        for layer in self.layers:
            x = layer(x,encoder_output,source_mask,target_mask)
        return self.norm(x)
# 测试解码器
def use_decoder():
    # 定义解码器的输入
    y = torch.LongTensor([
        [1, 2, 3, 4],
        [5, 6, 7, 8]
    ])
    my_embd = Embedding(1000, 512)
    embd_y = my_embd(y)
    my_position = PositionalEncoding(512, 0.1)
    position_y = my_position(embd_y)
    muti_attn = MultiHeadAttention(512, 8)
    src_attn = MultiHeadAttention(512, 8)
    feed_forward = FeedForward(512, 2048)
    decoder_layer = DecoderLayer(512, muti_attn, src_attn, feed_forward)
    decoder = Decoder(decoder_layer,6)
    # 获取编码器的输出
    encoder_output = use_encoder()
    # 定义掩码：
    source_mask = torch.zeros(8, 4, 4)
    target_mask = torch.zeros(8, 4, 4)
    result = decoder(position_y,encoder_output,source_mask,target_mask)
    # print(f'测试解码器result: {result},result.shape:{result.shape}')
    return result
if __name__ == '__main__':
    use_decoder()

