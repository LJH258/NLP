'''
    组建这个完整的transformer结构
'''
from demo09_decoder import *
class Transformer(nn.Module):
    def __init__(self,encoder_embed,encoder,decoder_embed,decoder,output):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.output = output
        self.encoder_embed = encoder_embed
        self.decoder_embed = decoder_embed
    def forward(self,source_x,target_y,source_mask,target_mask):
        '''
        :param source_x: 编码器的输入
        :param target_y: 解码器的输入
        :param source_mask: 防止填充的padding值影响注意力机制计算
        :param target_mask: 防止未来的信息被利用
        :return:
        '''
        encoder_result = self.encode(source_x,source_mask)
        decoder_result = self.decode(target_y,encoder_result,source_mask,target_mask)
        output = self.output(decoder_result)
        return output
    def encode(self,source_x,source_mask):
        # 对source_x 进行词嵌入层处理
        embd_x = self.encoder_embed(source_x)
        return self.encoder(embd_x)
    def decode(self,target_y,encoder_result,source_mask,target_mask):
        embd_y = self.decoder_embed(target_y)
        return self.decoder(embd_y,encoder_result,source_mask,target_mask)
