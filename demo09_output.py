'''
    Transformer 架构的输出
    线性层 + 激活函数
    将解码器的输出转成最终预测的结果
'''
from demo09_decoder import *
class Generator(nn.Module):
    def __init__(self,d_model,vocal_size):
        '''
        :param d_model: 词向量维度
        :param vocal_size: 词个数
        '''
        super().__init__()
        self.linear = nn.Linear(d_model,vocal_size)
    def forward(self,x):
        x = self.linear(x)
        # log_softmax 表示将分数转成概率分布
        return F.log_softmax(x, dim=-1)
def use_generator():
    decoder_output = use_decoder()
    generator = Generator(512,1000)
    result = generator(decoder_output)
    # print(f'result: {result},result.shape:{result.shape}')
    # 验证概率为1
    log_probs = result[0,0]
    probs = torch.exp(log_probs)
    print(f'sum(probs): {torch.sum(probs)}')
    print(f'probs.sum(): {probs.sum()}')
if __name__ == '__main__':
    use_generator()