'''
     编写 编码器子层
'''
from demo08_input import *
from demo08_encoder_element import *
# todo 1: 初始化子层连接结构
class SublayerConnection(nn.Module):
    def __init__(self,d_model,dropout=0.1):
        super().__init__()
        # 初始规范化层
        self.norm = LayerNorm(d_model)
        # 初始失活层
        self.dropout = nn.Dropout(dropout)
    def forward(self,x,sublayer):
        # 子层处理->层规范化->再失活->残差连接
        result = self.dropout(self.norm(sublayer(x))) + x
        return result
# todo 2: 测试子层连接函数
def usr_sublayer_connection():
    '''
    测试流程：
        1：初始化输入数据（词嵌入+位置编码）
        2：初始化子层连接对象
        3：定义子层函数（多头注意力还是前馈全连接）
        4：输出结果
    '''
    x = ues_positional_encoding()
    sublayer_conn = SublayerConnection(d_model=512)
    # 思路1先用一个函数嵌套的方式写一下多头注意力
    # def sublayer(x):
    #     multi_attn = MultiHeadAttention(512,8)
    #     return multi_attn(x,x,x)
    # return sublayer_conn(x,sublayer)
    # 思路2：用Lambda表达式
    # result = sublayer_conn(x,lambda x:MultiHeadAttention(512,8)(x,x,x))   # 多头注意力
    result = sublayer_conn(x,lambda x:FeedForward(512,2048)(x))  # 前馈全连接
    print(f'测试子层连接函数result is {result},result.shape:{result.shape}')
if __name__ == '__main__':
    usr_sublayer_connection()