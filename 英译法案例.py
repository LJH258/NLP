# 导包
import re               # 正则表达式相关
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, dataloader
import torch.optim as optim
import time
import random
import matplotlib.pyplot as plt
from tqdm import tqdm   # 进度条
# 获取当前设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f'当前设备: {device}')
# todo 1： 指定特殊的token
SOS_token = 0 # 起始标记
EOS_token = 1 # 结束标记
MAX_LENGTH = 10 # 最大句子长度不超过10
data_path = './data/eng-fra-v2.txt'
# todo 2: 数据清洗
def normalize(text):
    '''
    在.!? 前面加一个空格，方便切割  并且将除了a~z，A~Z .!?之外的符号换成空格
    :param text:
    :return:
    '''
    text = text.lower().strip()
    text = re.sub('([.!?])', r' \1', text)
    text = re.sub('[^a-zA-Z.!?]+',' ', text)
    return text
# todo 3: 数据加载
def get_data():
    # 1：利用with open 将文本数据加载到内存中
    with open(data_path,'r',encoding='utf-8') as f:
        lines = f.readlines()
        # print(lines[:5])
        # 清洗文本并构建双语 句子对.
        # for line in lines:         获取到每行数据,     例如: 'i m tired .	je suis fatigue !'
        # for s in line.split('\t'): 每行数据按照\t切割, 例如: ['i m tired .', 'je suis fatigue !']
        # mypairs是一个二维列表，第一行有两个元素，第一行的第一个元素是英语，第二个是法语
        my_pairs = [[normalize(s) for s in line.split('\t')] for line in lines]
        # print(my_pairs[:5])
    # 2： 创建英语和法语的词汇表
    english_word2index = {'SOS':SOS_token, 'EOS':EOS_token}
    french_word2index = {'SOS':SOS_token, 'EOS':EOS_token}
    english_word_n = 2; french_word_n = 2 # 词汇表计数器 后面每次往里面添加一个就++
    # 3: 遍历my_pairs 将对应的单词塞进去
    for pair in my_pairs:
        # 先加入英语的
        for word in pair[0].split(' '):
            if word not in english_word2index:
                english_word2index[word] = english_word_n
                english_word_n += 1
        # 再加入法语的
        for word in pair[1].split(' '):
            if word not in french_word2index:
                french_word2index[word] = french_word_n
                french_word_n += 1
    # 4: 创建反向映射表 （索引到单词）
    english_index2word = {v:k for k,v in english_word2index.items()}
    french_index2word = {v:k for k,v in french_word2index.items()}
    # 5. 打印词汇表统计信息.
    print(f'英语词汇表大小: {english_word_n}')  # 2803
    print(f'法语词汇表大小: {french_word_n}')  # 4345
    # 返回英语法语词汇表，英语法语反向词汇表，英语法语的单词个数
    return english_word2index,french_word2index,english_index2word,french_index2word,english_word_n,french_word_n,my_pairs
english_word2index,french_word2index,english_index2word,french_index2word,english_word_n,french_word_n,my_pairs = get_data()
# todo 4: 定义数据集对象
class MyPairsDataset(Dataset):
    def __init__(self,my_pairs):
        self.my_pairs = my_pairs
        self.simple_n = len(my_pairs)
    def __len__(self):
        return self.simple_n
    # 根据索引获取句子对（张量形式）
    def __getitem__(self,index):
        if index<0 or index>self.simple_n:
            raise IndexError('index out of range')
        # 先从my_pairs中将对应的句子获取出来
        english_line = self.my_pairs[index][0]
        french_line = self.my_pairs[index][1]
        x = [english_word2index[word] for word in english_line.split(' ')]
        x.append(EOS_token)
        y = [french_word2index[word] for word in french_line.split(' ')]
        y.append(EOS_token)
        x = torch.tensor(x,dtype=torch.long)
        y = torch.tensor(y,dtype=torch.long)
        return x,y
# todo 5: 获取数据加载器对象
def get_loader():
    my_dataset = MyPairsDataset(my_pairs)
    my_dataloader = DataLoader(my_dataset, batch_size=1, shuffle=True)
    for x,y in my_dataloader:
        # print(f'x:{x},x.shape:{x.shape}')
        # print(f'y:{y},y.shape:{y.shape}')
        break
    return my_dataloader
# todo 6: 构建GRU编码器
'''
 定义两个层：词嵌入 GRU
'''
class GRUEncoder(nn.Module):
    def __init__(self,input_size,hidden_size):
        """
            初始化属性信息的.
            :param input_size: 编码器词嵌入层的输入维度, 即: 词汇表的大小(2803个英语单词)
            :param hidden_size: 编码器的隐藏层维度, 即: 隐藏层单元的个数(256个隐藏单元)
        """
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        # 词嵌入层  参1 表示词汇表大小 参2 表示每个词的维度
        self.embedding = nn.Embedding(input_size,hidden_size)
        # GRU层
        # 参1 ：词嵌入维度 参2：隐藏层维度
        # 参3：GRU搭建的时候原来的格式要求是[句子长度, 批次大小, 词向量维度] 加了这个参数之后就变成：[批次大小，句子长度，词向量维度] 并且默认batch_size是1
        self.gru = nn.GRU(hidden_size,hidden_size,batch_first=True)
    def forward(self, input,hidden):
        #  词嵌入层的输出格式：输出形状: [batch_size, seq_len, hidden_size] 如果假设你输入的input是 [1,6] 出来之后就变成了[1,6,256]
        output = self.embedding(input)
        '''
        输入：
            output 因为前面的batch_first 改变了顺序，原来输入的output是[seq_len, batch_size, hidden_size]现在变成了[batch_size, seq_len, hidden_size]，就和上面对上了
            hidden没有变化
        输出：
            同理，output的输出也变了
            hidden也没有变化
        '''
        output,hidden = self.gru(output,hidden)
        return output,hidden
    # 初始化隐藏层
    def init_hidden(self):
        return torch.zeros(1,1,self.hidden_size)
# todo 7: 测试GRU编码器
def dm_test_gruencoder():
    # 获取数据集加载器对象
    dataloader = get_loader()
    # 初始化编码器参数
    vocal_size = english_word_n
    hidden_size = 256
    my_gru = GRUEncoder(vocal_size,hidden_size)
    for i,(x,y) in enumerate(dataloader):
        # print(f'x:{x},x.shape:{x.shape}')
        # 初始化隐藏状态
        h0 = my_gru.init_hidden()
        # gru编码器前向传播
        output,hidden = my_gru.forward(x,h0)
        # print(f'output:{output},output.shape:{output.shape}')
        # print(f'hidden:{hidden},hidden.shape:{hidden.shape}')
        break
# todo 8: 构建GRU解码器 (无注意力机制)
class GRUDecoder(nn.Module):
    def __init__(self,out_size,hidden_size):
        '''
        :param out_size: 输出的词汇表大小 法语单词的个数，上面的编码器是input_size 是英语单词的个数
        :param hidden_size:
        '''
        super().__init__()
        self.out_size = out_size
        self.hidden_size = hidden_size
        # 构建这个词嵌入层的时候，参1 是词汇表大小 参2 是词向量维度
        # 当你要使用这个词嵌入层将词转成词向量时 输入的input 是[1,6] 输出的output是[1,6,256]
        self.embedding = nn.Embedding(out_size,hidden_size)
        self.gru = nn.GRU(hidden_size,hidden_size,batch_first=True)
        self.output = nn.Linear(hidden_size,out_size) # 输出层
        self.softmax = nn.LogSoftmax(dim=-1) # 创建softmax层
    def forward(self,input,hidden):
        output = self.embedding(input)
        #Relu激活函数处理
        output = F.relu(output)
        output,hidden = self.gru(output,hidden)
        # print(f'output:{output},output.shape:{output.shape}') # 打印一下这个output的形状
        # 线性层需要二维的 output从gru层出来是一个[batch_size,seq_len,hidden_size] 所以要进行降维
        output = self.output(output[0])
        output = self.softmax(output)
        return output,hidden
    def init_hidden(self):
        return torch.zeros(1,1,self.hidden_size)
# todo 9: GRU解码器测试（无注意力机制）
def dm_test_grudecoder():
    # 获取数据集
    dataloader = get_loader()
    # 创建编码器对象
    my_gru_encoder = GRUEncoder(input_size=english_word_n,hidden_size=256)
    # 创建解码器对象
    my_gru_decoder = GRUDecoder(out_size=french_word_n,hidden_size=256)
    # 完整的编码流程 从数据集中取出一个批次的数据
    for i,(x,y) in enumerate(dataloader):
        # print(f'x.shape:{x.shape}')
        # print(f'y.shape:{y.shape}')
        # 编码器前向传播
        h0 = my_gru_encoder.init_hidden()
        output_encoder,hidden = my_gru_encoder(x,h0)
        # 逐个字符生成, 将隐藏状态解码为法语句子
        # 将法语句子的每个单词依次塞给解码器
        for i in range(y.shape[1]):
            # 提取当前时间步的单词索引 作用是：你将法语句子挨个单词取出来之后，就只是一个标量，你需要转成2维度的张量才能塞到Decoder中
            # view view(1, -1): 将标量转为[1, 1]的形状, 匹配: 解码器输入要求 就是y[0][i]只是一个[123] -> view一手就变成了 [[123]]
            tmp = y[0][i].view(1,-1)
            # 解码器前向传播
            output_decoder,hidden = my_gru_decoder(tmp,hidden)
            print(f'第 {i + 1} 个法语单词的预测概率分布: {output_decoder.shape}, {output_decoder.shape}')
        print('\n' * 5)
# todo 10: 构建GRU解码器（有注意力机制）
class AttnGRUDecoder(nn.Module):
    def __init__(self,output_size,hidden_size,dropout=0.1,max_length=10):
        super().__init__()
        self.output_size = output_size
        self.hidden_size = hidden_size
        self.dropout = dropout
        self.max_length = max_length
        # 创建词嵌入层  参1是（法语）词汇表大小 参2是隐藏层维度
        self.embedding = nn.Embedding(output_size,hidden_size)
        # 创建注意力权重计算层
        self.attn = nn.Linear(hidden_size * 2,max_length)
        # 创建注意力融合层
        self.attn_combine = nn.Linear(hidden_size * 2,hidden_size)
        # 创建随机失活层
        self.dropout = nn.Dropout(dropout)
        # 创建gru层
        self.gru = nn.GRU(hidden_size,hidden_size,batch_first=True)
        # 创建输出层
        self.out = nn.Linear(hidden_size,output_size)
        # 对数softmax层
        self.softmax = nn.Softmax(dim=-1)
    # 参1 ：Q 参2 ：K 参3：V
    def forward(self,input,hidden,encoder_outputs_c):
        # 词嵌入层处理 + 随机失活处理
        embedded = self.embedding(input)
        embedded = self.dropout(embedded)      # [1,1,256]
        # 计算注意力权重
        qkcat = torch.cat((embedded[0],hidden[0]),1)  # 将qk拼接起来
        attn_weights = self.attn(qkcat)   # 放到注意力权重层计算 [1,512] -> [1,10]
        attn_weights = F.softmax(attn_weights,dim=1) # softmax处理 [1,10] -> [1,10]
        # 计算注意力上下文(将权重和V相乘)
        # 上面那个注意力权重是二维的
        attn_applied = torch.bmm(attn_weights.unsqueeze(0),encoder_outputs_c.unsqueeze(0))
        # 注意力融合层
        output = torch.cat((embedded[0],attn_applied[0]),1)
        output = self.attn_combine(output).unsqueeze(0)
        # 激活函数处理
        output = F.relu(output)
        # gru层
        output,hidden = self.gru(output,hidden)
        # 输出层
        output = self.softmax(self.out(output[0]))
        # output 当前时间步的概率分布：[1,4345] hidden : 隐藏状态 attn_weights ：权重分布，用来做可视化处理
        return output,hidden,attn_weights
    def init_hidden(self):
        return torch.zeros(1,1,self.hidden_size)
# todo 11: 完成单批次训练过程
# 定义一些训练参数
epochs,my_lr,forch_teaching_ratio,print_interval_num,plot_interval_num = 5,1e-4,0.5,1000,100
def train_iter(x,y,my_encoder_rnn,my_att_decoder_rnn,my_adam_encoder,my_adam_decoder,my_crossentropy_loss):
    '''
    :param x: 英语句子
    :param y: 法语句子
    :param my_encoder_rnn: 编码器
    :param my_att_decoder_rnn: 带注意力机制得解码器
    :param my_adam_encoder:  编码器优化器
    :param my_adam_decoder:  解码器优化器
    :param my_crossentropy_loss: 损失函数
    '''
    # 1: 编码器参数准备
    encoder_hidden = my_encoder_rnn.init_hidden()
    encoder_output, encoder_hidden = my_encoder_rnn(x,encoder_hidden)
    # 2: 解码器参数准备 编码器实际输出 解码器隐藏状态 解码器的初始化输出SOS
    encoder_output_c = torch.zeros(MAX_LENGTH,my_encoder_rnn.hidden_size)
    for i in range(encoder_output.shape[1]):
        encoder_output_c[i] = encoder_output[0,i]
    decoder_hidden = my_att_decoder_rnn.init_hidden()
    input_y = torch.tensor([[SOS_token]]) #解码器的初始化输出SOS
    # 初始化损失值,待预测的序列长度和是否使用Teacher Forcing
    my_loss = 0.0
    y_len = y.shape[1]
    use_teacher_forcing = True if random.random() < forch_teaching_ratio else False
    # 训练
    for i in range(y_len):
        output_y, decoder_hidden, attn_weights = my_att_decoder_rnn(input_y,decoder_hidden,encoder_output_c)
        # 获取当前时间步的真实标签
        target_y = y[0][i].view(1)
        # 累加损失
        my_loss += my_crossentropy_loss(output_y,target_y)  #这里的output_y 是[1,4345] target_y 是一维的
        if use_teacher_forcing:
            input_y = y[0][i].view(1,-1)
        else:
            # 获取预测的下一个词，即 获取概率最高词的索引和概率
            topv,topi = output_y.topk(1)
            if topi.squeeze().item() == EOS_token:  # 就是说这个的output_y是[1,4345] 是一个二维的，然后我取里面最高概率词的值和索引，出来之后是一个[[1]] 是一个[1,1]在用squeeze压扁对吧
                break
            input_y = topi.detach()
    my_adam_encoder.zero_grad()
    my_adam_decoder.zero_grad()
    my_loss.backward()
    my_adam_encoder.step()
    my_adam_decoder.step()
    return my_loss.item()/y_len
# todo 12: 模型训练
def train_seq2seq():
    # 准备模型训练的参数
    my_dataloader = get_loader()
    my_encoder_rnn = GRUEncoder(input_size=english_word_n,hidden_size=256)
    my_attn_decoder_rnn = AttnGRUDecoder(output_size=french_word_n,hidden_size=256)
    my_adam_encoder = optim.Adam(my_encoder_rnn.parameters(),lr=my_lr)
    my_adam_decoder = optim.Adam(my_attn_decoder_rnn.parameters(),lr=my_lr)
    my_crossentropy_loss = nn.NLLLoss()
    # 存储绘图用的损失值
    plot_loss_list = []
    for epoch_idx in range(1,epochs+1):
        # 初始化本轮累加器
        print_loss_total,plot_loss_total = 0.0,0.0
        start_time = time.time()
        for item,(x,y) in enumerate(tqdm(my_dataloader),start=1):
            my_loss = train_iter(x,y,my_encoder_rnn,my_attn_decoder_rnn, my_adam_encoder, my_adam_decoder, my_crossentropy_loss)
            print_loss_total += my_loss
            plot_loss_total += my_loss
            if item % print_interval_num == 0:
                # 计算平均损失.
                print_loss_avg = print_loss_total / print_interval_num
                # 重置损失累加器.
                print_loss_total = 0.0
                # 打印训练信息: 轮次, 平均损失, 耗时.
                print(f'轮次: {epoch_idx}, 平均损失: {print_loss_avg:.4f}, 耗时: {time.time() - start_time:.4f} s(秒)!')
                # 6.4 记录损失用于绘图(每 plot_interval_num=100 个样本记录一次)
                if item % plot_interval_num == 0:
                    # 计算平均损失.
                    plot_loss_avg = plot_loss_total / plot_interval_num
                    # 存储损失值.
                    plot_loss_list.append(plot_loss_avg)
                    # 重置损失累加器.
                    plot_loss_total = 0.0

                # 扩展: 每轮训练3000个样本后, 结束训练, 实际开发, 这个代码万万不能写.
                if item > 3000:
                    break
        # 6.3 走到这里, 说明一轮训练完毕, 保存模型.
        torch.save(my_encoder_rnn.state_dict(),
                   f'./model/my_encoder_rnn_{epoch_idx}.pth')  # pickle文件后缀, .pth, .pkl, .pickle
        torch.save(my_attn_decoder_rnn.state_dict(), f'./model/my_attn_decoder_rnn_{epoch_idx}.pth')
    # 7. 训练结束后, 绘制损失曲线.
    plt.figure()
    plt.plot(plot_loss_list)
    plt.savefig('./img/seq2seq_loss.png')
    plt.show()

    # 8. 训练结束, 返回结果.
    return plot_loss_list           # 训练损失列表(每训练100个样本的平均损失)
# todo 13: 模型评估 ->用训练好的模型进行翻译
def evaluate_seq2seq(x,my_encoder_rnn,my_decoder_rnn):
    # 初始化编码参数
    encoder_hidden = my_encoder_rnn.init_hidden()
    encoder_output, encoder_hidden = my_encoder_rnn(x,encoder_hidden)
    # 初始化编码参数
    decoder_hidden = my_decoder_rnn.init_hidden()
    encoder_output_c = torch.zeros(MAX_LENGTH,my_decoder_rnn.hidden_size)
    for i in range(encoder_output.shape[1]):
        encoder_output_c[i] = encoder_output[0,i]
    input_y = torch.tensor([[SOS_token]])
    # 记录解码过程中的参数
    decoder_words = [] # 记录解码过程中产生的单词
    decoder_attentions = torch.zeros(MAX_LENGTH,MAX_LENGTH)
    # 开始解码
    for i in range(x.shape[1]):
        output, hidden, attn_weights = my_decoder_rnn(input_y,decoder_hidden,encoder_output_c)
        # 塞入注意力矩阵
        decoder_attentions[i] = attn_weights
        # 预测下一个词
        topv, topi = output.topk(1)
        if topi.squeeze().item() == EOS_token: break
        else:
            decoder_words.append(french_index2word[topi.squeeze().item()])
        input_y = topi.detach()
    return decoder_words,decoder_attentions[:i + 1]
# todo 14: 模型评估测试
# 定义模型路径
PATH1 = './model/my_encoder_rnn_5.pth'
PATH2 = './model/my_attn_decoder_rnn_5.pth'
def dm_test_evaluate_seq2seq():
    my_dataloader = get_loader()
    # 定义编码器对象
    my_encoder_rnn = GRUEncoder(input_size=english_word_n,hidden_size=256)
    # 加载编码器模型
    my_encoder_rnn.load_state_dict(torch.load(PATH1,map_location=device,weights_only=True),False)
    # 定义解码器对象
    my_attn_decoder_rnn = AttnGRUDecoder(output_size=french_word_n,hidden_size=256)
    my_attn_decoder_rnn.load_state_dict(torch.load(PATH2,map_location=device,weights_only=True),False)
    # 自定义测试样本
    my_sample_pairs = [
        # 格式: ['英文句子', '法语句子']
        ['i m the spokesperson for this organization .', 'je suis le porte parole de cette institution .'],
        ['i am thinking about buying a new parasol .', 'je songe a acheter un nouveau parasol .'],
        ['he is able to swim very fast .', 'il est capable de nager tres vite .']
    ]
    for pair in my_sample_pairs:
        x = pair[0]
        y = pair[1]
        # 将x句子中的单词根据索引表变成索引列表
        tempx = [english_word2index[word] for word in x.split(' ')]
        tempx.append(EOS_token)
        # 还要再转成张量
        tensor_x = torch.tensor(tempx,dtype=torch.long).view(1,-1)
        decoder_words,decoder_attentions = evaluate_seq2seq(tensor_x,my_encoder_rnn,my_attn_decoder_rnn)
        output_sentence = ' '.join(decoder_words)
        print(f'输入(原始英文句子): {x}')
        print(f'输入(原始法语句子): {y}')
        print(f'输出(翻译后的法语句子): {output_sentence}')
        print(' -.- ' * 10, '\n')
if __name__ == '__main__':
    dm_test_evaluate_seq2seq()
