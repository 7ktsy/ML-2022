import os
import re
from tkinter import Y
from turtle import right
from sympy import sequence
from sympy.parsing.sympy_parser import implicit_multiplication
import torch
import random
from torch._dynamo.utils import import_submodule
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import numpy as np
import gc #垃圾回收

#设置随机种子
def same_seed(seed):
    # 确保CUDA卷积操作的确定性（每次运行结果相同）
    torch.backends.cudnn.deterministic = True
    # 关闭CUDA的自动优化（可能影响性能，但保证结果一致）
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed) #设置numpy的随机种子
    torch.manual_seed(seed) #设置torch的随机种子
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed) #设置cuda的随机种子

#读取pt文件
def load_feat(path):
    feat = torch.load(path)
    return feat


#拼接frame
#shift函数：向左或向右移动n个frame
def shift(x,n):
    if n<0:
        left=x[0].repeat(-n,1)
        right=x[:n]
    elif n>0:
        right=x[-1].repeat(n,1)
        left=x[n:]
    else:
        return x
    return torch.cat([left,right],dim=0)

"""
x:pt(T,39),加载pt文件读取后的x是一个张量。一个x是由T个39维的帧构成的
concat_n:拼接的frame数目
"""
def concat_feat(x, concat_n):
    assert concat_n %2==1
    if concat_n <2:
        return x

    seq_len = x.shape[0]  #frame的个数
    feat_dim = x.shape[1]  #每个帧有多少维 39

    x=x.repeat(1,concat_n) #将x沿着第一维重复n次
    '''
    view:对x进行重构，变成[concat_n,seq_len,feat_dim]
    permute:改变顺序，第0个和第一个调换顺序，变成[seq_len,concat_n,feat_dim]
    '''
    x=x.view(seq_len,concat_n,feat_dim).permute(1,0,2) 

    mid = concat_n//2 #中间的frame数目,待预测的帧
    
    for r_idx in range(1,mid+1):
        x[mid+r_idx,:]=shift(x[mid+r_idx],r_idx)
        x[mid-r_idx,:]=shift(x[mid-r_idx],-r_idx)

    #最后对x重构一下
    return x.permute(1,0,2).view(seq_len,concat_n*feat_dim)


#预处理数据
def process_data(split,feat_dir,phone_path,concat_n,train_ratio=0.8,train_val_seed=1337):
    """
    split:帮助获取去读保存文件名的txt，并可以区分训练集、验证集、测试集
    feat_dir:pt文件的目录
    phone_path:txt文件的目录
    concat_n:拼接的frame数目
    train_ratio:训练集0.8，验证集0.2
    train_val_seed:训练集和验证集的随机种子
    """
    class_num=41 #音素有41个确定类别
    mode='train' if (split=='train' or split=='val') else 'test'

    label_dict={} #索引字典
    if mode!='test': #训练时候需要label
        phone_file=open(os.path.join(phone_path,f'{mode}_labels.txt')).readlines()
        for line in phone_file:
            line=line.strip('\n').split(' ')
            label_dict[line[0]]=[int(p) for p in line[1:]] #第0个元素是索引，剩下的从第一个开始都往后都存储在列表里面，作为value
    
    #划分数据集
    if split=='train' or split=='val':
        usage_list=open(os.path.join(phone_path,'train_split.txt')).readlines()
        random.seed(train_val_seed)
        random.shuffle(usage_list)
        percent=int(len(usage_list)*train_ratio) #当作下标去划分训练集和验证集
        if split=='train':
            usage_list=usage_list[:percent]
        else:
            usage_list=usage_list[percent:]
        
    elif split=='test':
        usage_list=open(os.path.join(phone_path,'test_split.txt')).readlines()
    else:
        raise ValueError(f'Invalid split: {split}')

    usage_list=[line.strip('\n') for line in usage_list]#去掉换行符
    print('[Dataset]-#Phone Classes:'+str(class_num)+',number of utterances for'+split+':'+str(len(usage_list)))

    #保存feat和label
    max_len=3000000
    x=torch.empty(max_len,39*concat_n)
    if mode!='test':
        y=torch.empty(max_len,dtype=torch.long)

    idx=0
    #i对应的是enumerate加的序号，fname对应的是文件名
    for i,fname in tqdm(enumerate(usage_list)):
        feat=load_feat(os.path.join(feat_dir,mode,f'{fname}.pt')) #提取pt文件作为feature
        cur_len=feat.shape[0] #一个pt文件有多少帧
        feat=concat_feat(feat,concat_n)

        if mode!='test':
            label=torch.LongTensor(label_dict[fname]) #提取一个feat的label，并转换成LongTensor
        
        x[idx:idx+cur_len,:]=feat #将feat拼接到x中

        if mode!='test':
            y[idx:idx+cur_len]=label #将label拼接到y中
        
        idx+=cur_len #读完一个pt，idx往后移动cur_len个位置

    
    x=x[:idx,:] #第一个维度从0开始到idx，第二个维度选全部
    if mode!='test':
        y=y[:idx]

    #打印一下信息现在取得是训练数据还是测试数据
    print(f'[INFO]{split}set')
    print(f'x张量情况:{x.shape}') #(idx,39*concat_n)

    if mode!='test':
        print(f'y张量情况:{y.shape}') #(idx,)
        return x,y #既要返回feat，也要返回label
    else:
        return x

#Dataset
class LibriDataset(Dataset):
    def __init__(self,x,y=None): #x是feat，y是label
        self.feature=x
        if y is None:#测试集没有label
            self.label=None
        else:#训练集或验证集有label
            self.label=torch.LongTensor(y)

    def __getitem__(self,idx):
        if self.label is None: #如果label为空，则只返回feature
            return self.feature[idx]
        else: #如果不为空既要取出feature也要取出label
            return self.feature[idx],self.label[idx]
    
    def __len__(self):
        return len(self.feature)

#Model
class BasicBlock(nn.Module):
    def __init__(self,input_dim,output_dim):
        super(BasicBlock,self).__init__() #继承父类
        self.block=nn.Sequential(
            nn.Linear(input_dim,output_dim), #全连接层
            nn.ReLU(), #激活函数
        )
    #前向传播
    def forward(self,x):
        x=self.block(x)
        return x

class Classifier(nn.Module):
    #hidden_dim:隐藏层的维度，规定256个激活函数
    def __init__(self,input_dim,output_dim=41,hidden_layers=1,hidden_dim=256):
        super(Classifier,self).__init__() #继承父类
        self.fc=nn.Sequential(
            BasicBlock(input_dim,hidden_dim),#第一个BasicBlock作为输入层
            *[BasicBlock(hidden_dim,hidden_dim) for _ in range(hidden_layers)],#中间的隐藏层
            nn.Linear(hidden_dim,output_dim),#最后一个全连接层（不用激活函数了）
        )
    
    def forward(self,x):
        x=self.fc(x)
        return x

#参数定义
#select device
device='cuda' if torch.cuda.is_available() else 'cpu'

#data parameters
concat_nframes=3 #一共多少个帧拼在一起
train_ratio=0.8

#training parameters
config={
    'seed':0,
    'batch_size':512,
    'n_epochs':5,
    'learning_rate':0.0001,
    'model_path':'./model.ckpt',
}
imput_dim=39*concat_nframes
hidden_layers=3
hidden_dim=256

#训练过程
def trainer(train_set,val_set,train_loader,val_loader,model,config,device):
    criterion=nn.CrossEntropyLoss()
    optimizer=torch.optim.Adam(model.parameters(),lr=config['learning_rate'])
    best_acc=0
    n_epochs=config['n_epochs']

    for epoch in range(n_epochs):
        train_acc=0
        train_loss=0
        model.train()
        for i,batch in enumerate(tqdm(train_loader)):
            features,labels=batch
            features,labels=features.to(device),labels.to(device) #将数据转移到设备上

            optimizer.zero_grad()
            outputs=model(features)
            loss=criterion(outputs,labels)
            loss.backward()
            optimizer.step()

            '''
            _:具体的value值
            train_pred:value所在的index
            '''  
            _,train_pred=torch.max(outputs,dim=1) #得到可能性最高的类别即train_pred

            train_acc+=(train_pred.detach()==labels.detach()).sum().item() 
            train_loss+=loss.item()

        # validation阶段 - 在epoch循环内，训练循环外
        if(len(val_set)>0):
            val_acc=0
            val_loss=0
            model.eval()
            with torch.no_grad():
                for i,batch in enumerate(tqdm(val_loader, desc='Validating')):
                    features,labels=batch
                    features,labels=features.to(device),labels.to(device)
                    outputs=model(features)

                    loss=criterion(outputs,labels)
                    _,val_pred=torch.max(outputs,dim=1)
                    val_acc+=(val_pred.cpu()==labels.cpu()).sum().item()
                    val_loss+=loss.item()

            train_acc_rate = train_acc / len(train_set)
            val_acc_rate = val_acc / len(val_set)
            print(f'Epoch {epoch+1}/{n_epochs}: Train loss: {train_loss/len(train_loader):.4f}, Train acc: {train_acc_rate:.4f}, Val loss: {val_loss/len(val_loader):.4f}, Val acc: {val_acc_rate:.4f}')

            #保存最优模型
            if val_acc_rate > best_acc:
                best_acc = val_acc_rate
                torch.save(model.state_dict(),config['model_path'])
                print(f'Saving model with acc {best_acc:.3f}...')
        else:
            train_acc_rate = train_acc / len(train_set)
            print(f'Epoch {epoch+1}/{n_epochs}: Train loss: {train_loss/len(train_loader):.4f}, Train acc: {train_acc_rate:.4f}')
    
    if len(val_set)==0:
        torch.save(model.state_dict(),config['model_path'])
        print(f'Saving model at last epoch...')

    del train_loader,val_loader
    gc.collect()
    return 

#训练准备
#same_seed
same_seed(config['seed'])

#preprocess data
train_x,train_y=process_data('train',feat_dir='libriphone/feat',phone_path='libriphone',concat_n=concat_nframes,train_ratio=train_ratio,train_val_seed=config['seed'])
val_x,val_y=process_data('val',feat_dir='libriphone/feat',phone_path='libriphone',concat_n=concat_nframes,train_ratio=train_ratio,train_val_seed=config['seed'])

#get dataset
train_set=LibriDataset(train_x,train_y)
val_set=LibriDataset(val_x,val_y)

del train_x,train_y,val_x,val_y
gc.collect()

#dataloader
train_loader=DataLoader(train_set,batch_size=config['batch_size'],shuffle=True,pin_memory=True)
val_loader=DataLoader(val_set,batch_size=config['batch_size'],shuffle=True,pin_memory=True)

#开始训练
print('Start training...')
model=Classifier(input_dim=imput_dim,hidden_layers=hidden_layers,hidden_dim=hidden_dim).to(device)
trainer(train_set,val_set,train_loader,val_loader,model,config,device)

#预测
def predict(model,test_loader):
    pred=np.array([],dtype=np.int32)

    model.eval()
    with torch.no_grad():
        for i,batch in enumerate(tqdm(test_loader)):
            features=batch.to(device)

            outputs=model(features)
            _,test_pred=torch.max(outputs,dim=1)

            pred=np.concatenate([pred,test_pred.cpu().numpy()],axis=0) if len(pred)>0 else test_pred.cpu().numpy()#所有的结果拼接到一个数组
        
    return pred

def save_pred(preds,file):
    with open(file,'w') as f:
        f.write('Id,Class\n')
        for i,y in enumerate(preds):
            f.write(f'{i},{y}\n')

test_x=process_data('test',feat_dir='libriphone/feat',phone_path='libriphone',concat_n=concat_nframes)
test_set=LibriDataset(test_x)
test_loader=DataLoader(test_set,batch_size=config['batch_size'],shuffle=False,pin_memory=True)

model=Classifier(input_dim=imput_dim,hidden_layers=hidden_layers,hidden_dim=hidden_dim).to(device)
model.load_state_dict(torch.load(config['model_path']))

preds=predict(model,test_loader)
save_pred(preds,file='predictions.csv')
#



