#数据操作
import math
import numpy as np
#读取写入数据
import pandas as pd
import os
import csv
#进度条
from tqdm import tqdm
#Pytorch
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
#绘制图像
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'  # 解决OpenMP冲突

#设置随机种子，保证实验结果的可重复性
def same_seed(seed):
    '''Fixes random number generator seeds for reproducibility.'''
    # 确保CUDA卷积操作的确定性（每次运行结果相同）
    torch.backends.cudnn.deterministic = True
    # 关闭CUDA的自动优化（可能影响性能，但保证结果一致）
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def train_valid_split(data_set, valid_ratio, seed):
    '''Split provided training data into training set and validation set'''
    # 计算验证集大小（总数据量 × 验证集比例）
    valid_set_size = int(valid_ratio * len(data_set))
    # 计算训练集大小（总数据量 - 验证集大小）
    train_set_size = len(data_set) - valid_set_size
    # 随机拆分数据集，使用固定种子确保拆分结果一致
    train_set, valid_set = random_split(
        data_set,
        [train_set_size, valid_set_size],
        generator=torch.Generator().manual_seed(seed)  # 固定随机生成器种子
    )
    # 将拆分后的数据集转换为numpy数组返回
    return np.array(train_set), np.array(valid_set)

#选择特征
def select_feat(train_set, valid_set,test_set,select_all=True):
    #选取标签
    y_train = train_set[:,-1] #全部行和最后一列
    y_valid = valid_set[:,-1]
    #选取特征
    raw_x_train = train_set[:,:-1] #全部行和除了最后一列的全部列
    raw_x_valid = valid_set[:,:-1]
    raw_x_test = test_set

    if select_all:
        feat_idx=list(range(raw_x_train.shape[1]))
    else:
        feat_idx=[0,1,2,3,4]

    return raw_x_train[:,feat_idx], raw_x_valid[:,feat_idx], raw_x_test[:,feat_idx], y_train,y_valid

def predict(test_loader, model, device):
    model.eval() # 将模型设为评估模式（关闭dropout、批量归一化等训练特有的操作）
    # 存储所有预测结果
    preds = []
    # 使用tqdm显示预测进度条
    for x in tqdm(test_loader):
        x = x.to(device)  # 将输入数据转移到指定设备（CPU/GPU）
        # 关闭梯度计算（节省内存，加速预测）
        with torch.no_grad():
            pred = model(x)
            # 将预测结果从GPU转移到CPU，并从张量转换为numpy数组后存储
            preds.append(pred.detach().cpu())
    # 将所有批次的预测结果拼接成一个numpy数组
    preds = torch.cat(preds, dim=0).numpy()
    return preds

#数据集
class COVID19Dataset(Dataset):
    '''
    x: Features.
    y: Targets, if none, do prediction.
    '''
    def __init__(self, x, y=None):
        if y is None:
            self.y = y
        else:
            self.y = torch.FloatTensor(y)
        self.x = torch.FloatTensor(x) #转换成浮点型的张量的形式

    #从数据集中取出数据
    def __getitem__(self, idx):
        if self.y is None: #预测
            return self.x[idx]
        else: #训练
            return self.x[idx], self.y[idx]

    def __len__(self):
        return len(self.x)

#神经网络
class My_Model(nn.Module):
    def __init__(self, input_dim): #input_dim 输入数据的维度
        super(My_Model, self).__init__()

        self.layers = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1)
        )

    def forward(self, x):
        x = self.layers(x) #一层层经过这个传输层
        x = x.squeeze(1)  # (B, 1) -> (B)
        return x

#参数设置
device = 'cuda' if torch.cuda.is_available() else 'cpu'
config = {
    'seed': 5201314,      # Your seed number, you can pick your lucky number. :)
    'select_all': True,   # 控制是否使用全部特征
    'valid_ratio': 0.2,   # 指定验证集占训练数据的比例
    'n_epochs': 1500,     # 训练轮数
    'batch_size': 256,    # 每次模型参数更新时使用的样本数量
    'learning_rate': 1e-5,# 学习步长
    'early_stop': 300,    # 早停机制的阈值，防止模型过拟合
    'save_path': './models/model.ckpt'  # Your model will be saved here.
}

#训练过程
# 训练过程
def trainer(train_loader, valid_loader, model, config, device):
    # 解决OpenMP冲突
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

    criterion = nn.MSELoss(reduction='mean')
    optimizer = torch.optim.SGD(model.parameters(), lr=config['learning_rate'], momentum=0.9)
    writer = SummaryWriter()

    if not os.path.isdir('./models'):
        os.mkdir('./models')

    n_epochs, best_loss, step, early_stop_count = config['n_epochs'], math.inf, 0, 0

    # 记录损失历史
    train_losses = []
    valid_losses = []
    best_train_loss = math.inf
    best_valid_loss = math.inf
    best_epoch = 0

    for epoch in range(n_epochs):
        model.train()
        epoch_train_losses = []

        train_pbar = tqdm(train_loader, position=0, leave=True)

        for x, y in train_pbar:
            optimizer.zero_grad()
            x, y = x.to(device), y.to(device)
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            step += 1
            epoch_train_losses.append(loss.detach().item())

            train_pbar.set_description(f'Epoch [{epoch + 1}/{n_epochs}]')
            train_pbar.set_postfix({'loss': loss.detach().item()})

        mean_train_loss = sum(epoch_train_losses) / len(epoch_train_losses)
        train_losses.append(mean_train_loss)
        writer.add_scalar('Loss/train', mean_train_loss, step)

        # 验证阶段
        model.eval()
        epoch_valid_losses = []
        for x, y in valid_loader:
            x, y = x.to(device), y.to(device)
            with torch.no_grad():
                pred = model(x)
                loss = criterion(pred, y)
                epoch_valid_losses.append(loss.item())

        mean_valid_loss = sum(epoch_valid_losses) / len(epoch_valid_losses)
        valid_losses.append(mean_valid_loss)
        print(f'Epoch [{epoch + 1}/{n_epochs}]: Train loss: {mean_train_loss:.4f}, Valid loss: {mean_valid_loss:.4f}')
        writer.add_scalar('Loss/valid', mean_valid_loss, step)

        if mean_valid_loss < best_loss:
            best_loss = mean_valid_loss
            best_train_loss = mean_train_loss
            best_valid_loss = mean_valid_loss
            best_epoch = epoch + 1
            torch.save(model.state_dict(), config['save_path'])
            print('Saving model with loss {:.3f}...'.format(best_loss))
            early_stop_count = 0
        else:
            early_stop_count += 1

        writer.add_scalar('Best_Loss/train', best_train_loss, step)
        writer.add_scalar('Best_Loss/valid', best_valid_loss, step)

        if early_stop_count >= config['early_stop']:
            print('\n模型没有优化，终止训练过程')
            break

    # 绘制损失曲线
    plot_loss_curves(train_losses, valid_losses, best_epoch)

    return train_losses, valid_losses, best_train_loss, best_valid_loss


def plot_loss_curves(train_losses, valid_losses, best_epoch):
    """绘制损失曲线"""
    plt.figure(figsize=(12, 5))

    # 子图1：原始损失曲线
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Training Loss', alpha=0.7)
    plt.plot(valid_losses, label='Validation Loss', alpha=0.7)
    plt.axvline(x=best_epoch - 1, color='r', linestyle='--', alpha=0.5, label=f'Best Epoch: {best_epoch}')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 子图2：最佳损失变化
    plt.subplot(1, 2, 2)
    best_train_history = [min(train_losses[:i + 1]) for i in range(len(train_losses))]
    best_valid_history = [min(valid_losses[:i + 1]) for i in range(len(valid_losses))]
    plt.plot(best_train_history, label='Best Training Loss', linewidth=2)
    plt.plot(best_valid_history, label='Best Validation Loss', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Best Loss Over Time')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    # 保存图片
    if not os.path.isdir('./plots'):
        os.mkdir('./plots')
    plt.savefig('./plots/loss_curves.png', dpi=300, bbox_inches='tight')
    print("损失曲线已保存到 './plots/loss_curves.png'")

    # 显示图片（如果环境支持）
    try:
        plt.show()
    except:
        print("无法显示图片，但已保存到文件")

    plt.close()

#训练开始前的准备工作
#设置随机种子
same_seed(config['seed'])
#读取数据
# train_data size: 2699 x 118 (id + 37 states + 16 features x 5 days)
# test_data size: 1078 x 117 (without last day's positive rate)
train_data = pd.read_csv('./covid.train.csv').values
test_data =  pd.read_csv('./covid.test.csv').values
#划分数据集
train_data, valid_data = train_valid_split(train_data, config['valid_ratio'], config['seed'])
print(f"""train_data size: {train_data.shape} 
valid_data size: {valid_data.shape} 
test_data size: {test_data.shape}""")

#选择特征
x_train, x_valid, x_test, y_train, y_valid = select_feat(train_data, valid_data, test_data, config['select_all'])
#打印特征
print(f'number of features: {x_train.shape[1]}')
#构造数据集
train_dataset, valid_dataset, test_dataset = COVID19Dataset(x_train, y_train), \
                                            COVID19Dataset(x_valid, y_valid), \
                                            COVID19Dataset(x_test)

#准备Dataloader
train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, pin_memory=True)
valid_loader = DataLoader(valid_dataset, batch_size=config['batch_size'], shuffle=True, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=config['batch_size'], shuffle=False, pin_memory=True) #测试集的shuffle是false，不需要去打乱数据

model = My_Model(input_dim=x_train.shape[1]).to(device)
trainer(train_loader, valid_loader, model, config, device)