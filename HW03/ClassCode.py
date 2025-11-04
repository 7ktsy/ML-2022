import os
import random
import gc
from PIL import Image
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm

# 垃圾回收 / 随机种子
def same_seed(seed):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Transforms
test_tfm = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

train_tfm = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.AutoAugment(transforms.AutoAugmentPolicy.IMAGENET),
    transforms.ToTensor(),
])


class FoodDataset(Dataset):
    def __init__(self, path, tfm=test_tfm, files=None):
        super().__init__()
        self.path = path
        self.tfm = tfm
        if files is None:
            # safe listing
            if os.path.isdir(path):
                self.files = sorted([os.path.join(path, x) for x in os.listdir(path) if x.lower().endswith('.jpg')])
            else:
                self.files = []
        else:
            self.files = files
        if len(self.files) > 0:
            print(f'Example file in {path}:', self.files[0])

    def __getitem__(self, idx):
        fname = self.files[idx]
        im = Image.open(fname).convert('RGB')
        if self.tfm is not None:
            im = self.tfm(im)
        try:
            label = int(os.path.basename(fname).split('_')[0])
        except Exception:
            label = -1
        return im, label

    def __len__(self):
        return len(self.files)


class CNNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Residual_Network(nn.Module):
    def __init__(self, num_classes=11):
        super().__init__()
        self.cnn_layer1 = CNNBlock(3, 64, 3, 1, 1)
        self.cnn_layer2 = CNNBlock(64, 64, 3, 1, 1)
        self.cnn_layer3 = CNNBlock(64, 128, 3, 2, 1)
        self.cnn_layer4 = CNNBlock(128, 128, 3, 1, 1)
        self.cnn_layer5 = CNNBlock(128, 256, 3, 2, 1)
        self.cnn_layer6 = CNNBlock(256, 256, 3, 1, 1)

        # adaptive pool to avoid hard-coded flatten size
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc_layer = nn.Sequential(
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x1 = self.cnn_layer1(x)
        x2 = self.cnn_layer2(x1) + x1
        x3 = self.cnn_layer3(x2)
        x4 = self.cnn_layer4(x3) + x3
        x5 = self.cnn_layer5(x4)
        x6 = self.cnn_layer6(x5) + x5

        x = self.avgpool(x6)
        x = torch.flatten(x, 1)
        x = self.fc_layer(x)
        return x


# Hyperparameters / config
MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
default_data_dir = os.path.join(MODULE_DIR, 'food11')
config = {
    'learning_rate': 0.003,
    'my_seed': 666,
    'batch_size': 64,
    'n_epochs': 4,
    'early_stop': 10,
    # 默认指向与脚本同级的 food11 文件夹；可通过修改 config['dataset_dir'] 覆盖
    'dataset_dir': default_data_dir,
}
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
_exp_name = "sample"


def trainer(train_loader, val_loader, model, config, device, save_path=None):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'], weight_decay=1e-5)
    best_val_acc = 0.0
    early_stop_counter = 0

    for epoch in range(1, config['n_epochs'] + 1):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in tqdm(train_loader, desc=f'Train Epoch {epoch}'):
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            train_correct += (predicted == labels).sum().item()
            train_total += labels.size(0)

        avg_train_loss = train_loss / max(train_total, 1)
        train_acc = train_correct / max(train_total, 1)

        # validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc=f'Val Epoch {epoch}'):
                images = images.to(device)
                labels = labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                _, predicted = outputs.max(1)
                val_correct += (predicted == labels).sum().item()
                val_total += labels.size(0)

        avg_val_loss = val_loss / max(val_total, 1)
        val_acc = val_correct / max(val_total, 1)

        print(f'Epoch [{epoch}/{config["n_epochs"]}] Train Loss: {avg_train_loss:.4f} Train Acc: {train_acc:.4f} Val Loss: {avg_val_loss:.4f} Val Acc: {val_acc:.4f}')

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            early_stop_counter = 0
            if save_path is not None:
                torch.save(model.state_dict(), save_path)
        else:
            early_stop_counter += 1

        if early_stop_counter >= config.get('early_stop', 10):
            print('Early stopping...')
            break

    return model


def predict(model, test_loader, device):
    preds = []
    model.eval()
    with torch.no_grad():
        for images, _ in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            preds.extend(predicted.cpu().tolist())
    return preds


def pad4(num):
    return str(num).zfill(4)


def save_pred(preds, file):
    with open(file, 'w') as f:
        f.write('id,Category\n')
        for i, p in enumerate(preds):
            f.write(f"{pad4(i+1)},{p}\n")


if __name__ == '__main__':
    # only run training when explicitly executed
    same_seed(config['my_seed'])
    data_dir = config['dataset_dir']
    train_dir = os.path.join(data_dir, 'training')
    val_dir = os.path.join(data_dir, 'validation')
    test_dir = os.path.join(data_dir, 'testing')

    if not os.path.isdir(train_dir) or not os.path.isdir(val_dir):
        print('Training/validation folders not found under', data_dir)
    else:
        train_set = FoodDataset(train_dir, tfm=train_tfm)
        val_set = FoodDataset(val_dir, tfm=test_tfm)
        train_loader = DataLoader(train_set, batch_size=config['batch_size'], shuffle=True, pin_memory=True, num_workers=0)
        val_loader = DataLoader(val_set, batch_size=config['batch_size'], shuffle=False, pin_memory=True, num_workers=0)

        model = Residual_Network(num_classes=11).to(device)
        save_path = f'./{_exp_name}_best.ckpt'
        trainer(train_loader, val_loader, model, config, device, save_path=save_path)

    # test/pred
    if os.path.isdir(test_dir):
        test_set = FoodDataset(test_dir, tfm=test_tfm)
        test_loader = DataLoader(test_set, batch_size=config['batch_size'], shuffle=False, pin_memory=True, num_workers=0)
        model = Residual_Network(num_classes=11).to(device)
        if os.path.exists(f'./{_exp_name}_best.ckpt'):
            model.load_state_dict(torch.load(f'./{_exp_name}_best.ckpt', map_location=device))
            preds = predict(model, test_loader, device)
            save_pred(preds, 'submission.csv')
            print('Saved submission.csv')
        else:
            print('No checkpoint found to run prediction')