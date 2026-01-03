import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import json

# CONFIG
class CONFIG:
    # 数据路径(QuickDraw414k)
    DATA_ROOT = "./QuickDraw414k"
    IMG_PATH = os.path.join(DATA_ROOT, "picture_files")
    # 模型参数
    NUM_CLASSES = 345
    BATCH_SIZE = 64
    NUM_EPOCHS = 15
    LEARNING_RATE = 0.001
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    MODEL_SAVE_PATH = "./SAVED_MODELS"
    HISTORY_MODEL_PATH="./HISTORY_MODELS"
    RESULTS_SAVE_PATH = "./RESULTS"

config = CONFIG()
os.makedirs(config.MODEL_SAVE_PATH, exist_ok=True)
os.makedirs(config.HISTORY_MODEL_PATH, exist_ok=True)
os.makedirs(config.RESULTS_SAVE_PATH, exist_ok=True)

class QuickDrawImageDataset(Dataset):
    """只使用图像数据的简化数据集"""
    def __init__(self, split='train', transform=None):
        self.split = split
        self.transform = transform
        self.samples = []
        self.label_to_idx = {}
        img_split_path = os.path.join(config.IMG_PATH, split)
        if not os.path.exists(img_split_path):
            print(f"图像数据路径不存在: {img_split_path}")
            return
        classes = sorted(os.listdir(img_split_path))
        for idx, class_name in enumerate(classes):
            self.label_to_idx[class_name] = idx
            img_class_path = os.path.join(img_split_path, class_name)
            if not os.path.exists(img_class_path):
                continue
            image_files = [f for f in os.listdir(img_class_path) if f.endswith('.png')]
            for img_file in image_files:
                img_path = os.path.join(img_class_path, img_file)
                self.samples.append({
                    'img_path': img_path,
                    'label': idx,
                    'class_name': class_name
                })
        print(f"加载{split}数据集完成，共{len(classes)}标签类型，{len(self.samples)}图像样本")
        
    def __len__(self):
        return len(self.samples)
        
    def __getitem__(self, idx):
        sample = self.samples[idx]
        try:
            img = Image.open(sample['img_path']).convert('RGB')
            if self.transform:
                img = self.transform(img)
            else:
                img = transforms.ToTensor()(img)
        except:
            img = torch.zeros(3, 224, 224) if self.transform else torch.zeros(3, 28, 28)
        return {
            'image': img,
            'label': sample['label'],
            'class_name': sample['class_name']
        }

class SimpleSketchCNN(nn.Module):
    """简单的CNN模型，只处理图像"""
    def __init__(self, num_classes=345):
        super(SimpleSketchCNN, self).__init__()
        # 特征提取层
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        # 分类层
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((7, 7)),
            nn.Flatten(),
            nn.Linear(512 * 7 * 7, 2048),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(2048, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, num_classes)
        )
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for batch_idx, batch in enumerate(dataloader):
        images = batch['image'].to(device)
        labels = batch['label'].to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        if batch_idx % 50 == 0:
            print(f'  Batch [{batch_idx}/{len(dataloader)}], Loss: {loss.item():.4f}')
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100. * correct / total
    return epoch_loss, epoch_acc

def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in dataloader:
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    val_loss = running_loss / len(dataloader)
    val_acc = 100. * correct / total
    return val_loss, val_acc

def main():
    print("========== Sketch Recognition (Image Only) ==========")
    
    # 数据增强
    transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    # 验证和测试使用相同的变换，但不需要数据增强
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    print("加载数据集中...")
    train_dataset = QuickDrawImageDataset(split='train', transform=transform)
    val_dataset = QuickDrawImageDataset(split='val', transform=val_transform)
    test_dataset = QuickDrawImageDataset(split='test', transform=val_transform)
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, 
                             shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, 
                           shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, 
                            shuffle=False, num_workers=2)
    print(f"训练集: {len(train_dataset)} 样本")
    print(f"验证集: {len(val_dataset)} 样本")
    print(f"测试集: {len(test_dataset)} 样本")
    print("创建模型中...")
    model = SimpleSketchCNN(num_classes=config.NUM_CLASSES)
    model = model.to(config.DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=config.LEARNING_RATE)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    print("开始训练...")
    best_val_acc = 0.0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    for epoch in range(config.NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{config.NUM_EPOCHS}:")
        train_loss, train_acc = train_epoch(model, train_loader, criterion, 
                                           optimizer, config.DEVICE)
        val_loss, val_acc = validate(model, val_loader, criterion, config.DEVICE)
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        print(f"训练 - Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%")
        print(f"验证 - Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%")
        scheduler.step()
        if (epoch+1) % 5 == 0:
            history_name='model_'
            history_name+=str(epoch+1)
            history_name+='.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'train_acc': train_acc,
            }, os.path.join(config.HISTORY_MODEL_PATH, history_name))
        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'train_acc': train_acc,
            }, os.path.join(config.MODEL_SAVE_PATH, 'best_model.pth'))
            print(f"保存最佳模型，验证准确率: {val_acc:.2f}%")
    print("测试最佳模型中...")
    checkpoint = torch.load(os.path.join(config.MODEL_SAVE_PATH, 'best_model.pth'))
    model.load_state_dict(checkpoint['model_state_dict'])
    test_loss, test_acc = validate(model, test_loader, criterion, config.DEVICE)
    print(f"测试集 - Loss: {test_loss:.4f}, Acc: {test_acc:.2f}%")
    # 保存结果
    results = {
        'best_val_acc': best_val_acc,
        'test_acc': test_acc,
        'test_loss': test_loss,
        'history': history
    }
    with open(os.path.join(config.RESULTS_SAVE_PATH, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n训练完成!")
    print(f"最佳验证准确率: {best_val_acc:.2f}%")
    print(f"测试准确率: {test_acc:.2f}%")
if __name__ == "__main__":
    main()