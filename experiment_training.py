"""
训练实验：超参数与损失函数对比

任务 1：在 IDNetLite 上对比不同学习率
任务 2：对比 CrossEntropyLoss 与 Label Smoothing
"""

import os
import sys
import json

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import accuracy_score, precision_score, f1_score, recall_score, cohen_kappa_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from idnet import IDNetLite

# ============================================================
# 配置
# ============================================================
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DATA_DIR = "data_split/flowers"
RESULTS_DIR = "results"
LOG_DIR = "logs"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
NUM_CLASSES = 5

print(f"Device: {DEVICE}")


# ============================================================
# 数据加载
# ============================================================
def get_data(batch_size=32):
    """创建带数据增强的 train/val 数据加载器"""
    train_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.5, hue=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    train_ds = datasets.ImageFolder(os.path.join(DATA_DIR, 'train'), transform=train_transform)
    val_ds = datasets.ImageFolder(os.path.join(DATA_DIR, 'val'), transform=test_transform)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False)
    return train_loader, val_loader


# ============================================================
# AverageMeter 工具类
# ============================================================
class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


# ============================================================
# 训练 / 验证
# ============================================================
def train_epoch(model, loader, criterion, optimizer):
    model.train()
    torch.set_grad_enabled(True)
    loss_meter = AverageMeter()
    for data, target in loader:
        data, target = data.to(DEVICE), target.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(data), target)
        loss.backward()
        optimizer.step()
        loss_meter.update(loss.item())
    return loss_meter.avg


def validate(model, loader, criterion):
    model.eval()
    torch.set_grad_enabled(False)
    loss_meter = AverageMeter()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(DEVICE), target.to(DEVICE)
            output = model(data)
            loss_meter.update(criterion(output, target).item(), data.size(0))
            _, preds = torch.max(output, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(target.cpu().numpy())
    acc = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    kappa = cohen_kappa_score(all_labels, all_preds)
    return loss_meter.avg, acc, precision, recall, f1, kappa


def adjust_lr(optimizer, epoch, decay_period=30):
    """每 decay_period 个轮次将学习率衰减 0.1 倍"""
    global_lr = 1e-3 * (0.1 ** (epoch // decay_period))
    for pg in optimizer.param_groups:
        pg['lr'] = global_lr


# ============================================================
# 训练运行
# ============================================================
def run_training(model, train_loader, val_loader, config, log_name):
    """运行完整的训练过程，返回最佳指标"""
    lr = config.get('lr', 1e-3)
    momentum = config.get('momentum', 0.7)
    weight_decay = config.get('weight_decay', 1e-4)
    epochs = config.get('epochs', 30)
    decay_period = config.get('decay_period', 30)
    criterion = config.get('criterion', nn.CrossEntropyLoss())

    model = model.to(DEVICE)
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)

    best_acc = 0
    best_metrics = {}
    history = {'train_loss': [], 'val_loss': [], 'val_acc': [], 'val_f1': []}

    log_path = os.path.join(LOG_DIR, f'{log_name}.log')
    with open(log_path, 'w') as f_log:
        for epoch in range(epochs):
            adjust_lr(optimizer, epoch, decay_period)
            train_loss = train_epoch(model, train_loader, criterion, optimizer)
            val_loss, acc, precision, recall, f1, kappa = validate(model, val_loader, criterion)

            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(acc)
            history['val_f1'].append(f1)

            line = (f'Epoch [{epoch+1}/{epochs}] '
                    f'Train Loss: {train_loss:.4f} | '
                    f'Val Loss: {val_loss:.4f} | Acc: {acc:.4f} | '
                    f'P: {precision:.4f} | R: {recall:.4f} | F1: {f1:.4f} | Kappa: {kappa:.4f}')
            print(line)
            f_log.write(line + '\n')

            if acc > best_acc:
                best_acc = acc
                best_metrics = {'epoch': epoch + 1, 'best_acc': acc, 'precision': precision,
                                'recall': recall, 'f1': f1, 'kappa': kappa,
                                'val_loss': val_loss, 'train_loss': train_loss}

    return best_metrics, history


# ============================================================
# 任务 1：超参数对比
# ============================================================
def experiment_hyperparams():
    print("\n" + "=" * 60)
    print("任务 1：超参数对比（学习率）")
    print("=" * 60)

    train_loader, val_loader = get_data(batch_size=32)

    configs = [
        {'name': 'lr_0.01', 'lr': 0.01, 'epochs': 10, 'momentum': 0.7, 'weight_decay': 1e-4},
        {'name': 'lr_0.001', 'lr': 0.001, 'epochs': 10, 'momentum': 0.7, 'weight_decay': 1e-4},
        {'name': 'lr_0.0001', 'lr': 0.0001, 'epochs': 10, 'momentum': 0.7, 'weight_decay': 1e-4},
    ]

    results = {}
    for cfg in configs:
        print(f"\n--- {cfg['name']} ---")
        model = IDNetLite(num_classes=NUM_CLASSES)
        best, history = run_training(model, train_loader, val_loader, cfg, cfg['name'])
        results[cfg['name']] = best

        # 绘制曲线
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(history['train_loss'], label='Train Loss')
        axes[0].plot(history['val_loss'], label='Val Loss')
        axes[0].set_title(f'{cfg["name"]} - 损失')
        axes[0].legend()
        axes[0].grid(True)
        axes[1].plot(history['val_acc'], label='验证准确率')
        axes[1].plot(history['val_f1'], label='验证 F1')
        axes[1].set_title(f'{cfg["name"]} - 指标')
        axes[1].legend()
        axes[1].grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, f'hyper_{cfg["name"]}.png'), dpi=150)
        plt.close()

    with open(os.path.join(RESULTS_DIR, 'hyperparams_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print("\n超参数对比结果已保存。")
    return results


# ============================================================
# 任务 2：损失函数对比
# ============================================================
def experiment_loss_functions():
    print("\n" + "=" * 60)
    print("任务 2：损失函数对比")
    print("=" * 60)

    train_loader, val_loader = get_data(batch_size=32)

    loss_configs = [
        {'name': 'CrossEntropy', 'criterion': nn.CrossEntropyLoss(), 'epochs': 10},
        {'name': 'CrossEntropy_Smooth', 'criterion': nn.CrossEntropyLoss(label_smoothing=0.1), 'epochs': 10},
    ]

    results = {}
    for cfg in loss_configs:
        print(f"\n--- {cfg['name']} ---")
        model = IDNetLite(num_classes=NUM_CLASSES)
        base_cfg = {'lr': 0.001, 'momentum': 0.7, 'weight_decay': 1e-4,
                    'epochs': cfg['epochs'], 'criterion': cfg['criterion']}

        best, history = run_training(model, train_loader, val_loader, base_cfg, f'loss_{cfg["name"]}')
        results[cfg['name']] = best

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(history['train_loss'], label='Train Loss')
        axes[0].plot(history['val_loss'], label='Val Loss')
        axes[0].set_title(f'损失函数：{cfg["name"]}')
        axes[0].legend()
        axes[0].grid(True)
        axes[1].plot(history['val_acc'], label='验证准确率')
        axes[1].plot(history['val_f1'], label='验证 F1')
        axes[1].set_title(f'损失函数：{cfg["name"]} - 指标')
        axes[1].legend()
        axes[1].grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, f'loss_{cfg["name"]}.png'), dpi=150)
        plt.close()

    with open(os.path.join(RESULTS_DIR, 'loss_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print("\n损失函数对比结果已保存。")
    return results


# ============================================================
# 主函数
# ============================================================
if __name__ == '__main__':
    print("训练实验：超参数与损失函数对比")
    print(f"运行设备：{DEVICE}")

    hp_results = experiment_hyperparams()
    loss_results = experiment_loss_functions()

    print("\n" + "=" * 60)
    print("所有实验完成！结果已保存到 results/ 和 logs/")
