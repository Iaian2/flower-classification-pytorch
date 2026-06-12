"""
ResNet 迁移学习实验

任务 3.1：直接评估预训练 ResNet18（冻结骨干网络）
任务 3.2：在花卉数据集上微调 ResNet18
"""

import os
import json

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import accuracy_score, precision_score, f1_score, recall_score, cohen_kappa_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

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
BATCH_SIZE = 32

print(f"Device: {DEVICE}")


# ============================================================
# 数据加载
# ============================================================
def get_data():
    """创建 train/val/test 数据加载器"""
    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    train_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.5, hue=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_ds = datasets.ImageFolder(os.path.join(DATA_DIR, 'train'), transform=train_transform)
    val_ds = datasets.ImageFolder(os.path.join(DATA_DIR, 'val'), transform=test_transform)
    test_ds = datasets.ImageFolder(os.path.join(DATA_DIR, 'test'), transform=test_transform)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE * 2, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE * 2, shuffle=False)
    return train_loader, val_loader, test_loader


# ============================================================
# 评估
# ============================================================
@torch.no_grad()
def evaluate_model(model, loader, label=''):
    """使用多种指标评估模型"""
    model.eval()
    model.to(DEVICE)
    all_preds, all_labels = [], []
    for data, target in loader:
        data, target = data.to(DEVICE), target.to(DEVICE)
        output = model(data)
        _, preds = torch.max(output, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(target.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    kappa = cohen_kappa_score(all_labels, all_preds)

    print(f"\n{label} 评估结果：")
    print(f"  准确率 (Accuracy)：  {acc:.4f}")
    print(f"  精确率 (Precision)： {precision:.4f}")
    print(f"  召回率 (Recall)：    {recall:.4f}")
    print(f"  F1 分数：           {f1:.4f}")
    print(f"  Kappa 系数：         {kappa:.4f}")
    return {'acc': acc, 'precision': precision, 'recall': recall, 'f1': f1, 'kappa': kappa}


# ============================================================
# 任务 3.1：直接评估（预训练 ResNet，未微调）
# ============================================================
def task31_direct_resnet():
    print("\n" + "=" * 60)
    print("任务 3.1：预训练 ResNet18 - 直接评估（不微调）")
    print("=" * 60)

    _, _, test_loader = get_data()

    # 加载预训练 ResNet18
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    # 替换最后的全连接层以适配 5 分类
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model.to(DEVICE)

    total = sum(p.numel() for p in model.parameters())
    print(f"ResNet18 总参数量：{total/1e6:.2f} M")

    results = evaluate_model(model, test_loader, label='ResNet18 直接评估（未微调）')

    # 注意：由于最后的全连接层是随机初始化的，准确率将接近随机水平 (20%)
    with open(os.path.join(RESULTS_DIR, 'resnet_direct.json'), 'w') as f:
        json.dump({k: round(v, 4) if isinstance(v, float) else v for k, v in results.items()}, f, indent=2)

    return results


# ============================================================
# 任务 3.2：微调
# ============================================================
def train_finetune(model, train_loader, val_loader, epochs=30, lr=1e-4):
    """微调模型"""
    model.train()
    model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)

    best_acc = 0
    history = {'train_loss': [], 'val_loss': [], 'val_acc': [], 'val_f1': []}

    for epoch in range(epochs):
        # 训练
        model.train()
        train_loss = 0
        for data, target in train_loader:
            data, target = data.to(DEVICE), target.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(data), target)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        # 验证
        model.eval()
        val_loss = 0
        all_preds, all_labels = [], []
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(DEVICE), target.to(DEVICE)
                output = model(data)
                val_loss += criterion(output, target).item()
                _, preds = torch.max(output, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(target.cpu().numpy())
        val_loss /= len(val_loader)

        acc = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
        scheduler.step(val_loss)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(acc)
        history['val_f1'].append(f1)

        print(f"微调轮次 [{epoch+1}/{epochs}] "
              f"训练损失：{train_loss:.4f} | 验证损失：{val_loss:.4f} | "
              f"准确率：{acc:.4f} | F1：{f1:.4f}")

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), os.path.join(RESULTS_DIR, 'resnet_finetuned_best.pth'))

    return history, best_acc


def task32_finetune_resnet():
    print("\n" + "=" * 60)
    print("任务 3.2：微调 ResNet18（迁移学习）")
    print("=" * 60)

    train_loader, val_loader, test_loader = get_data()

    # 加载预训练模型
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)

    # 使用较小的学习率进行微调
    history, best_acc = train_finetune(model, train_loader, val_loader, epochs=10, lr=1e-4)

    # 在测试集上评估
    model.load_state_dict(torch.load(os.path.join(RESULTS_DIR, 'resnet_finetuned_best.pth')))
    results = evaluate_model(model, test_loader, label='ResNet18 微调后')

    # 绘制微调曲线
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history['train_loss'], label='Train Loss')
    axes[0].plot(history['val_loss'], label='Val Loss')
    axes[0].set_title('ResNet18 微调 - 损失')
    axes[0].legend()
    axes[0].grid(True)
    axes[1].plot(history['val_acc'], label='验证准确率')
    axes[1].plot(history['val_f1'], label='验证 F1')
    axes[1].set_title('ResNet18 微调 - 指标')
    axes[1].legend()
    axes[1].grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'resnet_finetune_curves.png'), dpi=150)
    plt.close()

    with open(os.path.join(RESULTS_DIR, 'resnet_finetuned.json'), 'w') as f:
        json.dump({k: round(v, 4) if isinstance(v, float) else v for k, v in results.items()}, f, indent=2)

    return results


# ============================================================
# 主函数
# ============================================================
if __name__ == '__main__':
    print("ResNet 迁移学习实验")

    # 3.1 直接评估
    direct_results = task31_direct_resnet()

    # 3.2 微调
    finetune_results = task32_finetune_resnet()

    print("\n" + "=" * 60)
    print("任务 3 对比摘要：")
    print(f"  直接评估准确率：  {direct_results['acc']:.4f}")
    print(f"  微调后准确率：    {finetune_results['acc']:.4f}")
    print("=" * 60)
