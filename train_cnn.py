"""
CNN 模型训练与评估

在花卉数据集上训练 IDNet、IDNetv2 和 IDNetLite 模型，
包含数据增强、学习率调度和模型检查点保存。
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchinfo import summary
from thop import profile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from idnet import IDNet, IDNetv2, IDNetLite, get_model

# ============================================================
# 配置
# ============================================================
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 0.001
INPUT_SIZE = 224
NUM_WORKERS = 0  # Windows 上设为 0，Linux 上可设 >0

DATA_DIR = "data_split/flowers"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# 数据加载
# ============================================================
def get_data_loaders(data_dir, batch_size=BATCH_SIZE, input_size=INPUT_SIZE):
    """创建 train/val/test 数据加载器"""
    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'val')
    test_dir = os.path.join(data_dir, 'test')

    if not os.path.exists(train_dir):
        print(f"[警告] 找不到训练目录：{train_dir}")
        print("请先运行 download_and_split.py 准备数据集。")
        return None, None, None, []

    # 训练数据增强
    train_transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    test_transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(val_dir, transform=test_transform)
    test_dataset = datasets.ImageFolder(test_dir, transform=test_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_dataset, batch_size=batch_size,
                            shuffle=False, num_workers=NUM_WORKERS)
    test_loader = DataLoader(test_dataset, batch_size=batch_size,
                             shuffle=False, num_workers=NUM_WORKERS)

    classes = train_dataset.classes
    print(f"类别数：{len(classes)}，名称：{classes}")
    print(f"训练集：{len(train_dataset)} | 验证集：{len(val_dataset)} | 测试集：{len(test_dataset)}")

    return train_loader, val_loader, test_loader, classes


# ============================================================
# 训练
# ============================================================
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    return running_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    return running_loss / total, 100.0 * correct / total


def train_model(model, train_loader, val_loader, epochs=EPOCHS,
                lr=LEARNING_RATE, model_name='IDNet'):
    """完整的训练流程，含模型检查点保存"""
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )

    history = {'train_loss': [], 'train_acc': [],
               'val_loss': [], 'val_acc': []}

    best_val_acc = 0.0
    best_model_path = os.path.join(RESULTS_DIR, f'{model_name}_best.pth')

    for epoch in range(epochs):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, DEVICE
        )
        val_loss, val_acc = evaluate(
            model, val_loader, criterion, DEVICE
        )

        scheduler.step(val_loss)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        print(f"Epoch {epoch+1:2d}/{epochs} | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_model_path)
            print(f"  -> 已保存最佳模型（验证准确率：{best_val_acc:.2f}%）")

    # 加载最佳模型
    model.load_state_dict(torch.load(best_model_path))
    print(f"\n最佳验证准确率：{best_val_acc:.2f}%")

    return model, history


# ============================================================
# 可视化
# ============================================================
def plot_training_history(history, model_name='IDNet'):
    """绘制训练损失和准确率曲线"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    epochs = range(1, len(history['train_loss']) + 1)

    axes[0].plot(epochs, history['train_loss'], 'b-', label='Train Loss')
    axes[0].plot(epochs, history['val_loss'], 'r-', label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title(f'{model_name} - 损失曲线')
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(epochs, history['train_acc'], 'b-', label='训练准确率')
    axes[1].plot(epochs, history['val_acc'], 'r-', label='验证准确率')
    axes[1].set_xlabel('轮次')
    axes[1].set_ylabel('准确率 (%)')
    axes[1].set_title(f'{model_name} - 准确率曲线')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    save_path = os.path.join(RESULTS_DIR, f'{model_name}_training_curves.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"训练曲线已保存：{save_path}")
    plt.close()


def visualize_model_structure(model, model_name='IDNet', input_size=INPUT_SIZE):
    """打印模型结构摘要并保存到文本文件"""
    txt_path = os.path.join(RESULTS_DIR, f'{model_name}_structure.txt')
    with open(txt_path, 'w', encoding='utf-8') as f:
        model_summary = summary(
            model, input_size=(1, 3, input_size, input_size),
            verbose=0
        )
        f.write(f"模型：{model_name}\n")
        f.write(f"输入尺寸：3 x {input_size} x {input_size}\n")
        f.write(str(model_summary))
    print(f"模型结构已保存：{txt_path}")

    print(f"\n{'='*60}")
    print(f"模型：{model_name}")
    print(f"{'='*60}")
    summary(model, input_size=(1, 3, input_size, input_size))


def count_params_and_flops(model, model_name='IDNet', input_size=INPUT_SIZE):
    """统计参数量和 FLOPs"""
    dummy_input = torch.randn(1, 3, input_size, input_size)
    flops, params = profile(model, inputs=(dummy_input,), verbose=False)

    print(f"\n--- {model_name} 统计信息 ---")
    print(f"  FLOPs：{flops / 1e9:.2f} G")
    print(f"  参数量（thop）：{params / 1e6:.2f} M")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters()
                           if p.requires_grad)

    print(f"  总参数量（PyTorch）：{total_params / 1e6:.2f} M")
    print(f"  可训练参数量：{trainable_params / 1e6:.2f} M")

    return params, flops, total_params, trainable_params


def test_model(model, test_loader):
    """在测试集上评估模型"""
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    test_loss, test_acc = evaluate(model, test_loader, criterion, DEVICE)

    print(f"\n--- 测试集结果 ---")
    print(f"  测试损失：{test_loss:.4f}")
    print(f"  测试准确率：{test_acc:.2f}%")

    return test_loss, test_acc


# ============================================================
# 主函数
# ============================================================
def main():
    print("=" * 60)
    print("CNN 模型训练与评估")
    print(f"设备：{DEVICE}")
    print("=" * 60)

    # 检查数据集
    if not os.path.exists(DATA_DIR):
        print(f"[错误] 找不到数据集目录：{DATA_DIR}")
        print("请先运行 download_and_split.py。")
        return

    # 加载数据
    print("\n>>> 正在加载数据集...")
    train_loader, val_loader, test_loader, classes = get_data_loaders(DATA_DIR)

    if train_loader is None:
        return

    num_classes = len(classes)

    # 确定哪些模型需要训练
    models_config = []
    for name, cls in [('IDNet', IDNet), ('IDNetv2', IDNetv2), ('IDNetLite', IDNetLite)]:
        curve_path = os.path.join(RESULTS_DIR, f'{name}_training_curves.png')
        if os.path.exists(curve_path):
            print(f"[跳过] {name} 已训练（已有 {curve_path}）")
        else:
            models_config.append({'name': name, 'class': cls})

    results_summary = {}

    for config in models_config:
        model_name = config['name']
        print(f"\n{'='*60}")
        print(f">>> 训练：{model_name}")
        print(f"{'='*60}")

        # 创建模型
        model = config['class'](num_classes=num_classes, input_size=INPUT_SIZE)

        # 可视化结构
        visualize_model_structure(model, model_name)

        # 统计参数和 FLOPs
        params, flops, total_p, train_p = count_params_and_flops(model, model_name)

        # 训练
        model, history = train_model(
            model, train_loader, val_loader, model_name=model_name
        )

        # 绘制曲线
        plot_training_history(history, model_name)

        # 测试
        test_loss, test_acc = test_model(model, test_loader)

        results_summary[model_name] = {
            'params_M': total_p / 1e6,
            'flops_G': flops / 1e9,
            'test_acc': test_acc,
            'test_loss': test_loss,
            'best_val_acc': max(history['val_acc']),
        }

    # 摘要
    print("\n" + "=" * 60)
    print("实验结果摘要")
    print("=" * 60)
    print(f"{'模型':<12} {'参数量(M)':<12} {'FLOPs(G)':<12} {'最佳验证准确率':<14} {'测试准确率':<12}")
    print("-" * 62)
    for name, res in results_summary.items():
        print(f"{name:<12} {res['params_M']:<12.2f} {res['flops_G']:<12.2f} "
              f"{res['best_val_acc']:<14.2f}% {res['test_acc']:<12.2f}%")

    # 保存摘要
    summary_path = os.path.join(RESULTS_DIR, 'results_summary.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("实验结果摘要\n")
        f.write("=" * 62 + "\n")
        f.write(f"{'模型':<12} {'参数量(M)':<12} {'FLOPs(G)':<12} "
                f"{'最佳验证准确率':<14} {'测试准确率':<12}\n")
        f.write("-" * 62 + "\n")
        for name, res in results_summary.items():
            f.write(f"{name:<12} {res['params_M']:<12.2f} {res['flops_G']:<12.2f} "
                    f"{res['best_val_acc']:<14.2f}% {res['test_acc']:<12.2f}%\n")

    print(f"\n摘要已保存：{summary_path}")
    print("\n实验完成！")


if __name__ == '__main__':
    main()
