# 花卉分类 — 基于 PyTorch CNN 与迁移学习

一个综合性的深度学习花卉图像分类项目，包含自定义 CNN 架构（IDNet 系列）、超参数优化实验、损失函数对比以及 ResNet 迁移学习。

## 数据集

**5 种花卉类型分类数据集** — 5,000 张 RGB 图像，共 5 个类别：
- Lilly（百合）
- Lotus（荷花）
- Orchid（兰花）
- Sunflower（向日葵）
- Tulip（郁金香）

每个类别约含 1,000 张图像。数据集按 7:1.5:1.5 的比例划分为训练集/验证集/测试集。

> **注意：** 本仓库不包含数据集（`archive.zip`）。请从 [Kaggle](https://www.kaggle.com/datasets/kausthubkannan/5-flower-types-classification-dataset) 下载并放置到项目根目录。

## 项目结构

```
flower-classification-pytorch/
├── idnet.py                  # CNN 模型定义（IDNet、IDNetv2、IDNetLite）
├── download_and_split.py     # 数据集解压与训练/验证/测试集划分
├── visualize.py              # 模型结构可视化和参数量分析
├── train_cnn.py              # 自定义 CNN 模型的训练与评估
├── experiment_training.py    # 超参数与损失函数对比实验
├── experiment_resnet.py      # ResNet18 迁移学习（直接评估 + 微调）
├── requirements.txt          # Python 依赖
├── .gitignore
├── results/                  # 输出：图表、模型权重、评估指标
└── logs/                     # 训练日志
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 准备数据集

从 Kaggle 下载 `archive.zip` 并放到项目根目录，然后运行：

```bash
python download_and_split.py
```

### 3. 运行实验

**可视化模型架构并对比参数量：**
```bash
python visualize.py
```

**训练自定义 CNN 模型（IDNet、IDNetv2、IDNetLite）：**
```bash
python train_cnn.py
```

**超参数与损失函数对比实验：**
```bash
python experiment_training.py
```

**ResNet 迁移学习：**
```bash
python experiment_resnet.py
```

## 模型

| 模型        | 参数量    | FLOPs   | 说明                                    |
|------------|----------|---------|----------------------------------------|
| IDNet      | 51.48 M  | 0.57 G  | 基础 CNN：3 层卷积 + 2 层全连接             |
| IDNetv2    | 207.79 M | 9.59 G  | 深层 CNN：7 层卷积 + 3 层全连接（VGG 风格）   |
| IDNetLite  | 12.87 M  | 0.19 G  | 轻量级 CNN：3 层卷积 + 2 层全连接（通道数更少） |
| ResNet18   | 11.18 M  | 1.82 G  | ImageNet 预训练 + 微调                    |

## 训练

### 一：自定义 CNN 训练
- 从零构建并训练三种 CNN 架构
- 对比参数量、FLOPs 和分类准确率
- 可视化网络结构和训练曲线

### 二：训练优化
- **超参数对比：** 对比不同学习率（0.01、0.001、0.0001）配合 SGD + Momentum
- **损失函数对比：** CrossEntropyLoss vs. Label Smoothing
- **迁移学习：** ResNet18 ImageNet 预训练 → 在花卉数据集上微调（准确率：约 84%）

## 关键结果

| 方法                   | 测试准确率      |
|-----------------------|--------------|
| IDNetLite（从零训练）    | ~53%          |
| IDNet（从零训练）        | ~51%          |
| IDNetv2（从零训练）      | ~40%          |
| ResNet18（微调）        | **~84%**     |

ResNet18 的迁移学习显著优于从零开始训练，充分展示了在小数据集上利用预训练特征的优势。

## 环境要求

- Python 3.8+
- PyTorch 2.0+
- 完整依赖列表见 [requirements.txt](requirements.txt)

## 作者

- 邮箱：3108565030@qq.com

## 许可证

本项目仅供学习参考。
