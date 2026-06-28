<div align="center">

# 🌸 花卉图像分类 — PyTorch CNN 与迁移学习

[![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?logo=pytorch)](https://pytorch.org/)
[![TorchVision](https://img.shields.io/badge/TorchVision-0.15+-orange?logo=pytorch)](https://pytorch.org/vision/)
[![License](https://img.shields.io/badge/License-Educational-green)](#许可证)

**从零设计 CNN 架构 → 超参数调优 → 迁移学习，完整深度学习项目实战**

</div>

---

## 📋 项目概述

本项目针对 **5 类花卉图像分类任务**，系统性地实践了深度学习的完整流程：**手动设计 CNN 网络结构**、**训练策略对比实验**、以及**预训练模型的迁移学习与微调**。最终 ResNet18 微调方案取得 **~84% 测试准确率**，显著优于从零训练的自定义 CNN。

> 🎯 **核心价值**：不仅会调包，更深入理解了卷积层设计、训练技巧、迁移学习原理。

## 🛠 技术栈

| 类别 | 技术 |
|------|------|
| **框架** | PyTorch 2.0+, TorchVision |
| **模型** | 自定义 CNN (IDNet 系列), ResNet18 (ImageNet 预训练) |
| **训练技巧** | 数据增强, 学习率调度, Label Smoothing, SGD+Momentum, Adam |
| **评估指标** | Accuracy, Precision, Recall, F1-Score, Cohen's Kappa, FLOPs, 参数量 |
| **可视化** | Matplotlib (训练曲线, 网络架构图, 模型对比图) |
| **工具** | torchinfo (模型摘要), thop (FLOPs 统计), scikit-learn (指标计算) |

## 📁 项目结构

```
flower-classification-pytorch/
├── idnet.py                   # 🧠 自定义 CNN 模型（IDNet / IDNetv2 / IDNetLite）
├── download_and_split.py      # 📦 数据集解压与 7:1.5:1.5 划分
├── visualize.py               # 📊 网络结构可视化 + 参数量/FLOPs 对比
├── train_cnn.py               # 🏋️ 自定义 CNN 训练与评估
├── experiment_training.py     # 🔬 超参数 & 损失函数对比实验
├── experiment_resnet.py       # 🚀 ResNet18 迁移学习（冻结评估 + 微调）
├── requirements.txt           # 依赖列表
├── results/                   # 输出结果（图表、模型权重、评估报告）
└── logs/                      # 训练日志
```

## 🔬 核心工作

### 1. 从零设计 CNN 架构（IDNet 系列）

手动搭建了 **3 种不同复杂度的卷积神经网络**，涵盖轻量级到深层 VGG 风格：

| 模型 | 参数量 | FLOPs | 设计思路 |
|------|--------|-------|----------|
| **IDNet** | 51.48 M | 0.57 G | 3 层卷积 + 2 层全连接，基础基线 |
| **IDNetv2** | 207.79 M | 9.59 G | 7 层卷积 + 3 层全连接，VGG 风格深层网络 |
| **IDNetLite** | 12.87 M | 0.19 G | 3 层卷积 + 减少通道数，轻量化设计 |

> 💡 **设计亮点**：每层卷积后接 BatchNorm + ReLU + MaxPool，全连接层间使用 Dropout 防过拟合，`feature_size` 自动根据输入尺寸计算。

### 2. 训练优化对比实验

在 IDNetLite 上系统对比不同训练策略：

**超参数实验（学习率）：**
- 对比 SGD+Momentum 下 3 种学习率（0.01 / 0.001 / 0.0001）
- 配合学习率衰减策略（每 30 epoch 衰减 0.1×）
- 输出：Loss 曲线、多指标评估报告

**损失函数实验：**
- `CrossEntropyLoss` vs `CrossEntropyLoss + Label Smoothing(0.1)`
- 分析 Label Smoothing 对模型校准的影响

### 3. ResNet18 迁移学习

| 方案 | 方法 | 预期准确率 |
|------|------|-----------|
| 直接评估 | 冻结 Backbone，仅替换 FC 层（随机初始化） | ~20%（接近随机） |
| **微调** | 全模型微调，lr=1e-4，ReduceLROnPlateau | **~84%** ✅ |

> 📈 **结论**：迁移学习在小数据集上远超从零训练（~84% vs ~53%），充分验证了预训练特征的泛化能力。

## 📊 关键结果

### 模型性能对比

| 方法 | 测试准确率 | 说明 |
|------|-----------|------|
| IDNetv2（从零训练） | ~40% | 参数过多，小数据集上过拟合 |
| IDNet（从零训练） | ~51% | 基础 CNN 的参考基线 |
| IDNetLite（从零训练） | ~53% | 轻量设计更适合小数据 |
| **ResNet18（微调）** | **~84%** 🏆 | 迁移学习，最佳方案 |

### 实验输出

运行完成后，`results/` 目录下将生成：
- 📈 训练曲线图（Loss / Accuracy）
- 🏗️ 网络架构可视化图
- 📊 模型参数量 & FLOPs 对比柱状图
- 📋 详细评估指标（含 Precision / Recall / F1 / Kappa）
- 💾 最佳模型权重文件（`.pth`）

## 🚀 快速复现

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 准备数据集（从 Kaggle 下载 archive.zip 放到项目根目录）
python download_and_split.py

# 3. 可视化模型架构
python visualize.py

# 4. 训练自定义 CNN
python train_cnn.py

# 5. 超参数 & 损失函数对比实验
python experiment_training.py

# 6. ResNet18 迁移学习
python experiment_resnet.py
```

## 💡 项目亮点（面试可讲）

1. **手动实现 CNN 架构**：深入理解卷积核大小、通道数、池化层、全连接层的设计逻辑
2. **完整的对比实验设计**：控制变量法对比学习率、损失函数，培养实验思维
3. **迁移学习实战**：理解预训练模型微调的原理和技巧（学习率选择、scheduler 使用）
4. **多维度模型评估**：不只看准确率，还综合 Precision/Recall/F1/Kappa 判断模型质量
5. **工程化实践**：模块化代码结构、模型 checkpoint 保存、训练日志记录、结果可视化

## 🎓 技能标签

`PyTorch` `CNN` `ResNet` `迁移学习` `微调` `数据增强` `超参数调优` `Label Smoothing` `模型可视化` `VGG` `BatchNorm` `Dropout`

## 环境要求

- Python 3.8+
- PyTorch 2.0+
- 完整依赖见 [requirements.txt](requirements.txt)

## 作者

- 邮箱：3108565030@qq.com
- GitHub：[Iaian2](https://github.com/Iaian2)

## 许可证

本项目仅供学习参考。
