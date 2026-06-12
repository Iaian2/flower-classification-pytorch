"""
花卉分类 CNN 模型定义

三种自定义卷积神经网络架构：
  - IDNet：基础 CNN（3 层卷积 + 2 层全连接）
  - IDNetv2：深层 CNN（7 层卷积 + 3 层全连接，VGG 风格）
  - IDNetLite：轻量级 CNN（3 层卷积 + 2 层全连接，通道数更少）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class IDNet(nn.Module):
    """
    IDNet - 基础卷积神经网络

    结构：
      Conv1: 3->32, 3x3, padding=1 -> BN -> ReLU -> MaxPool(2x2)
      Conv2: 32->64, 3x3, padding=1 -> BN -> ReLU -> MaxPool(2x2)
      Conv3: 64->128, 3x3, padding=1 -> BN -> ReLU -> MaxPool(2x2)
      FC1: 128*28*28 -> 512 -> ReLU -> Dropout(0.5)
      FC2: 512 -> num_classes
    """

    def __init__(self, num_classes=5, input_size=224):
        super(IDNet, self).__init__()
        self.num_classes = num_classes
        self.input_size = input_size

        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        self.pool = nn.MaxPool2d(2, 2)

        feature_size = input_size // 8  # 3 层池化：/2 -> /4 -> /8
        self.fc1 = nn.Linear(128 * feature_size * feature_size, 512)
        self.fc2 = nn.Linear(512, num_classes)

        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class IDNetv2(nn.Module):
    """
    IDNetv2 - 深层卷积神经网络（VGG 风格）

    结构：
      模块1: Conv(3->64) -> Conv(64->64) -> MaxPool
      模块2: Conv(64->128) -> Conv(128->128) -> MaxPool
      模块3: Conv(128->256) -> Conv(256->256) -> Conv(256->256) -> MaxPool
      FC1: 256*28*28 -> 1024 -> ReLU -> Dropout(0.5)
      FC2: 1024 -> 512 -> ReLU -> Dropout(0.3)
      FC3: 512 -> num_classes
    """

    def __init__(self, num_classes=5, input_size=224):
        super(IDNetv2, self).__init__()
        self.num_classes = num_classes
        self.input_size = input_size

        # 模块 1
        self.conv1_1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.bn1_1 = nn.BatchNorm2d(64)
        self.conv1_2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn1_2 = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(2, 2)

        # 模块 2
        self.conv2_1 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2_1 = nn.BatchNorm2d(128)
        self.conv2_2 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn2_2 = nn.BatchNorm2d(128)
        self.pool2 = nn.MaxPool2d(2, 2)

        # 模块 3
        self.conv3_1 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3_1 = nn.BatchNorm2d(256)
        self.conv3_2 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn3_2 = nn.BatchNorm2d(256)
        self.conv3_3 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn3_3 = nn.BatchNorm2d(256)
        self.pool3 = nn.MaxPool2d(2, 2)

        feature_size = input_size // 8
        self.fc1 = nn.Linear(256 * feature_size * feature_size, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.fc3 = nn.Linear(512, num_classes)

        self.dropout1 = nn.Dropout(0.5)
        self.dropout2 = nn.Dropout(0.3)

    def forward(self, x):
        # 模块 1
        x = F.relu(self.bn1_1(self.conv1_1(x)))
        x = F.relu(self.bn1_2(self.conv1_2(x)))
        x = self.pool1(x)

        # 模块 2
        x = F.relu(self.bn2_1(self.conv2_1(x)))
        x = F.relu(self.bn2_2(self.conv2_2(x)))
        x = self.pool2(x)

        # 模块 3
        x = F.relu(self.bn3_1(self.conv3_1(x)))
        x = F.relu(self.bn3_2(self.conv3_2(x)))
        x = F.relu(self.bn3_3(self.conv3_3(x)))
        x = self.pool3(x)

        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)
        return x


class IDNetLite(nn.Module):
    """
    IDNetLite - 轻量级卷积神经网络

    结构：
      Conv1: 3->16, 5x5 -> BN -> ReLU -> MaxPool(2x2)
      Conv2: 16->32, 3x3 -> BN -> ReLU -> MaxPool(2x2)
      Conv3: 32->64, 3x3 -> BN -> ReLU -> MaxPool(2x2)
      FC1: 64*28*28 -> 256 -> ReLU -> Dropout(0.3)
      FC2: 256 -> num_classes
    """

    def __init__(self, num_classes=5, input_size=224):
        super(IDNetLite, self).__init__()
        self.num_classes = num_classes
        self.input_size = input_size

        self.conv1 = nn.Conv2d(3, 16, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)

        self.pool = nn.MaxPool2d(2, 2)

        feature_size = input_size // 8
        self.fc1 = nn.Linear(64 * feature_size * feature_size, 256)
        self.fc2 = nn.Linear(256, num_classes)

        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


def get_model(model_name='IDNet', num_classes=5, input_size=224):
    """根据名称获取模型实例。"""
    models = {
        'IDNet': IDNet,
        'IDNetv2': IDNetv2,
        'IDNetLite': IDNetLite,
    }
    if model_name not in models:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(models.keys())}")
    return models[model_name](num_classes=num_classes, input_size=input_size)


if __name__ == '__main__':
    from torchinfo import summary

    print("=" * 60)
    print("IDNet Model Structure")
    print("=" * 60)
    model1 = IDNet(num_classes=5, input_size=224)
    summary(model1, input_size=(1, 3, 224, 224))

    print("\n" + "=" * 60)
    print("IDNetv2 Model Structure")
    print("=" * 60)
    model2 = IDNetv2(num_classes=5, input_size=224)
    summary(model2, input_size=(1, 3, 224, 224))

    print("\n" + "=" * 60)
    print("IDNetLite Model Structure")
    print("=" * 60)
    model3 = IDNetLite(num_classes=5, input_size=224)
    summary(model3, input_size=(1, 3, 224, 224))
