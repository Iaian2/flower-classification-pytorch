"""
模型可视化

绘制网络架构图，统计参数量/FLOPs，
并生成 IDNet、IDNetv2 和 IDNetLite 的对比图表。
"""

import os
import torch
import torch.nn as nn
from torchinfo import summary
from thop import profile
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.font_manager as fm
import numpy as np

# 配置中文字体支持（优雅降级）
_chinese_fonts = [f.name for f in fm.fontManager.ttflist
                  if any(k in f.name for k in ['YaHei', 'SimHei', 'Song', 'Hei'])]
if _chinese_fonts:
    plt.rcParams['font.sans-serif'] = [_chinese_fonts[0], 'DejaVu Sans']
else:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

from idnet import IDNet, IDNetv2, IDNetLite, get_model

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)
INPUT_SIZE = 224
NUM_CLASSES = 5


def draw_network_diagram(model, model_name='IDNet'):
    """
    绘制网络架构的模块图，
    展示层类型、输入/输出形状。
    """
    fig, ax = plt.subplots(1, 1, figsize=(14, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis('off')
    ax.set_title(f'{model_name} 架构图', fontsize=14, fontweight='bold')

    y_center = 4
    layer_width = 1.8
    layer_height = 0.6
    gap = 0.4

    # 收集各层信息
    layers_info = []
    input_tensor = (1, 3, INPUT_SIZE, INPUT_SIZE)

    try:
        summary_info = summary(model, input_size=input_tensor, verbose=0)
    except Exception:
        summary_info = None

    if summary_info is not None:
        img_size = INPUT_SIZE
        channels = 3

        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d):
                out_c = module.out_channels
                layers_info.append({
                    'name': f'Conv2d\n{module.in_channels}->{out_c}\n{module.kernel_size[0]}x{module.kernel_size[1]}',
                    'type': 'conv',
                    'in_shape': f'{channels}x{img_size}x{img_size}',
                    'out_shape': f'{out_c}x{img_size}x{img_size}',
                })
                channels = out_c
            elif isinstance(module, nn.BatchNorm2d):
                layers_info.append({
                    'name': f'BatchNorm2d\n{module.num_features}',
                    'type': 'bn',
                    'in_shape': f'{channels}x{img_size}x{img_size}',
                    'out_shape': f'{channels}x{img_size}x{img_size}',
                })
            elif isinstance(module, nn.MaxPool2d):
                img_size = img_size // 2
                layers_info.append({
                    'name': f'MaxPool2d\n{module.kernel_size}x{module.kernel_size}',
                    'type': 'pool',
                    'in_shape': f'{channels}x{img_size*2}x{img_size*2}',
                    'out_shape': f'{channels}x{img_size}x{img_size}',
                })
            elif isinstance(module, nn.ReLU):
                layers_info.append({
                    'name': 'ReLU',
                    'type': 'activation',
                    'in_shape': f'{channels}x{img_size}x{img_size}',
                    'out_shape': f'{channels}x{img_size}x{img_size}',
                })
            elif isinstance(module, nn.Dropout):
                layers_info.append({
                    'name': f'Dropout\np={module.p}',
                    'type': 'dropout',
                    'in_shape': '-',
                    'out_shape': '-',
                })
            elif isinstance(module, nn.Linear):
                layers_info.append({
                    'name': f'Linear\n{module.in_features}->{module.out_features}',
                    'type': 'fc',
                    'in_shape': str(module.in_features),
                    'out_shape': str(module.out_features),
                })

        if len(layers_info) > 30:
            layers_info = layers_info[:30]

    # 颜色方案
    colors = {
        'conv': '#FFD700',
        'bn': '#87CEEB',
        'pool': '#98FB98',
        'activation': '#DDA0DD',
        'dropout': '#F0E68C',
        'fc': '#FFB6C1',
    }

    n_layers = len(layers_info)
    if n_layers == 0:
        ax.text(7, y_center, f'{model_name}\n（详情请查看控制台输出）',
                ha='center', va='center', fontsize=14)
        plt.tight_layout()
        save_path = os.path.join(RESULTS_DIR, f'{model_name}_diagram.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        return

    start_x = 1.0
    total_width = n_layers * (layer_width + gap)
    if total_width > 12:
        layer_width = 12 / n_layers - gap
        layer_width = max(0.6, layer_width)

    for i, layer in enumerate(layers_info):
        x = start_x + i * (layer_width + gap)
        color = colors.get(layer['type'], '#E0E0E0')

        rect = patches.FancyBboxPatch(
            (x, y_center - layer_height / 2),
            layer_width, layer_height,
            boxstyle="round,pad=0.1",
            facecolor=color, edgecolor='black', linewidth=0.8
        )
        ax.add_patch(rect)

        # 层名称
        lines = layer['name'].split('\n')
        font_size = 7 if len(lines) > 1 else 8
        for j, line in enumerate(lines):
            ax.text(x + layer_width / 2, y_center + 0.08 - j * 0.15,
                    line, ha='center', va='center', fontsize=font_size)

        # 输入/输出形状标注
        if i > 0:
            ax.annotate('', xy=(x, y_center + layer_height / 2 + 0.3),
                        xytext=(x - gap, y_center + layer_height / 2 + 0.3),
                        arrowprops=dict(arrowstyle='->', color='gray'))
            ax.text(x - gap / 2, y_center + layer_height / 2 + 0.5,
                    layer.get('in_shape', ''), ha='center', va='bottom',
                    fontsize=5, color='gray')

    # 输入和输出标签
    ax.text(start_x - 0.6, y_center, f'输入\n3x{INPUT_SIZE}x{INPUT_SIZE}',
            ha='center', va='center', fontsize=8,
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    last_x = start_x + (n_layers - 1) * (layer_width + gap)
    ax.text(last_x + layer_width + 0.3, y_center, f'输出\n{NUM_CLASSES} 个类别',
            ha='center', va='center', fontsize=8,
            bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.8))

    # Legend
    legend_patches = [patches.Patch(color=c, label=n.upper())
                      for n, c in colors.items()]
    ax.legend(handles=legend_patches, loc='upper right', fontsize=7)

    plt.tight_layout()
    save_path = os.path.join(RESULTS_DIR, f'{model_name}_diagram.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"网络架构图已保存：{save_path}")
    plt.close()


def compare_models():
    """对比所有模型的参数量和 FLOPs"""
    print("\n" + "=" * 60)
    print("模型对比")
    print("=" * 60)

    models = {
        'IDNet': IDNet(num_classes=NUM_CLASSES, input_size=INPUT_SIZE),
        'IDNetv2': IDNetv2(num_classes=NUM_CLASSES, input_size=INPUT_SIZE),
        'IDNetLite': IDNetLite(num_classes=NUM_CLASSES, input_size=INPUT_SIZE),
    }

    dummy_input = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE)
    results = []

    for name, model in models.items():
        flops, params_thop = profile(model, inputs=(dummy_input,), verbose=False)
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters()
                               if p.requires_grad)

        results.append({
            'name': name,
            'params_M': total_params / 1e6,
            'trainable_M': trainable_params / 1e6,
            'flops_G': flops / 1e9,
        })

    # 打印表格
    print(f"\n{'模型':<14} {'参数量(M)':<12} {'可训练(M)':<12} {'FLOPs(G)':<12}")
    print("-" * 50)
    for r in results:
        print(f"{r['name']:<14} {r['params_M']:<12.4f} {r['trainable_M']:<12.4f} "
              f"{r['flops_G']:<12.4f}")

    # 柱状图对比
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    names = [r['name'] for r in results]
    params_vals = [r['params_M'] for r in results]
    flops_vals = [r['flops_G'] for r in results]
    colors = ['#FFD700', '#87CEEB', '#98FB98']

    axes[0].bar(names, params_vals, color=colors, edgecolor='black')
    axes[0].set_ylabel('参数量 (M)')
    axes[0].set_title('模型参数量对比')
    for i, v in enumerate(params_vals):
        axes[0].text(i, v + 0.02, f'{v:.2f}M', ha='center', fontsize=10)

    axes[1].bar(names, flops_vals, color=colors, edgecolor='black')
    axes[1].set_ylabel('FLOPs (G)')
    axes[1].set_title('模型 FLOPs 对比')
    for i, v in enumerate(flops_vals):
        axes[1].text(i, v + 0.01, f'{v:.2f}G', ha='center', fontsize=10)

    plt.tight_layout()
    save_path = os.path.join(RESULTS_DIR, 'model_comparison.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n对比图已保存：{save_path}")
    plt.close()

    return results


def main():
    print("=" * 60)
    print("模型可视化")
    print("=" * 60)

    models = [
        ('IDNet', IDNet(num_classes=NUM_CLASSES, input_size=INPUT_SIZE)),
        ('IDNetv2', IDNetv2(num_classes=NUM_CLASSES, input_size=INPUT_SIZE)),
        ('IDNetLite', IDNetLite(num_classes=NUM_CLASSES, input_size=INPUT_SIZE)),
    ]

    for name, model in models:
        print(f"\n{'='*40}")
        print(f"模型：{name}")
        print(f"{'='*40}")

        # torchinfo 摘要
        summary(model, input_size=(1, 3, INPUT_SIZE, INPUT_SIZE))

        # 参数与 FLOPs 统计
        dummy_input = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE)
        flops, params_thop = profile(model, inputs=(dummy_input,), verbose=False)
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters()
                               if p.requires_grad)

        print(f"\n  参数量：{total_params:,} ({total_params/1e6:.2f} M)")
        print(f"  可训练参数：{trainable_params:,} ({trainable_params/1e6:.2f} M)")
        print(f"  FLOPs：{flops:,} ({flops/1e9:.2f} G)")

        print(f"\n  各层参数量：")
        for layer_name, param in model.named_parameters():
            print(f"    {layer_name}: {param.numel():,}")

        # 绘制架构图
        draw_network_diagram(model, name)

    # 模型对比
    compare_models()

    print("\n可视化完成！结果已保存到 results/")


if __name__ == '__main__':
    main()
