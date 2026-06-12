"""
数据集准备：花卉分类

从 archive.zip 中解压花卉数据集，并按 7:1.5:1.5 的比例
划分为训练集/验证集/测试集。
"""

import os
import sys
import shutil
import zipfile
import splitfolders

# ============================================================
# 配置
# ============================================================
ARCHIVE_PATH = "archive.zip"
DATA_DIR = "data"
OUTPUT_DIR = "data_split"
RATIO = (0.7, 0.15, 0.15)
SEED = 42


def extract_archive():
    """从 archive.zip 解压花卉数据集到 data/flowers/"""
    flower_dir = os.path.join(DATA_DIR, "flowers")

    # Skip if already extracted with class subdirectories
    if os.path.exists(flower_dir):
        subdirs = [d for d in os.listdir(flower_dir)
                   if os.path.isdir(os.path.join(flower_dir, d))]
        if subdirs:
            print(f"[跳过] 数据集已解压：{flower_dir}（{len(subdirs)} 个类别）")
            return flower_dir

    if not os.path.exists(ARCHIVE_PATH):
        print(f"[错误] 找不到 {ARCHIVE_PATH}")
        print("请将数据集压缩包 (archive.zip) 放到项目目录下。")
        print("压缩包应包含 flower_images/<类别名称>/<图片>.jpg")
        sys.exit(1)

    print(f"正在解压 {ARCHIVE_PATH} ...")
    os.makedirs(DATA_DIR, exist_ok=True)

    with zipfile.ZipFile(ARCHIVE_PATH, 'r') as zf:
        temp_dir = os.path.join(DATA_DIR, "_temp_extract")
        zf.extractall(temp_dir)

    # 如果没有，则直接寻找内部的数据目录
    inner_dirs = [d for d in os.listdir(temp_dir)
                  if os.path.isdir(os.path.join(temp_dir, d))]
    if not inner_dirs:
        print("[错误] archive.zip 内容格式无效")
        sys.exit(1)

    # 如果只有一个顶层目录，尝试展平它
    if len(inner_dirs) == 1:
        src_dir = os.path.join(temp_dir, inner_dirs[0])
        sub_items = os.listdir(src_dir)
        has_class_dirs = all(
            os.path.isdir(os.path.join(src_dir, item)) for item in sub_items
        )
        if has_class_dirs:
            os.makedirs(flower_dir, exist_ok=True)
            for class_name in sub_items:
                src = os.path.join(src_dir, class_name)
                dst = os.path.join(flower_dir, class_name)
                if not os.path.exists(dst):
                    shutil.move(src, dst)
        else:
            shutil.move(src_dir, flower_dir)
    else:
        for d in inner_dirs:
            src = os.path.join(temp_dir, d)
            dst = os.path.join(flower_dir, d)
            if not os.path.exists(dst):
                shutil.move(src, dst)

    # 清理临时目录
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)

    # 打印统计信息
    classes = [d for d in os.listdir(flower_dir)
               if os.path.isdir(os.path.join(flower_dir, d))]
    total = sum(
        len(os.listdir(os.path.join(flower_dir, c))) for c in classes
    )
    print(f"[完成] 数据集已解压：{flower_dir}")
    print(f"  类别数：{len(classes)}，图像总数：{total}")
    for c in classes:
        count = len(os.listdir(os.path.join(flower_dir, c)))
        print(f"    {c}：{count} 张")

    return flower_dir


def split_dataset(input_dir, output_name="flowers"):
    """使用 split-folders 将数据集划分为 train/val/test"""
    output_subdir = os.path.join(OUTPUT_DIR, output_name)

    if os.path.exists(output_subdir):
        print(f"[跳过] 数据集已划分：{output_subdir}")
        return output_subdir

    print(f"\n正在划分数据集：{input_dir} -> {output_subdir}")
    print(f"  比例（训练:验证:测试）= {RATIO}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    splitfolders.ratio(
        input_dir,
        output=output_subdir,
        seed=SEED,
        ratio=RATIO,
        group_prefix=None,
        move=False,
    )

    # 验证结果
    for subset in ['train', 'val', 'test']:
        subset_path = os.path.join(output_subdir, subset)
        if os.path.exists(subset_path):
            classes = [c for c in os.listdir(subset_path)
                       if os.path.isdir(os.path.join(subset_path, c))]
            total = sum(
                len(os.listdir(os.path.join(subset_path, c))) for c in classes
            )
            print(f"  {subset}: {total} 张图像，{len(classes)} 个类别")

    print(f"[完成] 数据集划分完毕")
    return output_subdir


def main():
    print("=" * 60)
    print("花卉分类 - 数据集准备")
    print("数据来源：archive.zip（5 种花卉类型）")
    print("=" * 60)

    # 解压
    flower_dir = extract_archive()

    # 划分
    split_dataset(flower_dir)

    print("\n" + "=" * 60)
    print("数据集准备完成！")
    print(f"  原始数据：{os.path.abspath(flower_dir)}")
    print(f"  划分后数据：{os.path.abspath(OUTPUT_DIR)}/flowers")
    print("=" * 60)
    print("\n下一步：python train_cnn.py")


if __name__ == '__main__':
    main()
