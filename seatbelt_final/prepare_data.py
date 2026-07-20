#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据预处理脚本：自动检测数据集根目录，将 XML 标注转换为 YOLO 格式，
并按 9:1 划分训练/验证集，生成 data.yaml。
"""

import os
import random
import shutil
import xml.etree.ElementTree as ET

# ---------- 配置 ----------
CLASS_NAMES = ['wear_belt', 'no_wear_belt', 'unknown_wear_belt']
OUTPUT_DIR = '/project/train/src_repo/dataset'
DATA_YAML_PATH = '/project/train/src_repo/data.yaml'
TRAIN_RATIO = 0.9
RANDOM_SEED = 42

# ---------- 自动检测数据集根目录 ----------
def find_dataset_root():
    """根据极市平台常见挂载路径自动查找数据集"""
    candidates = ['/home/data/1991', '/home/data/train', '/home/data/dataset']
    for cand in candidates:
        if os.path.exists(cand):
            # 检查是否存在 .jpg 或 .xml 文件
            files = os.listdir(cand)
            if any(f.endswith('.jpg') for f in files) or any(f.endswith('.xml') for f in files):
                print(f"检测到数据集根目录：{cand}")
                return cand
    raise FileNotFoundError("未找到数据集根目录，请确认数据集路径。")

# ---------- XML 转 YOLO ----------
def convert_xml_to_yolo(xml_path, img_width, img_height, class_names):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    yolo_lines = []
    for obj in root.findall('object'):
        cls_name = obj.find('name').text
        if cls_name not in class_names:
            continue
        cls_id = class_names.index(cls_name)
        bndbox = obj.find('bndbox')
        xmin = float(bndbox.find('xmin').text)
        ymin = float(bndbox.find('ymin').text)
        xmax = float(bndbox.find('xmax').text)
        ymax = float(bndbox.find('ymax').text)
        x_center = (xmin + xmax) / 2.0 / img_width
        y_center = (ymin + ymax) / 2.0 / img_height
        width = (xmax - xmin) / img_width
        height = (ymax - ymin) / img_height
        # 边界裁剪，防止超出
        x_center = max(0.0, min(1.0, x_center))
        y_center = max(0.0, min(1.0, y_center))
        width = max(0.0, min(1.0, width))
        height = max(0.0, min(1.0, height))
        yolo_lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
    return yolo_lines

# ---------- 处理配对 ----------
def process_pairs(pairs, subset, output_dir, class_names):
    for img_name, xml_name in pairs:
        img_path = os.path.join(dataset_root, img_name)
        xml_path = os.path.join(dataset_root, xml_name)
        # 从 XML 中读取图片尺寸
        tree = ET.parse(xml_path)
        size = tree.find('size')
        img_width = int(size.find('width').text)
        img_height = int(size.find('height').text)
        # 转换标注
        yolo_lines = convert_xml_to_yolo(xml_path, img_width, img_height, class_names)
        # 复制图片
        target_img_dir = f"{output_dir}/images/{subset}"
        os.makedirs(target_img_dir, exist_ok=True)
        shutil.copy(img_path, f"{target_img_dir}/{img_name}")
        # 写入标签
        target_txt_dir = f"{output_dir}/labels/{subset}"
        os.makedirs(target_txt_dir, exist_ok=True)
        txt_name = img_name.replace('.jpg', '.txt')
        with open(f"{target_txt_dir}/{txt_name}", 'w') as f:
            f.write('\n'.join(yolo_lines))

# ---------- 主函数 ----------
def main():
    global dataset_root
    dataset_root = find_dataset_root()
    random.seed(RANDOM_SEED)

    # 创建输出目录
    for sub in ['images/train', 'images/val', 'labels/train', 'labels/val']:
        os.makedirs(f"{OUTPUT_DIR}/{sub}", exist_ok=True)

    # 收集所有图片和 XML
    all_files = os.listdir(dataset_root)
    image_files = [f for f in all_files if f.endswith('.jpg')]
    xml_files = [f for f in all_files if f.endswith('.xml')]
    print(f"找到 {len(image_files)} 张图片，{len(xml_files)} 个标注文件")

    if len(image_files) == 0:
        raise Exception("未找到任何 .jpg 文件，请检查数据集是否挂载正确。")

    # 配对
    valid_pairs = []
    for img in image_files:
        base = img[:-4]  # 去掉 .jpg
        xml_candidate = base + '.xml'
        if xml_candidate in xml_files:
            valid_pairs.append((img, xml_candidate))
    print(f"有效配对数量：{len(valid_pairs)}")

    # 随机划分
    random.shuffle(valid_pairs)
    split_idx = int(len(valid_pairs) * TRAIN_RATIO)
    train_pairs = valid_pairs[:split_idx]
    val_pairs = valid_pairs[split_idx:]

    # 处理训练集和验证集
    process_pairs(train_pairs, 'train', OUTPUT_DIR, CLASS_NAMES)
    process_pairs(val_pairs, 'val', OUTPUT_DIR, CLASS_NAMES)

    print(f"转换完成！训练集: {len(train_pairs)}，验证集: {len(val_pairs)}")

    # 生成 data.yaml
    yaml_content = f"""
path: {OUTPUT_DIR}
train: images/train
val: images/val
nc: {len(CLASS_NAMES)}
names: {CLASS_NAMES}
"""
    with open(DATA_YAML_PATH, 'w') as f:
        f.write(yaml_content.strip())
    print(f"data.yaml 已生成：{DATA_YAML_PATH}")

if __name__ == '__main__':
    main()