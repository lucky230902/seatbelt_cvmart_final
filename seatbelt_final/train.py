#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
训练脚本：确保数据准备完成后，使用 YOLOv8n 训练 20 个 epoch。
注意：batch=32, workers=4，与中期报告调参一致（但截图显示 epochs=20）。
"""
import os
import sys
from ultralytics import YOLO

# ---------- 数据准备检查 ----------
def ensure_data():
    data_yaml = '/project/train/src_repo/data.yaml'
    if not os.path.exists(data_yaml):
        print("未找到 data.yaml，开始准备数据...")
        os.system('python /project/train/src_repo/prepare_data.py')
        return

    train_img_dir = '/project/train/src_repo/dataset/images/train'
    if os.path.exists(train_img_dir):
        num_images = len([f for f in os.listdir(train_img_dir) if f.endswith('.jpg')])
        if num_images < 100:
            print(f"当前训练集图片仅 {num_images} 张，可能为样例数据，重新准备完整数据集...")
            os.system('python /project/train/src_repo/prepare_data.py')
        else:
            print(f"数据集已就绪，训练集图片数量：{num_images}")
    else:
        print("数据集目录不存在，重新准备...")
        os.system('python /project/train/src_repo/prepare_data.py')

if __name__ == '__main__':
    # 1. 确保数据已准备
    ensure_data()

    # 2. 检查预训练权重是否存在
    model_path = '/project/train/src_repo/yolov8n.pt'
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"预训练模型不存在：{model_path}，请先上传 yolov8n.pt 到该目录。")

    # 3. 开始训练（参数与截图一致）
    model = YOLO(model_path)
    model.train(
        data='/project/train/src_repo/data.yaml',
        epochs=20,                 # 截图显示 20
        imgsz=640,
        batch=32,                  # 截图显示 32
        workers=4,
        cache=False,
        device=0,
        project='/project/train/models',   # 保存到 models 目录
        name='seatbelt_v2_s',             # 与 ji.py 中加载路径对应
        exist_ok=True
    )
    print("训练完成！最佳模型保存在 /project/train/models/seatbelt_v2_s/weights/best.pt")