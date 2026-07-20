#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
极市平台推理入口脚本 (ji.py)
- 加载训练好的模型 /project/train/models/seatbelt_v2_s/weights/best.pt
- 推理置信度阈值 conf=0.3
- 输出格式：algorithm_data + model_data
"""

import json
from ultralytics import YOLO

MODEL_PATH = "/project/train/models/seatbelt_v2_s/weights/best.pt"
CLASS_NAMES = ["wear_belt", "no_wear_belt", "unknown_wear_belt"]

_predictor = None

def init():
    """极市平台初始化函数（必须）"""
    global _predictor
    if _predictor is None:
        _predictor = YOLO(MODEL_PATH)
    return {}

def process_image(handle=None, input_image=None, args=None, **kwargs):
    """
    极市平台图像处理函数（必须）
    input_image: numpy array (H,W,3) BGR
    返回：json 字符串
    """
    global _predictor
    if _predictor is None:
        init()

    results = _predictor(input_image, conf=0.3, verbose=False)[0]
    detections = []

    if results.boxes is not None:
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append({
                "name": CLASS_NAMES[int(box.cls[0])],
                "x": int(x1),
                "y": int(y1),
                "width": int(x2 - x1),
                "height": int(y2 - y1),
                "confidence": float(box.conf[0])
            })

    is_alert = any(d["name"] == "no_wear_belt" for d in detections)

    result = {
        "algorithm_data": {
            "is_alert": is_alert,
            "target_count": len(detections),
            "target_info": []   # 可扩展
        },
        "model_data": {
            "objects": detections
        }
    }
    return json.dumps(result, indent=4)