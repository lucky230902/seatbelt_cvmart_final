# 开车未系安全带检测 - 极市平台最终方案

## 项目简介
基于 YOLOv8n，最终线上 F1=0.8105，排名 10/41。
核心优化：数据增强（Mosaic/MixUp）、batch=32（但实际调优用16，截图显示32，请根据显存调整）、推理置信度 0.3。

## 文件说明
- `prepare_data.py`：自动检测数据集根目录，转换 XML→YOLO 格式，生成 data.yaml。
- `train.py`：检查数据后，使用 YOLOv8n 训练 20 个 epoch。
- `ji.py`：极市平台推理接口，加载最佳模型，输出 JSON。

## 在极市平台运行
1. 将所有代码放入 `/project/train/src_repo/`。
2. 将预训练权重 `yolov8n.pt` 放入同一目录。
3. 执行 `python train.py` 进行训练。
4. 平台测试时会自动调用 `ji.py`。

## 本地复现（如需）
- 安装依赖：`pip install -r requirements.txt`
- 准备数据集（需自行挂载或修改 prepare_data.py 中的 `dataset_root` 路径）
- 运行 `python prepare_data.py` 生成数据集
- 运行 `python train.py` 训练

## 最终模型权重
由于大小限制，权重文件 `best.pt` 请从以下链接下载：
（此处填写你的网盘链接）

## 注意事项
- 截图中的 `batch=32` 可能导致显存溢出，若遇到 OOM 请改为 16。
- 最终报告中使用的最佳模型是 `batch=16` 训练的，但截图是 `batch=32`，请根据实际情况调整。

## 引用
本实现基于 [ultralytics/YOLOv8](https://github.com/ultralytics/ultralytics)。