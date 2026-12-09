# 基于 YOLOv9 的火焰与烟雾检测

[English](README.md)

本项目使用 YOLOv9 检测烟雾（Smoke）和火焰（Fire）两类目标。原始实验使用了整理和增强后的 41,142 张图像，其中训练集 34,147 张、验证集 6,259 张、测试集 736 张。数据集未随仓库发布。

## 模型配置

| 配置 | 说明 |
| --- | --- |
| [YOLOv9](yolov9-main/models/detect/yolov9.yaml) | 基线模型。`DualDDetect` 接收主分支和辅助分支各三个尺度的特征。 |
| [YOLOv9-CBAM](yolov9-main/models/detect/yolov9-CBAM.yaml) | 在辅助分支末端加入一个 CBAM 模块，应用通道注意力和空间注意力。 |
| [YOLOv9-MobileNetV4 Conv-M](yolov9-main/models/detect/yolov9-MobilenetV4.yaml) | 使用 `MobileNetV4ConvMedium` 主干，将多尺度特征接入 YOLOv9 检测网络。 |

## 实验结果

以下结果来自项目在原始数据集上的历史实验，本次修改没有重新测量这些指标。

| 模型 | 精确率 (%) | 召回率 (%) | mAP@0.50 (%) | mAP@0.50:0.95 (%) | GFLOPs |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv9 | 75.0 | 57.2 | 66.2 | 40.4 | 236.6 |
| YOLOv9-CBAM | 78.7 | 57.0 | 66.3 | 40.0 | 264.0 |
| YOLOv9-MobileNetV4 Conv-M | 74.5 | 52.7 | 60.6 | 35.6 | 247.6 |

## 使用自己的数据集

使用 YOLO 目标检测格式。每张图片对应一个同名的 `.txt` 标注文件，例如 `images/train/example.jpg` 对应 `labels/train/example.txt`。`train`、`val` 和 `test` 均采用相同的 `images/` 与 `labels/` 目录结构。

每个目标写一行，格式为 `class_id x_center y_center width height`。后四项按图像尺寸归一化。类别 `0` 为 Smoke（烟雾），类别 `1` 为 Fire（火焰）。

参照下例保存数据集 YAML，并将 `path` 替换为本机数据集根目录的绝对路径。

```yaml
path: /path/to/your/dataset
train: images/train
val: images/val
test: images/test
names:
  0: Smoke
  1: Fire
```

在 `yolov9-main/` 目录下运行 `python train_dual.py`，用 `--data` 指定自建数据集 YAML。脚本的默认路径以 `/root/` 开头，请按实际环境显式传入 `--cfg`、`--hyp` 和 `--weights`。

## 代码入口和致谢

训练入口为 [`train_dual.py`](yolov9-main/train_dual.py)。

本项目基于 [WongKinYiu/YOLOv9](https://github.com/WongKinYiu/yolov9)。详见[许可证](yolov9-main/LICENSE.md)。
