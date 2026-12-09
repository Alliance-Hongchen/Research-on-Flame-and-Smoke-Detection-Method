# YOLOv9 Flame and Smoke Detection

[简体中文](README.zh-CN.md)

This project uses YOLOv9 to detect two classes, Smoke and Fire. The original experiments used 41,142 curated and augmented images split into 34,147 for training, 6,259 for validation, and 736 for testing. The dataset is not included in this repository.

## Model configurations

| Configuration | Description |
| --- | --- |
| [YOLOv9](yolov9-main/models/detect/yolov9.yaml) | Baseline. `DualDDetect` receives features at three scales from each of the main and auxiliary branches. |
| [YOLOv9-CBAM](yolov9-main/models/detect/yolov9-CBAM.yaml) | Adds one CBAM block for channel and spatial attention at the end of the auxiliary branch. |
| [YOLOv9-MobileNetV4 Conv-M](yolov9-main/models/detect/yolov9-MobilenetV4.yaml) | Uses a `MobileNetV4ConvMedium` backbone to feed multiscale features into the YOLOv9 detection network. |

## Experimental results

These results come from the project's historical experiments on the original dataset. The metrics were not remeasured for this update.

| Model | Precision (%) | Recall (%) | mAP@0.50 (%) | mAP@0.50:0.95 (%) | GFLOPs |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv9 | 75.0 | 57.2 | 66.2 | 40.4 | 236.6 |
| YOLOv9-CBAM | 78.7 | 57.0 | 66.3 | 40.0 | 264.0 |
| YOLOv9-MobileNetV4 Conv-M | 74.5 | 52.7 | 60.6 | 35.6 | 247.6 |

## Use your own dataset

Use the YOLO object detection format. Each image has a same-named `.txt` label file. For example, `images/train/example.jpg` pairs with `labels/train/example.txt`. Use the same `images/` and `labels/` layout for the `train`, `val`, and `test` splits.

Write one line per object in the form `class_id x_center y_center width height`. The last four values are normalized to the image dimensions. Use `0` for Smoke and `1` for Fire.

Save a dataset YAML like the example below and replace `path` with the absolute path to your local dataset root.

```yaml
path: /path/to/your/dataset
train: images/train
val: images/val
test: images/test
names:
  0: Smoke
  1: Fire
```

From `yolov9-main/`, run `python train_dual.py` with `--data` pointing to your dataset YAML. The default paths start with `/root/`, so pass `--cfg`, `--hyp`, and `--weights` explicitly with paths for your environment.

## Code entry point and acknowledgments

The training entry point is [`train_dual.py`](yolov9-main/train_dual.py).

This project builds on [WongKinYiu/YOLOv9](https://github.com/WongKinYiu/yolov9). See the [license](yolov9-main/LICENSE.md).
