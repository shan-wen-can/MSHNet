# MSHNet 红外小目标检测

本项目是对 CVPR 2024 论文 [Infrared Small Target Detection with Scale and Location Sensitivity](https://arxiv.org/abs/2403.19366) 官方代码的修改版本。原始仓库为 [ying-fu/MSHNet](https://github.com/ying-fu/MSHNet)。

项目面向红外小目标检测任务，使用 MSHNet 网络和 SLSIoU 损失，在 IRSTD-1K、NUDT-SIRST 等数据集上进行训练、评估和结果可视化。

## 项目修改

本项目是对官方代码的修改版本，具体修改内容请参考 [`docs/revise.md`](docs/revise.md)。

## 目录结构

```text
.
├── dataset/                 # 数据集
│   ├── IRSTD-1K/
│   ├── NUDT-SIRST/
│   ├── IRSTD_real_mini/
│   └── NUAA-SIRST/
├── model/
│   ├── MSHNet.py            # 网络结构
│   └── loss.py              # SLSIoU 等损失函数
├── utils/
│   ├── data.py              # 数据读取和增强
│   └── metric.py            # mIoU、PD、FA
├── weight/                  # 训练输出的权重和 metric.log
├── resault/                 # test.py 输出的可视化结果
├── main.py                  # 训练和评估入口
└── test.py                  # 批量预测可视化
```

## 环境要求

- Python `3.8.20`
- PyTorch `2.2.2+cu121`
- GPU `NVIDIA GeForce RTX 4070 Ti`

## 数据集结构

```text
<dataset-dir>/
├── images/
├── masks/
├── train.txt
├── val.txt
└── test.txt
```

## 训练

在项目根目录执行：

```bash
python main.py --mode train --dataset-dir dataset/NUDT-SIRST
```

常用参数：

```bash
python main.py \
  --mode train \
  --dataset-dir dataset/IRSTD-1K \
  --batch-size 16 \
  --eval-batch-size 16 \
  --epochs 400 \
  --lr 0.05 \
  --warm-epoch 5 \
  --base-size 256 \
  --crop-size 256 \
  --seed 42 \
  --pd-fa-threshold 0.5
```

训练输出保存在：

```text
weight/<dataset-name>-<year-month-day-hour>/
├── best_weight.pkl
└── metric.log
```

`best_weight.pkl` 是验证集 mIoU 达到历史最优时保存的模型，`metric.log` 记录对应 epoch、IoU、PD 和 FA。由于最佳模型依据 mIoU 选择，mIoU 统计方式改变后，最佳 epoch 以及该 epoch 的 PD/FA 可能随之改变。

默认训练 400 个 epoch 时，第 0–199 个 epoch 每 2 个 epoch 验证一次，第 200–399 个 epoch 每个 epoch 验证一次；最后一个 epoch 始终执行验证。

## 测试

使用 `main.py` 评估指定权重：

```bash
python main.py \
  --mode test \
  --dataset-dir dataset/NUDT-SIRST \
  --weight-path weight/NUDT-SIRST-2026-09-25-21/best_weight.pkl \
  --base-size 256 \
  --eval-batch-size 16 \
  --pd-fa-threshold 0.5
```

评估完成后会输出：

```text
mIoU: ...
Pd: ...
Fa: ...
```

其中 FA 在终端输出中按 `10^-6` 量级显示，即代码中的 `FA * 1000000`。

## 生成可视化结果

编辑 `test.py` 文件顶部的 `DATA`、`WEIGHT` 和 `BASE`，使其分别指向数据集目录、模型权重和训练时使用的输入尺寸，然后执行：

```bash
python test.py
```

结果保存在：

```text
resault/<dataset-name>-MSHNet/
```

每张输出图从左到右依次为原图、真实标签和预测结果。

## 论文引用

如果本项目对你的研究有帮助，请引用原论文：

```bibtex
@inproceedings{liu2024infrared,
  title={Infrared Small Target Detection with Scale and Location Sensitivity},
  author={Liu, Qiankun and Liu, Rui and Zheng, Bolun and Wang, Hongkui and Fu, Ying},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2024}
}
```

本项目是在官方仓库基础上的修改版本，原始代码和论文资料请参考：[https://github.com/ying-fu/MSHNet](https://github.com/ying-fu/MSHNet)。
