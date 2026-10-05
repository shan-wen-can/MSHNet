# MSHNet 红外小目标检测

本项目是对 CVPR 2024 论文 [Infrared Small Target Detection with Scale and Location Sensitivity](https://arxiv.org/abs/2403.19366) 官方代码的修改版本。原始仓库为 [ying-fu/MSHNet](https://github.com/ying-fu/MSHNet)。

项目面向红外小目标检测任务，使用 MSHNet 网络和 SLSIoU 损失，在 IRSTD-1K、NUDT-SIRST 等数据集上进行训练、评估和结果可视化。

## 项目修改

相对于官方实现，本项目主要包含以下修改：

- 修正 PD、FA 的计算方式，使用单一概率阈值进行预测二值化。
- 将 PD/FA 的阈值通过 `--pd-fa-threshold` 参数配置，默认值为 `0.5`。
- 增加随机数种子参数 `--seed`，固定 Python、NumPy、PyTorch 和 CUDA 的随机源，便于复现实验。
- 将 mIoU 重新实现为二分类任务下的逐图片 IoU 平均值，删除未使用的 `nclass` 和冗余统计函数。
- 训练过程中自动保存当前验证集 mIoU 最优的模型和指标日志。
- 提供批量预测可视化脚本，将原图、标签和预测结果拼接保存。

## 目录结构

```text
.
├── dataset/                 # 数据集
│   ├── IRSTD-1K/
│   └── NUDT-SIRST/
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

建议使用 Python 3.8 或更高版本，并安装与本机 CUDA 匹配的 PyTorch 和 torchvision。其余依赖包括：

```bash
pip install numpy Pillow scikit-image tqdm
```

训练代码中的设备当前固定为 CUDA，因此训练前需要可用的 NVIDIA GPU 和 CUDA 环境。`test.py` 可以在 CUDA 或 CPU 上运行。

## 数据集格式

每个数据集目录需要包含以下结构：

```text
<dataset-dir>/
├── images/
│   ├── 0001.png
│   └── ...
├── masks/
│   ├── 0001.png
│   └── ...
├── trainval.txt
└── test.txt
```

`trainval.txt` 和 `test.txt` 每行填写一个不带扩展名的文件名，例如：

```text
0001
0002
0003
```

图像和标签必须使用相同的文件名。标签应为 0/255 二值 PNG 图像；数据加载器中的 `ToTensor()` 会将其转换为 0/1 浮点标签。`--base-size` 和 `--crop-size` 应设置为 16 的倍数，默认值均为 256。

当前仓库已包含：

| 数据集 | 图像数量 | 训练/测试划分 |
| --- | ---: | ---: |
| IRSTD-1K | 1001 | 800 / 201 |
| NUDT-SIRST | 1327 | 663 / 664 |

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

## 使用权重评估

使用 `main.py` 评估指定权重：

```bash
python main.py \
  --mode test \
  --dataset-dir dataset/NUDT-SIRST \
  --weight-path weight/NUDT-SIRST-2026-09-25-21/best_weight.pkl \
  --base-size 256 \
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

## 指标说明

- **mIoU**：当前实现对每张验证图片单独计算前景交集与并集，再对所有图片的 IoU 求平均。预测和标签都为空时，该图片 IoU 记为 1.0。
- **PD**：通过预测目标与真实目标的质心距离进行匹配，距离小于 3 个像素时认为检测成功。
- **FA**：统计未匹配预测区域的像素面积，并按图像总面积归一化。
- 模型输出是 logit，mIoU 使用 `logit > 0`，PD/FA 先执行 sigmoid，再按 `--pd-fa-threshold` 二值化；默认阈值 0.5 时两者一致。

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
