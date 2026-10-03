# 基于尺度与位置敏感性的红外小目标检测

## 通知！📰
首先，感谢所有相关工作者的关注。近期很多人发现代码中存在一些明显的错误，因此我们重新检查、修改并调试了代码。令人惊喜的是，我们在 IRSTD-1k 数据集上意外获得了相当不错的结果。现将结果公布如下，供大家参考。
| Dataset         | mIoU (x10(-2)) | Pd (x10(-2))|  Fa (x10(-6)) | Weights|
| ------------- |:-------------:|:-----:|:-----:|:-----:|
| IRSTD-1k | 67.87 | 92.86 | 8.88 | [new_weights](https://drive.google.com/file/d/1CSDwQG8xg7hv0_oGKa4NCEWUiMRU7eIs/view?usp=sharing) |

## 简介
本仓库是我们 CVPR 2024 论文 [Infrared Small Target Detection with Scale and Location Sensitivity](https://arxiv.org/abs/2403.19366) 的官方实现。

在本文中，我们首先提出了一种新颖的尺度与位置敏感（Scale and Location Sensitive, SLS）损失，以解决现有损失的局限性：1）在尺度敏感性方面，我们根据目标尺度为 IoU 损失计算一个权重，帮助检测器区分不同尺度的目标；2）在位置敏感性方面，我们引入了一个基于目标中心点的惩罚项，帮助检测器更精确地定位目标。随后，我们在朴素的 U-Net 上设计了一个简单的多尺度检测头（MSHNet）。通过将 SLS 损失应用于每个尺度的预测，我们的 MSHNet 大幅超越了现有的最先进方法。此外，在使用我们的 SLS 损失进行训练时，现有检测器的检测性能也能得到进一步提升，这证明了我们 SLS 损失的有效性与泛化能力。本文的贡献如下：

1. 我们提出了一种新颖的尺度与位置敏感损失，用于红外小目标检测，帮助检测器区分不同尺度和位置的目标。

2. 我们提出了一种简单但有效的检测器，在无需任何额外技巧（bells and whistles）的情况下即取得了 SOTA 性能。

3. 我们将该损失应用于现有检测器，并表明其检测性能可以进一步得到提升。

## 引用
**如果本代码对你的研究有所帮助，请引用以下论文。**

    @inproceedings{liu2024infrared,
      title={Infrared Small Target Detection with Scale and Location Sensitivity},
      author={Liu, Qiankun and Liu, Rui and Zheng, Bolun and Wang, Hongkui and Fu, Ying},
      booktitle={Proceedings of the IEEE/CVF Computer Vision and Pattern Recognition},
      year={2024}
    }

---

## 附一：训练所需的数据集格式规范

### 1. 目录结构（文件夹名与文件名都是硬编码的，不能改）

```
<dataset-dir>/              ← --dataset-dir 指向这里，例如 dataset/IRSTD-1K
├── images/                 ← 必须叫 images（utils/data.py:25）
│   ├── 0001.png
│   └── ...
├── masks/                  ← 必须叫 masks（utils/data.py:26）
│   ├── 0001.png            ← 文件名与 images 严格同名（含扩展名）
│   └── ...
├── trainval.txt            ← 训练集划分（utils/data.py:20）
└── test.txt                ← 测试集划分（utils/data.py:22）
```

`img_idx/`、`masks_centroid/`、`masks_coarse/` 等目录**代码不会读取**，保留或删除都不影响运行。

### 2. 划分文件格式

每行一个**文件名，不带扩展名**（代码自己拼 `.png`，见 `utils/data.py:43-44`）：

```
0001
0002
0003
```

| 要求 | 说明 |
|---|---|
| 不带扩展名 | 写 `0001.png` 会拼成 `0001.png.png`，报 `FileNotFoundError` |
| **不能有空行** | 空行 `strip()` 后是 `''`，拼出 `images/.png` |
| 换行符 | CRLF / LF 都可以，`line.strip()` 会去掉 `\r` |
| 行数 | 即该划分的样本数 |

### 3. 图像与标注要求

| 项 | 要求 |
|---|---|
| 格式 | `.png`；图像会被 `convert('RGB')`（`utils/data.py:46`），所以灰度红外图可直接用 |
| 分辨率 | 任意（训练会随机缩放+裁剪，验证会 resize） |
| **mask 取值** | **必须是 0 与 255 的二值图** —— 这是最容易踩的坑，见下 |
| 文件名 | `images/X.png` ↔ `masks/X.png` 严格同名 |

⚠️ **mask 为什么必须是 0/255**：`utils/data.py:57` 用 `transforms.ToTensor()(mask)`，而 torchvision 对 uint8 图像会**自动除以 255**：

- mask 是 **0/255** → 变成 `0.0 / 1.0` ✅
- mask 是 **0/1** → 变成 `0.0 / 0.0039` ❌ 损失与指标全部失效

另外，公开数据集里的标注有时因缩放残留含中间灰度值（例如 IRSTD-1K 官方数据有 85/1001 张如此）。这类像素会让 `mIoU` 的 `predict == target` 逐像素比较失败（`utils/metric.py:187`），并使 `PD_FA` 里的 `astype('int64')` 把它截断成背景（`utils/metric.py:71`）。**使用前应先做 `>0 → 255` 二值化**（改前务必备份）。

### 4. 尺寸约束

| 参数 | 约束 |
|---|---|
| `--crop-size`、`--base-size` | **必须是 16 的倍数**。网络有 4 次 `MaxPool2d(2,2)`（`model/MSHNet.py:108-113`），解码器再上采样回来做 `torch.cat`，尺寸必须能连续整除 4 次。默认 256 ✓ |
| `--base-size` 的三重作用 | ① 训练时随机缩放的基准（`[0.5×, 2×]`）；② 验证/测试集的 resize 目标；③ `PD_FA` 构造时的 `size`（`main.py:51`）。**三者必须一致**，改了要一起改 |

训练时的流程（`_sync_transform`，`utils/data.py:63-98`）：随机水平翻转 → 随机缩放到 `[0.5×, 2×] base_size` → 短边不足 `crop_size` 时补零黑边 → 随机裁剪 `crop_size` → 50% 概率高斯模糊。

验证/测试时（`_testval_sync_transform`，`utils/data.py:101-106`）：直接 resize 到 `base_size`，不做裁剪。

> 注意：`mode='val'` 读的是 **`test.txt`**，而 `main.py` 全程用 `val_loader` 做评估。也就是说**训练过程中每个 epoch 都在测试集上评估**，`metric.log` 里的最优指标并非来自留出验证集。这是 IRSTD 系列代码的常见做法，但解读结果时需要注意。

### 5. 两个已整理好的数据集

| 数据集 | 图片数 | 划分（训练/测试） | 原图尺寸 | mask 情况 |
|---|---|---|---|---|
| IRSTD-1K | 1001 | 800 / 201 | 512×512 | 85 张含中间灰度，**已二值化**；原始标注备份在 `masks_backup/` |
| NUDT-SIRST | 1327 | 663 / 664 | 256×256 | 全部已是 0/255，**未改动任何原始文件** |

两者的划分文件都是从各自 `img_idx/` 下的官方划分整理而来（统一为 LF、无空行）。NUDT-SIRST 的图像尺寸正好等于 `--base-size 256`，因此其验证集的 resize 是恒等变换、`PD_FA` 的 reshape 精确对齐，尺寸链路比 IRSTD-1K（512→256）更干净。

**一个已知现象**：按默认增强配置，约 **20% 的训练裁剪 mask 是全空的**（目标被裁掉或落在填充黑边内），平均约 16% 的画面是合成黑边。两个数据集都如此（NUDT-SIRST 20.3%/16.4%，IRSTD-1K 17.2%/21.7%），根源是"0.5×~2× 随机缩放 + 256 裁剪"配合极小目标（mask 面积中位数仅 38 像素）。这类样本在预热期的 soft-IoU 梯度**精确为零**，不产生 IoU 监督信号。

---

## 附二：项目各文件说明

### 代码文件

| 文件 | 作用 |
|---|---|
| `main.py` | **训练/测试入口**。`Trainer` 类负责构建数据集、模型、优化器（Adagrad）与三个指标；`train()` 跑一个 epoch 的训练，`test()` 跑评估并在指标刷新时保存最优权重与写 `metric.log` |
| `test.py` | **批量预测 + 可视化**。加载指定权重，对 `test.txt` 里的图逐张预测，把 `原图 / mask / 预测` 横向拼成一张对比图（顶部标注 img/mask/pred），输出到 `resault/<数据集>-MSHNet/` |
| `model/MSHNet.py` | **网络定义**。`ChannelAttention`（通道注意力）、`SpatialAttention`（空间注意力）、`ResNet`（残差块 + CBAM，全网 16 个）、`MSHNet`（U 型主干 + 4 路深监督输出 + `final` 融合层）。详见 `MSHNet_网络结构说明.md` |
| `model/loss.py` | **损失函数**。`SLSIoULoss`（主损失，即论文提出的 SLS 损失）、`LLoss`（位置/形状项）、`SoftIoULoss` 与 `Dice`（**定义了但未被调用**）、`AverageMeter`（滑动平均，用于进度条显示 loss） |
| `utils/data.py` | **数据加载**。`IRSTD_Dataset` 类；`_sync_transform`（训练增强）、`_testval_sync_transform`（验证/测试预处理） |
| `utils/metric.py` | **评价指标**。`mIoU`（交并比）、`PD_FA`（检测率 Pd / 虚警率 Fa）、`ROCMetric`（**已不再被调用**）及底层统计函数 |

### 数据与产物目录

| 目录 | 说明 |
|---|---|
| `dataset/` | 数据集，每个数据集一个子目录（`IRSTD-1K/`、`NUDT-SIRST/`），需符合附一的格式规范 |
| `weight/` | **训练产物**。每次训练新建 `weight/<数据集名>-<年-月-日-时>/`，内含 `best_weight.pkl`（最优权重）与 `metric.log`（每次刷新最优时的 IoU/PD/FA）。数据集名自动取自 `--dataset-dir` 的目录名 |
| `resault/` | **`test.py` 的输出**（注意目录名是 `resault` 而非 `result`），按 `resault/<数据集>-MSHNet/` 组织，文件名与测试图一致 |
| `docs/` | 文档。本 README 与三份补充说明：`MSHNet_网络结构说明.md`（结构 + 参数统计）、`MSHNet_结构图.html`（4 张结构图，含配套 PNG）、`MSHNet_损失函数说明.md`（损失函数的推导与实测分析） |
| `.idea/` | PyCharm 工程配置，与代码无关，可以删除 |

### 完整使用流程

```bash
# 1. 训练（每次训练生成 weight/<数据集名>-<时间>/）
python main.py --mode train --dataset-dir dataset/NUDT-SIRST

# 2. 用训练产物做可视化对比图
#    先改 test.py 顶部的 DATA 与 WEIGHT，指向对应数据集与权重，然后：
python test.py        # 输出到 resault/<数据集>-MSHNet/

# 3. 只跑评估（不训练）
python main.py --mode test --dataset-dir dataset/NUDT-SIRST \
               --weight-path weight/NUDT-SIRST-2026-09-25-21/best_weight.pkl
```

⚠️ 两个参数默认值容易踩坑：`--mode` 的默认值是 **`test`**（`main.py:22`），所以**训练必须显式写 `--mode train`**；`--dataset-dir` 的默认值是 `dataset/NUDT-SIRST`（`main.py:15`），换数据集时记得指定。
