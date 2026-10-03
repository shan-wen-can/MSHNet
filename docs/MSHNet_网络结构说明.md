# MSHNet 网络结构说明

> 对应代码：`model/MSHNet.py`
> 配套结构图：[`MSHNet_结构图.html`](./MSHNet_结构图.html)（浏览器打开，支持浅色/深色切换，含 4 张图）
> 本文所有参数量与张量形状均由 `MSHNet(3)` 实跑统计得出，非手工推算。

---

## 1. 一句话概览

MSHNet 是一个 **U 型编解码分割网络**，整体沿用 UNet 骨架，主要特点是：

1. 每个残差块内嵌 **CBAM 式双注意力**（通道注意力 CA + 空间注意力 SA）；
2. 解码器四个尺度上都有 **1×1 卷积输出头**，构成 4 路**深监督**；
3. 那 4 路输出不只是辅助损失，它们**同时是融合层 `final` 的输入**；
4. 训练分两阶段：**预热期**只走最浅的单路输出，预热结束后才打开深监督与融合层。

| 指标 | 数值 |
|---|---|
| 输入 | `B × 3 × 256 × 256`（RGB，ImageNet 均值方差归一化） |
| 输出 | `B × 1 × 256 × 256`（**原始 logit**，未过 sigmoid） |
| 总参数量 | **4,065,513**（≈ 4.07 M） |
| ResNet 块数 | 16 |
| 下采样次数 | 4（`MaxPool2d(2,2)`），分辨率 256→128→64→32→16 |
| 通道序列 | 16 → 32 → 64 → 128 → 256 |
| 注意力模块参数 | 28,768（占全网 **0.71%**） |

---

## 2. 顶层结构

```mermaid
flowchart LR
    IN["输入<br/>3 × 256²"] --> CI["conv_init<br/>1×1 · 16ch"]
    CI --> E0["enc_0<br/>16ch · 256²"]
    E0 -->|"MaxPool ↓2"| E1["enc_1<br/>32ch · 128²"]
    E1 -->|"MaxPool ↓2"| E2["enc_2<br/>64ch · 64²"]
    E2 -->|"MaxPool ↓2"| E3["enc_3<br/>128ch · 32²"]
    E3 -->|"MaxPool ↓2"| M["middle<br/>256ch · 16²"]

    M -->|"Up ×2"| D3["dec_3<br/>128ch · 32²"]
    D3 -->|"Up ×2"| D2["dec_2<br/>64ch · 64²"]
    D2 -->|"Up ×2"| D1["dec_1<br/>32ch · 128²"]
    D1 -->|"Up ×2"| D0["dec_0<br/>16ch · 256²"]

    E3 -.->|"跳连"| D3
    E2 -.->|"跳连"| D2
    E1 -.->|"跳连"| D1
    E0 -.->|"跳连"| D0

    D0 --> O0["out_0<br/>1 × 256²"]
    D1 --> O1["out_1<br/>1 × 128²"]
    D2 --> O2["out_2<br/>1 × 64²"]
    D3 --> O3["out_3<br/>1 × 32²"]

    O0 --> CAT["cat(dim=1) → 4ch<br/>final 3×3 conv"]
    O1 --> CAT
    O2 --> CAT
    O3 --> CAT
    CAT --> P["pred<br/>1 × 256² · logit"]

    classDef e fill:#e8f0fb,stroke:#2a78d6,color:#0b0b0b
    classDef d fill:#fdeee7,stroke:#eb6834,color:#0b0b0b
    classDef a fill:#e4f6ee,stroke:#1baf7a,color:#0b0b0b
    class IN,CI,E0,E1,E2,E3,M e
    class D0,D1,D2,D3 d
    class O0,O1,O2,O3,CAT,P a
```

对应 `forward()`（`model/MSHNet.py:107-131`）的 9 行主干：

```python
x_e0 = self.encoder_0(self.conv_init(x))       # 256²
x_e1 = self.encoder_1(self.pool(x_e0))         # 128²
x_e2 = self.encoder_2(self.pool(x_e1))         # 64²
x_e3 = self.encoder_3(self.pool(x_e2))         # 32²
x_m  = self.middle_layer(self.pool(x_e3))      # 16²

x_d3 = self.decoder_3(torch.cat([x_e3, self.up(x_m)],  1))   # 32² ← 上采样 + 跳连
x_d2 = self.decoder_2(torch.cat([x_e2, self.up(x_d3)], 1))   # 64²
x_d1 = self.decoder_1(torch.cat([x_e1, self.up(x_d2)], 1))   # 128²
x_d0 = self.decoder_0(torch.cat([x_e0, self.up(x_d1)], 1))   # 256²
```

**注意融合发生在解码器入口**：每个 decoder 接收「上一级上采样结果」+「同分辨率 encoder 输出」两路拼接，拼接后通道数翻倍或更多，再由块内的第一次卷积压回去。这个设计是 UNet 的标准做法，跳连保住了浅层的高分辨率细节 —— 对只有几十个像素的红外小目标来说是刚需。

---

## 3. 张量尺寸流转（实跑数据，B = batch）

| 模块 | 输出 shape | 分辨率 | 通道 | 该模块参数量 | 占比 |
|---|---|---:|---:|---:|---:|
| 输入 | `B×3×256×256` | 256² | 3 | — | — |
| `conv_init` | `B×16×256×256` | 256² | 16 | 64 | 0.00% |
| `encoder_0` | `B×16×256×256` | 256² | 16 | 4,834 | 0.12% |
| `encoder_1` | `B×32×128×128` | 128² | 32 | 33,700 | 0.83% |
| `encoder_2` | `B×64×64×64` | 64² | 64 | 133,252 | 3.28% |
| `encoder_3` | `B×128×32×32` | 32² | 128 | 530,500 | 13.05% |
| `middle_layer` | `B×256×16×16` | 16² | 256 | **2,117,572** | **52.09%** |
| `decoder_3` | `B×128×32×32` | 32² | 128 | **940,100** | **23.12%** |
| `decoder_2` | `B×64×64×64` | 64² | 64 | 235,652 | 5.80% |
| `decoder_1` | `B×32×128×128` | 128² | 32 | 59,300 | 1.46% |
| `decoder_0` | `B×16×256×256` | 256² | 16 | 10,258 | 0.25% |
| `output_0` | `B×1×256×256` | 256² | 1 | 17 | 0.00% |
| `output_1` | `B×1×128×128` | 128² | 1 | 33 | 0.00% |
| `output_2` | `B×1×64×64` | 64² | 1 | 65 | 0.00% |
| `output_3` | `B×1×32×32` | 32² | 1 | 129 | 0.00% |
| `final` | `B×1×256×256` | 256² | 1 | 37 | 0.00% |
| **合计** | | | | **4,065,513** | 100% |

### 各解码器的拼接输入

解码器的输入通道数是「上采样结果 + 跳连」之和，第一次卷积负责压回：

| 解码器 | `torch.cat` 后的输入通道 | 输出通道 |
|---|---:|---:|
| `decoder_3` | 128（enc_3） + 256（↑middle） = **384** | 128 |
| `decoder_2` | 64（enc_2） + 128（↑dec_3） = **192** | 64 |
| `decoder_1` | 32（enc_1） + 64（↑dec_2） = **96** | 32 |
| `decoder_0` | 16（enc_0） + 32（↑dec_1） = **48** | 16 |

### 一个值得留意的分布特征

**88.26% 的参数集中在最深的三个阶段**（`middle_layer` 52.09% + `decoder_3` 23.12% + `encoder_3` 13.05%）。原因很直接：参数量大致正比于 `C_in × C_out`，而这三个阶段的通道数是 128/256。

反过来看，真正承载小目标细节的高分辨率浅层（256² 的 `enc_0`/`dec_0`）只有约 1.5 万参数。这是小目标检测网络的典型结构特征，也是「跳连为什么重要」的量化解释 —— 浅层容量很小，它的价值主要在于**把高分辨率细节原样传下去**，而不是在浅层做复杂特征提取。

---

## 4. 四个构件详解

### 4.1 ResNet 块（`model/MSHNet.py:33-64`）

```mermaid
flowchart TB
    X["x"] --> C1["conv1　3×3, padding=1<br/>C_in → C_out（带 bias）"]
    C1 --> B1["BatchNorm2d"]
    B1 --> R1["ReLU（inplace）"]
    R1 --> C2["conv2　3×3, padding=1<br/>C_out → C_out（带 bias）"]
    C2 --> B2["BatchNorm2d"]
    B2 --> CA["ChannelAttention<br/>out = ca(out) * out"]
    CA --> SA["SpatialAttention<br/>out = sa(out) * out"]
    SA --> ADD(("＋"))
    X -.->|"shortcut：1×1 conv + BN<br/>仅当 stride≠1 或 C_in≠C_out"| ADD
    ADD --> R2["ReLU"]
    R2 --> OUT["out"]

    classDef a fill:#e4f6ee,stroke:#1baf7a,color:#0b0b0b
    class CA,SA a
```

关键点：

- **注意力的位置**：CA/SA 作用在**卷积支路**上（`out = sa(out) * out`），然后**才**与残差相加。也就是说注意力调制的是「这一块新学到的增量」，而不是整个块输出。这是 CBAM 嵌入残差块的标准接法。
- **attention 是"软掩码"**：`ca(out)` 和 `sa(out)` 都过 sigmoid 输出 0~1 权重，与原特征逐元素相乘，属于**重加权**而非替换。
- **shortcut 的触发条件**（`model/MSHNet.py:41-47`）：`stride != 1 or out_channels != in_channels`。所有块都用默认 `stride=1`，所以 shortcut **只在通道数变化时存在**；通道数不变时 `shortcut = None`，`residual` 直接就是 `x`（恒等映射，零参数）。
- 双 3×3 卷积带 `padding=1`，**不改变空间尺寸**。全网的尺寸变化只来自 `MaxPool2d` 和 `Upsample`。

块数与算子链（`param_blocks=[2,2,2,2]` 与 `_make_layer` 默认值 `block_num=1` 共同决定；↑ 表示上采样到该分辨率）：

| 阶段 | 算子链（按执行顺序） | ResNet 块数 | `_make_layer` 调用 |
|---|---|---:|---|
| `encoder_0` | ResNet ×1 | 1 | `(16, 16, block)` — 用默认 `block_num=1` |
| `encoder_1` | **MaxPool ↓2** → ResNet ×2 | 2 | `(16, 32, block, 2)` |
| `encoder_2` | **MaxPool ↓2** → ResNet ×2 | 2 | `(32, 64, block, 2)` |
| `encoder_3` | **MaxPool ↓2** → ResNet ×2 | 2 | `(64, 128, block, 2)` |
| `middle_layer` | **MaxPool ↓2** → ResNet ×2 | 2 | `(128, 256, block, 2)` |
| `decoder_3` | **cat**(enc_3, ↑middle) → ResNet ×2 | 2 | `(384, 128, block, 2)` |
| `decoder_2` | **cat**(enc_2, ↑dec_3) → ResNet ×2 | 2 | `(192, 64, block, 2)` |
| `decoder_1` | **cat**(enc_1, ↑dec_2) → ResNet ×2 | 2 | `(96, 32, block, 2)` |
| `decoder_0` | **cat**(enc_0, ↑dec_1) → ResNet ×1 | 1 | `(48, 16, block)` — 同样用默认值 |
| **合计** | | **16** | |

注意 `encoder_0` 和 `decoder_0` 各只有 **1** 个块（因为它们用默认的 `block_num=1`），其余 7 个阶段都是 2 个块。`conv_init`、`output_0~3`、`final` 都是单层卷积，不含 ResNet 块。

### 4.2 ChannelAttention（`model/MSHNet.py:4-17`）

```python
avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))   # 全局平均池化 → 瓶颈 → 还原
max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))   # 全局最大池化 → 瓶颈 → 还原
out = avg_out + max_out
return self.sigmoid(out)                                      # (B, C, 1, 1)
```

- 两条支路分别用 **全局平均池化** 和 **全局最大池化** 把 `(B,C,H,W)` 压成 `(B,C,1,1)`，共享同一个瓶颈 MLP（`fc1` 降维 → ReLU → `fc2` 升维），相加后 sigmoid 得到逐通道权重，再广播回 `(B,C,H,W)` 相乘。
- 用 1×1 卷积实现全连接（等价于对 `(B,C,1,1)` 做 `Linear`），`bias=False`。
- 输出形状 `(B,C,1,1)`，靠广播完成 `* out`。

### 4.3 SpatialAttention（`model/MSHNet.py:19-31`）

```python
avg_out = torch.mean(x, dim=1, keepdim=True)        # (B,1,H,W) 通道平均
max_out, _ = torch.max(x, dim=1, keepdim=True)      # (B,1,H,W) 通道最大
x = torch.cat([avg_out, max_out], dim=1)            # (B,2,H,W)
x = self.conv1(x)                                    # 7×7 conv, padding=3, bias=False
return self.sigmoid(x)                               # (B,1,H,W)
```

- 反方向：沿**通道维**做平均和最大，拼成 2 通道，用一个 **7×7 大核卷积** 压成 1 通道空间权重图。
- `padding = 3` 保证 7×7 卷积不改变空间尺寸，输出 `(B,1,H,W)`，广播回 `(B,C,H,W)` 相乘。
- 只有 2×1×7×7 = 98 个参数。

### 4.4 输出头与融合（`model/MSHNet.py:91-97, 120-127`）

```python
output_0 = nn.Conv2d(16, 1, 1)   # 接在 x_d0（256²）上
output_1 = nn.Conv2d(32, 1, 1)   # 接在 x_d1（128²）上
output_2 = nn.Conv2d(64, 1, 1)   # 接在 x_d2（64²）上
output_3 = nn.Conv2d(128, 1, 1)  # 接在 x_d3（32²）上
final    = nn.Conv2d(4, 1, 3, 1, 1)
```

```python
output = self.final(torch.cat([mask0, self.up(mask1), self.up_4(mask2), self.up_8(mask3)], dim=1))
```

四个输出头各出一张单通道热力图，**尺寸各不相同**（256²/128²/64²/32²）。融合前要先把它们对齐到 256²：

| 输出 | 原始尺寸 | 上采样 | 结果 |
|---|---|---|---|
| `mask0` | 256² | 不需要 | 256² |
| `mask1` | 128² | `self.up`（×2） | 256² |
| `mask2` | 64² | `self.up_4`（×4） | 256² |
| `mask3` | 32² | `self.up_8`（×8） | 256² |

对齐后沿通道拼成 `(B,4,256,256)`，再由 `final`（3×3 卷积）压成 `(B,1,256,256)`。

**这里的关键认识**：四个输出头**不是可有可无的辅助分支** —— 它们是 `final` 的唯一输入。所以哪怕在推理阶段只想要 `pred`，四路也必须全部计算，省不掉。

### 4.5 输出是原始 logit，没有 sigmoid

`output_0~3` 和 `final` 都是裸的卷积，返回值就是 logit。sigmoid 是在下游各自加的：

| 使用方 | 是否加 sigmoid |
|---|---|
| `SLSIoULoss.forward`（`model/loss.py:48`） | ✅ 内部加 |
| `mIoU`（`utils/metric.py:185`） | ❌ 直接 `output > 0`（等价 sigmoid > 0.5） |
| `PD_FA`（`utils/metric.py:68`） | ❌ 直接在 logit 上取 0~255 的阈值 |
| `ROCMetric`（`utils/metric.py:155`） | ✅ 内部加 |

**所以不要在 `masks` / `pred` 上再手动 sigmoid**，否则损失和指标的口径都会变。

---

## 5. 两种前向路径：`warm_flag` 开关

`forward()` 的返回取决于 `warm_flag`，而它由训练代码里的 `epoch > warm_epoch` 决定（`main.py:83-84`、`main.py:116-117`）：

| | `warm_flag = False` | `warm_flag = True` |
|---|---|---|
| 触发条件 | 预热期，`epoch ≤ warm_epoch` | 预热结束，或**测试模式**（`warm_epoch = -1`） |
| 前向计算 | 只算 `output_0(x_d0)` | 算全部 4 个输出头 + `final` 融合 |
| 返回值 | `[], output` | `[mask0, mask1, mask2, mask3], output` |
| 有梯度的模块 | 仅 `output_0` | `output_0~3` + `final` 全部 |
| 损失项数 | 1 | 5（`pred` + 4 个 `mask`） |

```python
if warm_flag:
    mask0 = self.output_0(x_d0)
    ...
    output = self.final(torch.cat([mask0, up(mask1), up_4(mask2), up_8(mask3)], 1))
    return [mask0, mask1, mask2, mask3], output
else:
    output = self.output_0(x_d0)
    return [], output
```

**预热期等价于随机初始化的融合层不参与**。这个设计的意图是：先用最简单的单路输出把主干网络训到大致收敛，再打开深监督和融合层做精细调整。副作用是 `warm_epoch` 必须明显小于 `--epochs`，否则 `final` 和 `output_1/2/3` 从头到尾没训练过，测试时却要走融合路径，指标会直接崩。

训练代码里配套的处理：

- `main.py:90-95` 的深监督循环 `for j in range(len(masks))` 在预热期 `masks == []`，循环体一次都不执行，`loss / (len(masks)+1)` 正好除以 1，写法自洽；
- 预热期标签逐级 `MaxPool2d(2,2)` 下采样以匹配 4 路输出的尺寸（`main.py:87`）。用 MaxPool 而非插值是正确选择：2×2 取最大值，只要区域内有目标像素，下采样后仍为前景，**不会漏掉小目标**。

---

## 6. 设计要点小结

| 设计 | 作用 |
|---|---|
| U 型跳连 | 把高分辨率细节从编码器直送解码器。浅层参数极少（`enc_0` 仅 4,834），跳连是这些细节能到达输出的主要通道 |
| 每块内嵌 CA/SA | 只用 0.71% 的参数量换来通道级+空间级的自适应重加权；对低信噪比的红外图，空间注意力能压制背景杂波 |
| 4 路深监督 | 让 decoder_3/2/1 的中间特征也被直接监督，缓解小目标在深层被稀释 |
| `final` 融合 4 路 | 多尺度热力图互补：深层语义准、浅层定位细 |
| 双阶段训练 | 先稳主干、再加精细监督，避免训练初期融合层把梯度带偏 |

---

## 7. 阅读代码时的几个提醒

**① 输入尺寸必须是 16 的倍数。**
有 4 次 `MaxPool2d(2,2)`，解码器再 `Upsample` 回原尺寸做 `torch.cat`，所以 `H`、`W` 要能被 16 整除（256 ÷ 16 = 16 ✓）。设成 250 之类的值会在 `torch.cat` 处因尺寸不匹配报错。

**② `ChannelAttention` 的 `ratio` 参数是无效的。**
`model/MSHNet.py:5` 声明了 `ratio=16`，但 `model/MSHNet.py:9,11` 硬编码写成 `in_planes // 16`，`ratio` 从未被引用。实际后果：当 `in_planes=16`（`encoder_0` 的块）时，瓶颈层被压到 **1 个通道**，压缩比 16:1；通道越多压缩越缓和（256 通道时压到 16）。功能上能跑，但如果想做消融实验改压缩比，改 `ratio` 是没用的。

**③ `self.up_16` 是死代码。**
`model/MSHNet.py:75` 定义了 `up_16 = nn.Upsample(scale_factor=4, ...)`，但 `forward()` 里从未使用；而且它命名为 `up_16` 却用 `scale_factor=4`，与实际语义不符。可以忽略。

**④ 注意力模块的命名遮蔽。**
`ResNet` 里 `self.ca` / `self.sa` 是模块属性，与外层的类名不冲突，但读代码时注意 `self.ca(out) * out` 是「先算注意力权重再逐元素相乘」，不是调用某个叫 ca 的函数。

**⑤ 块内的 conv bias 在 BN 之后是冗余的。**
`conv1`/`conv2` 都带 `bias=True`，但后面紧跟 `BatchNorm2d`，而 BN 会减掉均值、再乘 β 加 γ，卷积的常数偏置会被完全吸收。改成 `bias=False` 可以省下约 2,880 个参数（占全网 0.07%，可忽略，纯属代码整洁问题）。

**⑥ 参数量高度集中在深层。**
如果显存吃紧，`middle_layer`（52%）和 `decoder_3`（23%）是唯一值得动刀的地方；浅层砍了没什么效果。

---

## 8. 与训练/测试代码的对应

| 网络里的东西 | 训练代码中的位置 | 说明 |
|---|---|---|
| `warm_flag` | `main.py:83-84`、`main.py:116-117` | 由 `epoch > self.warm_epoch` 决定 |
| 返回的 `masks` | `main.py:90-95` | 逐级下采样标签后算 4 路深监督损失 |
| 返回的 `pred` | `main.py:86`、`main.py:120` | 主损失；测试时只取它 |
| `output_0` 单路（预热期） | `main.py:86` | 预热期 `masks == []`，只有这一项损失 |
| `final` 融合层 | `main.py:120`（测试） | 测试模式 `warm_epoch = -1` → `tag` 恒 True，保证融合层生效 |
| 原始 logit | `utils/metric.py:68,185` | `mIoU`/`PD_FA` 直接以 0 为阈值，等价 sigmoid > 0.5 |

---

## 附：结构图文件说明

`MSHNet_结构图.html` 是一个**自包含**的单文件页面（无外部依赖），用浏览器直接打开即可：

- **图 1** 主干 U 型结构：每格第三行标注该阶段的 `ResNet ×N`，箭头文字是跨分辨率算子（MaxPool / Upsample），解码器入口用圆点＋`cat` 标出拼接位置
- **表 1**（紧随图 1）逐阶段算子链，含 `_make_layer` 参数与每阶段参数量
- **图 2** ResNet 块内部（含 CA/SA 与 shortcut 支路）
- **图 3** 输出头与融合（4 路 → 对齐 → cat → `final` → `pred`）
- **图 4** `warm_flag` 两条前向路径对比

右上角按钮可切换浅色/深色；配色在两种模式下都经过色盲安全性校验（最差配对 CVD ΔE ≥ 9.2），且每类模块都带文字标签，识别不依赖颜色。
