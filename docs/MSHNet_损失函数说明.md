# MSHNet 损失函数说明（SLSIoULoss）

> 对应代码：`model/loss.py`（主体为 `SLSIoULoss`，`model/loss.py:42-74`；位置项 `LLoss`，`model/loss.py:78-105`）
> 调用点：`main.py:83`（融合输出）与 `main.py:87`（4 路深监督输出），共 5 次，`main.py:90` 取平均
> 本文所有数值均由实际运行 `SLSIoULoss` 得到，非手工推算。GT 统一用 57 像素的圆盘，对齐 IRSTD-1K 目标面积中位数（≈57），图像为 256×256（N = 65,536）。

---

## 1. 概览

`SLSIoULoss` 由三部分叠加而成，并按训练阶段切换：

```
预热期 (epoch ≤ warm_epoch)：   loss = 1 − mean(soft-IoU)
预热后 (epoch >  warm_epoch)：   loss = 1 − mean(α · soft-IoU) + LLoss
```

| 组成部分 | 作用 | 代码位置 |
|---|---|---|
| **soft-IoU** | 软化的 Jaccard 指数，直接可导 | `model/loss.py:62-63` |
| **α（尺寸一致性系数）** | 按预测面积与目标面积的接近程度给 soft-IoU 加权 | `model/loss.py:57-60` |
| **LLoss（位置项）** | 惩罚质心距离与方向的不一致 | `model/loss.py:64, 78-105` |

---

## 2. 参数

```python
def forward(self, pred_log, target, warm_epoch, epoch, with_shape=True):
```

| 参数 | 含义 | 实际传入 |
|---|---|---|
| `pred_log` | **原始 logit，未过 sigmoid**。函数第一行才做 `torch.sigmoid`（`loss.py:48`） | `pred` 或 `masks[j]` |
| `target` | GT 掩码，形状同 `pred_log`。深监督那 4 次的标签是**逐级 MaxPool 下采样过**的（`main.py:86`） | `labels` |
| `warm_epoch` | 预热轮数，决定走哪个分支 | `self.warm_epoch`（默认 5） |
| `epoch` | 当前轮次 | 当前 epoch |
| `with_shape` | 是否加入 `LLoss` | **未传，取默认 `True`** → `loss.py:71` 的 `else` 分支是死代码 |

---

## 3. 工作流程

```mermaid
flowchart TB
  A["pred_log（logit）"] --> B["torch.sigmoid → pred（概率）"]
  B --> C["按样本求和 dim=(1,2,3)<br/>intersection / pred_sum / target_sum"]
  C --> D["soft-IoU = I / (P + T − I)"]
  C --> E["dis = ((P − T)/2)²<br/>α = (min+dis)/(max+dis)"]
  B --> F["LLoss：坐标网格加权求质心<br/>角度项 + 长度项"]
  D --> G{"epoch > warm_epoch ?"}
  E --> G
  F --> G
  G -->|否| H["loss = 1 − mean(soft-IoU)"]
  G -->|是| I["loss = 1 − mean(α · soft-IoU) + LLoss"]

  classDef proc fill:#e8f0fb,stroke:#2a78d6,color:#0b0b0b
  classDef decision fill:#e4f6ee,stroke:#1baf7a,color:#0b0b0b
  class A,B,C,D,E,F,H,I proc
  class G decision
```

### 3.1 概率化与逐样本标量（`loss.py:48-55`）

```python
pred = torch.sigmoid(pred_log)                       # logit → 概率
intersection_sum = (pred * target).sum(dim=(1,2,3))  # 逐样本软交集
pred_sum         = pred.sum(dim=(1,2,3))             # 逐样本预测总质量
target_sum       = target.sum(dim=(1,2,3))           # 逐样本目标面积
```

`dim=(1,2,3)` 把 C、H、W 全部压掉，**每个样本得到一个标量**，后续运算都是 batch 内逐样本的。

### 3.2 软 IoU（`loss.py:62-63`）

$$\text{IoU}_{\text{soft}} = \frac{\sum p \odot t}{\sum p + \sum t - \sum p \odot t}$$

注意 `smooth = 0.0`（`loss.py:49`），**没有平滑项**。

### 3.3 尺寸一致性系数 α（`loss.py:57-60`）

$$\text{dis} = \left(\frac{m_p - m_t}{2}\right)^2,\qquad
\alpha = \frac{\min(m_p, m_t) + \text{dis}}{\max(m_p, m_t) + \text{dis}}$$

其中 $m_p = \sum p$、$m_t = \sum t$ 分别是预测与目标的面积。设计意图：面积越接近 α 越接近 1，差得越远权重越低。

### 3.4 位置项 LLoss（`loss.py:64, 78-105`）

对 batch 内每个样本循环（`loss.py:87`，Python 循环，非向量化）：

$$\hat{x} = \frac{\sum_{i,j}(j/W)\,p_{ij}}{m},\qquad \hat{y} = \frac{\sum_{i,j}(i/H)\,p_{ij}}{m}$$

$$\mathtt{angle\_loss} = \frac{4}{\pi^2}\left(\arctan\frac{\hat{y}_p}{\hat{x}_p} - \arctan\frac{\hat{y}_t}{\hat{x}_t}\right)^2$$

$$\ell = \sqrt{\hat{x}^2 + \hat{y}^2},\qquad \mathtt{length\_loss} = \frac{\min(\ell_p,\ell_t)}{\max(\ell_p,\ell_t)}$$

$$\text{LLoss} = \frac{1}{B}\sum_{i=1}^{B}\Big(1 - \mathtt{length\_loss}^{(i)} + \mathtt{angle\_loss}^{(i)}\Big)$$

### 3.5 分支选择（`loss.py:66-73`）

```python
if epoch > warm_epoch:
    siou_loss = alpha * loss
    loss = 1 - siou_loss.mean() + lloss      # 预热后
else:
    loss = 1 - loss.mean()                   # 预热期：纯软 IoU
```

预热期只有纯 `1 − IoU`，结束之后才加上 α 加权和位置项。

---

## 4. 逐项实测数值

| 情形 | pred 面积 | 交集 | 软 IoU | dis | α | LLoss | 预热期 loss | 预热后 loss |
|---|---|---|---|---|---|---|---|---|
| 完全重合 | 218 | 56 | 0.260 | 6542 | 0.9761 | 0.7355 | 0.7403 | 1.4820 |
| 偏移 4 像素 | 218 | 13 | 0.050 | 6542 | 0.9761 | 0.7376 | 0.9502 | 1.6890 |
| 半径放大 2× | 381 | 56 | 0.149 | 26399 | 0.9879 | 0.8486 | 0.8512 | 1.7016 |
| 大范围虚警 | 1412 | 56 | 0.040 | 459569 | 0.9971 | 0.9591 | 0.9598 | 1.9190 |

注意 LLoss 与 IoU 项量级相当（0.74 vs 0.74），**在总损失里约占一半权重**，不是小修正项。而且完全重合时 LLoss = 0.0126 而非 0。

---

## 5. 三个反直觉的实测发现

### 5.1 `pred_sum` 的主体其实是背景

$m_p = \sum p$ 是**整张图**的软概率之和。256×256 有 65,536 个背景像素，sigmoid 后哪怕每点只有 0.0025，累积起来也很可观：

| 背景 logit 幅值 | 单点概率 | 背景累积 | pred_sum | **软 IoU** | 硬 IoU（>0.5） |
|---|---|---|---|---|---|
| 4 | 0.0180 | 1179 | 1233 | **0.045** | 1.000 |
| 6 | 0.0025 | 162 | 218 | **0.260** | 1.000 |
| 8 | 0.00034 | 22 | 78 | **0.722** | 1.000 |
| 12 | 6.1e-6 | 0.4 | 57 | **0.993** | 1.000 |

**硬 IoU 全是 1.000（二值化后预测与 GT 完全一致），软 IoU 却从 0.045 到 0.993 天差地别。** 目标只有 57 像素、背景有 65,536 个，所以损失值很大程度上在衡量"背景 logit 压得够不够低"，而不是定位准不准。

这解释了为什么 epoch 0 时 loss ≈ 1.0：早期网络背景 logit 接近 0，泄漏使 $m_p \gg m_t$，IoU → 0。**训练前期 loss 的快速下降有相当一部分来自背景被压低。** 要让该损失正常工作，网络必须把背景 logit 推到 −10 以下。

### 5.2 α 几乎恒等于 1，"尺寸感知加权"实际近乎失效

`dis` 是**未归一化的平方项**，量级（10⁴~10⁵）远大于面积本身（10¹~10³），在分母里占绝对主导，把比值项淹没了。

解析下界：固定 $b = \max(m_p,m_t)$，令 $\delta = |m_p-m_t|$，则

$$\alpha = \frac{b-\delta+\delta^2/4}{b+\delta^2/4} = 1 - \frac{\delta}{b+\delta^2/4}$$

对 $\delta$ 求极值：$\dfrac{\mathrm{d}}{\mathrm{d}\delta}\dfrac{\delta}{b+\delta^2/4}=0 \Rightarrow \delta = 2\sqrt b$，代入得 $f_{\max} = 1/\sqrt b$，于是

$$\boxed{\ \alpha_{\min} = 1 - \frac{1}{\sqrt b}\ }$$

| max 面积 b | α 最小值 |
|---|---|
| 57 | 0.8675 |
| 200 | 0.9293 |
| 1000 | 0.9684 |
| 5000 | 0.9859 |

实测扫描（目标 56 像素）得到的最小 α = **0.8725**，与解析值吻合。即 $\alpha \in [0.87, 1]$，**最多把权重压低 13%，典型情况不到 3%**。上表四种差异极大的情形中 α 全在 0.976~0.997 之间浮动。

按作者本意 α 应为纯面积比 $\min/\max$，但因 `dis` 未归一化，`dis` 主导了结果。

### 5.3 LLoss 的 `length_loss` 实际是个"面积项"

`loss.py:89` 的 `(x_index * pred[i]).mean()` —— **分母是像素总数 N，不是 `pred.sum()`**（详见第 6 节）。所以它算出的不是质心，而是

$$(\text{软质量}/N) \times \text{真质心}$$

该量同时正比于**质量**与**质心距**。因此

$$\mathtt{length\_loss} = \frac{\min(m_p|\hat c_p|,\ m_t|\hat c_t|)}{\max(m_p|\hat c_p|,\ m_t|\hat c_t|)}$$

当预测与目标位置接近时距离因子相消，**退化成面积比**：

| 情形 | pred 面积 | 真质心 x | 预质心 x | 角度项 | 长度项 | LLoss |
|---|---|---|---|---|---|---|
| 完全重合 | 57 | 0.250 | 0.252 | 0.0000 | 0.0126 | 0.0126 |
| 同位置 面积×4 | 221 | 0.250 | 0.250 | 0.0000 | **0.7307** | 0.7307 |
| 右移 面积不变 | 57 | 0.250 | 0.500 | 0.0000 | **0.4846** | 0.4846 |
| 右移 且 面积×4 | 221 | 0.250 | 0.500 | 0.0000 | 0.8648 | 0.8648 |

第 2 行位置完全一致、只是面积差 4 倍，长度项就给出 0.7307，与纯面积比 $1 - 57/221 = 0.7425$ 相差不到 2%。

**角度项本身是准确的**（质量因子在比值里约掉）：

| 预测位置 | 真角度 | 预角度 | 角度项 | 长度项 |
|---|---|---|---|---|
| 完全重合 (0.25,0.25) | 45.0° | 45.0° | 0.0000 | 0.0126 |
| 右移 (0.25,0.625) | 45.0° | 22.0° | 0.0655 | 0.4592 |
| 对角线 (0.50,0.50) | 45.0° | 45.0° | 0.0000 | 0.4846 |

（解析核对：右移用例角度差 23.2°，$(4/\pi^2)\theta^2 = 0.0664$，与实测 0.0655 吻合。）

> **有意思的是**：α 想做的"面积一致性"没做成，反而被 LLoss 的 length 项意外承担了。两者本意相同，一个因 `dis` 未归一化失效，一个因 `.mean()` 除数不对而"歪打正着"。

---

## 6. 坐标网格与 `.mean()` 的细节

### 6.1 两张坐标网格（`loss.py:84-85`）

```python
x_index = torch.arange(0,w,1).view(1, 1, w).repeat((1,h,1)).to(pred) / w
y_index = torch.arange(0,h,1).view(1, h, 1).repeat((1,1,w)).to(pred) / h
```

| 步骤 | 表达式 | 结果 |
|---|---|---|
| ① | `torch.arange(0, w, 1)` | `[0, 1, ..., w-1]`，一维，**int64** |
| ② | `.view(1, 1, w)` | `(1, 1, w)` 行向量 |
| ③ | `.repeat((1, h, 1))` | `(1, h, w)`，每行都是 `[0..w-1]` |
| ④ | `.to(pred)` | 对齐 `pred` 的设备与数据类型 |
| ⑤ | `/ w` | 归一化到 `[0, 1)` |

两行唯一区别在 ② 的 `view`：`x_index` 用行向量复制 h 次（沿列递增），`y_index` 用列向量 `view(1,h,1)` 复制 w 次（沿行递增）。所以

$$x\_index[0,i,j] = j/W,\qquad y\_index[0,i,j] = i/H$$

**③ 的 `.repeat()` 是多余的** —— PyTorch 会自动广播，实测两种写法结果完全相同：

```
原写法   shape=(1,8,8)  元素数=64   -> mean = 0.2265001982
广播写法 shape=(1,1,8)  元素数=8    -> mean = 0.2265001982
```

`.repeat()` 只带来实际显存占用与一次数据拷贝（256×256 时 65,536 个元素 × 2 张 × 每步 5 次调用）。

### 6.2 `.mean()` 的语义

`Tensor.mean()` 不带参数时 = **先展平成一维、求和、再除以元素总数**：

```python
prod.mean()  ==  prod.sum() / prod.numel()      # 实测完全相等
```

分母是**元素个数**（`1·H·W`，256×256 时为 65,536），**不是 `pred.sum()`**。返回值是 **0 维标量张量**，仍带 `requires_grad`、仍在计算图里。

### 6.3 它算出来的是什么

$$\mathtt{pred\_centerx} = \frac{1}{N}\sum_{i,j}\frac{j}{W}\,p_{ij} = \frac{m}{N}\cdot \hat{x},\qquad \hat{x} = \frac{\sum_{i,j}(j/W)\,p_{ij}}{m}$$

**即「(软质量 / 像素总数) × 真质心横坐标」**，比真质心多一个 $m/N$ 的因子。

**4×4 手算验证**（`x_index` 首行 `[0, 0.25, 0.5, 0.75]`，N = 16）：

| 用例 | 非零项 | `.mean()` | 软质量 m | 真质心 | `(m/N) × 真质心` | 若除以 `pred.sum()` |
|---|---|---|---|---|---|---|
| 单像素（列 3） | `[0.75]` | **0.046875** | 1 | 0.7500 | (1/16)×0.75 = 0.046875 ✓ | 0.7500 |
| 双像素（列 1、3） | `[0.25, 0.75]` | **0.062500** | 2 | 0.5000 | (2/16)×0.5 = 0.062500 ✓ | 0.5000 |

真实场景下该因子：目标 57 像素、N = 65,536，故 $m/N \approx 8.7\times 10^{-4}$，**质心被缩小约 1150 倍**。

### 6.4 为什么角度项不受影响

`pred_centerx` 与 `pred_centery` **同比例缩放**，比值不变：

$$\arctan\frac{\mathtt{pred\_centery}}{\mathtt{pred\_centerx}} = \arctan\frac{\hat y}{\hat x}$$

所以 `angle_loss` 是准确的；但 $\ell = \sqrt{\hat x^2+\hat y^2}$ 里该因子约不掉，这正是 5.3 节的成因。

### 6.5 逐像素梯度

$$\frac{\partial\,\mathtt{pred\_centerx}}{\partial p_{ij}} = \frac{1}{N}\cdot\frac{j}{W}$$

实测（4×4）与手算 `(j/W)/N = [0, 0.015625, 0.03125, 0.046875]` 完全一致。含义：

1. **越靠右的像素梯度越大**（正比于 `j/W`）；
2. **整体被 $1/N$ 缩放**，256×256 时每像素梯度 $\le 1.5\times 10^{-5}$。

### 6.6 坐标原点在左上角 → LLoss 不是平移不变的

`x_index`/`y_index` 取值是 $[0,1)$ 而非 $[-1,1)$，**原点在图像左上角**。于是 $\ell$ 是"质心到左上角的距离"，```arctan(py/px)``` 是"相对左上角的方向"。

后果：**同样的相对定位误差，惩罚大小取决于目标在画面中的绝对位置**。固定"向右偏移 20% 图宽"，只改目标位置：

| 目标位置（归一化） | 到左上角距离 | 长度项 |
|---|---|---|
| 左上区 (0.25, 0.25) | 0.354 | **0.3005** |
| 中间 (0.50, 0.50) | 0.707 | **0.1785** |
| 右下区 (0.75, 0.75) | 1.061 | **0.1256** |

同样的横向偏移，目标越靠右下、长度项越小、惩罚越轻 —— 因为 $|\hat c|$ 本身随位置变大，做比值后误差被稀释。**模型在画面右下角的定位精度受到更弱的约束。** 若把坐标改为以图像中心为原点，LLoss 才是平移不变的。

### 6.7 一个隐含假设

`x_index` 与通道无关。若 `pred` 的 `C > 1`，广播后 `.mean()` 的分母会变成 `C·H·W`，$m/N$ 中 N 的含义随之改变。本项目所有输出头都是 1 通道，不会触发；但改成多类别分割时需注意。

---

## 7. 累加器那一行

```python
loss = torch.tensor(0.0, requires_grad=True).to(pred)      # loss.py:79
```

配合循环里的 `loss = loss + (1 - length_loss + angle_loss) / patch_size`（`loss.py:103`），最终结果是 **batch 内的平均值**（实测：各项 1,2,3,4 累加得 2.5 = 均值）。

### 7.1 `requires_grad=True` 是多余的

```
requires_grad=True ：out.requires_grad=True  grad_fn=AddBackward0
requires_grad=False：out.requires_grad=True  grad_fn=AddBackward0
```

`0.0 + 带梯度的项` 的结果自带 `AddBackward0`，梯度照常回传。它唯一的潜在价值是防御空 batch（`patch_size == 0` 时循环不执行，返回叶子张量本身，带 `requires_grad` 才能 `backward()`）—— 但 DataLoader 不会产生空 batch。

### 7.2 但它与 `loss = loss + ...` 的写法是**配套**的

初值是 `requires_grad=True` 的**叶子张量**，所以必须用 out-of-place 写法。改成 `loss += ...` 会报错：

```
RuntimeError: a leaf Variable that requires grad is being used in an in-place operation.
```

（不带 `requires_grad` 的初值则 `+=` 正常。）**这两处要一起改，不能只动一处。**

### 7.3 `.to(pred)` 对齐 device + dtype

`.to(张量)` 这个重载会**同时**取目标的设备与数据类型（实测 float32/float64/float16 都跟随）。若写成 `.to(pred.device)` 则只对齐设备、dtype 仍是 float32。

两个附带影响：

- 先在 CPU 建张量再拷到 GPU，有一次小的 H2D 拷贝（每步 5 次调用，可忽略）；
- 混合精度（AMP）下累积器会变成 float16，累加 `patch_size` 次有半精度误差累积。此处每项已除过 `patch_size`、量级小，影响有限，但上 AMP 时值得留意。

---

## 8. 注意点与死代码

| 项 | 说明 |
|---|---|
| **`smooth = 0.0`** | `loss.py:49` 没有平滑项。实测只有 **GT 全为背景** 且 **logit ≤ −100**（sigmoid 下溢到精确 0，`pred_sum = 0`）两个条件同时满足才会 `0/0 = NaN`。IRSTD-1K 每张图都有目标，正常训练不会触发；但若换到含纯背景图的数据集，需补平滑项 |
| **`SoftIoULoss`** | `loss.py:8-23`，**死代码**，`main.py` 从未调用 |
| **`Dice`** | `loss.py:25-40`，**死代码**。且分母写成 `pred_sum + target_sum + intersection_sum`（`loss.py:36`）—— Dice 应为 $2I/(P+T)$、IoU 为 $I/(P+T-I)$，此式两者皆非，属笔误；因未被调用故不影响训练 |
| **`LLoss` 逐样本循环** | `loss.py:87` 是 Python for 循环，batch=16 时每步循环 16 次，5 个损失项各调一次。目前不是瓶颈（每 epoch 约 18 秒），但可向量化 |
| **`with_shape`** | 调用时未传，恒为 `True` → `loss.py:71` 分支不可达 |

---

## 9. 可选的等价重写

若要让损失行为符合直觉（面积加权真正生效、长度项真的度量距离、坐标以图像中心为原点），下面三处是等价的修改点：

```python
# ① 让 α 真正表达面积比：把 dis 归一化，或直接用 min/max
alpha = torch.min(ps, ts) / torch.max(ps, ts)          # 纯面积比，∈(0,1]

# ② 让质心真的是质心：分母改用 pred.sum()
pred_centerx = (x_index * pred[i]).sum() / (pred[i].sum() + eps)

# ③ 坐标以图像中心为原点，使 LLoss 平移不变
x_index = (torch.arange(w, device=pred.device, dtype=pred.dtype) + 0.5 - w/2) / w
y_index = (torch.arange(h, device=pred.device, dtype=pred.dtype) + 0.5 - h/2) / h
```

⚠️ 这三处都会改变损失的量级与语义（②③ 会让 LLoss 的数值从 0.01~0.9 的区间变成量级完全不同的小量），**必须重新调学习率与损失权重**，不能直接替换后按原超参训练。
