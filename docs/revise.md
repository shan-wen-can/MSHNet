# 修改记录

## 随机数种子与可复现训练

- 新增 `set_seed(seed)`，统一固定 Python、NumPy、PyTorch 和 CUDA 的随机数种子。
- 设置 cuDNN 的 `deterministic=True`、`benchmark=False`，减少训练结果的随机差异。
- `main.py` 新增 `--seed` 参数，默认值为 `42`，程序启动时自动设置随机种子。

## PD_FA 单阈值统计

- 将 `PD_FA` 的构造函数从 `PD_FA(nclass, bins, size)` 简化为 `PD_FA(threshold, size)`。
- 删除未使用的 `nclass` 参数和多阈值 `bins` 统计逻辑。红外小目标检测是前景/背景二分类，只保留一个概率阈值。
- `update()` 现在先对模型输出的原始 logit 执行 `sigmoid`，将结果映射到 `[0, 1]`，再使用 `probability >= threshold` 判为目标。
- `threshold` 必须位于 `[0, 1]`，默认使用 `0.5`。
- `FA`、`PD` 和 `target` 改为单值累计统计，`get()` 返回当前阈值对应的 FA 和 PD。
- 修复 `reset()` 未清零 `target` 的问题；每次评估开始时会同时重置 `FA`、`PD` 和 `target`。

## 主程序参数

- `main.py` 新增命令行参数 `--pd-fa-threshold`，默认值为 `0.5`。
- `PD_FA` 初始化方式改为：

  ```python
  self.PD_FA = PD_FA(args.pd_fa_threshold, args.base_size)
  ```

- 训练日志和测试输出已适配单个 FA、PD 数值，不再使用原多阈值数组的下标。

## mIoU 逐图片统计

- 红外小目标识别是前景/背景二分类，删除 `mIoU` 中未实际使用的 `nclass` 参数。
- 删除重复计算 TP、FN、FP 的 `cal_tp_pos_fp_neg`、`batch_pix_accuracy` 和 `batch_intersection_union` 函数。
- `mIoU.update()` 直接将 logit 大于 0 的位置作为预测前景，将标签大于 0 的位置作为真实前景，计算当前图片的交集和并集。
- `mIoU.update()` 支持 `[B, 1, H, W]` 输入，逐图片保存 IoU；`get()` 返回所有已统计图片的平均 IoU，与验证/测试 batch size 无关。
- 当预测和标签都没有前景、并集为 0 时，该图片的 IoU 记为 `1.0`。

## 数据集目录和划分规范

- 每个数据集目录必须包含 `images/`、`masks/`、`train.txt`、`val.txt` 和 `test.txt`。
- 三个列表文件每行写入一个不带扩展名的样本名；`images/X.png` 与 `masks/X.png` 必须严格同名。
- mask 使用 0/255 二值 PNG 图像，经过 `ToTensor()` 后转换为 0/1 浮点标签。
- `train.txt` 用于训练，`val.txt` 用于训练期间每个 epoch 的模型选择，`test.txt` 只用于训练结束后的最终测试。
- `--base-size` 和 `--crop-size` 必须设置为 16 的倍数，默认值为 256。
- 验证和测试使用 `--eval-batch-size` 控制 batch size，默认值为 16；训练 batch size 仍由 `--batch-size` 控制。

## 数据加载和验证频率

- 训练、验证和测试的 `DataLoader` 使用 `num_workers=4` 和 `pin_memory=True`，减少数据准备和 CPU 到 GPU 传输开销。
- CPU 到 GPU 的训练、验证和测试数据传输使用 `non_blocking=True`。
- `IRSTD_real_mini` 的验证集缩减为 1000 张，`val.txt` 与对应 `val_*.png` 文件保持一致。
- 默认 400 个 epoch 时，前 200 个 epoch 每 2 个 epoch 验证一次，后 200 个 epoch 每个 epoch 验证一次；最后一个 epoch 始终验证。

## 验证与最终测试流程

- 原 `Trainer.test()` 验证流程重命名为 `Trainer.val(epoch)`，训练期间只读取 `val.txt`。
- 每个 epoch 结束后使用验证集 mIoU 判断是否保存 `best_weight.pkl`，并将验证指标追加到 `metric.log`。
- 所有训练 epoch 完成后，加载本次训练目录中的裸 `best_weight.pkl`，使用 `test.txt` 进行一次最终测试。
- 最终测试的 mIoU、PD 和 FA 直接追加到同一份 `metric.log` 的末尾，并用 `test` 标记。
- `--mode test` 直接加载 `--weight-path`，在 `test.txt` 上评估指定权重，不参与最佳模型选择。

## 验证和测试批量统计

- `mIoU` 和 `PD_FA` 均支持一个 batch 中包含多张图片。
- mIoU 仍对每张图片独立计算交集、并集和 IoU，再求逐图片平均值。
- PD/FA 仍对每张图片独立进行连通域分析和目标匹配，FA 按实际图片总数归一化。
- 在不改变模型权重的前提下，仅调整验证/测试 batch size 不应改变 mIoU、PD、FA 的定义和结果。
