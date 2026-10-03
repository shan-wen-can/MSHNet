# 修改记录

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
