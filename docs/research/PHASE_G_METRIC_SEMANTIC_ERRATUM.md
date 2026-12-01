# Phase G 指标语义勘误

**日期：** 2026-12-01  
**适用范围：** Task A baseline、candidate screen 和 multi-seed replication 的亮点 ROI 指标  
**原始运行与 CSV：** 保持不变

## 发现

任务定义文档列的是“亮点均值偏差”；Task A evaluator 与 screen/replication CSV 使用字段 `bright_point_mean_absolute_error`，候选协议也将该项作为亮点 MAE 护栏。实际实现为：

```text
abs(mean(prediction - reference over bright-point mask))
```

这表示**亮点 ROI 绝对平均偏差**。它不同于像素 MAE：

```text
mean(abs(prediction - reference) over bright-point mask)
```

正负像素残差可在平均偏差中抵消，因此已有结果不能证明像素 MAE 护栏通过或失败。对首轮候选 screen 与三种子复核的全部 4,352 条轻量记录做公式交叉核验，字段值均对应 `abs(mean(signed residual))`。原 CSV、候选协议和 `replication_decision.json` 均原样保留；其中自动决策的亮点项不能按字面 MAE 解释。

## 结果如何解释

- 首轮和复核中的 PSNR、M2 容量控制及其它已明确定义的指标保留其原值和原统计。
- L=4 的亮点绝对平均偏差比较可作为该项描述性结果；候选协议所要求的 pixel-MAE 护栏**未验证**，所以完整 L=4 候选 gate 为**未判定**。
- L=1 的 SSIM 与亮点**绝对平均偏差**护栏未过；这不等于像素 MAE 护栏未过。
- 报告中先前的“亮点 MAE”与“全部 L=4 护栏通过”表述已更正。没有在已开启的 screen 或 confirmation 上重算指标、修改阈值或改变原始决策文件。

## Seed 独立性补充

复核协议使用 `20261201`、`20261202`、`20261203` 三个 seed 值，其中 `20261201` 与初筛训练 seed 相同。复核日志中的该 seed 与初筛 M2/M3 训练轨迹逐步一致；因此这次复核有三个配置 seed，但只有两个新增训练随机轨迹。seed/group bootstrap 数值忠实反映已冻结的三 seed 计算，但不能称作三次全新独立初始化。下一次多 seed 复核应预先登记未用于筛选的独立 seed，并在新 confirmation groups 上评价。

## 后续协议要求

Phase H 新协议应在运行前分别命名、实现并 known-case 测试 `bright_point_absolute_mean_bias` 与 `bright_point_pixel_mae`；对 MAE 使用逐像素绝对误差公式。冻结各自使用目的、聚合方式和护栏后再训练/打开新评价组，不复用已揭示的 screen 或 confirmation。
