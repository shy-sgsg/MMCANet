# F3：AllClear 云影掩膜值语义审计

**日期：** 2026-11-30  
**阶段：** F3 训练前实现核验  
**样本范围：** 冻结 F2 train/development，共 1,200 对；不含 confirmation/test 载荷  
**结论：** F3 v1.1 的 mask 二值化规则通过全量数据审计；固定输入正在按该规则重建

## 事实

- F2 冻结清单 SHA-256：`a7d9213eb24f9e8a2a1ad1e13aafe7b5460e67cfa42ed9261c7655a35985dbdb`。
- F3 合并载荷清单 SHA-256：`ec02f8bafe51c727ae7f9c00b386b9b333f99725f5f7b17ec37af21315d52b53`。
- 所有 1,200 个影像对都通过官方载荷与栅格合同；角色为 train 1,000/250 组、development 200/200 组，跨角色来源组交集为 0。
- AllClear 论文将 cloud/shadow 第 2 波段称为 binary cloud mask、第 5 波段称为 binary shadow mask；官方 loader 对应选择 `[2, 5]`。官方实现未声称交付 COG 中每个值都只能是 0 或 1。[官方补充材料](https://streetstyle.cs.cornell.edu/assets/allclear_supp.pdf)；[官方 loader](https://github.com/Zhou-Hangyu/allclear/blob/main/allclear/dataset.py)
- 在 1,200 对应 mask COG 中，110 对的第 2 或第 5 波段含 `[0,1]` 内的分数值。F2 的 cloud+shadow 百分比与读取到的两通道均值之和逐样本完全相等，最大绝对差为 0 个百分点。

## 全量掩膜规则对照

| 二值化方式 | 最大并集覆盖率 | 超过 10% 的样本数 | 含义 |
|---|---:|---:|---|
| 两通道分别 `>0.5` 再取并集 | 9.86328% | 0 | 将分数边界值恢复成二值占多数像元 |
| 两通道任意正值即无效 | 13.51471% | 5 | 把任意小的分数覆盖计作整像元云影 |
| F2 原始两通道均值之和 | 9.98688% | 0 | 冻结样本筛选所用的连续覆盖统计 |

F3 初版固定输入入口把官方 `binary` 通道错误地断言为严格 `{0,1}`，在第 2 个 train 样本失败；该失败只留下 1 个已派生样本，没有训练或模型评价。代码纠正前已完成全量只读统计。F3 v1.1 在模型训练前固定使用逐通道严格 `>0.5`，恰为 0.5 时记为有效，再对云和影取并集。这个决定对应二值标签含义，不改 F2 样本、10% 筛选、角色或任何模型/效果晋级门槛。

官方评估器处理二值有效掩膜时也使用 `>0.5`；其数据 loader 与评估源代码分别见[官方 loader](https://github.com/Zhou-Hangyu/allclear/blob/main/allclear/dataset.py)和[官方 evaluator](https://github.com/Zhou-Hangyu/allclear/blob/main/allclear/benchmark.py)。这里的输入阈值是为当前已观察到的分数像元恢复第 2/5 波段的二值类别；不是声称复现官方所有 benchmark 流程。

## 结果与限制

**已验证观察：** 在固定阈值 `>0.5` 下，所有 F2 train/development 样本的二值 cloud/shadow 并集均不超过 10%；连续元数据和实际通道均值一致。当前 data pipeline 的后续步骤将使用这一冻结规则。

**仍未知：** 不同 ROI 的分数值来自 COG 构建期间的何种具体重采样参数，当前数据源包和公开代码不足以核实。报告只陈述载荷值和本轮选用的二值恢复规则，不推断上游重采样算法。

**可复核文件：**

- `experiments/phase_f_20261130_v1/f3_mask_semantics_audit_run01/掩膜值审计.json`
- `experiments/phase_f_20261130_v1/f3_mask_semantics_audit_run01/掩膜值审计.csv`
- 外置卷终端记录：`.../phase_f_20261130_allclear_optical_utility_v1/f3_mask_semantics_audit_run01_terminal.txt`

逐样本 CSV SHA-256：`3a7da95ccca2cfd997dbb414a845d6edf621b61f1d9f4f4d42c5b36a4eba91c1`。
