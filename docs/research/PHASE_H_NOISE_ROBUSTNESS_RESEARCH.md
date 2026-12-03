# Phase H4：强噪声恢复与退化适应结果

**协议：** `phase_h_noise_adaptation_v1_cuda`<br>
**协议 SHA-256：** `1ef2aa13f61c630aeda3562e7835af0db56bcd70e97da94495515cedff684cbb`<br>
**范围：** EDSR-Joint 确定性基线；新 namespace 三 seed；每条件 5,000 updates；归一化合成强度 ×2。<br>
**判定：** L1 专项与 mixed-noise 训练的 PSNR 提升均未满足完整结构/亮点护栏；mixed-noise 的 L4 retention 失败。没有进入后续自适应模块训练。

## 预登记条件与资源

| 条件 | 训练噪声 | 评价噪声 | 含义 |
|---|---|---|---|
| A | L4 only | L4 | 同分布主基线 |
| B | L4 only | L1 | 噪声分布外推压力 |
| C | L1 only | L1 | L1 专项训练；与 A 比较诊断训练分布错配 |
| D | L1/L4 等概率混合 | L1、L4 | 主 mixed-noise 适应候选；D−A@L1 为主对比 |

采用 3 个全新训练 seed `20261221`、`20261222`、`20261223`。train/selection/diagnostic/evaluation 分别使用 512/64/64/128 个全新 group，ID 范围 300000–300767；不复用 H1 或 Phase G evaluation 组。九个 regime×seed checkpoint 均冻结后才一次性打开评价。RTX 3050 Laptop 4 GB、PyTorch 2.8.0+cu128、CUDA 12.8；确定性算法开启、TF32 关闭。9 条轨迹各完成 5,000 更新；H4 全程墙钟 1,560 秒（26.0 分钟），低于冻结 14,400 秒预算。

H4 前后检查了项目根分区与 `/tmp`：`df -h` 显示根分区可用空间约 43→44 GiB，`/tmp` 约 2.9→2.8 GiB（显示值按 GiB 取整）。本轮未清理训练日志、结果、审计材料或 checkpoint；checkpoint 保留在本地并由 run 内 `.gitignore` 排除 Git。

## 结果

各绝对 PSNR 均为 3 seeds × 128 groups 汇总的 group-row 平均；对比区间为预登记的 10,000 次双向 seed/group percentile bootstrap。差值为前者减后者。

| 训练条件 | 评价条件 | group-row 平均 PSNR (dB) |
|---|---|---:|
| A：L4 only | L4 | 23.7618 |
| B：L4 only | L1 | 19.5951 |
| C：L1 only | L1 | 21.1363 |
| D：mixed equal | L1 | 21.1409 |
| D：mixed equal | L4 | 23.3339 |

| 预登记对比 | ΔPSNR 均值 (95% CI), dB | 关键结构/亮点护栏 | 完整判定 |
|---|---:|---|---|
| C−A @ L1（训练噪声错配，次要） | +1.5412 [ +1.3159, +1.7591 ] | edge-strength 绝对比值偏差上界 +0.33048；亮点绝对平均偏差上界 +0.05846；亮点 pixel MAE 上界 +0.04603；均超冻结限值 | `training_noise_mismatch_supported=false` |
| D−A @ L1（mixed 主对比） | +1.5458 [ +1.3579, +1.7313 ] | edge-strength 上界 +0.29216；亮点绝对平均偏差上界 +0.04687；亮点 pixel MAE 上界 +0.03503；均失败。SSIM、edge correlation、flat/background MAE 护栏通过 | `mixed_training_l1_gain_supported=false` |
| D−A @ L4（L4 retention） | −0.4280 [ −0.5642, −0.3083 ] | SSIM 下界 −0.01411、edge correlation 下界 −0.03223、edge-strength 上界 +0.07689、亮点绝对偏差上界 +0.02845、亮点 pixel MAE 上界 +0.02234 均失败 | `mixed_training_l4_retention_supported=false` |

H4 机器决策和独立复算均为三个布尔结论 `false`。`D−A@L1` 的 PSNR 平均和区间明显为正，但不满足复合 gate；不能将 PSNR 收益单独写成“强噪声鲁棒”。`C−A@L1` 同样显著提升 PSNR，说明在本受控合成 EDSR 设置里，L4 训练带来的 L1 PSNR 损失有相当部分与训练噪声分布错配有关。与此同时，L1 专项和混合训练都未保住高强度结构；D 还造成明显 L4 损失。因此证据不支持“仅加入 mixed training 即可解决强噪声恢复”。

## 独立复核与访问边界

[独立审计 v3](../../experiments/phase_h_sar_jdsr_20261202/evidence/h4_noise_adaptation_20261202_cuda_v1/h4_independent_audit_v3.json)状态 `PASS`：1,920 条逐组评价键完整唯一，9 个选定 checkpoint SHA 与 freeze manifest 一致，评价开门计数为 1；输入/掩膜 manifest 精确覆盖 128 组×2 looks；源码指纹与运行记录一致。审计还要求协议 SHA 与 canonical 冻结值一致，并独立复算双向 bootstrap 和三个完整 gate。原 v2 审计保留不覆盖。审查修复时，将 `phase_h_noise.py` 原始字节按运行记录 SHA 补存到 `source_snapshot/`，并由 snapshot manifest 标记为运行后补存；结果、门槛和评价数据未改动。`PASS` 只表示审计/复算有效，不表示候选通过。

`test_set_accessed=false`、`test_set_used=false`、历史受保护 confirmation/screen payload flags 均为 false；H1 评价组未复用。统计、训练记录和协议位于[H4 evidence package](../../experiments/phase_h_sar_jdsr_20261202/evidence/h4_noise_adaptation_20261202_cuda_v1/)。

## 是否追加轻量自适应模块

本轮不继续训练新模块。L1-only 专项训练已使模型专门适配 L1，但与 mixed-noise 一样仍未通过 edge-strength 和亮点偏差护栏；mixed-noise 又没有保持 L4 质量。现有对照无法支持“缺一个噪声标签输入”是结构/亮点失败的根因。此时追加条件通道或新门控会把可见失败转成新假设，无法由本轮结果区分目标函数、输出平滑、数据支撑或架构因素。若以后研究，需独立冻结新协议、全新组及单因素控制；当前 H4 按证据停止。

## 解释边界

这些结果只适用于新生成的 normalized synthetic intensity、固定 PSF/面积下采样和 `Gamma(L, rate=L)` 表示域退化。`L` 是受控合成分布参数，不等于真实 SAR 的实测 ENL 或产品视数；参考仍是合成 noisy pseudo-target。不能外推到 Sentinel-1 真实产品、任意网络或真实去斑质量。

## 运行后源码快照补充（2026-12-02）

SwinIR 补充为扩展 `phase_h_data.py` 的 evaluation ID 范围后，H4 的源码哈希审计不再能从当前源文件验证原运行字节。已从与 H4 `source_hashes.json` 中 `b18029ac30349bd29454f42c25d26804df08073387d03a772c5f54c056634aa1` 完全匹配的 H1 源快照补存原 H4 数据模块字节，并更新 H4 `source_snapshot_manifest.json`。H4 audit v4 随后重新通过，完整重算 1,920 行和原三个 `false` 决策。该补存未修改 H4 训练、评价、指标或 gate；原 audit v3 保留。

## 追加语义勘误（2026-12-02，Phase I I0 代码核验）

H4 历史叙述中将训练参考称为“noisy pseudo-target”不符合实际生成代码。`make_h4_sample` 先生成并归一化已知的合成潜在强度场 `reference`，随后计算 `clean_lr = A(reference)`，最后仅在 LR 观测上乘以 `Gamma(L, rate=L)` 散斑：`observation = clean_lr * speckle`。H4 主训练中的 `x` 目标对应该合成 reference；它不是从真实 SAR 获取的 clean ground truth。独立的 HR-speckle 诊断条件也不能改写 H4 主训练监督目标的定义。

本勘误只纠正术语与观测链描述；保留本报告此前文本、H4 原协议、逐组结果、checkpoint、独立审计和三个 `false` 机器决策，不重判 gate。实现依据见[`phase_h_noise.py`](../../experiments/phase_h_sar_jdsr_20261202/phase_h_noise.py) 中的 `make_h4_sample`；正式运行源码快照保存在[H4 evidence package](../../experiments/phase_h_sar_jdsr_20261202/evidence/h4_noise_adaptation_20261202_cuda_v1/source_snapshot/)。
