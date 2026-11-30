# F7 生成式方法路线决策

**日期：** 2026-11-30  
**依据：** F1 数值诊断、F2–F6 数据与模型实验，以及既有 C3-A、Phase D、Phase E 决策记录  
**研究范围：** 归一化表示域 SAR noisy pseudo-target；AllClear train/development 角色内的受控 ×2 Optical 效用 screen

## 决定

**停止当前 Flow/DDIM 配置，不追加生成模型训练。** F1 找到了有力的数值失稳机制，但没有证明一种修复后的生成方案能超过确定性重建。多个不同场景和配置中的 Flow/DDIM 结果均为负向；现有证据不足以说明本轮有必要继续消耗 GPU 训练预算。

下一步只推荐一条路线：**先解决新独立 development 数据的来源组、footprint、配对与目标协议，再建立确定性 SAR-only 基线；生成研究暂缓。** 不启动 C3-B，也不改变 C2 v2、C3-A 或其他历史 gate。

## 证据汇总

| 阶段/配置 | 已观察结果 | 决策范围 |
|---|---|---|
| C3-A v3：SAR-only Flow | 单 seed、5 epoch；相对确定性基线 ΔPSNR −3.0724 dB，95% CI [−3.4720, −2.6922]；未达到第二 seed 条件 | 停止该冻结像素域配置；复用 development 上的探索性观察 |
| Phase D：SARptical Flow Bridge | 柏林单城区；相对 SwinIR ΔPSNR −2.6412 dB，95% CI [−2.7286, −2.5647]；背景偏差 8/8 组恶化，高回波护栏 0/8 组可估 | 停止该 bridge 配置；不外推为全部 Flow 无效 |
| Phase E：GT25 残差 DDIM | 相对 EDSR ΔPSNR −19.2125 dB；严重过度离散及端点饱和 | 停止该配置 |
| Phase E：GT25 似然引导 DDIM | 相对 EDSR ΔPSNR −17.4368 dB；重投影与结构表现仍差 | 停止该配置 |
| F1：复核与失稳诊断 | 11 项公式/已知答案检查通过；残差标准差 0.044–0.066，而扩散噪声初始标准差约 1；高噪声端 ε 误差经 `1/sqrt(alpha_bar)` 放大，未裁剪残差标准差达 35.3–37.6，最终约 98.7%–98.9% 像素落在裁剪端点。似然空间求和梯度与硬裁剪饱和进一步造成约 2.99×10⁶ 标准差的首次 `x0` 位移 | 机制证据强；历史原始脚本 SHA 不匹配，故不能称已唯一重现历史根因 |
| F4/F5：确定性 Optical screen | EDSR 主干 SAR-only M1 与匹配 Optical M2 完成 30 epoch 训练；F5 在 160 个未参与 epoch 选择的来源组上完成 8 条件推理 | F5 未通过 Optical 效用主 gate，不构成 Flow 效用或生成分布证据 |

## F5/F6 对路线的补充约束

- F5 的 Matched−M1 组等权 ΔPSNR 为 **+0.03069 dB**，95% bootstrap CI **[+0.02506, +0.03560]**；160 组中 90% 为正，但低于预冻结的 **+0.05 dB** 均值门槛，故总体状态为 `OPTICAL_UTILITY_NOT_SUPPORTED`。其余 12 项门槛通过。
- Matched−Permuted 的均值为 **+0.05353 dB**，95% CI **[+0.03799, +0.07128]**，但中位数仅 **+0.00066 dB**，正向组比例约 59.4%。这只说明本次 screen 的均值对组置换有差异；不证明普遍或可泛化的配对收益，也不能绕过总体 gate。
- F6 中 M1 残差绝对值较大、高频能量较高的组往往有更高的 M2−M1 改进；M1 PSNR 较低的组也更可能出现较大差值。这些是同一 screen 内的描述性相关，不是因果、残差可预测性或生成潜力证据。
- F6 的 `M2 MSE 降低率` 与 ΔPSNR 是由相同误差量构成的严格单调变换，其 Spearman `ρ=1` 仅为代数排序检查，决策中不将其作为独立解释证据。M2 改善与 Optical 边缘的相关区间跨零；未观察到支持“可由 Optical 结构预测误差”的独立证据。
- F5/F6 使用的 160 个来源组属于 AllClear validation 映射的 development screen，不能称独立 test、跨区域泛化或 clean SAR 评价。AllClear 不含 clean SAR ground truth。

## 方法价值判断

**当前 Flow 路线：不值得继续同类训练。** 三个历史配置与 F1 诊断共同显示，现有像素域/残差 Flow-Diffusion 方案在任务指标、散射结构或数值稳定性上没有形成可继续扩展的证据。F1 的数值根因诊断具有方法研究价值，可作为负结果和未来设计约束；它不等于已找到有效修复。

只有同时满足以下条件时，才重新提交一个边界明确的新方案：

1. 获得未用于历史训练/模型选择的新 development cohort，完成来源身份、空间 footprint、SAR–Optical 配对、表示域和许可审计；
2. 在该 cohort 上先验证任务匹配的确定性 SAR-only 基线，并通过预登记残差尺度/可预测性诊断；
3. 明确生成模型要提供的点估计或分布级增量价值，以及对应的可核验评价参照；
4. 预先固定残差参数化、观测项与数值停止条件，仅开展有决策价值的短筛选；
5. 取得与后续阶段相符的单独授权后再训练。

当前授权和证据不满足这些前提。本轮不准备“修复版 Flow”训练，也不依据 F6 子组结果挽救 Optical 或生成路线。

## 产物与复核入口

- [F1 扩散失稳数值诊断](PHASE_F1_DIFFUSION_FAILURE_ROOT_CAUSE_REPORT.md)
- [F2 数据路线资格审查](PHASE_F2_DATA_ROUTE_DECISION_REPORT.md)
- [F3 数据与退化协议](PHASE_F3_DATASET_AND_DEGRADATION_PROTOCOL.md)
- [F4 确定性基线协议](PHASE_F4_BASELINE_PROTOCOL.md)
- [F5 Optical 效用协议](PHASE_F5_OPTICAL_UTILITY_PROTOCOL.md)
- [F6 Optical 信息与残差解释协议](PHASE_F6_OPTICAL_INFORMATIVENESS_PROTOCOL.md)
- 外置运行根目录：`/run/media/shy/C61C9A341C9A200B/Codex_JDSR_runs/phase_f_20261130_allclear_optical_utility_v1/`
