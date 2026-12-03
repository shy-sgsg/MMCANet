# Phase I 强基线、消融与级联筛查结果

## 范围与证据等级

本报告汇总 I4 结构 Screen 与 I5 同生成器 Screen 的描述性比较。输入为归一化 `[0,1]` 合成强度图；屏幕不是独立确认。I4 候选每个一个训练 seed × 7,000 updates；D3 EDSR 40,000 updates × 1 seed；SwinIR 与两种学习级联各 3 seeds × 5,000 updates。每个 Screen 含 512 个基础场景组、L={1,2,3,4,6,8} 和三份固定噪声实现。先在同组内平均噪声副本，统计单位仍为场景组。

## 强基线与传统参考

| 方法 | 训练/处理 | L1 PSNR | L4 PSNR | L1 边缘幅值 MAE | L4 边缘幅值 MAE | L1 亮点 pixel MAE | L4 亮点 pixel MAE |
|---|---|---:|---:|---:|---:|---:|---:|
| Bicubic ×2 | 非学习上采样 | 11.147 | 15.278 | 0.73724 | 0.47456 | 0.29468 | 0.18442 |
| Lee + Bicubic ×2 | 已知 look 的受控 Gamma 强度域 Lee 参考 | 21.191 | 26.274 | 0.14803 | 0.07473 | 0.11612 | 0.07513 |
| C0 EDSR | 7k 单 seed，约 194.8k 参数 | 29.134 | 32.492 | 0.06091 | 0.05499 | 0.09287 | 0.07251 |
| D3 EDSR | 40k 单 seed，8,192 组在线噪声 | **30.557** | **34.090** | **0.05643** | **0.04467** | **0.08679** | **0.06276** |
| SwinIR | 5k × 3 seeds，约 80.6k 参数 | 26.279 ± 0.175 | 29.612 ± 0.103 | 0.06292 ± 0.00063 | 0.06791 ± 0.00064 | 0.10277 ± 0.00074 | 0.08757 ± 0.00103 |
| DN→SR | 5k × 3 seeds，352,642 参数 | 29.437 ± 0.078 | 32.696 ± 0.146 | 0.06527 ± 0.00109 | 0.05968 ± 0.00192 | 0.09529 ± 0.00137 | 0.07858 ± 0.00280 |
| SR→DN | 5k × 3 seeds，352,642 参数 | 29.397 ± 0.035 | 32.708 ± 0.020 | 0.06500 ± 0.00029 | 0.06120 ± 0.00070 | 0.09520 ± 0.00032 | 0.07866 ± 0.00123 |

表内 ± 是各训练 seed 组均值之间的样本标准差，只作描述；D3 与 C0 是单 seed。Lee 使用真实合成 look 参数，是 look-aware 经典参考，不是盲去斑结果。参数和预算不同，不能将此表解释成完全等成本排名。

## 学习级联对强 EDSR 的配对差值

级联 v3 分析以 Screen 场景组作 10,000 次配对 bootstrap，比较期间对三个固定噪声副本先求组内均值。区间条件于级联的三个训练 seed；D3 只有一个 seed，区间不是双向 seed/group 推断。没有多重比较校正，且 Screen 已用于选型。

| 候选−D3 | Look | ΔPSNR dB [95% CI] | Δ边缘幅值 MAE [95% CI] | Δ亮点 pixel MAE [95% CI] |
|---|---:|---:|---:|---:|
| DN→SR | L1 | −1.120 [−1.221, −1.019] | +0.00884 [+0.00716, +0.01060] | +0.00850 [+0.00693, +0.01013] |
| DN→SR | L4 | −1.394 [−1.497, −1.289] | +0.01500 [+0.01254, +0.01762] | +0.01582 [+0.01361, +0.01814] |
| SR→DN | L1 | −1.160 [−1.258, −1.065] | +0.00857 [+0.00690, +0.01027] | +0.00841 [+0.00695, +0.00995] |
| SR→DN | L4 | −1.382 [−1.493, −1.276] | +0.01653 [+0.01388, +0.01936] | +0.01590 [+0.01347, +0.01842] |

两种级联的 Screen 均未显示足以进入独立 A/B Final 的优势，且相对 D3 的 PSNR、边缘幅值及亮点误差同时较差。正式 A/B 规则没有在独立 cohort 上判定。相对 7k C0，级联在 L1/L4 的 PSNR 分别提高约 0.26–0.30/0.20–0.22 dB，但边缘幅值 MAE 和亮点 pixel MAE 上升；级联参数量亦约为 C0 的 1.8 倍。当前 Screen 结果因此不支持晋级级联。

## 消融解释

- I4 中 C0 在所有候选中具有最高 PSNR；多尺度 C1 和双分支 C2 均未呈现稳定收益。
- Oracle 条件 C3 并未在 L1/L4 同时改进 C2，且不具备部署可用的噪声估计输入。
- I5 两种学习级联虽然比低预算 C0 的 PSNR 略高，但结构/亮点护栏更差，并显著落后 D3。
- SwinIR 在当前 5k 预算下低于 D3 约 4.28 dB（L1）和 4.48 dB（L4）；这不等于充分调优后的 SwinIR 上界。
- Screen 失败后没有开启 Final；没有候选被提升为正式复核方法。Final/test 载荷均未访问。

## 运行成本与未纳入的基线

I4 C0–C3 各约193–195k 参数，run elapsed 454.5–965.9 秒，峰值 CUDA 分配约65.7–70.7 MiB。I5 SwinIR 为80,556参数，三个 run 各509–543秒、峰值约219 MiB；两种级联各352,642参数，DN→SR 每 seed 约492–504秒/103 MiB，SR→DN 每 seed约947–1,052秒/231 MiB。`elapsed_s` 是运行记录的总 elapsed，不是统一的模型推理 latency；未取得可靠 MAC/FLOPs 或各模型同批推理基准。

任务书建议在实现与资源允许时补充 SAR-BM3D、DSRKD 等方法。Phase I 本地运行路径没有已核验可执行实现/权重，因此未运行这些方法，也未把论文报告数字当作本地测量。已有的 SAR2SAR 组件在本任务中以两个冻结的学习级联实现参与 Screen；这不是对 DSRKD 的代码复现。

## 可审查产物

- I4：[`i4_screen_analysis_v1`](../../experiments/phase_i_structure_speckle_20261202_run02/runs/i4_screen_analysis_v1/)。
- D3 与经典方法：[`i5_screen_addendum_analysis_v4`](../../experiments/phase_i_structure_speckle_20261202_run02/runs/i5_screen_addendum_analysis_v4/)。
- SwinIR：[`i5_swinir_screen_analysis_v2`](../../experiments/phase_i_structure_speckle_20261202_run02/runs/i5_swinir_screen_analysis_v2/)。
- 级联最终分析：[`i5_cascade_screen_analysis_v3`](../../experiments/phase_i_structure_speckle_20261202_run02/runs/i5_cascade_screen_analysis_v3/)；v1/v2 因源哈希校验范围不全而保留为被替代版本。
- 协议自哈希核验：[Phase I 协议完整性记录](../../experiments/phase_i_structure_speckle_20261202_run02/phase_i_protocol_integrity_audit.json)。一个未被 run evidence 引用的 SwinIR rep01 v1 协议 SHA 不匹配；实际评价及分析绑定 v3。该 v1 保留在本地且不进入 Git。
- 统一 Screen 输入、噪声副本和模型指标源绑定见各分析目录 `analysis_manifest.json` 及冻结协议。checkpoint 不进入 Git。
