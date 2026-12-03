# Phase I 数据规模与训练充分性研究

## 研究问题

I1 比较 512 与 8,192 个独立合成场景，以及固定 Gamma 噪声样本与在线噪声重采样对同一 EDSR 骨干训练的影响；并按预先冻结的 40,000 次更新预算检查末段收敛。

结果属于当前 Phase I 合成全局归一化强度任务。它不证明真实 SAR 泛化，也不构成多 seed 候选晋级证据。

## 冻结设计

训练协议为 [`phase_i_i1_data_convergence_v4_40k.json`](../../protocols/mmcanet_phase_i/phase_i_i1_data_convergence_v4_40k.json)，canonical SHA-256：`0e354ab96cf86751c9867107ad2af216dbb14f77958e3faa256883a025f9c89a`。四个条件使用相同 EDSR 32×8、seed `20261203`、8,192 组 train bank、256 组 Selection、固定 PSF 与 ×2 下采样、L1、Adam、40,000 updates；512 组条件使用同一冻结 train 组子集。在线噪声每次采样重生成；固定噪声条件复用预先保存的 Gamma 实现。Selection 每 500 步评估一次，共 80 次；每次包含 256 个基础组 × L=1/2/4/8，即 1,024 个 group–look 条目。

D0 的首次 40,000 步尝试于 28,500 步收到 SIGTERM；原日志保留。D0 重试使用同 seed、同配置与同输入，完成 40,000 步，并作为主矩阵 D0 记录，不覆盖失败 run。

## 收敛与资源结果

| 条件 | 场景数 | 噪声方案 | 最佳步数 | 最佳 Selection PSNR | 40,000 步 PSNR | 35k→40k PSNR 增量 | 训练耗时 |
|---|---:|---|---:|---:|---:|---:|---:|
| D0 | 512 | 固定 | 32,000 | 28.9332 dB | 28.9084 dB | +0.0312 dB | 2,356.7 s |
| D1 | 512 | 在线重采样 | 31,000 | 29.0369 dB | 29.0219 dB | +0.0168 dB | 2,383.7 s |
| D2 | 8,192 | 固定 | 37,500 | 29.0954 dB | 29.0841 dB | +0.0193 dB | 2,713.5 s |
| D3 | 8,192 | 在线重采样 | 37,000 | 29.0693 dB | 29.0645 dB | +0.0325 dB | 2,405.5 s |

![I1 训练收敛曲线](../../experiments/phase_i_structure_speckle_20261202_run02/runs/i1_convergence_analysis_v2/i1_data_convergence.png)

四个条件在最后 5,000 步的 Selection PSNR 增量均小于冻结的 `0.05 dB` 延长阈值，按 I1 的单 seed 末段规则通过训练预算充分性检查。该检查只说明当前 Selection 指标在 40,000 步附近趋缓；不证明更大预算无收益，也不替代多 seed 稳定性分析。

## 因子对照

各项是同 seed 下的最佳 Selection checkpoint 均值差，没有使用组 bootstrap 推断；Selection 同时参与 checkpoint 选择，因此这些差值属于探索观察。

| 配对 | 最佳 PSNR 差（前者减后者） | 可支持的解释 |
|---|---:|---|
| D1−D0：512 组在线−固定 | +0.1037 dB | 512 组条件下在线重采样与较高的 Selection PSNR 同现 |
| D2−D0：8,192−512 固定噪声 | +0.1621 dB | 固定噪声条件下扩充场景与更高 Selection PSNR 同现 |
| D3−D1：8,192−512 在线噪声 | +0.0323 dB | 在线条件下扩充场景的差值较小 |
| D3−D2：8,192 在线−固定 | −0.0261 dB | 在大场景规模下没有观察到在线重采样的 Selection 优势 |

这组单 seed 结果显示数据规模与噪声方案存在交互迹象：在线重采样在 512 组条件下有正向观察，在 8,192 组条件下则略低于固定噪声。当前证据不足以将其中任一差值推广为稳定效应。后续损失与模型筛选统一采用 8,192 组在线训练，是冻结的探索配置；I1 本身并未证明它优于 8,192 组固定噪声。

## 解释边界与阶段判断

- Selection 组曾用于 checkpoint 选择，以上差异不是独立验证集效应；四个方案只有一个训练 seed。
- D3 为 8,192 组在线条件的 40,000 步运行；末段增益 `0.0325 dB` 通过协议阈值，但不能称为全面收敛或“充分训练到最优”。
- 最佳 Selection PSNR 的排序为 D2、D3、D1、D0；I1 没有独立 Screen 或 Final 结果。
- I1 支持以 40,000 步作为后续统一筛选预算的当前参考，保留数据规模×噪声方案交互为未知；它不解锁历史或正式数据角色。

## 可审查产物

- 汇总表、完整曲线与输入哈希：[`i1_convergence_analysis_v2`](../../experiments/phase_i_structure_speckle_20261202_run02/runs/i1_convergence_analysis_v2/)
- D0–D3 的配置：[`configs/phase_i/i1_v4_40k`](../../configs/phase_i/i1_v4_40k/)
- D0 重试及 D1–D3 运行：[`I1 run02`](../../experiments/phase_i_structure_speckle_20261202_run02/runs/)
- 逐次训练、选择、运行时、checkpoint 哈希及源码快照均保存在各 run 目录的 manifest 与日志中。
- 失败的 D0 首次尝试和 I1 首次分析器失败均保留在独立目录，没有覆盖历史证据。
