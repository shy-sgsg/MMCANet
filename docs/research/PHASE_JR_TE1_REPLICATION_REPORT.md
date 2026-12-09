# Phase JR6 TE1 独立复核报告

## 结论

冻结的三 seed 独立训练与一次性 Screen 已完成。TE1 没有取得预登记的结构保真增益，整体 gate 为 `FAIL`：边缘幅值 MAE 相对恶化 0.236%，三个 seed 均同向；PSNR 非劣要求通过，但 6 项非劣护栏中只有 2 项通过。N1（TE1）及依赖它的组合不晋级，也不基于该 Screen 追加训练或重跑评价。

## 训练和评价设计

- 训练协议：`PHASE-JR6-TE1-INDEPENDENT-REPLICATION-V1R2`，SHA-256 `a3563632340b0da4e3923d5fd0e61ef3e487f16b185abe1e899e6477e7ef6052`。
- M0 为 `L1`，M1 为 `L1 + 0.05 × TE1 edge loss`；使用相同 EDSR（194,817 参数）、数据、优化设置、选择规则与 40,000 updates。
- 训练 seed：`202612041`、`202612042`、`202612043`。训练集 8,192 组，Selection 256 组；Screen 为同生成器 512 组及第二生成器 512 组。
- Screen 协议 SHA-256 `5563a46c7d053351d6a83cadcb7308b821b9a5cc743786c46ac0dbcedb306a4f`；运行时采用的 V1R1 访问边界修订 SHA-256 `e101aedbc29735935e73b8ee594c14c4e3e73fbcab8312dcf8eb2a272f3adaa8`。
- 唯一 Screen 于 `2026-12-09T02:36:29Z` 完成，共 30,720 行；CUDA、batch32，耗时 544.65 秒，峰值分配 173,803,008 字节，峰值保留 245,366,784 字节。Screen manifest 标记 test 与历史 confirmation 均未访问、未使用。

## Screen 结果

主要边缘幅值 MAE 越低越好。M1−M0 为正表示误差变大。

| 指标 | M0 | M1 | M1−M0 或相对改善 | 95% 区间 | 冻结判定 |
|---|---:|---:|---:|---:|---|
| 边缘幅值 MAE（主要指标） | 0.043521 | 0.043624 | +0.0001026；相对改善 −0.236% | 相对改善 [−0.345%, −0.125%] | 失败；三 seed 同向恶化 |
| PSNR (dB) | 32.70832 | 32.71265 | +0.00433 dB | Δ [ +0.00023, +0.00844 ] dB | 非劣通过（下限 −0.05 dB） |
| 亮结构局部积分绝对相对误差 | 0.136535 | 0.137287 | +0.000752 | Δ [ +0.000453, +0.001052 ] | 非劣护栏失败 |
| 亮结构峰值绝对误差 | 0.133204 | 0.133739 | +0.000535 | Δ [ +0.000350, +0.000717 ] | 非劣护栏失败 |
| 亮点像素 MAE | 0.067357 | 0.067362 | +0.0000042 | Δ [ −0.0000673, +0.0000732 ] | 非劣护栏未通过 |
| 虚假亮结构率 | 0.008920 | 0.008940 | +0.0000204 | Δ [ −0.0000231, +0.0000628 ] | 非劣护栏未通过 |
| 平坦区残差噪声能量 | 2.120×10⁻⁶ | 1.909×10⁻⁶ | 相对改善 9.939% | [9.356%, 10.526%] | 通过 |
| 残差高频能量 | 6.114×10⁻⁶ | 5.774×10⁻⁶ | 相对改善 5.559% | [5.209%, 5.929%] | 通过 |

护栏判定是冻结的非劣规则。亮点像素 MAE 与虚假亮结构率的区间包含零，因此不把它们写成已确认的恶化；它们仍未达到预登记非劣要求。亮结构积分和峰值误差的区间则整体为正。主要边缘指标未改善，故即使 PSNR 与平坦区噪声指标有小幅改善，也不满足整体晋级条件。

## 训练资源与运行记录

六条训练的 `runtime.json.elapsed_s` 合计 161,665.59 秒（44.91 小时；该字段是运行记录 elapsed，不等同于纯 GPU kernel 时间）。单条峰值分配约 243–250 MiB；每个模型参数量 194,817。固定 batch32。batch64 预检吞吐约提高 7.1%，低于协议采用门槛 10%，故没有改动本轮并行度。

### Screen 后分层重分析

独立复核发现原聚合 bootstrap 未按冻结 `screen_role` 保持生成器分层。未读取 Screen 输入、未推理或重跑 Screen；仅从原始逐组 CSV 对完整 group cluster 在两个 generator role 内分别重采样，并保留每组所有 noise/look 配对。原 Screen 决策、逐组 CSV、配对汇总 CSV 与 manifest 均保持原字节。修正后的主要相对改善区间为 [−0.345%, −0.125%]，仍低于 10% 门槛；PSNR 下界 +0.00023 dB、非劣通过；误差护栏仍为 2/6 通过，总体 `FAIL` 不变。详见[重分析协议](../../protocols/mmcanet_phase_j/jr6_screen_stratified_reanalysis_v1_20261209.json)、[结果](../../experiments/phase_jr6_screen_reanalysis_20261209_v1/jr6_screen_stratified_reanalysis.json)与[重分析 manifest](../../experiments/phase_jr6_screen_reanalysis_20261209_v1/reanalysis_manifest.json)。

复核另加入了亮点指标适用性检查：只有冻结场景元数据 `bright_regions` 为空时，`bright_peak_abs_error` 与 `bright_local_integral_absolute_relative_error` 可共同为空；其余指标缺失即失败。六个训练 manifest 现需绑定当前 `data_manifest.json` SHA，防止用其他数据清单下的 checkpoint 开 Screen。

## 可复核证据

- Screen 决策 SHA-256：`298ad48e56b99679ed185f157042f964d929752485a5b1450baff6eca3c08489`。
- 配对汇总 SHA-256：`3e6a6d1eaa5d805fbf2bf81ce12a0fd89539c5db136d2bc213e03bd1825ca329`。
- 逐组指标 SHA-256：`4d07ad52ce2e9af5862ea5d2b42b85f26b20bea56fdf93fe546725cb2bbb85d6`。
- Screen input manifest SHA-256：`94dbbe4611622b5da4f88725e652e745d09777e0f7e997f65dee88507e9d3f87`。
- 运行目录：`experiments/phase_jr_te1_replication_20261204_v1/screen_evaluation_v1/`；训练 run 位于同一实验根下的 `runs_v1r2/`。输出、数组与 checkpoint 保存在本地忽略目录，不提交 Git。

运行 manifest 记录的 `scripts/phase_jr6_screen.py` 源码 SHA-256 为 `55bf0c096358200effd7b3c3ef90e609bb971b20f75c730ddfb74e1777f3e3f2`。Screen 完成后，对该脚本仅做路径归一化修复：将相对 `--output-root` 先转成绝对路径，再执行仓库边界检查。它不改变 Screen 输入、模型、指标或聚合；本次成功 Screen 使用默认绝对输出根目录。对应回归测试先复现相对路径报错，再在修复后通过。该源码时间差显式保留，不把运行时 SHA 误称为当前文件 SHA。

## 解释边界

结果适用于这次冻结的程序生成表示域数据及预登记 Screen。它不说明 TE1 在真实定标 SAR 产品上的表现，也不改变 Phase I 历史结果或其他研究 gate。旧 Phase I 单 seed Selection 中 TE1 的 PSNR +0.2253 dB 只是提出独立复核的依据；当前新 cohort 的 Screen 未确认该信号。
