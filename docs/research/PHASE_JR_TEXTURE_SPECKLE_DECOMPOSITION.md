# Phase JR2 地物纹理与散斑方差分解

## 结论

在已知真值的受控乘性噪声模拟中，固有纹理使空间方差存在下限，从而限制空间 ENL 增益的上限。时序平均确实可以降低按潜在真值归一化后的散斑方差，但空间 ENL 的改善会被纹理项压住。因此，“空间 ENL 增益不足”与“时序平均没有降低散斑”不是同一结论。该机制在本轮模拟得到支持；它尚未被验证为 S23E015 历史资格失败的主要原因。

## 设计与运行

- 协议：`PHASE-JR2-TEXTURE-SPECKLE-DECOMPOSITION-V1`，SHA-256 `72f418a17d4ac94623077640918aea87c415fd1a0485a432c987bd204ee95880`。
- 64×64 已知潜在强度图；纹理 CV 0–0.50、looks 1/2/4/8/16/32、参考期数 1/2/4/8/11/16/24；包含时间相关、空间相关及其联合条件。
- 比较 S0 空间方差、S1 日期差、S2 双参考差、S3 已知真值辅助分解；总计 17,640 行，墙钟 156.4 秒。
- 未读取 S23E015、test 或历史 confirmation 载荷；无真实数据访问。

## 估计器观察

各噪声条件的平均绝对偏差如下，数值为模拟场景平均，不能当作真实 RTC 估计精度：

| 噪声条件 | S1 日期差 | S2 独立双参考 | S2 同序列相关参考 | S3 真值辅助 |
|---|---:|---:|---:|---:|
| 独立 | 0.00954 | 0.00247 | 0.00243 | 0.00122 |
| 时间相关 ρ=0.3 | 0.09673 | 0.00231 | 0.02201 | 0.00625 |
| 时间相关 ρ=0.6 | 0.19504 | 0.00193 | 0.05903 | 0.01932 |
| 空间相关 σ=1 | 0.01511 | 0.00446 | 0.00421 | 0.00320 |
| 时间 ρ=0.3 + 空间 σ=1 | 0.09839 | 0.00421 | 0.02300 | 0.00730 |

S1 与 S2 在模拟中都按潜在真值归一化，因此其误差估计不是无需真值的实际在线估计量；S2 独立双参考的 0.00247 是这一真值归一化模拟条件下的偏差。日期差估计对时间相关和时间变化敏感；共享同一相关序列的双参考差也会低估方差。独立双参考在这些模拟条件下偏差较小，但真实数据中时间独立、共同辐射偏差和配准误差仍未经校准。S3 明确使用潜在真值，不能作为真实场景可直接部署的方法。

## 对 S23E015 的解释边界

JR2 合成模拟运行本身未访问该组像元，因此单靠模拟结果不能回答其 ENL 门失败“主要由纹理导致”。能支持的结论仅是：在受控模型里，纹理足以限制空间 ENL 增益；该机制需要与下方独立的单组开发描述诊断一同解释。历史资格状态保持 `FAIL`。

## S23E015 单组开发描述诊断

随后按独立冻结的 JR2.3 描述协议读取既有 S23E015 development Q/A/B 归档；在读像元前，Q、A/B、reference-product 与 date-freeze manifest/archive SHA 均与原始清单一致。NPZ 将 A/B/I 存在同一个时序数组中，因此读取 `S23E015_vv` 时 I 像元也随整个数组解码；I 没有进入 A/B 指标，但 v1 误把 I 的 mask 和有限性纳入共同支持，违反协议的“I excluded”定义。旧 v1 输出未改写，已追加[运行后偏差说明](../../experiments/phase_jr2_s23e015_texture_diagnostic_20261207_v1/jr2_s23e015_postrun_access_amendment.json)并由 v1r1 取代。修订版仅对 Q 与 A/B mask/有限性求交，明确标记 I 数组随堆叠归档解码、但其像元值不参与支持或指标。v1 与 v1r1 的 66 行成员表和 12 行参考期数表 SHA 相同；本次归档中 I mask/像元均有效有限，所以纠正后支持仍为 65,536。未访问 test 或历史 confirmation。

| 固定 ROI | A/B 归一化 RMS spread 比值（n=8 相对 n=1） | A 空间 ENL 增益（n=8） | B 空间 ENL 增益（n=8） | n=8 A/B 均值相对差 |
|---|---:|---:|---:|---:|
| low | 0.685 | 1.345 | 1.285 | 1.91% |
| mid | 0.504 | 1.513 | 1.588 | 1.32% |
| high | 0.545 | 1.252 | 1.258 | 4.89% |

随着参考期数从 1 增至 8，三个 ROI 的 A/B split spread proxy 均下降；空间 ENL 增益在 n=4 到 n=8 间趋于平缓，尤其 low/high ROI。Q 六期 ROI 均值相对 pooled A/B 均值的范围分别为 low −3.43% 至 +6.86%、mid −3.20% 至 +6.85%、high −4.27% 至 +6.24%。这些是一组场景和固定 ROI 的描述量，符合“时序平均降低参考差异，但空间 ENL 留有残差”的观察；并不能把残差认定为固有纹理，也不能排除日期相关、场景变化或 RTC 产品处理的影响。S23E015 的历史资格失败仍是 `FAIL`，没有做因果归因或门槛晋级。

最终解释以[JR2.3 V1R1 协议](../../protocols/mmcanet_phase_j/jr2_s23e015_real_diagnostic_v1r1_20261207.json)、[V1R1 摘要](../../experiments/phase_jr2_s23e015_texture_diagnostic_20261207_v1r1/jr2_s23e015_summary.json)、[逐成员指标](../../experiments/phase_jr2_s23e015_texture_diagnostic_20261207_v1r1/jr2_s23e015_member_metrics.csv)、[参考期数指标](../../experiments/phase_jr2_s23e015_texture_diagnostic_20261207_v1r1/jr2_s23e015_reference_period_metrics.csv)及[运行 manifest](../../experiments/phase_jr2_s23e015_texture_diagnostic_20261207_v1r1/jr2_s23e015_run_manifest.json)为准。旧 V1 协议及运行产物保留作审计记录。

## 可复核产物

- 协议：[JR2 V1](../../protocols/mmcanet_phase_j/jr2_texture_speckle_decomposition_v1_20261204.json)
- 汇总：[summary JSON](../../experiments/phase_jr2_texture_speckle_20261204_v1/jr2_texture_speckle_summary.json)
- 指标：[metrics CSV](../../experiments/phase_jr2_texture_speckle_20261204_v1/jr2_texture_speckle_metrics.csv)
- 图：[理论 ENL](../../experiments/phase_jr2_texture_speckle_20261204_v1/jr2_theoretical_enl_gain_heatmap.png)、[实测 ENL](../../experiments/phase_jr2_texture_speckle_20261204_v1/jr2_measured_enl_gain_heatmap.png)、[真实噪声方差衰减](../../experiments/phase_jr2_texture_speckle_20261204_v1/jr2_true_speckle_variance_heatmap.png)
