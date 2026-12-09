# Phase JR4 含噪参考开发恢复试验

## 结论

已经在授权开发组 S23E015 上实际运行 Bicubic 与 `Lee7 + Bicubic` 两个基线，输入为真实 DE Africa Sentinel-1 RTC VV 线性强度，使用固定 2×2 面积均值下采样；六个 Q 日期分别由八期 A、B 时序均值评价。两组参考均继承历史资格 `FAIL`，所以结果只描述该开发组与该协议下的相对误差，不是真值恢复质量、独立泛化或正式 J4。

## 指标观察

| 方法 / 参考 | PSNR 均值±SD (dB) | SSIM 均值±SD | 梯度幅值 MAE | 平均相对均值偏差 | 亮结构积分相对差 |
|---|---:|---:|---:|---:|---:|
| Bicubic / R1_A | 21.049±0.462 | 0.7086±0.0176 | 0.01723 | +0.00624 | −0.1045 |
| Bicubic / R1_B | 21.148±0.399 | 0.7087±0.0163 | 0.01622 | +0.02881 | −0.0620 |
| Lee7+Bicubic / R1_A | 18.984±0.186 | 0.3711±0.0160 | 0.02885 | +0.00458 | −0.2683 |
| Lee7+Bicubic / R1_B | 19.396±0.171 | 0.3806±0.0177 | 0.02706 | +0.02711 | −0.2335 |

同一参考内的配对 MSE 差定义为 `bicubic − lee7_bicubic`。六个日期均为负：R1_A 平均 −0.000768（SD 0.000091），R1_B 平均 −0.000613（SD 0.000070），方向都偏向 Bicubic。日期来自同一场景组，不能把六日期当作六个独立场景重复。

固定边缘位置 p95 误差：Bicubic 对 R1_A 为 1.375–2.875 像素、对 R1_B 为 1.25–2.125 像素；Lee7+Bicubic 分别为 1.40–2.75 和 1.25–1.50 像素。边缘宽度差也逐日期保留于逐图结果。Lee 滤波提高平坦 ROI ENL 的同时削弱边缘幅值，并在亮结构局部积分上产生更大负偏差；这一权衡与 PSNR/SSIM 的下降同时出现。

## 已知真值的配对参考假设模拟

按固定 seed、5000 次重复、每次 256 像素运行三种参考噪声情形。偏差定义为“同一预测对的 noisy-reference MSE 差 − clean-truth MSE 差”。独立、无偏参考噪声下的平均偏差为 −0.000028，95% trial percentile 区间 [−0.00706, +0.00712]；共享均值偏差参考下为 −0.03005 [−0.04126, −0.01910]；参考噪声与模型 1 预测误差相关时为 −0.06010 [−0.07268, −0.04846]。这验证了配对抵消依赖参考无偏且与预测误差独立的假设；真实 S23E015 的 A/B 参考尚未证明满足这些条件。

模拟协议与结果：[固定真值协议](../../protocols/mmcanet_phase_j/jr4_reference_assumption_simulation_v1_20261209.json)、[结果及 manifest](../../experiments/phase_jr4_reference_assumption_simulation_20261209_v1/jr4_reference_assumption_simulation.json)。该模拟不读取真实 SAR、test 或 confirmation。

![第一个 Q 日期的输入、预测及含噪参考对比](../../experiments/phase_jr_noisy_reference_20261204_v3/jr4_first_q_date_comparison.png)

图像使用冻结的共同显示范围，仅用于观察；不参与指标计算。

## 参考及协议边界

- 真实产品是 RTC VV 线性强度，不是原始 SLC，也未给出 clean SAR 真值。
- R1_A/R1_B 为互不重叠日期集合的均值，但不能据此断定误差独立、无偏或和预测误差条件独立。
- 输入 256×256，LR 128×128，固定 2×2 面积平均；两个方法输出 256×256，无额外后处理。
- 运行约 9.90 秒；未访问评价组、test 或历史 confirmation；正式 J4 状态未改。

## 可复核产物

- 协议：[JR4 V1](../../protocols/mmcanet_phase_j/jr4_development_noisy_reference_pilot_v1_20261204.json)
- 汇总：[summary JSON](../../experiments/phase_jr_noisy_reference_20261204_v3/jr4_pilot_summary.json)
- 逐图指标：[metrics CSV](../../experiments/phase_jr_noisy_reference_20261204_v3/jr4_per_image_metrics.csv)
- 配对 MSE：[CSV](../../experiments/phase_jr_noisy_reference_20261204_v3/jr4_paired_mse_differences.csv)
- 运行记录：[manifest](../../experiments/phase_jr_noisy_reference_20261204_v3/jr4_run_manifest.json)
- 清单字段勘误：[JR4 manifest erratum](../../protocols/mmcanet_phase_j/jr4_run_manifest_erratum_v1_20261209.json)。原 v3 manifest 的 `command` 错写为 v1 硬编码路径，不能据其恢复真实 CLI 命令；原 manifest 保留不改。
