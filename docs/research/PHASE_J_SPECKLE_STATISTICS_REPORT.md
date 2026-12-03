# Phase J 真实 SAR 散斑统计报告

## 数据域与解释边界

本轮新数据来自 Digital Earth Africa `s1_rtc` Sentinel-1 RTC 产品。官方规格将 `VV` 定义为线性后向散射强度 `float32`，将 `MASK` 值 1 定义为有效像元、值 2 定义为雷达阴影/近阴影无效像元；产品像元间隔为 0.0002 度、CRS 为 EPSG:4326，产品约 20 m 空间分辨率。本文保留该官方产品域，不把它称为原生 SLC，也不把低散斑时序平均称为 clean ground truth。[Digital Earth Africa Sentinel-1 产品规格](https://docs.digitalearthafrica.org/en/latest/data_specs/Sentinel-1_specs.html)

本报告中的五个 V2 完整 Q 组共含 40 个独立日期窗口。每组 Q-only 选择 3 个 32×32 空间低异质候选 ROI，共 120 个“ROI×日期”ENL 和空间 lag 统计。所有 ROI 在时间等效性门槛上失败，因此这些统计是候选区描述性结果，不能解释为已确认同质地表的真实 ENL。

## V2 候选 ROI 的散斑统计

| 冻结组 | 3 个候选 ROI 的 ENL 中位数范围 | 合并中位数 ENL | lag-1 行相关中位数 | lag-1 列相关中位数 | Gamma 矩估计 KS 距离中位数 |
|---|---:|---:|---:|---:|---:|
| Tanzania_natural | 5.86–12.07 | 9.61 | 0.479 | 0.398 | 0.0287 |
| Namibia_arid | 10.78–14.04 | 11.83 | 0.432 | 0.488 | 0.0238 |
| Kenya_inland | 5.82–11.31 | 8.63 | 0.497 | 0.482 | 0.0279 |
| Ethiopia_inland | 1.96–10.66 | 6.01 | 0.540 | 0.591 | 0.0573 |
| Senegal_inland | 3.94–7.32 | 5.09 | 0.494 | 0.463 | 0.0333 |
| **合计** | **1.96–14.04** | **8.54** | **0.484** | **0.482** | **0.0294** |

ENL 按每个 32×32 候选 ROI、每个日期计算 `mean²/sample_variance`。Gamma KS 距离用同一 ROI 的矩估计 shape 与 scale，只作描述性拟合差异，不报告独立像素假设下的显著性，因为窗口存在明显空间相关。逐组、逐 ROI、逐日期数值见 [Q-only 统计与资格结果](../../experiments/phase_j_real_sar_reference_pilot_20261203/q_analysis_v1.json)。

## V3 通过 Q 门的开发组与固定下采样

V3 只有开发组 S23E015 通过 Q 稳定性门。其三个 Q 选定 ROI 共 18 个“ROI×日期”统计的 ENL 中位数为 7.36，范围 5.61–8.99；lag-1 行/列空间相关中位数分别为 0.569/0.605；矩估计 Gamma KS 距离中位数为 0.0415。由于三个 ROI 均通过 Q 时间等效检验，这些统计比 V2 更有资格解释为稳定候选区的描述性噪声统计，但仍仅代表一个开发地理组，不是独立评价结果。

固定的 2×2 线性强度面积平均作用于每期 Q 图像后，18 个 ROI×日期的 HR ENL 中位数为 7.36，LR ENL 中位数为 11.32，中位数增益为 1.53 倍。低/中/高强度 ROI 的增益中位数分别为 1.50、1.66、1.50；单次统计范围为 1.44–1.73。LR ROI 只有 16×16 像元，且 HR 像素 lag-1 相关约 0.57–0.61；因此该数值只作产品域描述，不能解释为独立 Gamma 视数、去斑质量或相对 clean truth 的误差。[逐 ROI/日期记录](../../experiments/phase_j_real_sar_reference_pilot_20261203/speckle_downsample_v3.csv)与[机器汇总](../../experiments/phase_j_real_sar_reference_pilot_20261203/speckle_downsample_v3.json)保留了完整数值。

V3 两个独立评价组 S31E020、S32E024 的稳定覆盖均为 0%，时间等效 ROI 为 0/3；它们没有进入散斑汇总，也没有读取其 A/B/I。仅一个开发组通过 Q，尚不足以支持跨地理组的真实 RTC 散斑结论。

V4 两个冻结评价组各有 1 个 Q 窗口超时，均未满足完整 Q 成员条件；按冻结规则没有计算时间稳定性或 ROI 散斑统计，也没有读取其 A/B/I。V4 部分 Q 数组与错误记录保留在 checkpoint/cache 中，不纳入 ENL 或 Gamma 汇总。整个 Phase J 共得到 75 个完整 Q VV/MASK 窗口；仅 V3 的 6 期开发 Q 序列通过稳定门并用于本节的合格候选区描述统计。

## 与独立 Gamma 散斑模拟的差异

Phase J 独立强度 Gamma 模拟满足均值为 1、方差为 `1/L` 的设定；在单视情况下归一化强度方差为 1，空间独立生成时相邻像元相关应近于 0。V2 候选 ROI 的 ENL 中位数为 5.09–11.83，lag-1 空间相关中位数约为 0.40–0.59。这显示 DE Africa RTC 影像的有效噪声场不能直接等同于独立同分布 Gamma 乘性噪声。观测差异可同时包含多视处理、重采样、滤波和真实亚像元纹理，不能仅凭 ENL 反推出传感器视数。

五组中 Gamma 矩拟合的 KS 距离中位数为 0.024–0.057。该值与所选候选 ROI、时间变化和空间相关同时有关；它不足以证明 RTC 残差服从或不服从一个独立 Gamma 模型。后续训练退化应至少覆盖实测的空间相关与观测间辐射变化，不能只用单参数 i.i.d. Gamma 作为真实数据代理。

## 时间变化与参考资格

五个完整 V2 组的每期 MASK 和 finite VV 覆盖均为 100%，配准估计最大平移 0.247 像元，满足各自数据有效性和 0.5 像元配准门槛。但时间等效区间未全部落入 ±10%，稳定覆盖仅为 0–6.25%，低于 70% 要求；因此没有 V2 组通过 Q 阶段。缺少 Q 阶段资格后未读取这些组的 A/B/I。

这意味着本轮不能报告“4、8、11 期双参考 ENL 增益”，也不能用候选 ROI 的 ENL 代替参考 ENL。短跨度 V3 的 Q 结果见真实数据报告；只有其 Q 阶段通过后，才会构建独立 A/B 参考并计算参考增益。

## 可复现产物

- [独立 Gamma 与变化模拟逐场景 CSV](../../experiments/phase_j_real_sar_reference_pilot_20261203/simulation_metrics.csv)
- [V2 Q 窗口归档](../../experiments/phase_j_real_sar_reference_pilot_20261203/q_windows.npz)
- [V2 获取清单与数组 SHA-256](../../experiments/phase_j_real_sar_reference_pilot_20261203/q_ingest_manifest_v2.json)
- [V2 Q-only 资格、配准、ROI 与统计清单](../../experiments/phase_j_real_sar_reference_pilot_20261203/q_analysis_v1.json)
- [V3 Q-only 资格、配准、ROI 与统计清单](../../experiments/phase_j_real_sar_reference_pilot_20261203/q_analysis_v3.json)
- [V3 固定 2×2 面积平均逐 ROI/日期统计](../../experiments/phase_j_real_sar_reference_pilot_20261203/speckle_downsample_v3.csv)
- [V4 Q 超时与部分读取记录](../../experiments/phase_j_real_sar_reference_pilot_20261203/q_acquisition_checkpoint_v4.json)

## 判断

H-J2 得到有限支持：真实 RTC 候选区显示出比独立 Gamma 噪声更强的空间相关，并且 Q 时序发现了显著的区域级变化风险。V3 的一个 Q 稳定开发组上，多时相参考有降低散斑的观察，但 ENL 点估计未达到 1.5 门；V2/V3 评价组未过 Q 门，V4 两组因成员缺失而无法判断。当前没有跨地理组散斑结论，也没有任何独立评价组通过完整参考资格。
