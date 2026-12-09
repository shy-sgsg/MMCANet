# Phase JR3 时间相关性估计修正

## 结论

自身时间均值中心化会令每个像元的残差和严格为零。对独立、可交换日期残差，平均两两相关的理论值是 `−1/(T−1)`。模拟结果与该式的最大差为 `1.51×10⁻⁴`，且残差和最大绝对值为 `1.74×10⁻¹⁴`。历史开发值 `−0.196` 接近 T=6 时的 `−0.2`，说明中心化足以解释该量级的负值；它不证明真实散斑没有时间相关。

## 设计与运行

- 协议：`PHASE-JR3-TEMPORAL-CORRELATION-V1`，SHA-256 `be0adc192eea9e08e0aa9a3fd8fd1e6a04c0a0280c2578196ec2594cc597994c`。
- 时间长度 T=4/6/8/12/24，真实时间功率相关 ρ=0/0.1/0.3/0.6/0.9，纹理 CV=0/0.2/0.5；还包含稳定、10% 阶跃和 10% 线性变化。
- 比较自身均值 C0、独立参考 C1、交叉拟合 C2、真值辅助差分 C3；86,400 行，CPU 墙钟 118.3 秒。
- 未访问真实数据、test 或历史 confirmation；未启动 GLS。

## 方法表现与限制

`mean_pairwise_correlation` 对每一期空间相关矩阵的所有无序时间对求平均。因而 C0/C1/C2 的正确 AR(1) 目标是 `rho_bar_T = sum((T-k)*rho**k)/(T*(T-1)/2)`，不是 lag-1 `rho`；C3 的相邻差分才估计 lag-1。原始 run 的 summary 将四种方法都对 `rho` 计算 bias/RMSE，保留作历史记录，不再用于 C0/C1/C2 的方法优劣解释。对原 86,400 行 CSV 的只读补充重分析后，稳定、纹理 CV=0 子集的 RMSE 为：C0 0.4918、C1 0.2568、C2 0.4761、C3 0.0128。C1 相比 C0/C2 仍较好，但对修正目标的平均偏差为 +0.2234；C2 未改善 C0。C3 使用真值归一化，误差最低只作诊断上界，不是无监督真实数据估计。

因此，JR3 没有给出可直接用于真实日期的可靠相关性估计器，GLS 暂停。需要先找到不使用目标真值、又能处理参考误差共享和真实场景变化的估计方法，再考虑 GLS。

估计量勘误仅重算派生 bias/RMSE，没有重新运行模拟、访问真实数据或修改历史 CSV/manifest。结果和父输入 SHA 记录在[估计量重分析 JSON/逐行 CSV](../../experiments/phase_jr3_temporal_correlation_reanalysis_20261209_v1/jr3_temporal_correlation_reanalysis.json)及[重分析 manifest](../../experiments/phase_jr3_temporal_correlation_reanalysis_20261209_v1/reanalysis_manifest.json)；冻结定义见[重分析协议](../../protocols/mmcanet_phase_j/jr3_temporal_estimand_reanalysis_v1_20261209.json)。

## 可复核产物

- 协议：[JR3 V1](../../protocols/mmcanet_phase_j/jr3_temporal_correlation_v1_20261204.json)
- 汇总：[summary JSON](../../experiments/phase_jr3_temporal_correlation_20261204_v1/jr3_temporal_correlation_summary.json)
- 指标：[metrics CSV](../../experiments/phase_jr3_temporal_correlation_20261204_v1/jr3_temporal_correlation_metrics.csv)
- 运行记录：[manifest](../../experiments/phase_jr3_temporal_correlation_20261204_v1/jr3_run_manifest.json)
