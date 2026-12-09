# Phase JR1 统计资格验证

## 结论

冻结的 JR1 V2 核心模拟已经完成。M2 在预定的 20% 阶跃变化上有较高检出率，但其场景级误拒率单侧 95% 上界为 0.05184，略高于 0.05 门槛，因此状态是 `UNCERTAIN`，不能宣称已通过校准。M1 的误拒率上界为 0.03831，但跨 looks 平均检出率只有 0.3757，未达到冻结的 0.8 目标。M4 的场景状态率可由已保存 CSV 重建，但预期的 `jr1_m4_roi_sensitivity_v2.json` 在原运行目录中缺失；CSV 也没有空间 ROI 真值标签或覆盖清单，因此空间稳定区识别准确率和有效覆盖率仍不可计算，M4 不构成合格真实组资格器。

## 设计与运行

- 协议：`PHASE-JR1-CORE-M0-M1-M2-M4-V2`，SHA-256 `5ec58978ac273c4ceaf6cfbf1d044fa37b5a955ed22d29a0d3cdafcfa1edf137`。
- 使用 3,500 个校准场景、1,400 个稳定 holdout、1,400 个 20% 阶跃 holdout，以及 3,150 个冻结压力场景；V2 与此前 V1 的 seed 交集为 0。
- 结果共 9,450 行；4 个 worker，CPU 墙钟 1,689.2 秒，最大子进程 RSS 约 127 MiB。性能预检使用另 10 个训练侧场景，不用于推断。
- M3 只做成本诊断，不进入本轮校准/比较：单场景统计约 271 CPU 秒，1,344,000 次 ROI bootstrap 会使完整方案超出当前预算。
- test 与历史 confirmation 载荷未访问。

## 指标解释

| 方法 | 稳定场景误拒率结果 | 20% 阶跃变化检出 | 判定 |
|---|---:|---:|---|
| M1 | 最大单侧 95% 误拒上界 0.03831 | looks 平均点估计 0.37571 | 误拒控制有信号，功效不足 |
| M2 | 最大单侧 95% 误拒上界 0.05184 | looks 平均点估计 1.0 | 接近但未达到误拒门槛，`UNCERTAIN` |
| M4 | 32-look 稳定 PASS 率 1.0（200/200；单侧 95% 下界 0.9851）；20% 阶跃 FAIL 率 0.73（146/200；区间 [0.6735, 0.7813]） | 4-look 稳定 PASS 率 0.995（199/200），20% 阶跃 FAIL 率 0.70（140/200；区间 [0.6422, 0.7533]）；1-look 稳定 PASS 率 0、阶跃 FAIL 率 1.0 | 场景级状态率有区分信号，但缺少空间 ROI 真值/覆盖，资格分析不完整 |

M4 的场景状态率随 looks 显著变化：4-look 稳定 PASS 为 199/200，20% 阶跃 FAIL 为 140/200；32-look 分别为 200/200 与 146/200。注意 `step20` 的 `PASS` 是变化场景被误作等效，`FAIL` 才是检出变化，原先把 32-look 的 0.27 PASS 率误写成 FAIL 率，现已更正。重分析仅从场景级 CSV 计算单侧 95% 精确 Clopper–Pearson 区间；没有逐 ROI 真值和覆盖记录，不能据场景状态替代空间识别准确率或有效稳定区域覆盖率，也不能据此宣称 M4 通过。

## 对真实数据的含义

M2 当前不能用于确认独立真实组；M4 也未获得可直接应用的资格。JR5 新组若通过像素覆盖检查，仍只作为开发组，不能因为通过 Q 覆盖门就被称为独立确认组或低噪声参考。S23E015 的历史资格失败状态不变。

## 可复核产物

- 协议：[JR1 V2](../../protocols/mmcanet_phase_j/jr1_core_m0_m1_m2_m4_v2_20261204.json)
- 汇总：[summary JSON](../../experiments/phase_jr_core_m0_m1_m2_m4_20261204_v2/jr1_core_summary.json)
- 逐场景：[metrics CSV](../../experiments/phase_jr_core_m0_m1_m2_m4_20261204_v2/jr1_core_metrics.csv)
- 运行记录：[manifest](../../experiments/phase_jr_core_m0_m1_m2_m4_20261204_v2/jr1_run_manifest.json)
- 重分析协议：[M4 状态率重分析](../../protocols/mmcanet_phase_j/jr1_m4_sensitivity_reanalysis_v1_20261209.json)
- 重分析结果：[M4 状态率及精确区间](../../experiments/phase_jr_core_m4_sensitivity_reanalysis_20261209_v1/jr1_m4_roi_sensitivity_reanalysis.json)；标记 `INCOMPLETE_SPATIAL_GROUND_TRUTH_UNAVAILABLE`，不覆盖旧 run。
