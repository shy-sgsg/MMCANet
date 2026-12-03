# Phase I 独立审查请求

请对 `codex/phase-i-structure-speckle-restoration` 相对起点 `d27c7833cfb150d9439bf2d22ab8bfde63b63b95` 做一次独立增量审查。此请求关注可核验的实现、协议、统计与结论，不要求重新打开历史 Phase G/H 评价载荷。

## 审查入口

- [Phase I 最终研究报告](PHASE_I_FINAL_RESEARCH_REPORT.md)
- [实施计划与运行索引](PHASE_I_IMPLEMENTATION_PLAN.md)
- [实验登记](EXPERIMENT_REGISTRY.md)、[机器决策](../../experiments/phase_i_structure_speckle_20261202_run02/phase_i_decision.json)
- [I0 误差诊断](PHASE_I_RESTORATION_ERROR_DIAGNOSIS.md)、[I1 数据与收敛](PHASE_I_DATA_AND_CONVERGENCE_STUDY.md)、[I2 损失研究](PHASE_I_STRUCTURE_RADIOMETRIC_LOSS_STUDY.md)、[I3 条件恢复](PHASE_I_NOISE_CONDITIONED_RESTORATION.md)、[I4 SSDC 结构](PHASE_I_SSDC_NETWORK_DESIGN.md)、[I5 基线与消融](PHASE_I_BASELINE_AND_ABLATION_RESULTS.md)
- [I6 获取记录](PHASE_I_REAL_SAR_DATA_ACQUISITION.md)、[真实 SAR pilot 状态](PHASE_I_REAL_SAR_PILOT_RESULTS.md)、[访问披露](PHASE_I_ACCESS_DISCLOSURE.md)
- Phase I 源码、测试及冻结协议：`experiments/phase_i_structure_speckle_20261202_code/`、`tests/test_phase_i_*.py`、`protocols/mmcanet_phase_i/`。

## 重点检查

1. Phase I 的训练/Screen/Final 角色、seed、固定噪声副本、场景组统计、模型和输入哈希是否与对应报告一致；特别确认 Final/test 未因代码路径或分析而打开。
2. I5 跨方法输入一致性、组覆盖与统计边界是否充分；单 seed 组 bootstrap、不同训练预算和未作多重校正的结果是否均被限制为描述观察，未形成候选晋级。
3. I2 TE1 与 I3 N4 的结论是否准确表达为待独立验证；N4 评价在末尾 manifest 序列化失败后，完成附注是否通过原协议、运行源快照和所有结果哈希完整绑定，且未覆盖失败证据。
4. I6 产品候选、HTTP 状态和用户凭证阻塞是否被限定为“未取回 raster”，没有由匿名请求推断用户账号或许可状态；60 个 OPERA 目录候选是否未误称为60个地理独立组。
5. 文档、README、当前状态、决策日志、风险、下一步和机器决策是否一致，研究总纲 v1.9 与 Phase G/H gates 是否保持不变。
6. 46 份 runtime 的8小时冻结预算账本是否完整、预检/N4推理与训练诊断 elapsed 是否分开报告、超限处置是否如实记录。

## 需报告

请列出阻止合并/发布的具体问题、建议修正及其依据，并将需改进但不改变结果的事项与致命问题分开。审查不应要求访问 Phase G/H 受保护图像、checkpoint、confirmation/test payload，也不应以合成 Screen 代替真实 SAR 结果。I6 的凭证阻塞须保留为未完成项。
