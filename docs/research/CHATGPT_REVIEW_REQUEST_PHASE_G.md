# Phase G 独立研究审查请求

请对 JDSR Phase G 的研究总纲、实验设计、实现、结果和阶段决策作一次独立、证据驱动的审查。

## 固定审查对象

- **结果仓库：** `shy-sgsg/MMCANet`
- **结果分支：** `codex/phase-g-reconstruction-20261201`
- **结果提交：** `0fb8d3fcb9ab77221010ead38aa91930432fd5e3`
- **结果提交固定入口：** [GitHub commit](https://github.com/shy-sgsg/MMCANet/commit/0fb8d3fcb9ab77221010ead38aa91930432fd5e3)
- **审查基准：** 只审查上述 commit 的树；不要把后续提交倒灌到结果证据中。

重点材料：

- [正式研究总纲 v1.9](https://github.com/shy-sgsg/MMCANet/blob/0fb8d3fcb9ab77221010ead38aa91930432fd5e3/docs/research/RESEARCH_CHARTER.md)
- [v1.8 完整归档](https://github.com/shy-sgsg/MMCANet/blob/0fb8d3fcb9ab77221010ead38aa91930432fd5e3/docs/research/RESEARCH_CHARTER_V1_8_ARCHIVE_2026-11-09.md) 与[版本变更记录](https://github.com/shy-sgsg/MMCANet/blob/0fb8d3fcb9ab77221010ead38aa91930432fd5e3/docs/research/RESEARCH_CHARTER_CHANGELOG.md)
- [Phase F 证据交叉核验](https://github.com/shy-sgsg/MMCANet/blob/0fb8d3fcb9ab77221010ead38aa91930432fd5e3/docs/research/PHASE_F_EVIDENCE_CROSSWALK_20261201.md)
- [Task A/B/C 任务和参考定义](https://github.com/shy-sgsg/MMCANet/blob/0fb8d3fcb9ab77221010ead38aa91930432fd5e3/docs/research/PHASE_G_TASK_AND_REFERENCE_DEFINITION.md) 与[冻结基线协议](https://github.com/shy-sgsg/MMCANet/blob/0fb8d3fcb9ab77221010ead38aa91930432fd5e3/docs/research/PHASE_G_BASELINE_PROTOCOL.md)
- [基线比较](https://github.com/shy-sgsg/MMCANet/blob/0fb8d3fcb9ab77221010ead38aa91930432fd5e3/docs/research/PHASE_G_BASELINE_BENCHMARK.md)、[级联比较](https://github.com/shy-sgsg/MMCANet/blob/0fb8d3fcb9ab77221010ead38aa91930432fd5e3/docs/research/PHASE_G_CASCADE_COMPARISON.md)、[瓶颈分析](https://github.com/shy-sgsg/MMCANet/blob/0fb8d3fcb9ab77221010ead38aa91930432fd5e3/docs/research/PHASE_G_JOINT_RESTORATION_BOTTLENECKS.md)
- [候选设计](https://github.com/shy-sgsg/MMCANet/blob/0fb8d3fcb9ab77221010ead38aa91930432fd5e3/docs/research/PHASE_G_CANDIDATE_METHOD_DESIGN.md)、[候选实测结果](https://github.com/shy-sgsg/MMCANet/blob/0fb8d3fcb9ab77221010ead38aa91930432fd5e3/docs/research/PHASE_G_CANDIDATE_METHOD_RESULTS.md)、[指标语义勘误](https://github.com/shy-sgsg/MMCANet/blob/0fb8d3fcb9ab77221010ead38aa91930432fd5e3/docs/research/PHASE_G_METRIC_SEMANTIC_ERRATUM.md)
- [先进方法路线决策](https://github.com/shy-sgsg/MMCANet/blob/0fb8d3fcb9ab77221010ead38aa91930432fd5e3/docs/research/PHASE_G_ADVANCED_METHOD_SELECTION.md)、[Phase G 最终研究报告](https://github.com/shy-sgsg/MMCANet/blob/0fb8d3fcb9ab77221010ead38aa91930432fd5e3/docs/research/PHASE_G_FINAL_RESEARCH_REPORT.md)、[机器可读决策](https://github.com/shy-sgsg/MMCANet/blob/0fb8d3fcb9ab77221010ead38aa91930432fd5e3/protocols/mmcanet_phase_g/phase_g_decision.json)
- [Task A 轻量实验记录](https://github.com/shy-sgsg/MMCANet/tree/0fb8d3fcb9ab77221010ead38aa91930432fd5e3/experiments/phase_g_sar_jdsr_20261201/evidence)

## 审查边界与已知限制

1. Task A 是程序生成的归一化强度 ×2 受控合成任务，使用固定 Gaussian PSF、面积下采样和乘性 `Gamma(L, rate=L)` 噪声（主条件 `L=4`，压力条件 `L=1`）。它不代表复数 SLC、定标幅度/功率、真实传感器散斑或真实 SAR 恢复。
2. Task B 本轮没有新独立来源组，因此没有启动新训练；Task C 没有可信低散斑参考。历史受保护 confirmation/test 不得用于审查复算或补充评价。
3. L=4 的 M3−EDSR PSNR 为 `+0.1117022 dB`，双向 seed/group bootstrap 95% CI 为 `[+0.0453485,+0.1815319]`；M3−M2 为 `+0.2118527 dB`，CI 为 `[+0.1497688,+0.2803520]`。这些是同一生成器下的探索结果。
4. 候选字段 `bright_point_mean_absolute_error` 实际计算 `abs(mean(pred-reference))`，不是像素 MAE `mean(abs(pred-reference))`。因此 pixel-MAE 护栏未验证，完整 L=4 候选 gate 未判定。原 protocol、CSV 和 run 决策保持不变；勘误只纠正解释。
5. 复核用了三个 seed 值 `20261201/20261202/20261203`，但 `20261201` 与初筛训练轨迹复用；只有两个新增训练随机轨迹。不得把它表述成三次全新独立初始化。
6. DN→SR 的 SR 阶段以 clean LR 训练、推理时接收第一阶段估计 LR；SR→DN 的第二阶段以第一阶段预测为训练输入。该 train/inference 分布差异限制级联顺序的因果解释。
7. 统一评价前，各方法预测均 clamp 到 `[0,1]`，并记录越界比例。CUDA 在运行环境不可用，因此没有 GPU smoke、GPU 训练、GPU latency 或峰值显存结果。
8. M4 表示域观测一致性项在已知合成算子下原理上可测，但 Phase G 未冻结、实现或运行 M4；当前为延期，不等于 `NOT_APPLICABLE`，也没有效益证据。
9. 本次结果记录和协议的 test/受保护 confirmation flags 为 false。只使用 commit 内代码、文档和轻量 CSV/JSON/PNG evidence；不要访问受保护 test/confirmation 载荷或项目影像/权重。

## 必须回答的审查问题

1. v1.9 是否真正将研究重心从预设技术转向任务、参考资格、恢复质量和可证伪问题？与 v1.8 相比，历史阶段与门槛是否保持不变？
2. 联合去斑与超分的科学任务、输入/输出和退化顺序是否定义清楚？哪些设置支持 Joint 与 DN→SR、SR→DN 的公平比较？
3. Task A/B/C 的参考目标各有什么资格？数据来源、场景组独立性和参考噪声有哪些尚未解决的问题？
4. Task A 的受控表示域结果是否被误写成真实 SAR 物理恢复、真实去斑、辐射一致性或跨来源泛化证据？
5. Bicubic、oracle `L` Lee+Bicubic、EDSR-Joint、SwinIR-Joint、学习级联是否在同输入、同目标、统一评价和相称训练预算下比较？架构适配与原论文 recipe 的边界是否说明？
6. 当前 Joint 相对两种 Cascade 有哪些实测优势和限制？cascade train/inference 不匹配、首阶段抑噪能力和成本报告是否足以限制因果结论？
7. 当前表现最好的公开基线与候选分别是什么？是否区分 L=4、L=1、diagnostic、screen 和新组复核，且没有混用数据集/论文外部数字？
8. 当前误差瓶颈有哪些可观察证据？平坦区、边缘、高回波、背景与频域统计是否使用固定规则？是否避免把高频能量当作真实结构？
9. M3 相对 EDSR 和 M2 的收益是否只支持完整候选结构？现有结果能否归因于多尺度交互机制，还是仍需单因素消融？
10. 参数量、更新数、训练成本、推理时间和 GPU 资源是否足以排除容量、训练预算与设备差异等替代解释？
11. Optical 是否值得继续？Phase F 未达门槛和 Optical 降采样至 LR 网格各自允许与不允许什么结论？
12. Flow/Diffusion 应继续、转向还是暂缓？已测配置的负结果是否被限制在相应方法、假设与数据条件？
13. 哪些研究主张已经获得直接支持，哪些只是探索性观察、开放问题或无支持主张？请特别核查真实 SAR、强噪声稳健性、机制因果、跨生成器和 M4 的表述。
14. 指标勘误和 seed 复用对 L=4 gate、置信区间及“多 seed 复核”称谓有什么影响？报告是否正确将 pixel-MAE 与绝对平均偏差分开？
15. Phase H 下一阶段建议是否顺序合理且资源可行？指标合同、同生成器全新组/全新 seed 复核、跨生成器验证和真实 SAR 资格审计是否需要拆成独立 cohort？

## 审查输出格式

请先给出**项目级决策**（CONTINUE / PIVOT / DEFER / STOP，可组合但需说明优先级），再给出**M3 候选级决策**（继续、修改、延期或停止），并为每项结论标记 `事实 / 观察 / 假设 / 开放问题 / 无支持主张`。逐项回答以上 15 问；关键判断引用 commit 内文件路径、协议字段或轻量结果行，并指出任何计算无法独立复核之处。按严重度列出 P0/P1/P2 问题，给出一个优先实验方案及明确停止条件。不要以“Phase G 完成”替代证据审查，也不要将结果写成可投稿或可复现的真实 SAR 方法结论。
