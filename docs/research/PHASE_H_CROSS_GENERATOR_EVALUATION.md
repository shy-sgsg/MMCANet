# Phase H2：跨生成器验证状态

**状态：** `NOT_ADJUDICATED`（前置 gate 未通过，未运行）。

H2 依赖 H1 L4 完整 gate 通过。H1 在三 seed、128 个新组的复核中，M3−EDSR 平均 PSNR 为 +0.11588 dB，但 seed/group bootstrap 95% CI 下界为 −0.00099 dB，未达到严格大于零的冻结条件。因此本轮没有生成 H2 场景组、没有在新生成器上调用 checkpoint，也没有评价或适配。

不得把 H1 结果解释为跨生成器泛化，也不得在已揭示的 H1 评价组上继续选择模型。未运行 H2 的机器状态为 [H2 decision](../../experiments/phase_h_sar_jdsr_20261202/h2_cross_generator_decision.json)。

下一次若重新提出跨生成器研究，须是独立新目标：先提供新的授权协议与场景组、预算和停止规则；当前结果不自动解锁该工作。
