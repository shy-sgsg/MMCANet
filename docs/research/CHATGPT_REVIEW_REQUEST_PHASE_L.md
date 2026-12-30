# Phase L ChatGPT 独立研究审查请求（随最终结果更新）

日期：2026-12-30
目标分支：`codex/phase-l-robust-noisy-supervision`
基线提交：`f41ade96b80b12a0a879a99dbd0742e75c399e36`
当前正式报告：[Phase L 研究报告](PHASE_L_RESEARCH_REPORT.md)
当前权威状态：[CURRENT_STATE.md](CURRENT_STATE.md)

## 首要审查指令

**请先打开并完整阅读本次被审查提交中的 [`RESEARCH_CHARTER.md`](RESEARCH_CHARTER.md)，再阅读本请求和 Phase L 研究报告。** 先据研究总纲确定本项目的总体目标、Q1–Q6、C1–C6 顺序、科学主张边界与晋级规则；随后判断 Phase L 是否真正推动了高保真、高精度、高可靠的 SAR 联合去斑与超分辨率研究。审查不能只核对 L0–L6 的事项是否打勾，也不能把阶段流程完成等同于总体研究目标达成。

## 审查目标与范围

请独立审查目标分支推送后的最终提交。核对本报告每一项事实、观察、假设、开放问题及结论能否追溯到实现、冻结协议、数据清单、run manifest、checkpoint、逐组结果、统计和可视化。不要修改历史结果、冻结协议或事后降低门槛；对证据缺失的结论明确判为未验证。

Phase L 研究含噪监督向高性能联合恢复架构的迁移、多参考监督方差与偏差、RRNS 候选的适用边界、退化泛化、Copernicus Sentinel-1 真实数据资格与正式三 seed 评价。合成目标处于程序化 normalized intensity 表示域，真实 RTC 探索评价以 noisy pseudo-target 为参照；不得据此直接宣称真实辐射恢复、无散斑真值质量或跨地理泛化。

## 关键阶段结果与边界

- L0 的 Phase K 独立审计和 writer 修复不得改写 Phase K 原始结果或裁决。
- L1–L3 的模型实现、含噪监督、多参考和 RRNS 结论应区分软件合同、Monte Carlo 机制证据与模型级恢复证据；当前权重模拟暴露出的偏差不得写成已解决。
- L4 v3a 单 seed 的 fixed/conditioned/random/RRNS 组合结果应同时呈现名义质量与组合退化鲁棒性的权衡，不能泛化为全面优越。
- L5 v1z 的真实 RTC 试验是小规模探索性、已访问地理组、noisy-pseudo-target 一致性评价；不得把带噪参考误差改称 clean SAR 恢复精度或独立泛化。
- **最终执行状态：** L6 v1a 的7方法×3配对seed矩阵21/21完成，27个checkpoint stage独立审计通过并冻结；唯一evaluation/stress为42/42 bundle（512/4,096组）。EDSR noisy-M1非劣门与randomized-M8的质量/容量匹配门失败；结构/辐射护栏通过。Phase L裁决`REFINE`。正式结果见第323节；第324节及[post-gate诊断报告](../../experiments/phase_l_robust_noisy_supervision_20261216/l6_postgate_diagnostic_20261230_v1e/report.md)补充了新合成development cohort上的条件敏感性观察，该观察不作正式推断、不用于选模、不改gate。`test_set_accessed=false`、`test_set_used=false`，project test继续封存。

## 请逐项审查

1. **总体研究贡献：** 对照研究总纲，Phase L 的主要观察是否实质推进 optical/多参考/含噪监督对 SAR 联合恢复的效用与失效边界？如果没有支持原路线，报告是否提出与证据相称的 REFINE、PIVOT 或 STOP 解释，而非用阶段完成度替代科学结论？
2. **来源与划分：** 核对数据来源、split/group 独立性、输入与目标角色、clean/noisy 监督隔离、所有 manifest 哈希和 test flags；确认 L4/L5/L6 的数据角色没有被混作独立 test 或外部泛化证据。
3. **实现与可复现性：** 审查 Direct-HR、EDSR-Joint、DN→SR、L2 多参考及 RRNS 的训练目标、推理输入、更新数、seed、恢复状态、checkpoint freeze、环境、配置和代码指纹。重点检查 noisy DN→SR 是否始终没有借用 clean 中间标签。
4. **统计与评价：** 独立核对 L6 三 seed 配对 cohort、bootstrap 单侧/双侧区间、−0.15 dB 含噪监督非劣门槛、压力 cohort、结构/亮点/边缘/辐射护栏、缺失样本失败策略、参数/成本和冻结决策规则。检查多重比较、场景分组和重复使用 development 的限制。
5. **RRNS 与机制解释：** 核实参考相关、强度异质、局部变化和错位实验区分了 bias 与 variance；检查报告是否如实呈现权重可能引入偏差、是否保留等权强基线及反证。
6. **真实 SAR 证据：** 核对 Sentinel-1 产品级别、来源/许可、轨道与极化、时间、配准、辐射域和有效像元证据；区分可核实元数据、探索观察及尚未取得的 clean-reference 证据。
7. **图件与结论：** 检查每张正式图是否由冻结的逐组数据按预声明样本/显示范围生成，图像增强未进入指标；确认论文式结论与结果、失败样本和反证一致，并明确未解决问题。
8. **工程交付：** 检查测试实际覆盖的范围、`py_compile` 与完整报告/图件构建证据；核对精确提交范围、远端分支 SHA 与可复现入口，不把 CPU smoke 当作 GPU 正式验证。

## 核心证据索引

- 研究总纲：[`RESEARCH_CHARTER.md`](RESEARCH_CHARTER.md)
- 权威状态、计划、登记、决策与风险：[`CURRENT_STATE.md`](CURRENT_STATE.md)、[`MASTER_RESEARCH_PLAN.md`](MASTER_RESEARCH_PLAN.md)、[`EXPERIMENT_REGISTRY.md`](EXPERIMENT_REGISTRY.md)、[`DECISION_LOG.md`](DECISION_LOG.md)、[`NEXT_ACTIONS.md`](NEXT_ACTIONS.md)、[`RESEARCH_RISKS.md`](RESEARCH_RISKS.md)
- 完整阶段研究报告：[`PHASE_L_RESEARCH_REPORT.md`](PHASE_L_RESEARCH_REPORT.md)
- 冻结协议：`protocols/phase_l/`
- L6 训练、checkpoint freeze、manifest、逐图评价、压力 cohort、分析和图件：`experiments/phase_l_robust_noisy_supervision_20261216/l6_formal_20261221_v1a/`
- L5 RTC 探索结果：`experiments/phase_l_robust_noisy_supervision_20261216/l5_real_rtc_screen_20261218_v1z/`
- 训练、统计、评价和图件入口与测试：`scripts/phase_l_*.py`、`tests/test_phase_l_*.py`

## 输出格式

- **阻塞缺陷：** 精确文件/函数、可复现证据、影响的指标或结论，以及能否在不破坏冻结规则的情况下修复。
- **重大科学问题：** 哪些核心主张不受当前证据支持、是否存在反证、对总体 SAR 联合恢复目标意味着什么。
- **非阻塞问题：** 改进建议及其是否触及协议或门槛。
- **证据核对：** 数据角色、hash、run 覆盖、测试、统计区间、test flags、失败样本和图件来源。
- **总体裁决：** 接受 / 有条件接受 / 退回修复，并分别给出 Phase L 交付状态和对研究总纲总体目标的贡献判断。
- **下一阶段建议：** 只按证据提出具体 CONTINUE、REFINE、PIVOT 或 STOP 路线，不预设方法获胜或投稿准备。
