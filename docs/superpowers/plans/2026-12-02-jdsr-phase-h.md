# Phase H Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** 在不改写 Phase G 历史证据的前提下，完成 Phase H H0–H5 中所有满足前置条件且资源可行的实验和数据资格审查。

**Architecture:** 新代码放在独立 Phase H 实验包内；复用 Phase G 模型与训练原语，不改变历史实现。H0 冻结指标/治理；H1 冻结后执行全新 seed 与组；H2/H3 只在 H1 gate 通过后解锁；H4 依实测噪声差异冻结有界矩阵；H5 全程并行。

**Tech Stack:** Python 3.13.7/AISAR PyTorch 2.8.0+cu128/CUDA 12.8（RTX 3050 Laptop）、NumPy、SciPy、pytest、JSON/CSV、Git。

**Spec:** docs/superpowers/specs/2026-12-02-jdsr-phase-h-design.md

## Global Constraints

- 基于固定提交 0fb8d3fcb9ab77221010ead38aa91930432fd5e3，分支 codex/phase-h-research-20261202。
- Phase G evaluator、CSV、protocol、历史决策、checkpoint 和既有工作区均不覆盖、不回退、不重写。
- 每个新训练、selection、diagnostic、evaluation 使用冻结、互斥、版本化清单；confirmation 评价组只能在所有 checkpoint 和指标合同冻结后打开一次。
- H1 已使用全新 seeds 20261211、20261212、20261213；实际在 GPU 上运行约 152.8 分钟。不得因 CUDA 提权可用而重写 CPU v1 中断证据或削弱科学 gate。
- test_set_accessed=false、test_set_used=false、受保护 confirmation payload flags=false；C2 v2=UNJUDGED、C3-B=CLOSED、B1/B1R/B1F=NOT_PROMOTED。
- 真实 SAR 与合成强度代理分开陈述；没有合格参考不得称 clean SAR ground truth。
- Python/项目文档/终端摘要使用简体中文；数据、checkpoint、大型预测不进入 Git。

## Review Focus

1. 亮点残差正负抵消必须区分 signed bias、absolute mean bias、pixel MAE；已知答案测试覆盖该情形。
2. H1 新 group/seed 与历史 Phase G 组、seed、checkpoint 不重叠；拆分/manifest 测试验证集合与 hash。
3. 缺指标、公式版本不符、manifest 不符或旧 replication_pass=true 均不能产生 PASS；governance tests 覆盖。
4. 预测越界时主指标采用共同 clamp，且 unclipped 指标和裁剪率仍可审计；metric tests 覆盖。
5. 双向 bootstrap 不得把 seed×group 单元当 IID，也不得静默丢失方法/seed/group；统计测试覆盖。

## Task 1: H0 指标合同与失败即关闭治理

**Files:**
- Create: experiments/phase_h_sar_jdsr_20261202/phase_h_metrics.py
- Create: experiments/phase_h_sar_jdsr_20261202/phase_h_governance.py
- Create: tests/test_phase_h_metrics.py
- Create: tests/test_phase_h_governance.py
- Create: docs/research/PHASE_H_METRIC_CONTRACT.md
- Create: protocols/mmcanet_phase_h/phase_h_metric_contract_v1.json

**Interfaces:**
- phase_h_metrics.bright_point_metrics(prediction, reference, mask) -> dict[str, float]
- phase_h_governance.adjudicate_gate(evidence, protocol) -> dict

- [x] 先写 known-answer tests：正负抵消、均匀正/负偏差、完美重建、空/非法 mask、非有限值、尺寸不匹配、共同裁剪与 unclipped 诊断。
- [x] 先写 governance tests：历史 replication_pass=true 不晋级；缺 metrics、公式 hash 或输入 manifest mismatch 为 NOT_ADJUDICATED；完整数值未过阈值为 FAIL；资源失败单列 RESOURCE_BLOCKED。
- [x] 运行新增测试并确认按预期失败。
- [x] 实现精确公式、共同 clamp/unclipped 诊断、top-1% ROI 命名和生成器点区域诊断。
- [x] 运行定向 tests；生成指标合同和 protocol hash，并只读核对 Phase G 历史文件 hash 未变。

## Task 2: H1 生成器扩展、清单与冻结复核协议

**Files:**
- Create: experiments/phase_h_sar_jdsr_20261202/phase_h_data.py
- Create: tests/test_phase_h_data.py
- Create: protocols/mmcanet_phase_h/phase_h_replication_v1.json
- Create: docs/research/PHASE_H_FRESH_SEED_REPLICATION.md

**Interfaces:**
- phase_h_data.make_phase_h_sample(group_id, looks, generator_version) -> dict
- phase_h_data.write_phase_h_manifest(path, group_ids, looks, role) -> dict

- [x] 写测试：新 H namespace 确定性/不重叠、Gamma 均值方差、共同退化固定、亮点生成参数和 mask hash、Phase G 历史 ID golden hashes 不变。
- [x] 运行新增 data tests；修复后通过。
- [x] 实现新 seed namespace 与 Phase G 场景/退化公式适配；Phase G 模块未修改。
- [x] 冻结 H1 新 group ID、三个新 seed、训练超参、所有护栏、评价 mask、双向 seed/group bootstrap 和访问 flags。
- [x] GPU train/selection 校准后执行完整矩阵；记录环境和实际运行时间。

## Task 3: H1 三新 seed 训练与一次性评价（完成）

**Files:**
- Create: experiments/phase_h_sar_jdsr_20261202/run_h1_replication.py
- Create: experiments/phase_h_sar_jdsr_20261202/phase_h_statistics.py
- Create: tests/test_phase_h_statistics.py
- Output (persistent, not committed): experiments/phase_h_sar_jdsr_20261202/runs/H1_20261202_001/

- [x] 写统计测试：不完整/重复集合、配对统计、seed/group bootstrap 与 leave-one-seed-out 已知样例通过。
- [x] 使用 Phase G fit_supervised 与模型 builder 训练 EDSR/M2/M3 × 三个全新 seed，5,000 updates、L4 train、64-group L4 selection；RNG/environment/source/checkpoint hash 已记录。
- [x] 九个 checkpoint 冻结后一次性打开新 128-group evaluation；完成 L4/L1 评价并保留 diagnostic 独立。
- [x] 写出逐组、逐 seed、场景、绝对分数、配对统计、seed/group 不确定性和敏感性分析。
- [x] 依据冻结 gate 生成机器决策；独立 NumPy 审计重算关键主比较与亮点指标。

## Task 4: H2 跨生成器与强基线（仅 H1 PASS）

**Files:**
- Create: experiments/phase_h_sar_jdsr_20261202/phase_h_cross_generator.py
- Create: protocols/mmcanet_phase_h/phase_h_cross_generator_v1.json
- Create: docs/research/PHASE_H_CROSS_GENERATOR_EVALUATION.md
- Output (persistent, not committed): H2 独立 train/selection/evaluation run

- [x] H1 未通过，记录 NOT_ADJUDICATED 与未解锁依据；未生成 H2 evaluation 组。
- [x] H1 gate 未通过；不运行零样本评价或新 baseline 训练，保留 gate 未解锁状态。
- [x] H2 未运行，因此没有 H2 evaluation group 或 H2 收益结论；结果状态与原因已登记。

## Task 5: H3 机制消融（仅 H1 PASS 且 H2 有增量）

**Files:**
- Create: experiments/phase_h_sar_jdsr_20261202/phase_h_mechanism.py
- Create: protocols/mmcanet_phase_h/phase_h_mechanism_v1.json
- Create: docs/research/PHASE_H_MECHANISM_ABLATION.md

- [x] H1/H2 机制资格不满足，记录停止状态；未开启 H3 evaluation 组。
- [x] H1/H2 前置条件未满足；未冻结 H3 对照或评价组。
- [x] H3 未运行；保持机制归因未判定。
- [x] H3 未运行；H1/H4 结果未被解释成多尺度机制证据。

## Task 6: H4 噪声适应与退化研究

**Files:**
- Create: experiments/phase_h_sar_jdsr_20261202/phase_h_noise.py
- Create: protocols/mmcanet_phase_h/phase_h_noise_v1.json
- Create: docs/research/PHASE_H_NOISE_ROBUSTNESS_RESEARCH.md

- [x] 根据 H1 L1/L4 结果冻结 A/B/C/D 训练测试组合和新 group/seed；M3 不合格，使用 EDSR-Joint。
- [x] 完成预算校准和冻结 L4-only/L1-only/mixed 训练，并一次性评价。
- [x] Mixed L1 PSNR 提升但亮点/edge 护栏失败且 L4 retention 失败；L1 specialist 共享结构失败，本轮不追加未经机制支持的模块。
- [x] H4 报告明确 L 是受控合成分布参数，不解释为真实产品 ENL。

## Task 7: H5 真实 SAR 来源/参考资格与文献核验

**Files:**
- Create: docs/research/PHASE_H_REAL_SAR_DATA_QUALIFICATION.md
- Modify: docs/research/literature_review.md
- Modify: docs/research/related_work_matrix.csv
- Modify: docs/research/research_gaps.md

- [x] 核读 Amieva et al. DOI 正文、SAR2SAR、MERLIN 与 ESA/Copernicus Sentinel-1 产品/目录一手资料。
- [x] 审核 Sentinel-1 不同模式、多时相、受控退化、自监督四路线的来源/许可/模式/极化/时间/足迹/配准/强度域/残噪/组数/成本。
- [x] 与 Phase D/E/F 已用数据登记交叉；未读取受保护载荷，未把旧 development 重新命名。
- [x] 本轮没有路线满足资格；记录可核验阻塞和最小外部解锁条件，不启动 pilot。

## Task 8: 阶段报告、状态同步、回归与审查入口（审查修复完成，交付收尾中）

**Files:**
- Create: docs/research/PHASE_H_FINAL_RESEARCH_REPORT.md
- Create: docs/research/CHATGPT_REVIEW_REQUEST_PHASE_H.md
- Modify: docs/research/CURRENT_STATE.md
- Modify: docs/research/MASTER_RESEARCH_PLAN.md
- Modify: docs/research/EXPERIMENT_REGISTRY.md
- Modify: docs/research/DECISION_LOG.md
- Modify: docs/research/NEXT_ACTIONS.md
- Modify: docs/research/RESEARCH_RISKS.md

- [x] H-Q1–H-Q7 和九项终局决定已回答，并区分事实/观察/假设/未知/反证。
- [x] Phase H 定向 51 项通过；项目 `tests/` 全集 389 项通过；H1/H4 相关 Python `py_compile`、117 个本地 Markdown 链接、76 个 JSON、73 个 CSV、hash 与独立统计审计均检查。1 条既存 README 诊断链接在固定基线 worktree 缺失，未做 Phase H 外修复。
- [x] 独立代码审查无 Critical，发现的两项 Important 均已修复；canonical protocol SHA、H1 `(group_id, looks)` 完整性、run manifest/hash、checkpoint-freeze lock 和源码快照由新测试与 H1 v2/H4 v3 audit 验证通过。
- [ ] 检查 diff 与暂存范围，仅纳入 Phase H 代码、协议、轻量证据及文档。
- [ ] 创建授权 commit、推送配置的目标远端分支，并重新读取远端 HEAD 及提交文件清单。
