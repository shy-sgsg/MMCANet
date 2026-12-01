# Phase H 最终研究报告

**日期：** 2026-12-02<br>
**执行分支：** `codex/phase-h-research-20261202`<br>
**固定起点：** `0fb8d3fcb9ab77221010ead38aa91930432fd5e3`<br>
**阶段执行状态：** 已完成所有满足前置资格且在本轮可执行的 H0–H5 工作，包括在确认 CUDA 资源可行后补做的轻量 SwinIR 描述性比较。科学 gate 结果不等同于任务执行成功；原 H1/H4 为失败结果，H2/H3 未判定，H5 未取得本地 pilot 资格。

## 执行摘要

H0 修正亮点指标语义并添加 fail-closed 治理；原 H1 在 CUDA 上使用新组和三个全新 seed 完成复核。M3−EDSR L4 平均 PSNR 为 +0.11588 dB，但双向 seed/group 95% CI 下界 −0.00099 dB，未通过冻结的严格正向条件；M3−M2 区间为正。L1 的 SSIM、亮点绝对平均偏差和亮点 pixel MAE 护栏失败。随后用全新 evaluation groups 对已冻结核心模型和三个新训练 seed 的轻量 SwinIR 做描述性补充：L4 SwinIR 的 PSNR/SSIM 低于三项核心方法；L1 对 M2/M3 的 PSNR/SSIM 提高，但边缘强度误差恶化。该补充无 gate，不改变父 H1 `FAIL`。H2/H3 仍依原 gate 不运行。H4 显示 L1 专项和 mixed-noise 训练能提升 EDSR 的 L1 PSNR，但亮点/边缘护栏失败，mixed 还损失 L4 保持能力。H5 未发现具备许可、来源组和可信参考资格的本地新真实 SAR pilot 数据。

H1/H4 的独立复算通过只说明运行记录、逐组集合、哈希与统计计算可以核验；不把失败的科学 gate 改成通过。Phase G 历史结果及决策没有回写；test/受保护 confirmation/screen payload 没有访问。另有 post-run 审计边界偏离：兼容性测试重建父 H1 200640/L4 合成组，父 H1 audit v3 重读旧 manifests 与逐组指标；终稿递归搜索覆盖整个 Phase H 实验目录，无法排除旧 H1 文本被搜索。没有旧组模型推理、SwinIR 选模或 gate 调整，详见 v2 追加访问披露。

## 研究问题 H-Q1–H-Q7

### H-Q1：修复指标语义后，M3 能否在全新场景与训练轨迹上复现增益？

**未通过完整晋级 gate。** 新 H1 L4 组均值 M3−EDSR 为 +0.11588 dB，满足均值 +0.05 dB；双向 seed/group 95% CI [−0.00099,+0.24690] dB 的下界不大于零，只有这一项使 L4 主 gate 失败。M3−M2 为 +0.18447 dB，CI [+0.11438,+0.27097] dB。L1 独立压力条件另有三项失败，不能由 L4 抵消。

### H-Q2：M3 是否优于更强、充分训练且容量匹配的基线？

**尚未建立普遍或晋级级别的强基线优势。** 原 H1 主矩阵未包括 SwinIR；补充比较使用约 80.6k 参数的轻量 SwinIR，三个新 seed 各 5,000 updates，并在全新 128 组上描述性比较。L4 中 M3−SwinIR PSNR 为 +0.4545 dB（95% CI [+0.3377,+0.5802]），方向三个 seed 一致；L1 中 SwinIR−M3 PSNR 为 +0.5880 dB（[+0.4225,+0.7924]），但边缘强度绝对偏差更高，亮点误差也未呈稳定改善。这是本配置、同训练预算下的补充观察，不是预登记 gate，也不代表充分超参优化或其他 SwinIR。H2 因原 H1 gate 失败而未运行；因此仍不能主张 M3 跨生成器或普遍优于强基线。

### H-Q3：收益是否具有跨生成器稳定性？

**未知。** H2 未解锁；没有构造或打开第二生成器评价集。H1 仅验证 Phase G 相同生成机制上的新样本组，不能推断跨生成器泛化。

### H-Q4：哪些机制可以归因？

**尚无可归因机制。** 没有 H3 消融。M3−M2 正差只是本轮受控结构对比，不足以把收益归因于跨尺度交互、共享权重、感受野、额外计算或模型容量。Phase G 揭示后的场景分层只保留为假设；H1 新结果没有机制级验证。

### H-Q5：强噪声失败来自分布变化还是方法能力不足？

H4 对确定性 EDSR 的结果提示训练分布错配会显著降低本受控任务的 L1 PSNR：L1-only−L4-only 为 +1.5412 dB，95% CI [+1.3159,+1.7591]；mixed−L4-only 为 +1.5458 dB，CI [+1.3579,+1.7313]。然而两个比较都未通过亮点绝对平均偏差、亮点 pixel MAE 和 edge-strength 护栏。Mixed 训练的 L4 retention 为 −0.4280 dB，CI [−0.5642,−0.3083]，低于冻结 −0.05 dB 下限，并伴随结构护栏失败。因此训练噪声错配能解释明显的 PSNR 差异，但不能解释或解决全部强噪声高保真不足；当前候选仍不具备强噪声鲁棒资格。

### H-Q6：恢复质量、结构和计算成本的权衡是否值得继续发展？

**当前不支持把 M3 作为默认候选继续晋级。** 原 H1 M3 有对 EDSR 的正均值和对 M2 的正区间，但对 EDSR 的严格 gate 未通过。EDSR 为 30,465 参数、M2 为 83,785、M3 为 83,761；在同一 RTX 3050 上 3×5,000 更新训练时间分别为 557.3、3,734.2、4,850.6 秒。M3 约为 EDSR 的 2.75 倍参数、8.70 倍实测 GPU 训练时间，且 H1 没有可比的 GPU inference latency 测量。补充 SwinIR 为 80,556 参数，训练相同 updates 的总耗时 约 1,583 秒；它在补充 L4 组上低于所有核心方法，L1 虽有对 M2/M3 的 PSNR/SSIM 优势但牺牲边缘强度一致性。补充结果不是成本匹配的正式晋级比较。相对 M2，M3 增加约 30% 原 H1 训练时间而参数量近似；当前质量和成本证据仍不足以证明实际部署/研究收益值回代价。

### H-Q7：是否建立新的真实 SAR 联合恢复实验资格？

**没有。** H5 核验了 Sentinel-1 IW/SM 直接联合恢复先例、SAR2SAR、MERLIN 和官方产品目录。Amieva 的 SM 参考经 Lee 滤波且跨模式/跨时间；本地没有完成产品许可、footprint/acquisition group crosswalk、表示链和参考残余噪声资格的新数据包。已知 2,000 对 normalized 8-bit PNG 不是原始 SLC 或定标强度/功率。未下载新影像，也未启动真实 pilot。

## 九项研究决策

| # | 决策 | 当前答案 |
|---|---|---|
| 1 | M3 是否通过新版独立复核？ | **否。** L4 严格 CI 下界门槛失败；L1 三项护栏失败。 |
| 2 | M3 是否优于强、充分训练、容量匹配 baseline？ | **未建立普遍或晋级级别优势。** 新组补充观察中 M3 L4 高于轻量 SwinIR，L1 SwinIR 对 M3 的 PSNR/SSIM 更高但 edge-strength 更差；H2 未解锁。 |
| 3 | M3 是否跨生成器稳定？ | **未知。** H2 未运行。 |
| 4 | 是否有已归因的有效机制？ | **没有。** H3 未运行。 |
| 5 | 强噪声问题来自哪里、解决程度如何？ | **训练分布错配明显影响 L1 PSNR，但亮点/边缘失败仍在，mixed 牺牲 L4；没有通过高保真 gate。** |
| 6 | 质量—成本权衡是否合理？ | **现有证据不支持继续晋级 M3。** 其正均值未过 gate，GPU 训练比 EDSR 慢约 8.7 倍。 |
| 7 | 是否形成新的真实 SAR 资格？ | **否。** 没有新来源和参考资格，不运行 pilot。 |
| 8 | 哪些值得继续，哪些停止？ | **停止当前 M3 晋级、H2/H3 和用当前 M3 主张高保真优势；停止将混合训练写成稳健解。** 保留本轮负结果；继续来源/参考资格与亮点/边缘失败根因审计。 |
| 9 | 下一阶段最多两个方向 | **(1)** 完成有许可 Sentinel-1 产品、acquisition/footprint 分组和参考残噪 crosswalk，再冻结小型真实数据 pilot；**(2)** 若仍需 synthetic 方法研究，先对亮结构/边缘丢失做独立误差机制审计和新协议，之后再决定是否测试单因素目标或模型改动。 |

## 事实、观察、假设、未知与反证

- **事实：** H0–H4 的代码、协议、manifest、训练、逐组指标和机器决策均有可检查证据；H1/H4 独立统计审计通过。H1 L4 主 gate 与 L1 护栏失败，H4 三个完整适应 gate 均未支持。H2/H3 未运行。H5 无合格本地来源。test 与历史受保护 payload access/use flags 为 false；父 H1 evaluation 记录另有 post-run 访问，范围与影响见追加披露。
- **观察：** 原 H1 中 M3 的 L4 均值高于 EDSR 和 M2；M3−EDSR 双向区间跨零，M3−M2 区间为正。SwinIR 补充评价在同一新组上表现为 L4 PSNR/SSIM 均低于三项核心方法，L1 的 M2/M3 PSNR/SSIM 优势伴随 edge-strength 绝对偏差上升。H4 L1-specialist 和 mixed 都明显高于 L4 specialist 的 PSNR，但 bright-point 与 edge-strength 误差不合格，mixed 对 L4 造成负差。
- **假设：** M3 的某些结构类别可能受益；Phase G 的后验分类不能用于确认这一机制。噪声条件输入/自适应目标可能改善 L1/L4 的折衷，但本轮没有测试该假设，且 H4 不能将 failures 归因于缺失噪声标签。
- **未知：** M3 的跨生成器收益、强 baseline 优越性、机制因果、真实 SAR 效用、许可可复现的数据下载、真实参考的残余 speckle/配准误差。
- **反证与限制：** M3−EDSR 的一项 seed 均值略为负，双向区间下界跨零；M3 的 L1 结构/亮点失败；H4 的 noise-specific PSNR 提升伴随亮点、边缘和 L4 retention 损失。这些结果反对“总体 PSNR 提升就足以证明高保真稳健”的解释。

## 证据入口与复现

- [H0 指标与治理合同](PHASE_H_METRIC_CONTRACT.md)
- [post-run 访问披露](../../experiments/phase_h_sar_jdsr_20261202/evidence/h1_swinir_descriptive_addendum_20261202_cuda_v1/postrun_access_amendment_v2.json)
- [H1 新 seed 复核报告](PHASE_H_FRESH_SEED_REPLICATION.md)、[H1 SwinIR 描述性补充](PHASE_H_SWINIR_DESCRIPTIVE_ADDENDUM.md)、[父 H1 独立审计 v3](../../experiments/phase_h_sar_jdsr_20261202/evidence/h1_fresh_seed_replication_20261202_cuda_v1/h1_independent_audit_v3.json)与[补充评价独立审计](../../experiments/phase_h_sar_jdsr_20261202/evidence/h1_swinir_descriptive_addendum_20261202_cuda_v1/h1_swinir_independent_audit_v3.json)
- [H2 状态](PHASE_H_CROSS_GENERATOR_EVALUATION.md)与[H3 状态](PHASE_H_MECHANISM_ABLATION.md)
- [H4 噪声适应报告](PHASE_H_NOISE_ROBUSTNESS_RESEARCH.md)、[独立审计 v3](../../experiments/phase_h_sar_jdsr_20261202/evidence/h4_noise_adaptation_20261202_cuda_v1/h4_independent_audit_v3.json)与[使用完整原始源码快照复核的 audit v4](../../experiments/phase_h_sar_jdsr_20261202/evidence/h4_noise_adaptation_20261202_cuda_v1/h4_independent_audit_v4.json)
- [H5 真实 SAR 资格审查](PHASE_H_REAL_SAR_DATA_QUALIFICATION.md)
- [Phase H 机器决策](../../experiments/phase_h_sar_jdsr_20261202/phase_h_decision.json)
- [独立审查提示词入口](CHATGPT_REVIEW_REQUEST_PHASE_H.md)
- [实施计划](PHASE_H_IMPLEMENTATION_PLAN.md)、[协议目录](../../protocols/mmcanet_phase_h/)与[实验登记](EXPERIMENT_REGISTRY.md)

H1/H4/SwinIR 补充运行命令、环境、源码 hash、配置、seed、manifest、checkpoint hash、逐组 CSV、统计 JSON 与 GPU 训练日志保存在相应 `evidence/` 目录。父 H1 独立审计 v3、SwinIR 补充 audit v3 的 artifact integrity 为 `PASS`、总体为 `PASS_WITH_ACCESS_DISCLOSURE`；H4 audit v4 为 `PASS`。H4 v4 使用与运行哈希完全匹配的原始 `phase_h_data.py` 快照重新复算；H4 的结果/三个 gate 未变化。SwinIR 补充审计核验 256 条输入/掩膜记录，以独立参考实现复算 72 项配对 bootstrap；父 H1 L4/L1 gate 仍 `FAIL`。checkpoint 在各 run 的 `.gitignore` 下排除 Git；真实影像没有下载，历史大文件未重写。论文主张和 Phase G 历史 gate 不因本报告自动变更。

H4 运行前后检查磁盘：根分区可用空间约 43→44 GiB，`/tmp` 约 2.9→2.8 GiB（`df -h` 显示值取整）。未清理任何实验结果或历史证据；仅本任务的临时验证脚本/缓存会在最终核验后按精确路径清理。
