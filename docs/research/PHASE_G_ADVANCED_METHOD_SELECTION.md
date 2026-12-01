# Phase G 先进方法路线选择

**决策日期：** 2026-12-01  
**依据：** v1.9 研究总纲、Phase F 交叉核验、指定一手来源边界；这不是对所有相关论文的系统综述。

| 路线 | 状态 | 依据 | 重新开启的条件 |
|---|---|---|---|
| Optical guidance | **DEFER** | Phase F5 Matched−M1 +0.03069 dB 未达冻结 +0.05 dB gate；AllClear noisy SAR pseudo-target 和已使用 screen 组不能回答干净 SAR 恢复或独立泛化。HSFMamba 与 OGSFlow 也表明光学引导/相关任务已有直接先例。C2 v2 仍 `UNJUDGED`，C3-B `CLOSED`。 | 新的未用于训练/选择的 source groups、配对/配准/HR 信息资格通过，并冻结 SAR-only容量控制、错配和缺失控制后，再单独提出实验。 |
| Flow / Diffusion | **STOP 已测配置；DEFER 新配置** | F1 证明当前 residual DDIM 与 likelihood-guided 路径存在尺度放大/硬裁剪饱和机制，但未验证修复；不能认定 unit Gaussian 本身是 implementation error，也未唯一解释历史 run。SAR RSDM/LSIR 等已形成直接先例。 | 先有可信 deterministic baseline 和可衡量的 posterior/point-estimate 问题、合格新数据及独立参照；按预注册方案测一个与既有工作不同的候选。 |
| 表示域观测一致性（M4） | **DEFER** | Task A 的合成 PSF、下采样和 Gamma 强度噪声算子已知，M4 在原理上可测试；本阶段没有冻结或运行该损失。M3 的亮点 pixel-MAE 未验证，完整 L=4 gate 未判定，现无证据说明似然项能补足误差或提高高保真度。 | 先完成新指标合同下的 M3/EDSR/M2 同生成器复核；若主收益成立且失败分析支持观测约束假设，再以单一损失消融、新场景组及稳定性 known case 单独测试。结果只称表示域观测一致性。 |
| Knowledge distillation | **DEFER** | DSRKD 已是 SAR 去斑+SR 蒸馏先例，因此方法名不是创新。当前尚无确定大模型收益、推理瓶颈或同架构学生对照。 | 完成 baseline 后出现足够的教师优势或推理成本瓶颈；比较相同学生架构/数据/更新预算下蒸馏与非蒸馏，并报告速度/质量 tradeoff。 |
| Transformer / Mamba | **DEFER 作为新机制；保留 SwinIR 架构基线** | EDSR/SwinIR 可作为任务适配恢复参照；当前 screen 没有识别局部感受野或长程关系为主瓶颈。MambaIRv2 是一般图像恢复骨干，HSFMamba 是 Optical-guided SAR 直接先例。 | 跨生成器/合格 SAR 来源显示可重复的上下文建模瓶颈，并能提供同预算、同参数量控制时，再设计 Mamba/attention 候选。 |

## 当前最多两个投入方向

1. **Phase H 首要方向：** 先冻结新版亮点绝对平均偏差与像素 MAE 的公式、阈值和用途，再保持原 Task A 生成器不变，以新场景组和 3 个全新 seed、同训练预算及容量控制复核 EDSR、M2 与 M3；confirmation 组只开一次。新协议结果用于独立判断指标修正后的复核，不追溯判定 Phase G 旧 gate。只有该复核达到新协议门槛，才以另一个独立 cohort 检查不同合成生成器及最小机制消融。现有复核中 M3−EDSR +0.1117 dB（seed/group 95% CI [+0.0453,+0.1815]）、M3−M2 +0.2119 dB，但一个 seed（20261201）复用初筛且亮点 pixel-MAE 未验证。L=1 的 SSIM/已测亮点偏差护栏未通过；M3 参数为 EDSR 的 2.75 倍，CPU 中位时延约 4.48 倍。
2. **并行资格方向：** 只读筛查新的真实 SAR 来源组、许可、配准和参考目标，寻找可满足 Task B/C 的真实 SAR 任务证据；没有资格时不启动训练。

**明确推荐：** 项目层面继续 SAR-only 确定性路线；候选层面仅保留 M3 作有限探索，不增加网络模块。先冻结指标合同，并在原 Task A 生成器下以全新 seed/场景组开展复核；只有达到新协议门槛后，才启动独立跨生成器复核和机制消融。M4 观测一致性当前延期；Optical 延期，当前 Flow/DDIM 配置停止、新配置延期，蒸馏延期，Mamba/Transformer 暂仅作为已运行架构基线。Phase G 综合证据见[最终研究报告](PHASE_G_FINAL_RESEARCH_REPORT.md)及[指标语义勘误](PHASE_G_METRIC_SEMANTIC_ERRATUM.md)；Phase F 的组级来源、run/checkpoint/source hashes 与饱和定义更正见[交叉核验](PHASE_F_EVIDENCE_CROSSWALK_20261201.md)。不追溯更新 Phase F、C2 v2 或 C3-B。
