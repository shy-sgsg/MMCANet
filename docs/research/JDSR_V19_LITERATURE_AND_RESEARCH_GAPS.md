# v1.9 文献边界与研究缺口审查

**复核日期：** 2026-12-01  
**范围：** 用户指定的 SAR 联合恢复、自监督去斑、恢复骨干、扩散/Flow、蒸馏和 Optical 引导先例。依据出版方或作者一手来源与仓库；这是有界复核，不是系统综述，也不把论文作者报告的分数写成项目结果。

## 直接 SAR 联合恢复先例

| 工作 | 可核实任务/机制 | 对本项目的含义 | 尚不能外推 |
|---|---|---|---|
| [DSRKD (IEEE TGRS 2024)](https://ieeexplore.ieee.org/document/10606284/) | 作者题名与摘要直接描述 SAR 去斑+SR，并使用特征/目标知识蒸馏。 | “首次联合 SAR 去斑与 SR”以及“蒸馏首次用于该联合任务”均不成立。 | 当前可访问出版方/作者资料不足以核清所有数据版本、reference 语义、split、实际权重及复现配方；本项目不能将作者结果替代同协议复现。 |
| [ISSMSAR (Remote Sensing 2024)](https://www.mdpi.com/2072-4292/16/1/18) | 两时相 SAR 输入，包含多时相特征融合与重建；期刊全文说明了乘性 Gamma 斑点和多时相模型。 | 直接表明多时相 SAR 下联合处理有先例；支持比较融合与顺序处理的研究问题。 | 它不是 Optical 引导证据，也不是单幅 SAR baseline；来源、时序变化、配准和 reference 资格与本地任务不同。作者摘要中的“首次”不作为项目新颖性依据。 |
| [HSFMamba (IEEE JSTARS 2025)](https://ieeexplore.ieee.org/document/11045185/) | 光学引导 SAR 联合 SR/去噪；出版方摘要提到跨模态选择融合、频空聚合，并报告 3,200 对、八种退化。 | Optical-guided SAR joint restoration 已有直接先例；Mamba 和 Optical 融合本身不能作为贡献。 | 摘要所报数据量和方法不等于本地可核实的可用样本；正式数据 split、配准、target 和可执行作者实现仍需逐项核实。 |
| [Amieva 等 (Acta Astronautica 2026)](https://academica-e.unavarra.es/entities/publication/c0c0e6a8-7084-423e-b803-198ef716aee8) | 已有全文复核记录描述 Sentinel-1 IW 输入、SM 模式参考、Lee 滤波与配准、联合去斑/SR。 | 跨成像模式可作为 Task C 候选方向；说明参考质量、跨模式差异和整景划分本身是方法边界。 | SM 参考经过处理，不自动成为 clean SAR；不能推出 Optical 增益，也不等于本地固定任务下的公平 baseline。 |
| [RSDM/LSIR (IEEE JSTARS 2026)](https://ieeexplore.ieee.org/abstract/document/11359000) | 出版方记录提出 SAR 的 region-specific diffusion model 与 latent-space integration，用于联合去斑和 SR；官方 PDF 说明 SR 主要由推理时目标分辨率与潜空间整合实现。 | 生成式 SAR 联合恢复已有新近先例，且架构/任务层面不同于普通自然图像扩散；必须把新问题缩到可证伪且相对先例不同的主张。 | 论文作者的效果声明不是本项目复现；当前没有独立核验其公开训练数据、同一参考含义或与本项目目标的可比性。 |

## SAR 去斑与参考构造先例

- [SAR2SAR](https://arxiv.org/abs/2006.15037) 从噪声 SAR 多时相观测学习，并用适配 SAR 统计的自监督目标；它不提供 HR clean reference，也不直接回答联合 SR。
- [MERLIN](https://doi.org/10.1109/TGRS.2021.3128621) 面向复数 SLC 的 blind-spot/self-supervised 关系；[多时相 MERLIN](https://researchportal.ip-paris.fr/en/publications/multitemporal-speckle-reduction-with-self-supervised-deep-neural-/) 扩展到多景并显式讨论空间、时间和实虚部相关。其假设不应未经推导迁移到归一化强度 PNG。
- [Speckle2Void](https://ieeexplore.ieee.org/document/9383788/) 提供基于 blind-spot 的自监督去斑先例。它不提供 SR target。
- [Muzeau 等关于去斑对 SAR SR 影响的工作](https://www.jeanphilippeovarlez.com/publications/ewExternalFiles/Papier_Superresolution.pdf) 和 Amieva 的跨模式研究提示：先去斑造成的结构损失、pseudo/filtered reference 质量都可能影响后续超分。其作者/配置与公开实现的历史差异已在本地来源审计记录，不能把论文表格当本地强基线。
- [Sim2Real SAR Image Restoration](https://arxiv.org/html/2601.01541) 是作者预印本，讨论 metadata-driven 模拟与联合去斑/旁瓣抑制；题名任务并非 SR。它可提示合成域差异的审计维度，不能支撑本项目 Task A 的真实域结论。

## 通用恢复方法与候选骨干

| 工作 | 作为 Phase G 的适用位置 | 边界 |
|---|---|---|
| [EDSR (CVPR Workshops 2017)](https://openaccess.thecvf.com/content_cvpr_2017_workshops/w12/html/Lim_Enhanced_Deep_Residual_CVPR_2017_paper.html) | CNN 超分架构参照；按 Task A 的单通道×2输入输出、数据和训练预算重新适配。 | 作者分数来自自然图像/其退化协议；本地任务适配不称作者配方复现。 |
| [SwinIR (ICCV Workshops 2021)](https://openaccess.thecvf.com/content/ICCV2021W/AIM/html/Liang_SwinIR_Image_Restoration_Using_Swin_Transformer_ICCVW_2021_paper.html) | Transformer 类超分与恢复架构参照；相同输入、目标和训练组下任务适配。 | 不因注意力或“全局信息”名称推断对本项目更优；需量化成本和效果。 |
| [MambaIRv2 (CVPR 2025)](https://openaccess.thecvf.com/content/CVPR2025/html/Guo_MambaIRv2_Attentive_State_Space_Restoration_CVPR_2025_paper.html) | 通用 restoration backbone 新近先例；若诊断指向长程建模不足，可作为后续候选。 | 不是 SAR 专用，也不证明线性复杂度下的 SAR 斑点恢复/高保真收益。 |
| [DiffIR (ICCV 2023)](https://openaccess.thecvf.com/content/ICCV2023/html/Xia_DiffIR_Efficient_Diffusion_Model_for_Image_Restoration_ICCV_2023_paper.html) | 将 diffusion 用于紧凑 restoration prior，而不是整幅输出图像，说明一般图像恢复存在不同建模方案。 | 自然图像先验/退化下的方法，不能证明 SAR likelihood、speckle 模型或本项目噪声尺度适用。 |
| [CDFormer (CVPR 2024)](https://openaccess.thecvf.com/content/CVPR2024/html/Liu_CDFormer_When_Degradation_Prediction_Embraces_Diffusion_Model_for_Blind_Image_CVPR_2024_paper.html) | 在 blind natural-image SR 中以 diffusion 估计 content/degradation prior，并交给 SR 网络，属于 prior estimation 先例。 | 其观测介绍使用 blur/downsample/additive Gaussian 等一般图像假设，不是 SAR 乘性 Gamma 证据。 |

## Optical、Flow 与公开资源

- [OGSFlow 作者仓库](https://github.com/AG-WDS/OGSFlow) 自述是 Optical-guided UAV-SAR SR 的两阶段 Flow Matching 框架，并提供 OGSFlow 与 OGSRL 下载说明。仓库称代码 MIT、OGSRL CC BY-NC 4.0，训练设置含 ×4/×8/×16；其 README 尚未给出可核对的论文引用信息。将它登记为作者代码/数据来源，不当作已出版的一手论文，也不把 SAR SR 直接等同于联合去斑。
- Optical guide 的可用性必须与 SAR-only 容量控制、Matched/Permuted/Missing、空间错位、时间间隔、Optical 有效区域以及 HR Optical 信息保留分别对照。Phase F5 的 AllClear screen 没有通过其冻结总效用门槛，不能支撑当前继续训练 Optical 分支。
- Phase F1 的现有 residual DDIM/likelihood 配置有强数值失稳机制证据，但没有验证修复；新近 RSDM/LSIR 又收窄了生成路线可声称的新颖性。停止当前配置不等于生成方法类普遍无效。

## 研究缺口与证据级别

**已核实事实：** SAR 的联合去斑与超分已有单时相/多时相、蒸馏、光学引导、跨成像模式、以及扩散式先例；自监督 SAR 去斑也有多种观测假设。自然图像领域已有 CNN、Transformer、Mamba 与 diffusion-prior SR/restoration 模型。

**当前观察：** Phase F Optical 效用主 gate 未过；Phase D/E/F 的若干 Flow/DDIM 配置已停止。它们只对各自固定数据、target、seed、训练和 evaluation protocol 成立。

**可检验假设：** Task A 的已知参考合成强度基线可量化结构、亮点与散斑的权衡；Task A 的容量匹配候选有无增益需由 diagnostic 结果提出、由一次独立 screen 检验。

**开放问题：** Task A 结果能否迁移到真实 SAR；有没有未用于选择的新 Task B source groups；能否取得可信低散斑 HR reference；任何候选是否跨 seed/source 稳定；Optical 是否在 SAR-only 容量匹配基础上有额外、配对特异且可复现效用。

**无支持主张：** 本项目首次联合去斑与 SR；首次采用 Mamba/flow/distillation/optical；普通 Transformer 或门控结构本身是机制创新；pixel mean 或生成 spread 已是校准不确定性；AllClear/SARptical noisy pseudo-target 指标证明 clean SAR 恢复或物理一致性。

## 研究优先级决定

1. **优先：** 建立匹配 reference/task 的 SAR-only 经典与学习型基线，明确退化、顺序、指标和总成本。
2. **优先：** 只从分区误差提出一个可证伪的确定性候选，并使用容量匹配控制及独立来源组 screen 检验。
3. **暂缓：** Optical、Flow/Diffusion、蒸馏和 Mamba 作为独立贡献的训练。只有前两条显示了可复现瓶颈/效益，再以新资格数据和冻结 protocol 重新审查。

本报告对应研究总纲 v1.9，不自动改变 C1–C6 历史状态；C2 v2 仍 `UNJUDGED`，C3-B 仍关闭。源文献和现有项目审计在 [related work matrix](related_work_matrix.csv)、[Phase F7](PHASE_F7_GENERATIVE_METHOD_DECISION.md) 及本地 literature audit records 中保留。
