## 2026-12-16 Phase L 多参考权重的目标偏差与模型级验证缺口

预登记的 CPU 标量 Gamma 试验表明，当前 MAD 距离可靠性权重会偏向本批参考的样本中位数：在 M=8、L=4、clean intensity 0.5 下，其目标偏差约为 −0.045 至 −0.066，且目标 MSE 高于等权均值。固定阈值变化 mask 的补充筛查在无变化时 FPR=13.26%，单参考 5%–20% 局部变化的 TPR 仅 13.58%–15.34%。这些试验不含图像空间结构真实性、地物变化多样性、错位或网络拟合，因此只定位候选定义本身的偏差/检出风险。仍需在同一模型、输入、初始化、训练更新与开发选择下比较等权、多参考稳健融合及 RRNS；检查网络是否补偿目标偏差，并量化亮点、边缘、辐射偏差和变化 mask 误报/漏报。CUDA 训练资源当前被其他进程占用，真实产品也受认证阻塞；目前不能判断这些候选的模型级价值或真实 SAR 适用性。此观察不更新 optical 效用、C2/C3 或总纲 gate。详见 [Phase L 研究报告](PHASE_L_RESEARCH_REPORT.md)与 [决策 D-2026-12-16-005](DECISION_LOG.md#d-2026-12-16-005--发现当前-rrns-权重在-gamma-目标上存在负偏差)。

L1 runner 的模型初始化现已在模型构建前固定 seed；CPU 重复 run 确认相同 seed 产生相同 checkpoint。矩阵恢复入口也已通过 CPU 故障注入，并校验源代码和输入/配置绑定。这解决了正式 L1 训练前发现的软件可复现性缺陷；CUDA 模型性能、clean/noisy 监督差异与优化器收敛仍完全未知。

**解析替代边界：** 在等方差、等协方差的参考模型中，线性无偏广义最小二乘解与算术均值相同。因而仅估计共同相关系数不能为当前 RRNS 候选提供非均匀权重收益；若异方差/参考质量无法由独立校准或采集元数据支持，等权均值应保留为无偏对照。后续应先冻结并测试独立估计的参考噪声方差，或依据独立来源元数据预筛低相关参考，再决定是否进入网络训练。此为模型假设下的解析推论，不是实际 SAR 证据。详见 [Phase L 研究报告](PHASE_L_RESEARCH_REPORT.md)。

**已知噪声统计的边界：** 独立校准 looks 在 IID、简化纹理/块相关和共同 Gamma 噪声相关 screen 中降低了各自模拟的目标 MSE；相关度最高的 k=0.8 条件下，估计边际 looks 权重 MSE 为等权的 0.4064，但为已知协方差 GLS 的 1.7345 倍。解析 patch 的局部变化/亚像素错位 screen 中，六种扰动下 MSE 低于等权，却只有无扰动基线通过全部偏差检查；20% 局部变化时偏差 +0.0259，1 px 错位时偏差 −0.0737。结果说明随机方差的降低没有消除目标偏差。当前剩余缺口是模型训练能否补偿偏差、可靠变化拒绝/配准校正能否在亮点和边缘护栏内改善恢复，以及真实多时相数据上的空间/时间协方差与校准有效域。所有机制诊断都是受控合成，不构成真实 SAR 可迁移证据。结果见[Phase L 报告](PHASE_L_RESEARCH_REPORT.md)、[参考相关协议](../../protocols/phase_l/phase_l_l3_reference_correlation_mc_v1.json)和[变化/错位协议](../../protocols/phase_l/phase_l_l3_change_shift_mc_v1.json)。

## 2026-11-30 F5 效用门槛失败后的剩余缺口

AllClear 的受控 Optical screen 中，Matched−M1 ΔPSNR 为 +0.03069 dB，95% CI 为 [+0.02506,+0.03560]，未达预冻结 +0.05 dB 门槛。当前同一 screen 不再用于调参或选择。F6 的残差幅值/频率相关与云影覆盖相关不能证明错误残差可由 Optical 结构预测；其中一个预登记“解释量”实际与响应量 ΔPSNR 是单调等价变换，已排除其机制解释。

关键缺口转为：取得来源、footprint、配对、时间差、数据表示与许可均可核验的新 development cohort；验证任务匹配 SAR-only 基线及配对的独立增量；若考虑生成方法，先证明残差结构可预测且存在可量化的分布级或点估计价值。AllClear 与历史 C1 的空间交叉、clean SAR 参照以及跨区域稳健性仍未知。不得从本轮子组中挽救 gate，也不启动 C3-B。结果见[F阶段最终审查](PHASE_F_FINAL_RESEARCH_DECISION_REVIEW.md)。

## 2026-11-28 生成候选停止；新 SAR 参考数据仍待资格审计

两项表示域 Task B 生成方法都未达到冻结门槛；已复用的 70 个 development 组不再加候选或调参。AllClear 的角色差异已通过任务 JSON 交叉：额外 34 个 train 行没有样本，另有 334/13 个清单 ROI 未出现在已查 JSON；逐项原因未知。该数据仍输出 Optical 且无 clean SAR target。既有 Mendeley GT25 来源已进入 Task B，但真实单景 SAR 包缺少直接配对键而未使用；该代理不构成新 cohort 或真实 SAR 输入/目标实验。另发现 SAR-NDIP/DG-SARFM 的 FANS 去噪预训练资源，但其源数据许可、逐样本 provenance、固定 split、数据规模和本地交叉未核；其 noisy/denoised patch 也不能构成 SAR–Optical 配对或 SR 目标。当前缺口是先审该资源能否合法、可分组地支持 SAR-only 预训练，同时继续寻找不同的合格 restoration development 来源。多时相均值不能写作 clean truth。详见[广域数据路线](PHASE_E_BROAD_SAR_DATA_ROUTE_REVIEW_20261128.md)。

## 2026-11-26 有限空间 pilot 已结束；跨城区证据与局部高回波支持仍缺

SARptical 柏林 pilot 已完成，但双三次锚定 Flow Bridge 落后任务适配 SwinIR，且当前高回波 mask 在 0/8 development 组达到冻结最小像素数；当前配置已停止。该结果只覆盖单城区 SAR dB noisy pseudo-target 与 bicubic ×2 表示域任务。下一轮若开展，需先获得多采集区域、来源组及足迹可核验的 development，并在新预登记协议中确保局部高回波统计有效；不能使用本次开发集事后降低阈值。BigEarthNet 官方 train/validation 的来源代理交叉和八邻接仍未解决，官方 validation 不能直接替代独立来源组。结果见[Research Decision Review](PHASE_D_SARPTICAL_SPATIAL_PILOT_RESULTS_20261126.md)。

## 2026-11-25 单城区空间 pilot 与跨来源恢复证据仍缺

SARptical metadata 容许 28 个 250 m 网格组/1,528 个保守内缩 SAR patch，有限空间划分已用于检验 SAR-only 表示域训练流程；其单一柏林城区、noisy dB target 和中心级 SAR/Optical 配准不足以验证 clean SAR 去斑、跨城泛化或 Optical 像素增量。BigEarthNet v2/reBEN 具有多国 SAR scenes 与 geospatial split，但官方 train/validation 的 acquisition 时间代理共享 241 组，分别覆盖两角色绝大多数记录；另有 23,453 对八邻接 patch。官方 validation 因此暂不具备来源独立资格。须从官方 train+validation 重划，并核验完整 source scene、空间足迹、本地 C1 身份与 10 m 产品适配。pilot 已完成；详情见[空间 pilot 设计](PHASE_D_SARPTICAL_SPATIAL_PILOT_DESIGN_20261125.md)、[结果复核](PHASE_D_SARPTICAL_SPATIAL_PILOT_RESULTS_20261126.md)、[数据源审计](PHASE_D_BROAD_SAR_DATA_SOURCE_AUDIT_20261125.md)和[BigEarthNet 元数据审计](PHASE_D_BIGEARTHNET_METADATA_AUDIT_20261125.md)。

## 2026-11-24 D2 观测梯度缺口

当前正值观测项在 `z<0,y>0` 区域经双重 clamp 后梯度为零；这会使 posterior guidance 无法修复负振铃与正观测的冲突。未来要提出明确定义的支持域模型和边界测试，当前 D2 配置已停止。详见 [审查复核](PHASE_D2_RESEARCH_DECISION_REVIEW_20261124.md)。

# 候选研究缺口

## 2026-12-21 L4/L5之后的正式证据缺口

L4虽有512组一次性评价，但四臂各只有一个训练seed，且conditioned模型呈现明显名义质量损失与组合退化收益。尚缺三seed配对复现、全压力strata的结构/亮点/辐射护栏与成本核算。L5 v1z虽然使用真实RTC输入，但全部12个地理组此前均已读取；4个开发组的M3目标带噪且无clean reference，结果只支持pseudo-target一致性观察，不能证明clean restoration。完成L5后，需按冻结v1a完成L6独立评价与stress，才能判断总体方案是否具备稳定、任务匹配的收益。


## 2026-11-24 SAR 表示域 clamp 零值的后验建模未解决

观测约束扩散 Pilot 中，pixel-mean 的正值 Gamma 负对数项显著降低，但零值 hinge 约束和违规率高于 SwinIR，且图像质量落后约 10.66 dB。当前证据指出“正值项”和“clamp 零原子”不能分别改善后就视为完整观测相容；零项采用的 `relu(z)^2` 是可微近似，不是已验证的精确零质量似然。新研究缺口是：在真实冻结表示域里确定合理的零值概率质量、梯度尺度与图像质量权衡，并在新的独立来源组上预注册验证。当前不基于同一 development 调权、不继续原扩散配置。详见[观测约束 Pilot 复核](PHASE_D2_RESEARCH_DECISION_REVIEW_20261124.md)。

## 2026-11-09 生成机制先例扩大，但 SAR 任务证据仍缺

CODSR 已覆盖自然图像单步扩散超分与梯度区域化先验激活；条件 Flow Matching 已覆盖模拟式贝叶斯后验采样。后续不能把单步采样、区域门控或通用后验 Flow 单独当作新颖性。仍未回答的本地问题是：在 SAR 去斑/超分联合输出上，匹配 optical 是否带来稳定增益、生成样本是否保留 SAR 表示域统计、所用退化/观测假设是否可核验，以及 optical 错配时能否安全回退。当前这些问题各自受 C2/C3/C4 既定阶段与门槛约束；本轮文献没有提供答案。见[审查报告](../../experiments/literature_audits/flow_and_one_step_sr_prior_art_20261109_v1/审查报告.md)。

## 局部亮点护栏阈值只做过解析合成敏感性 — 2026-11-09

独立 Gamma 模型的 108 组解析计算显示，固定阈值 0.25 的单 draw 目标命中率随目标均值与 Gamma 形状从 8.72×10⁻¹² 到 0.999989；按独立像素计算的整图误报概率也强烈依赖分布形状。该计算没有项目影像、空间相关或模型输出，不能校准真实阈值。剩余问题是如何在受限的 normalized PNG 表示域为局部目标/背景统计预先定义阈值来源、掩膜和空间误报处理；它仍是评价设计候选，不代表 SAR 物理或正式 gate。见[阈值敏感性报告](../../experiments/synthetic_cpu/c3a_bright_scatterer_threshold_sensitivity_cpu_20261109_v1/报告.md)。

## 全图评分对单个目标的分差受图幅稀释 — 2026-11-09

单亮点漏检的 64×64 至 256×256 合成扫描显示，全图评分的绝对配对差随亮点密度下降而约按面积缩小；当前配对构造中排序仍保持，但不代表真实模型检出率。尚未覆盖多亮点密度、非均匀背景、目标形态或实际预测集合；跨图幅方法比较须控制目标密度，局部护栏也需要单独验证。见[图幅敏感性报告](../../experiments/synthetic_cpu/c3a_bright_scatterer_resolution_sweep_cpu_20261109_v1/报告.md)。

## C1 SEN12MS train-only 文件级身份交叉仍不可用 — 2026-11-09

公开作者训练清单过大，现有网页和网络接口未能提供正文；三个 C1 train-only 文件名搜索没有形成可核验交叉。既有清单哈希审计未保留原始文本，因此无法对冻结 C1 train/development 做离线映射。该缺口不是“无匹配”的证据；在获得可读取的官方 train/development 身份交叉前，不传递地理参考，也不提升来源组独立性表述。见[获取尝试报告](../../experiments/data_audits/c1_sen12ms_trainlist_access_attempt_20261109_v1/report.md)。

## C1 来源组的地理与 patch footprint 映射仍缺 — 2026-11-09

发现 SEN12MS 官方作者资料提供地理参考 GeoTIFF 和 ROI/patch 命名，但它与 C1 v2 PNG 的逐文件身份尚未核实。分类 `train_list` 不是 C1 划分，不能将其空间属性直接移植。只有获得仅限 train/development 的可追溯文件级映射后，才能评估坐标或 footprint 交叠；目前仍不能声称地理/采集独立。见[来源复核](../../experiments/data_audits/c1_sen12ms_georeference_crosswalk_recheck_20261109_v1/report.md)。

## 方向错配诊断仅覆盖平稳可分离场 — 2026-11-09

横纵相关值 0.75/0.35 互换的合成场中，现行逐边变差分数可以识别方向错配；但该案例只覆盖平稳可分离 AR(1) logistic-normal 场。h=8 单尺度区分较弱，其他 lag、边缘/散射点、非平稳方向变化和本地 SAR 输出均未验证。尚无依据修改评分实现或给 lag 设权重。见[诊断报告](../../experiments/synthetic_cpu/c3a_spatial_variogram_anisotropy_cpu_20261109_v1/report.md)。

## 多尺度变差分数的参数稳健性仍不完整 — 2026-11-09

相关强度敏感性诊断扩展了单一 ρ=0.8 结果：ρ={0.4,0.6,0.8,0.9} 的 8 个 AR(1)/RBF 真值条件中，7 个达到预登记区间和排序门槛；ρ=0.4、RBF 真值的排序率为 0.600，低于 0.65。故多距离分数仍是待比较候选，且其区分力依赖参数与真值方向。尚缺非平稳结构、散射点、边缘和本地 SAR 表示案例，真实评价前仍需另行冻结距离、权重与汇总规则。见[敏感性实验](../../experiments/synthetic_cpu/c3a_spatial_variogram_correlation_sweep_cpu_20261109_v1/report.md)。

## 空间分布评分的距离覆盖仍未验证 — 2026-11-09

单邻接变差分数可能无法区分具有相同边际与一阶相关、但长程依赖不同的生成集合。一个预登记的 24×24 logistic-normal AR(1)/RBF 诊断中，`h=1` 排序约为机会水平；四距离等权变差分数在两种真值方向分别以 0.990/0.857 比例选中正确协方差。然而该结论只对应一个平稳可分离协方差对照；其他距离、非平稳结构、亮点与 SAR 图像域尚未验证。因此真实生成评价仍须把距离集合、权重和边界作为预先冻结的设计参数，而不是直接迁移这组值。详见[合成诊断](../../experiments/synthetic_cpu/c3a_spatial_variogram_multiscale_cpu_20261109_v1/report.md)和[C3-A 多样本补充设计](C3A_DISTRIBUTION_EVALUATION_ADDENDUM_DESIGN_20261109.md)。

## 复数 SAR 扩散去斑已有物理引导先例，JDSR 与 optical 效用仍未回答

PCSDD 已在复数 SAR SLC 域结合各向异性 PDE 漂移、学习型 score 修正和 blind-spot 自监督，并在强度域使用 Gamma 似然及 ENL 等约束。因此，通用物理引导/扩散去斑不能单独构成本项目的新颖性。现有全文没有 SAR 超分观测模型、optical 条件、几何错配或回退实验。本地仍需回答 normalized 8-bit PNG/noisy pseudo-target 表示域下的 SAR 联合去斑与超分、optical 的增量价值，以及相应可靠性边界；PCSDD 的复数 SLC 假设不能直接替代这些证据。详见[全文审查](../../experiments/literature_audits/pcsdd_complex_diffusion_despeckling_fulltext_20261109_v1/report.md)。

## 多样本评价量尚未在真实 SAR 输出分布上验证 — 2026-11-09

已知分布诊断表明，均值点估计误差、样本距离、模态质量、支持率、逐像素 CRPS、整图能量分数和空间变差分数回答不同问题；样本数影响有限集合估计波动。图像域受控案例中，边缘分布正确不保证空间依赖正确。通用评分规则来源也表明，整图能量分数对依赖失配可能不够敏感，变差分数不是严格适当且仅概括预先选定的像素对统计。当前仍没有本地模型 draw、SAR 表示域生成分布参照、draw 依赖估计或校准检查。C3-A v3 只覆盖协议内的逐 draw 指标及逐像素标准差，无法事后恢复未保存的分布评价。真实评价须先冻结互补指标、空间权重/边界、所需输出/统计量与计算预算；合成案例中的数值阈值不迁移为正式设置。详见[评分规则来源核验](../../experiments/literature_audits/proper_scoring_rules_multisample_eval_20261109_v1/report.md)、[评价量诊断](../../experiments/synthetic_cpu/c3a_distribution_metric_sanity_cpu_20261109_v1/report.md)、[样本数诊断](../../experiments/synthetic_cpu/c3a_distribution_draw_count_cpu_20261109_v1/report.md)、[图像空间依赖指标诊断](../../experiments/synthetic_cpu/c3a_image_distribution_metrics_cpu_20261109_v1/report.md)及[C3-A 源码/协议审查](C3A_MULTI_SAMPLE_DEPENDENCE_AUDIT_20261107.md)。

## SAR-only 联合去斑/超分已有非生成式直接先例 — 2026-11-07

Amieva 等人的 IW→SM 研究是直接 SAR 联合恢复先例，因此“此前没有 SAR 联合去斑和超分工作”不是可用的宽泛研究缺口。当前仍需回答的是本地归一化 PNG/noisy pseudo-target 设置下的任务匹配比较、光学增量效用及其失效边界；该论文没有 optical 或错配实验，不能提供这些证据。其整集百分位先于拆分的评估边界也应保留。见 D-2026-11-07-055 与[全文审查](../../experiments/literature_audits/amieva_direct_fulltext_followup_20261107_v1/report.md)。

## SAR 联合扩散先例边界需等待 IOP 正文 — 2026-11-07

一个 IOP DOI 线索的题名直接指向 SAR 联合去斑与超分，但 IOP 正文与可验证作者稿尚未取得；现有仅为 ResearchGate 摘要级二手信息。该线索足以要求避免宽泛“无直接先例”表述，却不足以确认方法、比较协议或结果。优先等待新的可验证全文路径，期间不把二手摘要当作本地方法设计依据。见[来源复核](../../experiments/literature_audits/frequency_enhanced_sar_jdsr_source_check_20261107_v1/report.md)。

## 生成式 SAR 超分辨率须区分单样本与均值点估计 — 2026-11-07

MONTI 2026 的 SAR 两阶段潜扩散作者稿报告结构超分后生成散斑，并展示像素均值可提升 PSNR/SSIM；该均值会改变原生成分布，不能当作单个生成样本。独立 Gamma CPU 诊断验证，在理想独立乘性噪声下 K 样本均值的方差按 `1/K` 缩小、ENL 按 K 增长。此观察只限解析合成模型。现有 C3-A 多 draw 评价采用逐次指标汇总，边界正确；真实模型的样本分布与波动仍待训练后评价。见[全文审查](../../experiments/literature_audits/monti_two_stage_sar_sr_20261107_v2/report.md)和[CPU 诊断](../../experiments/synthetic_cpu/c3a_sample_mean_variance_cpu_20261107_v1/report.md)。

相关性补充实验进一步显示，该均值收益依赖 draw 间独立性：共同 Gamma 分量模型中，K=8 的 PSNR 增益随相关系数 ρ 从 0 增至 0.5、0.9、1，约从 9.03 dB 降到 2.49、0.40、0 dB。真实模型的 draw 相关性仍未知；不能把独立噪声的收益推广到模型样本。见[相关 draw 诊断](../../experiments/synthetic_cpu/c3a_correlated_draw_mean_cpu_20261107_v1/report.md)。

当前 C3-A v3 evaluator 不估计显式 draw 依赖，也不保留预测图用于事后求像素均值；这是冻结协议范围，不是缺陷。真实任务若要估算 draw 依赖或均值点估计，需在预测生成前另行冻结采样数、指标与存储/在线统计规则；当前 C3-A 结果不支持这些后设分析。见[协议/源码审查](C3A_MULTI_SAMPLE_DEPENDENCE_AUDIT_20261107.md)。

## SAR-to-optical 条件 flow 已有先例；SAR 输出 JDSR 问题仍未回答 — 2026-11-07

ICLR 2026 ML4RS Workshop 作者稿描述以 SAR latent 为条件的 flow matching 光学生成；IEEE Xplore 有同题名 GRSL Early Access 记录。通用 SAR 条件 flow 与结构一致性不能单独构成本项目新颖性。该工作生成 optical，而不做 SAR 输出去斑/超分或使用 optical 辅助 SAR 恢复；因此本地 Q1/C3-A 仍须由匹配 SAR-only 对照、冻结数据协议和模型实验回答。期刊全文与 workshop 版本对应、按场景分组的拆分尚未核实。见 D-2026-11-07-050 和[来源审查](../../experiments/literature_audits/sar_conditioned_flow_sar_to_optical_review_20261107_v1/report.md)。

## 条件扩散 SAR 去斑已有直接先例，联合 SR 与 optical 价值仍未解决 — 2026-11-07

DiffusionSAR 的一手全文表明，以观测 SAR 为条件的扩散去斑、Gamma speckle 合成及其 log-Yeo–Johnson 噪声变换已有工作。该文没有 SAR 超分或 inference-time optical，故不能将宽泛去斑扩散作为本地独占主张；本项目仍待检验联合去斑/超分任务收益、表示域适配与 optical 的增量价值/失效边界。当前 C3-A 训练暂停且效果未知，不构成反证或支持。详见 D-2026-11-07-026 与[全文审查](../../experiments/literature_audits/diffusionsar_conditional_sar_despeckling_fulltext_20261107_v1/report.md)。

## C1 v2 train/development 官方文件来源链已核实，地理交叉表仍缺 — 2026-11-07

冻结协议、暂存脚本和 manifest 将 C1 v2 train/development 的 3,600 个文件连接到 TUM MediaTUM 条目 1436631，并记录官方 SHA-512 文件校验。旧 `fixed_train_dev2k` / `fixed_val_dev2k` 审计的零精确匹配只适用于其历史输入，不适用于 C1 v2；`./data/` 数字命名子集仍未映射。现有清单没有坐标、日期、轨道或 patch footprint，故不能声称地理/采集独立，也不能排除局部空间重叠。在线 TUM/OAI-PMH 当前 HTTP 429 只阻止刷新，不覆盖已保存的获取记录。见 D-2026-11-07-009 和[C1 来源链核查](C1_OFFICIAL_SOURCE_METADATA_AUDIT_20261107.md)。

## C2 零背景对比差只能描述既有失败样本 — 2026-11-07

已对 6 条 development 零目标背景中位数记录应用零安全均值/中位数对比差，但样本由旧指标失败筛选、每条件仅 1–2 条且总计 2 个来源组。该方法补足了“分母为零时如何描述目标—背景差”的指标缺口，没有解除原 C2 fail-closed，也没有回答完整开发集或独立来源上的 optical 增量效用。后续若将该合同扩展到更多 development 样本，须另行预登记并明确它只是复用 development 的描述分析；不得把本次结果用于晋级或物理一致性主张。见 D-2026-11-07-005。

## C1 v2 来源组拆分通过元数据互斥核验；地理独立仍是开放缺口 — 2026-11-07

冻结清单的三个角色按 `source_group_id` 互斥，train/development 的样本路径和官方文件哈希也互斥。裸 `scene_id`/`patch_id` 有跨季节根目录复用，不能据此认定身份重叠；同时，现有元数据没有坐标、采集日期或 patch footprint。因此可报告来源场景文件夹级隔离，不能上升为地理/采集独立或无部分空间重叠。该拆分事实不支持任何 SAR 质量或 optical utility 假设。详见 D-2026-11-07-003。

## 通用流逆问题与生成式 SAR 回波成像不是本地 PNG-JDSR 证据 — 2026-11-07

MS-Flow 已在通用图像逆问题中使用多重射击流轨迹优化，并报告自然图像超分；UAV SAR Imaging 预印本已在复数反射率与 MIMO-OFDM 回波模型下使用扩散后验重建。因而不能把“流模型求逆问题”“生成先验加观测一致性”或“SAR 扩散成像”单独概括为本项目新颖性。本项目尚待回答的是其固定 8-bit 表示域 SAR 栅格、noisy pseudo-target、optical 条件与失配/可靠性边界下的具体问题；这些先例没有给出本地有效性或 optical 增益证据。当前训练暂停使 C3-A 尚无质量结果，不能越过 C3 gate 推进 C4/C5/C6。见 D-2026-11-07-002 与[文献审查](../../experiments/literature_audits/sar_echo_and_flow_trajectory_prior_art_20261107_v1/report.md)。

## C3-A 条件采样稳定性尚无本地观察 — 2026-11-05 17:24（中国标准时间）

原 C3-A 单次固定噪声筛选不足以估计同一 checkpoint 的采样波动，因此已冻结四次 draw 的 development 补充协议。复核后在任何载荷访问前发布 v2，加入由固定 LR/noisy pseudo-target 生成并复用于所有方法/采样的 edge mask、EPI、边缘强度比及 mask manifest。AISAR C3-A 专项测试 18 项通过，加入共用 evaluator 回归后合计 44 项通过；GPU 等待会话 `77673` 最近观察到 4 个计算进程和 1,186/4,096 MiB 空闲，训练和完整 development 指标均未运行。该复用 development 的描述性诊断不构成独立泛化或后验校准证据。见[协议 v2](../../protocols/mmcanet_phase_c3a/multi_sample_stability_c1_v2_20261105_v2.json)与[等待记录](../../experiments/diagnostics/c3a_gpu_wait_20261105_v3/manifest.json)。
## Flow Matching 的 SAR-only 可行性仍无完整训练证据 — 2026-11-05

已基于 C1 v2 train/development 预登记 `x2_light` SAR-only conditional flow 小筛选，代码和单样本 CPU 通路通过；GPU 预检资源不足，完整训练与 200 个 development 身份评价尚未运行。当前因此没有任何本地 flow 质量或效用观察，C3/H3 仍开放。通用输入中心化流源已有自然图像超分先例 RFMSR；本地可检验问题是该机制对固定的 noisy SAR pseudo-target 是否有可复现的任务效用，而非提出通用 flow 机制。见 D-2026-11-05-002、[预登记协议](../../protocols/mmcanet_phase_c3a/sar_only_flow_c1_v2_20261105_v1.json)和[扩散可行性记录](diffusion_feasibility.md)。

## confirmation 复核后 Q1 仍未判定 — 2026-11-05

冻结 C1 v2 划分已沿用，未重新切分。200 个 confirmation 样本上的 matched optical 对 SAR-only PSNR 增益在四种退化条件下为 −0.0114 至 +0.0048 dB，均未达到预设继续门槛；执行器在载荷访问后修订并技术恢复重跑，故只能作为描述性结果。Q1 仍开放，不能声称稳定 optical 增益，也不能据此推断 optical 必然无效。来源组文件夹互斥之外的地理/采集独立性及精细空间重叠仍未核验。C2 v2 原 gate 仍未判定，B1 未晋级，B2/B3 关闭。见 D-2026-11-05-001、[实验登记](EXPERIMENT_REGISTRY.md)和[执行结果](../../experiments/phase_c2_confirmation_c1_v2_20261105_amended_v2/report.md)。

## C2 v2 已完成探索训练；光学增量价值仍未判定 — 2026-10-31

沿用冻结 C1 v2 划分完成固定输入生成和八组 ×30 epoch 训练。正式 screen 因必需 median TBR 在两个 development 身份上未定义而 fail-closed，C2 v2 gate 未判定。非门槛诊断观察到 matched optical 相对 SAR-only 的四条件 PSNR 增益接近零且区间均跨零；matched 对 permuted optical 有小幅正差值。因而 Q1 仍开放，且当前指标定义、单 seed 和 development 复用不足以支撑稳定结论。Q2 可迁移线索及 Q3–Q6 仍未回答；来源组地理/采集交叉证据和精细空间重叠也仍缺。详见 D-2026-10-31-007 和[实验登记](EXPERIMENT_REGISTRY.md)。

## C2 代码合同完善不改变研究缺口状态 — 2026-10-30

协议/来源绑定、未定义指标拒绝和掩膜记录 helper 已有首轮实现，但来源可追溯数据、跨条件一致性、任务匹配模型实验和正式报告 runner 仍缺。Q1–Q6 的假设状态没有因合成代码测试而改变。

更新日期：2026-10-30。下列内容均为待进一步审查的假设，不是已确立的新颖性主张。

## 通用流后验采样已有先例；SAR/JDSR 条件模型仍未验证 — 2026-10-30

已有贝叶斯条件流离线学习先验—观测映射，也已有固定流先验后的似然引导和源空间后验采样。它们回答通用反问题中的推断机制问题，没有回答归一化 SAR PNG、带噪伪目标、联合去斑／超分和配对光学条件是否对应合理后验。项目的具体开放问题仍是：可核验来源与独立分组下，能否建立任务匹配的表示域观测模型，并证明其相对确定性 SAR-only 联合恢复的增量效用；光学负迁移时能否安全退回 SAR 证据。见 D-2026-10-30-007 和[审查报告](../../experiments/literature_audits/flow_posterior_sampling_frontier_20261030_v1/report.md)。

## OGSFlow 已描述两阶段光学引导流超分；联合恢复效用仍待检验 — 2026-10-30

OGSFlow README 描述了结构估计后进行条件流生成，并称两阶段均使用可靠性门控引导融合。因此，单独提出相同的一般架构或门控不能支撑新颖性。仍开放的问题是：在来源组可追溯、任务匹配的条件下，光学信息相对 SAR-only 联合去斑／超分能否产生可重复增益；观测模型是否适合声明的数据表示；错配时是否能降低 SAR 输出损害并可靠回退。仓库说明本身没有回答这些问题，也没有提供本地证据。见 D-2026-10-30-006 和[审查报告](../../experiments/literature_audits/ogsflow_readme_details_20261030_v1/report.md)。

## DiSpeckle 书目线索尚未核实，不改变现有缺口 — 2026-10-30

ORCID 记录提供一条题名和 DOI 线索，但未取得出版方全文或作者稿。现有资料不足以判断其方法是否涉及与本地任务相同的观测模型、超分目标或光学条件。它不构成已验证的新颖性边界，也不改变当前缺口；保持为未核实线索。见 D-2026-10-30-005 和[审计报告](../../experiments/literature_audits/dispeckle_metadata_route_20261030_v1/report.md)。

## 自然图像参考超分辨率已有自适应可靠性先例；SAR 任务效用仍开放 — 2026-10-30

Ada-RefSR 为扩散式参考超分辨率中的自适应参考门控及无关参考/模糊/仿射压力测试提供直接先例。STMP-DiT 提供阶段感知多模态先验引导的相关证据，并由作者报告了不准确语义提示导致虚构纹理的案例。项目中更具体的开放问题是：相对于匹配的 仅 SAR 联合恢复，经过验证且推理时可用的 光学 可靠性信号能否降低 SAR 输出恢复中的负迁移，同时保持亮散射点和结构保真度。两篇论文都未确立这一研究缺口为贡献，也未提供本地证据。见 D-2026-10-30-004 和[审查记录](../../experiments/literature_audits/adaptive_reference_guidance_prior_art_20261030_v1/report.md)。

## VFM 缩小条件流映射恢复的新颖性范围，但不提供 SAR 证据 — 2026-10-30

VFM 是条件流映射逆问题及图像 ×4 超分辨率的直接先例，其实验使用 ImageNet、已知线性算子、成对底层图像和加性高斯观测噪声。因此，条件流映射后验恢复本身不能作为新贡献。已基于冻结 C2 表示域退化链及其已含噪伪目标解析推导连续域逐像素 Gamma 密度；完整变分目标、零值支撑数值行为和 float32 观测语义尚未验证，也不支持任何物理解释。仍待回答的任务匹配问题是：VFM 未评估 SAR 散斑、光学引导的 SAR 输出或雷达亮散射点保持。BFM 仅是通用效率先例。见 D-2026-10-30-001/002/003 和[来源审查](../../experiments/literature_audits/flow_inverse_generation_prior_art_20261030_v1/report.md)。

## Reliability-aware SAR–optical fusion is prior art outside restoration — 2026-10-29

Vulli et al. (2026) report a sample-dependent SAR/optical gate for patch-level land-cover classification under synthetic optical degradation. This further rules out a generic reliability gate as a standalone novelty claim. The paper does not test SAR-output restoration, joint despeckling/SR, scattering fidelity, controlled geometric mismatch, or SAR-only reconstruction fallback. Its publisher-indexed discussion reports heavy-noise instability and a one-region/season source limitation. The reliability mechanism remains a candidate only if restoration-specific experiments establish utility, failure reduction, and safe fallback over matched SAR-only controls. Direct publisher file access was unavailable; see D-2026-10-29-021 and the [bounded audit](../../experiments/literature_audits/reliability_aware_sar_optical_classification_20261029_v1/report.md).

## GLCdiffcr narrows generic conditional-consistency diffusion novelty — 2026-10-29

GLCdiffcr applies SAR-guided conditional diffusion and an optical pixel/SSIM consistency loss to cloud-free optical reconstruction. It shows that generic conditional-consistency diffusion in SAR–optical imagery is prior art. The abstract does not establish SAR-output restoration, a SAR forward-model likelihood, joint despeckling/SR, geometric mismatch tolerance, or SAR fallback. The task-specific SAR observation-consistency question remains open. See D-2026-10-29-018 and the [audit](../../experiments/literature_audits/glcdiffcr_sar_guided_optical_cloud_consistency_diffusion_abstract_20261029_v1/report.md).

## DMDiff narrows multimodal diffusion and cloud-gating novelty, not SAR restoration — 2026-10-29

DMDiff is a SAR-conditioned diffusion method for cloud-free optical reconstruction with a gated cloudy-image branch. It makes generic claims about multimodal conditional diffusion or learned gating under invalid optical pixels untenable as novelty by themselves. Its optical output and cloud-mask condition do not answer optical utility for SAR-output restoration, joint despeckling/SR, geometric misregistration, or SAR fallback. The publisher-indexed text leaves the real-data ROI assignment unclear and the linked repository has no code at the reviewed snapshot. See D-2026-10-29-017 and the [audit](../../experiments/literature_audits/dmdiff_optical_cloud_removal_diffusion_fulltext_excerpt_20261029_v1/report.md).

## CDD narrows optical–SAR diffusion-fusion novelty, not SAR restoration evidence — 2026-10-29

Liu and Chang's CDD abstract describes conditional diffusion for optical–SAR multimodal clustering, generating optical from SAR and using learned features for clustering. It does not establish SAR-output restoration, JDSR, optical utility over a matched SAR-only restoration model, or mismatch-safe fallback. The narrower restoration question remains open, subject to the current B1 and data gates. Full text and code attribution remain unresolved. See D-2026-10-29-016 and the [abstract-level audit](../../experiments/literature_audits/conditional_dual_diffusion_optical_sar_clustering_abstract_20261029_v1/report.md).

## Diffusion posterior sampling for optical–SAR fusion is adjacent, not SAR-output JDSR evidence — 2026-10-29

Zhang et al.'s SDIF applies SAR-BM3D preprocessing and a variational diffusion fusion objective with semantic classification guidance. The article's output is a fused image assessed for image-fusion and landscape-classification metrics. It does not answer whether optical improves a matched SAR-only joint despeckling/SR model or whether a SAR-output estimator can reject mismatched optical input. Equation 20 uses annotation-based semantic guidance in reverse sampling, but inference-time label availability is unresolved. This narrows broad optical–SAR diffusion-fusion novelty without establishing the local research gap as a contribution. See D-2026-10-29-015 and the [audit](../../experiments/literature_audits/sdif_remote_sensing_image_fusion_fulltext_20261029_v1/report.md).

## Flow posterior-sampling fidelity under a SAR observation model remains open — 2026-10-29

FlowDPS supplies a general flow-prior guidance method, while the 2026 posterior-transport preprint shows, in one controlled exact 2D example, that FlowDPS-style trajectory guidance can misweight posterior modes even when the source-reweighting identity is exact. Its image-scale method is separately described as heuristic and is not posterior-calibrated. Neither source evaluates SAR multiplicative noise, optical-conditioned SAR output, or the local noisy normalized-PNG pseudo-target. If a posterior-sampling route is later authorized, the unresolved question is whether a locally supported likelihood and practical sampler yield useful, distribution-faithful SAR restorations, not merely improved pointwise metrics. This is methodological context, not evidence for or against conditional flow training. See D-2026-10-29-013 and the [audit](../../experiments/literature_audits/flow_posterior_transport_source_review_20261029_v1/report.md).

Full-text SAR split-Gibbs work supplies direct measurement-domain diffusion-posterior prior art: a complex Fourier sampling operator, additive Gaussian measurement noise, and alternating likelihood/prior updates. Its data and operator do not validate a Gamma likelihood over the project's normalized-PNG pseudo-targets. The unresolved local question remains whether an observation model supported by the eligible data can improve raster SAR JDSR while preserving optical utility and fidelity. See D-2026-10-29-014 and the [source audit](../../experiments/literature_audits/sar_split_gibbs_posterior_imaging_fulltext_20261029_v1/report.md).

## Recent flow-matching SAR-to-EO work is reverse-task prior art — 2026-10-29

ContraFM-S2O and ReFlowSET apply flow matching to SAR-conditioned optical/EO generation. They narrow generic SAR/optical generative-method novelty, but they do not test optical input for SAR-output restoration, JDSR, or SAR fallback. ReFlowSET discusses local misalignment without a controlled shift/warp tolerance experiment. The narrower optical-utility and SAR-output robustness questions remain open, not established gaps. See D-2026-10-29-010 and the [audit](../../experiments/literature_audits/sar_to_eo_flow_matching_preprints_20261029_v1/report.md).

## γ-Bridge narrows Gamma-diffusion novelty but not the optical JDSR gap — 2026-10-29

The look-parametric Gamma–Lévy bridge is direct SAR-only generative despeckling prior art. Its natural-image synthetic training and author-reported no-reference real-SAR evaluation do not establish optical utility, joint super-resolution, mismatch robustness, or calibrated likelihood validity for the local data. The remaining question is not whether a Gamma-structured SAR denoiser exists, but whether eligible optical input adds value to joint SAR restoration under a validated target and observation model. See [D-2026-10-29-008](DECISION_LOG.md#d-2026-10-29-008--add-gamma-bridge-as-sar-only-gamma-diffusion-prior-art) and the [supporting audit](RESEARCH_CHARTER_SUPPORTING_AUDIT_20261029.md).

## Conditional generative SAR restoration lacks a local task-matched evidence chain — 2026-10-29

Primary flow-matching and posterior-guidance methods provide candidate training and inference tools, but do not establish a valid likelihood for the local normalized 8-bit pseudo-targets. Direct optical-guided joint SAR SR/denoising (HSFMamba), optical-assisted diffusion despeckling (GCOANet), SAR posterior diffusion for despeckling, and “physically consistent” SAR SR (ProSR) narrow broad novelty claims. The open question is narrower: after optical utility is shown against a matching SAR-only JDSR baseline, can conditional generation retain that benefit while satisfying a verified SAR observation model and reducing measured negative transfer under optical failure? Current local representation and C2 status do not yet answer it. See the [supporting audit](RESEARCH_CHARTER_SUPPORTING_AUDIT_20261029.md).

## CloudLULC narrows degraded-optical fusion novelty, not SAR restoration evidence — 2026-10-28

CloudLULC's author-described optical reliability modulation addresses cloud-contaminated optical features for semantic LULC mapping. It narrows a generic claim that reliability-guided SAR–optical fusion under degraded optical input is new. The reviewed arXiv abstract and official README do not evaluate pixelwise SAR reconstruction, SAR despeckling/SR, the optical-vs-matched-SAR-only restoration comparison in H1, geometric misregistration tolerance, or safe fallback to a SAR-only restoration output. Cloud contamination and spatial misregistration must remain separate research conditions. Full text, runnable code, split independence, and journal status remain open. See D-2026-10-28-065 and the [source audit](../../experiments/literature_audits/cloudlulc_cloud_degraded_semantic_fusion_20261028_v1/report.md).

## Direction-aware matching metadata does not close the restoration gap — 2026-10-28

The search-indexed publisher listing and official citation record establish a 2026 SAR–optical image-matching paper's bibliographic identity, but its article text was inaccessible. Its specific method, split, independent reference-point design, controlled geometric perturbations, and code remain open. The title narrows generic registration novelty only; it does not establish optical utility for SAR despeckling/SR, local residual registration, or a mismatch-safe restoration fallback. See D-2026-10-28-064 and the [metadata-only audit](../../experiments/literature_audits/direction_aware_sar_optical_matching_metadata_20261028_v1/report.md).

## MTDN change-aware despeckling does not close the optical-reliability gap — 2026-10-28

MTDN uses SAR-derived temporal change information to constrain despeckling across repeated dual-polarization observations. This is adjacent prior art for task-derived reliability cues, but it has no optical inference input or SR output. It does not establish whether optical information adds value over a matched SAR-only joint restoration model, how optical mismatch should be detected, or when a SAR fallback is safe. Treat any transfer to cross-modal guidance as a hypothesis only. See D-2026-10-28-063 and the [audit](../../experiments/literature_audits/mtdn_adjacent_multitask_despeckling_20261028_v1/report.md).

## PLISA is registration prior art, not local residual evidence — 2026-10-28

Zhang et al.'s 2025 PLISA paper adds a learned optical–SAR matching method, but the publisher-indexed text says its pseudo-labeling stage assumes already co-registered input pairs. The paper reports a SEN1-2 registration split of 9,036 training and 1,260 test patches; the reviewed text does not specify parent-scene separation or independently georeferenced checkpoints. Its controlled matching scenarios do not provide a natural residual-error distribution for this repository's numeric 2k cohort. Treat PLISA as registration-method prior art only. The local source/product mapping, acquisition metadata, and independent fine-registration checks remain unresolved; no B2 shift or restoration claim follows. Direct publisher HTML/XML retrieval returned HTTP 429, and the code route remains unverified. See D-2026-10-28-058 and the [publisher-indexed audit](../../experiments/literature_audits/plisa_optical_sar_registration_publisher_indexed_20261028_v1/report.md).

## RGSNet narrows generic reliability-fusion novelty, not restoration claims — 2026-10-28

The SSRN abstract describes frequency-evidence reliability-guided SAR–optical fusion for semantic segmentation under SAR speckle and optical cloud degradation. The linked repository says code will be released upon acceptance and currently exposes only a README. This is adjacent prior art: it does not establish SAR-output restoration, joint despeckling/SR, SAR scatterer fidelity, controlled geometric mismatch tolerance, or an SAR-only restoration fallback. Full-paper protocol and publication status remain unverified. See D-2026-10-28-045 and the [audit](../../experiments/literature_audits/rgsnet_reliability_guided_sar_optical_segmentation_20261028_v1/report.md).

## Crosswalked adjacent datasets do not close the local restoration gap — 2026-10-28

The matrix now separately records Capella SAR-only SR with bicubic-generated LR, the 3MOS and SOMA-1M alignment datasets, and SAR400 as a conditional denoising-data candidate. Their task definitions, patch/split limitations, and unresolved target/source semantics do not establish a source-group-independent benchmark or optical utility for SAR-output restoration. See the [crosswalk audit](../../experiments/literature_audits/related_work_matrix_literature_review_crosswalk_20261028_v1/report.md).

## DPS1-SAR adds a conditional temporal-reference source — 2026-10-28

The official DPS1-SAR record describes SAR-only despeckling with mean/median multitemporal references. File-level source grouping, input exclusion from the references, and split independence are not established in the public record; it also has no optical guidance or SR output. It does not close the local provenance or task-matched benchmark gap. See D-2026-10-28-042 and the [audit](../../experiments/literature_audits/dps1_sar_source_screen_20261028_v1/report.md).

## Optical–SAR registration residuals remain source-specific (2026-10-25)

Lan et al.'s HongTu-1/Google Earth paper describes manual coarse alignment and translation-based refinement, but does not state whether its manually annotated control points are spatially independent of that refinement or quantify annotation/reference uncertainty. Its 16-pair affine stress is synthetic, and its commercially licensed imagery is not public. This is useful pipeline prior art, not an error distribution for the local SEN1-2 subset. The local gap remains an exact product/baseline mapping plus spatially separate checkpoints against a documented common reference; no B2 shift follows from the paper. See the [full-text audit](../../experiments/literature_audits/lan_multilevel_registration_fulltext_20261025_v1/report.md).

### Independent-checkpoint registration precedent (2026-10-26)

Liao et al. (2025) [describe registration checks](https://doi.org/10.3390/rs17152630) across four equatorial cloudy regions using at least six manually measured checkpoints per region, separated from the points used for block adjustment and referenced to an external georeferenced map. This is a validation-design precedent only: it does not establish fine-alignment accuracy for the project’s local SAR–optical cohort, and the reviewed evidence leaves reference-map and manual checkpoint uncertainty unresolved. Local source identity and spatially independent checkpoints are still needed before making a local registration claim. See [D-2026-10-26-053](DECISION_LOG.md#d-2026-10-26-053--add-independent-checkpoint-registration-precedent-as-current-evidence).

### SMAF-Net establishes registration prior art, not restoration robustness (2026-10-26)

The corresponding-author-uploaded full text describes semantic SAR-to-pseudo-optical translation followed by hierarchical feature matching. Its stress tests cover global rotation and scale, not local residual displacement/warps or downstream SAR restoration. The text does not expose a file-level source-group split, a clear QXS train/test crosswalk, or an independent reference-point protocol for its “correct match” RMSE. It therefore narrows registration/matching novelty but does not establish local optical utility, local residual-registration accuracy, SAR-output fidelity, or a safe fallback rule. See [D-2026-10-26-071](DECISION_LOG.md#d-2026-10-26-071--review-smaf-net-full-text-as-registration-only-prior-art) and the [full-text audit](../../experiments/literature_audits/smafnet_optical_sar_registration_abstract_screen_20261026_v1/report.md).

### Structure-confidence registration does not establish restoration trust (2026-10-28)

Lian et al. (2026) use structure-confidence-weighted phase congruency and coarse-to-fine matching to improve optical–SAR correspondences. This narrows generic novelty around structural-confidence cues in registration, but the available publisher-indexed text does not establish a controlled local-shift/warp protocol or any SAR reconstruction outcome. Registration confidence cannot be treated as a pixelwise estimate of optical utility for SAR restoration. See D-2026-10-28-030 and the [publisher-indexed audit](../../experiments/literature_audits/registration_structure_confidence_phase_congruency_20261028_v1/report.md).

## Sim2Real joint despeckling and sidelobe reduction is adjacent SAR-only prior art (2026-10-28)

De Paepe et al. (CAID 2025) train MOCEM-driven models for joint SAR despeckling and sidelobe reduction, with acquisition metadata as auxiliary input. This narrows broad claims of being the first joint SAR-restoration method, but the paper does not perform spatial super-resolution or use optical guidance. Its reflectivity target is explicitly an effective, not physically measurable, reference; the inserted CAD objects receive scattering simulation while backgrounds are contextual maps. Real Umbra/Capella assessment reports ENL and qualitative sidelobe results without a quantitative sidelobe metric, and the authors note that metadata deviations can introduce artifacts. It does not establish local optical utility, a SAR-only fallback under mismatch, or sensor-faithful restoration of the project's PNG representation. See D-2026-10-28-040 and the [full-text audit](../../experiments/literature_audits/sim2real_joint_despeckling_sidelobes_20261028_v1/report.md).

## SAR-DDPM full-text evidence boundary (2026-10-25)

The author manuscript confirms conditional diffusion for SAR despeckling, but its optical images are only synthetic training references and it evaluates real SAR without a clean reference using ENL on two scenes. It therefore narrows generic SAR-despeckling diffusion novelty while leaving optical input utility, joint SR/despeckling, misregistration tolerance, and SAR-only fallback unanswered. Separately, the official IGARSS 2025 program lists a physics-inspired SAR-despeckling diffusion paper, but its accessible record verifies only title/authors/session; it adds no method or performance evidence. The program-level matrix row is documented under D-2026-10-27-016. See the [SAR-DDPM audit](../../experiments/literature_audits/sar_ddpm_fulltext_code_audit_20261025_v1/report.md) and [IGARSS record](https://2025.ieeeigarss.org/view_paper.php?PaperNum=5431&SessionID=1136).

## So2Sat LCZ42 city grouping is only a candidate source partition (2026-10-25)

The v4 training geolocation metadata identifies 42 city labels. Within-EPSG footprint checks found no cross-city overlap, but a buffered common-CRS screen found one different-EPSG city-envelope candidate. Patch-level overlap remains unresolved because transformed boundaries were non-convex and the attempted convex-clipping output was invalidated and removed. City labels cannot currently support a certified source-disjoint split. The classification release also lacks a clean SAR restoration target, per-patch acquisition/product lineage, and measured optical/SAR residuals, so it cannot support JDSR model selection or optical-utility claims. See [D-2026-10-25-154](DECISION_LOG.md#d-2026-10-25-154--keep-so2sat-city-labels-out-of-disjoint-splits) and the [cross-EPSG audit](../../experiments/data_audits/so2sat_lcz42_cross_epsg_envelope_screen_20261025_v1/report.md).

## SEN12TS spatial cohort is verified, but target validity is open (2026-10-25)

A 2,000-pair Sumatra metadata cohort has paired 256×256 S1/S2 grids and a conservative minimum 400 m footprint clearance of 1.225 km. Grouping shared SAR date/track/pass proxies and S2 dates yields 43 components and a prospective 1,101/899 train/development manifest. Official documentation now supplies the band mapping; the frozen 43-tile pilot and 38-tile second-rank supplement passed schema and coverage checks. Their normalized-residual correlations remained positive and paired temporal-change differences varied, so stationarity and an independent pseudo-target remain unverified. The grouping keys are not official parent-scene IDs, and local optical/SAR residual registration is only coarsely screened. The cohort does not answer whether optical improves SAR restoration or provide clean SAR truth. Stop further sampling for this temporal-reference question; see D-2026-10-25-95/96/98 and the [paired audit](../../experiments/data_audits/sen12ts_temporal_reference_supplement_20261025_v1/report.md).

## Current pilot manuscript citation coverage (2026-10-25)

The pilot draft now cites OMA-SSR for inference-time optical-guided SAR SR and HSFMamba for optics-guided joint SAR SR/denoising, and cites the original SFT formulation for its SFT-style baseline. This addresses the direct-prior-art omission, but the Related Work section remains brief and the claim-to-source map is incomplete. Keep the draft classified as an engineering pilot; the citations do not establish novelty, method effectiveness, or submission readiness. See the [integration audit](../../experiments/literature_audits/related_work_integration_20261025_v1/report.md) and the earlier [bibliography audit](../../experiments/literature_audits/draft_bibliography_integrity_20261025_v1/report.md).

The author-linked HSFMamba repository index lists OGSSR as a dataset resource but leaves its Algorithm table blank. This does not provide an implementation route for reproducing the paper; it also does not establish that code is absent elsewhere or by request. The data share was not opened. Keep HSFMamba as paper-level prior art and do not count it as a reproduced baseline. See [D-2026-10-25-69](DECISION_LOG.md#d-2026-10-25-69--bound-hsfmamba-implementation-availability-to-the-linked-author-route) and the [access audit](../../experiments/literature_audits/hsfmamba_fulltext_audit_20261024_v1/report.md).

## SAMDFuse author-source and version boundary (2026-10-25)

The publisher-indexed record places SAMDFuse in the 2026 ISPRS journal volume, while the linked author repository's BibTeX still labels it “under review.” Its visible code is limited to core modules and omits the complete training/evaluation pipeline. The inspected SFEM, SGFM, and fusion modules show channel-wise top-k sparse attention with multiscale depthwise convolution, semantic-conditioned feature modulation, and patch self/cross-attention; they do not expose registration estimation or a SAR-only output bypass. Since the publisher full text is inaccessible, do not infer that these components are absent from the complete paper. This strengthens the prior-art boundary for semantic/degradation-aware SAR–optical fusion, but supplies no evidence for SAR-output restoration or controlled geometric-mismatch fallback. See the [source audit](../../experiments/literature_audits/samdfuse_author_source_followup_20261025_v1/report.md).

## Quantitative SAR joint-SR and task-order evidence remains limited (updated 2026-10-29)

MD-Glow is direct SAR multi-task despeckling/SR prior art, but its reported quantitative tables measure despeckling and its SR demonstration is qualitative; the paper does not provide a matched quantitative joint-versus-cascade comparison. ISSMSAR explicitly discusses the stepwise despeckling→SR and SR-first auxiliary-task strategies and qualitatively critiques the former, but its reported comparisons do not isolate order and training coupling against a direct-joint control. These sources establish SAR-specific strategy discussion and integrated-model prior art, not a measured ranking between task-matched routes. The open project question is whether a task-matched SAR-only joint output improves both restoration tasks over fair single-task/cascade controls under independently grouped data and SAR-specific structure safeguards. That question remains gated on source/target provenance and a valid development cohort; this literature update authorizes no run. See [D-2026-10-25-08](DECISION_LOG.md#d-2026-10-25-08--record-md-glow-as-sar-multi-task-despeckling-sr-prior-art), [D-2026-10-29-025](DECISION_LOG.md#d-2026-10-29-025--bound-issmsars-sar-task-order-discussion), and the [ISSMSAR audit addendum](../../experiments/literature_audits/issmsar_fulltext_audit_20261023_v1/report.md#addendum-2026-10-29-sar-task-order-framing).

Amao-Oliva et al.'s ADAM adds an author-reported joint despeckling/compression comparison against a MERLIN→JPEG2000 cascade, but compression is not SR and the method has no optical input. Its Hamburg quantitative reference is a temporal average of 21 co-registered HH intensity acquisitions; the paper notes that temporal changes can affect this reference, and the reviewed text does not establish source-group-disjoint train/test allocation. This narrows broad claims that integrated processing has never been compared with a cascade, but it does not answer the local task-matched joint-SR question or provide a local baseline. Keep the data, objective, output, and metrics separate. See the [ADAM audit](../../experiments/literature_audits/adam_joint_compression_despeckling_20261028_v1/report.md).

## InSAR spatial regularization is adjacent to, not evidence for, optical-guided JDSR (2026-10-25)

The MuChaPro-based JSTARS abstract adds a spatial-regularization precedent for low-coherence InSAR phase/coherence restoration. It does not test optical input, single-channel intensity SAR, super-resolution, or geometric mismatch/fallback. It narrows generic structured-restoration novelty only; the project's optical utility question and local forward-model validity remain open. See [D-2026-10-25-07](DECISION_LOG.md#d-2026-10-25-07--bound-muchapro-insar-spatial-regularization-prior-art).

## New QXS-derived package lead (2026-10-24)

A new Figshare v2 record names QXS-SAROPT as its upstream source, but the accessible page exposes no reviewed archive inventory or parent-scene crosswalk and warns that filename pairing does not prove alignment. Its record-level CC BY 4.0 notice does not settle upstream imagery rights. Targeted Kaggle/GitHub searches found no author-controlled notebook, and the linked profile returned 403. This does not establish identity with the local 2k files or resolve their source-group leakage. See the [screen audit](../../experiments/data_audits/figshare_qxs_semantic_repackage_source_screen_20261024_v1/report.md) and the [local cache crosswalk](../../experiments/data_audits/sar2opt_qxs_cache_crosswalk_20261019_v1/report.md).

## DSRKD primary-source route recheck (2026-10-23)

The current author homepage and GitHub/title routes plus a direct IEEE check did not provide a full manuscript or official implementation. The author page contributes only an architecture summary; the abstract-level synthetic/SAR wording still conflicts with HSFMamba's natural-image description. Keep DSRKD as direct joint-restoration prior art while leaving its data/training protocol unresolved. See the [route audit](../../experiments/literature_audits/dsrkd_access_route_recheck_20261023_v1/report.md).

The 2026-10-29 bounded H8 search found an official issue-preview summary of a separate same-topic Chinese-language KD article and an EBSCO abstract claiming a cascade comparison. The publisher article/PDF routes returned 403, so neither the comparison protocol nor this article's relation to DSRKD is established. Keep the item as an unresolved retrieval lead; it does not close the SAR task-order evidence gap. See D-2026-10-29-028 and the [source audit](../../experiments/literature_audits/sar_task_order_source_review_20261029_v1/report.md).

## MONTI 2026 indexed-text detail

The official OpenReview-indexed text reports 64 Sentinel-1 scenes, 135,406 non-overlapping 512×512 patches, IW training, EW Japan test inputs, and lower structure/speckle FWD distances after stage 2 across three SR backbones. A separate 1,000-sample synthetic paired table shows the four-sample average raising PSNR/SSIM while individual diffusion samples score below stage 1, consistent with a smoothing tradeoff. This supports only that paper's ordered structure-to-speckle SAR-SR design; exact split allocation and direct-PDF review remain unavailable. See the [indexed-text audit](../../experiments/literature_audits/monti_two_stage_sar_sr_20261023_v1/report.md).

## Established boundaries

- A separate MLOG-related patent publication, CN114359043B, specifies an added zero-mean Gaussian LR noise term with no variance and repeats an 800-train/10-test SEN1-2 protocol. The patent's modality path remains SAR-only at inference, and the patent/preprint/2025-JARS version relationship is unresolved; keep its protocol separate from the Research Square and journal records. See the [patent audit](../../experiments/literature_audits/mlog_related_patent_cn114359043b_20261024_v1/report.md).
- Li, Xu, and Zhou's Research Square MLOG v1 preprint is full-text-reviewed: it trains with paired HR optical guidance but forms a SAR-derived pseudo-optical tensor at inference, and evaluates BM3D-prefiltered SEN1-2 SR at ×2/×4/×8/×16 on 10 test pairs. It is optical-guided SAR SR prior art, not joint despeckling/SR or true optical-at-inference evidence; the reported ×2 optical-ablation difference is 0.03 dB with unchanged SSIM. A JST machine-translated abstract for the similarly titled 2025 *Journal of Applied Remote Sensing* article also names MLOG and OWG/MLN/RMB, suggesting a relationship, but primary text and version lineage remain unverified. These records narrow broad optical-guided SAR SR claims but do not establish residual-mismatch fallback.

- Prior work already includes training-time optical guidance (OGSRN/OGRN), optical-derived weighted supervised SAR SR (Li et al.'s 2022 SSRN abstract; inference-time optical use unresolved), direct inference-time optical SAR SR (OMA-SSR and the OS_SR preprint), optical-guided joint SR/denoising (HSFMamba), single/multi-temporal joint despeckling+SR (DSRKD, ISSMSAR), same-sensor Sentinel-1 IW-to-SM joint SR/despeckling (Amieva et al., 2026; 10 paired areas and three full-image test cases), supervised SAR SR with noisy-LR/denoised-HR joint supervision (Muzeau et al., EUSAR 2024; one airborne SLC scene), and SAR diffusion denoising/SR. Muzeau et al. compare target/input conditions but do not compare sequential restoration order against joint restoration. A 2026-10-28 check of all 14 reachable commits found no versioned 100-epoch configuration (seven config-bearing commits use 10 epochs and three earlier configs omit the setting); this does not identify the paper's run config, so paper-to-code lineage remains unresolved. See the [history audit](../../experiments/literature_audits/muzeau_author_repository_config_history_20261028_v1/report.md). Lee and Son's MONTI 2026 workshop paper adds an ordered structure-restoration→speckle-synthesis latent-diffusion pipeline and a two-stage versus single-stage comparison using separate structure/speckle distributional metrics. The targeted manuscript text reviewed here does not report a reversed despeckling/SR-order ablation or a matched joint-versus-cascade comparison with fixed paired inputs and targets; this narrows, but does not answer, H8's restoration-order question. Kuang et al.'s 2026 IEEE JSTARS full text adds SAR-only joint SR/despeckling diffusion with region-specific LoRA adaptation and latent interpolation. A secondary 2026 listing for a second SAR-only joint diffusion article by Cao et al. surfaces an abstract describing a cascaded Transformer denoiser plus diffusion SR subnet on FAIR-CSAR-V1.0; without primary full text, its protocol and joint-training meaning remain unverified. GCOANet (2025) adds conditional-diffusion cross-domain reference generation in optical-assisted SAR despeckling; the official indexed abstract also names non-local filtering and interval downsampling, reports real/simulated experiments, and says data are available on request. Test-time generator inputs and detailed dataset/protocol/code fields remain unresolved, so it does not establish joint SAR SR or controlled-mismatch fallback. OS_SR and OMA-SSR are same-author 2025 records with different abstract/full-text module descriptions; the OS_SR PDF is inaccessible and their version relationship is unresolved. Broad task novelty is unavailable; none of these works alone establishes a new optical-guided joint SAR SR contribution.
- Zhu et al.'s 2025 Ka-SAR article adds direct SAR-only integrated speckle suppression and ×4 SR prior art. Its high-resolution hybrid training set includes external optical examples screened for SAR-like U-Net features, with reported similarity varying by terrain; optical is not a same-scene guide in the described inference path. This is evidence about training-data selection, not aligned-optical utility, local reliability, or misregistration fallback. Its Ka-band, bicubic ×4, and no-reference real-strip-map evidence differ from the local ×2 noisy-LR/pseudo-target task.
- Optical-guided SAR despeckling and local rejection also predate the current work. Verdoliva et al. (2015) combine optical-guided bilateral predictor weights with a SAR-BM3D output using a pixelwise sigmoid of multiscale SAR ENL; the full article evaluates one real COSMO-SkyMed/GeoEye scene and reports ENL and edge measures without a clean reference or joint SAR/optical Monte Carlo simulation. This is classifier-controlled local blending for despeckling, not a controlled test of residual spatial shifts or joint SR. Vitale et al.'s 2019 GNLM uses a SAR-domain patch-distance test to reject risky predictors and reports one qualitative stale-guide example (2009 optical versus 2008 SAR with changed buildings). GCOANet (2025) is a learned optical-assisted despeckling method using a diffusion-generated cross-domain reference and blind-spot SAR restoration, according to its publisher abstract. These works narrow claims around first optical-guided SAR despeckling and first local rejection of unreliable guidance. GCOANet's abstract leaves inference-time optical use unclear and does not establish controlled residual spatial-shift performance, quantitative safe fallback, or joint SAR SR restoration; its full method and protocol remain to be checked.
- Onat's 2026 publisher abstract adds metric-driven pixelwise fusion of several SAR despeckling outputs, using full-reference and no-reference quality maps and pseudo-reference generation inspired partly by optical-assisted restoration. This narrows generic quality-scored output selection in SAR despeckling, but does not establish optical-at-inference use, controlled geometric-mismatch behavior, joint SAR SR, or SAR-only reconstruction fallback. The PLFSID landing page and README are now accessible; the README says `main.m` is a demo, the algorithm scripts are withheld, and an academic-use license is planned. The actual `main.m` route and publisher full text remain inaccessible, and effective reuse terms are unverified. See the [route audit](../../experiments/literature_audits/onat_quality_fusion_route_update_20261024_v1/report.md).
- MambaDIP (2026) adds a full-text-reviewed SAR-only, per-image deep-image-prior method for despeckling and Retinex contrast enhancement, with a Gamma-MAP term and ENL/M early stopping. Its paper lists SR as future work, uses preprocessed 8-bit HRSID inputs for real-image assessment, and provides no optical guidance or code link in the reviewed manuscript. This is adjacent single-image despeckling prior art, not joint SAR SR or optical-fallback evidence; its processed representation and iterative inference also make it an unmatched baseline for the local 128→256 task.
- New 2026 neighbors include VGSRF-Net for Retinex-visible-prior SAR feature reconstruction before image fusion, SOMA for SAR–optical registration, SAMDFuse and WEMFusion for registered image fusion, SORF for joint registration and image fusion, MHFNet for misaligned ship detection; the official publisher index clarifies that its US-Loss downweights detector examples affected by box-label shift, not pixelwise optical-use reliability for SAR reconstruction. Exact data partitions and controlled offset protocol remain unverified, as does an apparent loader/YAML channel-order question in the mutable archive, and ProSR for discrete-model SAR SR. VGSRF-Net reports synthetic speckle-strength robustness on well-registered pairs but evaluates the fused product, not SAR restoration fidelity. WEMFusion adds discrepancy-aware gated feature interaction, but its experiments assume co-registered input and the authors state that high-quality co-registration is still required. These methods do not demonstrate SAR joint restoration with controlled residual-mismatch evaluation and an SAR-only fallback; SORF remains abstract-level, SAMDFuse's public code lacks a full training/evaluation pipeline, and ProSR's author repository releases the dataset but not model code.
- Two September 2026 flow-matching preprints, [ReFlowSET](https://arxiv.org/abs/2609.00968) and [ContraFM-S2O](https://arxiv.org/abs/2609.31378), use SAR to generate EO images. ReFlowSET's training-only EO representation teacher and delayed SAR/EO fusion are adjacent generative ideas, but neither paper predicts restored SAR from optical guidance or evaluates SAR-output scatterer fidelity/fallback. ReFlowSET discusses possible local input misalignment but gives no controlled shift sweep in the reviewed full text. The papers' QXS experiment splits are downstream model partitions, not source-group maps; neither resolves the local cache lineage.
- A September 2026 patent-index record (CN122694669A) describes aligned high-resolution visible guidance, edge gating, cross-modal interaction, and wavelet low/high-frequency fusion for SAR SR. Its exact publication, status, and complete claims remain unverified against CNIPA. Treat it as a diligence lead that may narrow broad optical-edge/high-frequency SAR-SR novelty, not as peer-reviewed evidence or proof of restoration gains.
- The 2025 SAG-CR paper is direct adjacent prior art for alignment-aware SAR–optical reconstruction: publisher-indexed article text describes supervised align-guided fusion and injected 1/3/5/7-pixel SAR offsets for SAR-assisted optical cloud removal. Its reconstructed output is optical imagery, and the linked author repository currently reports empty; its exact table-to-code mapping is unavailable. This does not establish SAR-output restoration fidelity or SAR-only fallback.
- CGD-Net (2026) adds multi-temporal SAR-guided optical cloud removal and publisher-reported registration, temporal-mismatch, mask-perturbation, and other stress tests. Its architecture note specifies a cloud-mask/prior reliability gate for optical-reflectance reconstruction, not an optical-utility gate for SAR output or an SAR-only fallback. The README reports an ROI/sub-ROI split, but identities and exact stress magnitudes remain unverified. It does not answer SAR-scatterer fidelity under residual mismatch. See the [architecture-source follow-up](../../experiments/literature_audits/cgdnet_architecture_source_followup_20261024_v1/report.md).
- Ma et al.'s 2026 flood-mapping preprint uses a ±2-pixel shift-invariant loss between S1 flood predictions and S2-derived labels, plus a separate SAR-only CVAE conditioned on multitemporal SAR. The paper describes a 104-cluster temporospatial S1 split, but also says held-out S2 test performance was used to choose the patching scheme/stride. Its public repository documents an S2+PRISM data download; S1/CVAE data and dataset license were not verified, and the nested code files were not inspectable in this review. This adds downstream label-misalignment and SAR despeckling evidence, not optical-conditioned SAR restoration fidelity, optical-guide rejection, or fallback.
- SARGANet (Talreja and Hashemi Beni, 2026) adds SAR-only Sentinel-1 ×2 SR with GAN/U-Net reconstruction. It does not use optical guidance or evaluate SAR-only fallback. Its stated 10 m-to-simulated-5 m target construction and scene grouping are unclear; the article says a test subset informed loss-weight selection and has inconsistent descriptions of dual-polarization processing and SAR-specific metrics. Treat it as adjacent SR prior art, not evidence for the local aligned-optical question or a matched baseline.
- Ahn et al.'s 2025 Capella study uses real SAR source imagery but generates LR/HR pairs by bicubic downsampling; patches are split after extraction and source-group independence is unspecified. It therefore supports a real-source/synthetic-degradation distinction, not claims based on measured real LR/HR acquisitions or an independently grouped test scene. It has no optical guidance, joint despeckling objective, or fallback evaluation.
- Mao et al.'s 2026 SASRF paper addresses real-world residual spectral/geometric inconsistency in Gaofen-6 PMS/WFV optical-to-optical SR and reports a 500-landmark alignment analysis. This narrows general claims about cross-sensor SR under residual geometry, but it uses no SAR and describes no injected-offset sweep or SAR-only fallback; its code is not yet available.
- Registration-error evidence now includes a simulated three-level fusion sensitivity study for land-cover classification, a misalignment-aware ship detector, a 2026 zero-shot matcher benchmark, and the GUSO/FHReg ultra-high-resolution registration benchmark/method. A 2025 uncertainty-aware matcher reports calibrated correspondence confidence, but none of these results establishes a target-free cue for optical usefulness or safe fallback in SAR restoration. The GUSO author repository makes dataset access request-gated and states academic-only use, prohibits commercial use, and requires prior consent for derivative development; its separate MIT code label is not a data license. Its 0.16–0.98 m registration corpus has no restored-SAR reference and is not a drop-in restoration dataset; split membership/source grouping and provider-specific terms were not audited.
- The 2025 3MOS dataset and 2026 SOMA-1M preprint extend the multi-source and multi-resolution alignment literature. 3MOS reports 50%-overlap crops followed by a random 6:2:2 split, so its paper does not establish source-scene-disjoint validation; its author repository says split filename lists are organized by satellite and scene, but list membership has not been audited and this does not establish group separation. The repository's CC BY-NC-ND dataset label and underlying third-party source terms also need review before adoption. SOMA-1M reports georeferenced aligned pairs and uses a 100k training subset in its paper, but the public author repository currently exposes a README and test-set links while stating that other subsets are still being released. Both target matching/fusion/translation tasks rather than SAR-output restoration. They narrow generic alignment and dataset novelty, but do not test residual-mismatch fidelity or SAR fallback.
- SAR diffusion literature now covers despeckling, single-modality SR, feature-space despeckling refinement, and SAR-only joint SR/despeckling. A 2025 despeckling study reports hallucination and quantitative-fidelity tradeoffs for unmodified DDPM; ProSR (2026) uses discrete tokens for Umbra SLC ×4 SR and argues that smooth prediction can merge nearby scattering peaks. Its reported pixel/perceptual metric trade-off and source-disjoint validation, without a separate Umbra SR test, are specific to that single-modality representation and do not establish optical-guided joint restoration or make diffusion unsuitable generally. See the [ProSR full-text audit](../../experiments/literature_audits/prosr_fulltext_audit_20261024_v1/report.md).
- Amieva et al. (2026) add direct SAR-only Sentinel-1 IW→SM joint SR/despeckling prior art, with end-to-end ESRT/SSIM+histogram matching as the reported best configuration and a MERLIN+bicubic comparison. The institutional indexed text reports a 5/2/3 whole-image split with three full-image test scenes and says full-image-set input/reference percentiles are computed before splitting, so held-out value distributions contribute to preprocessing. Exact stream-statistic pooling, independent geographic crosswalk, and registration residuals remain unverified. This is not optical guidance, a controlled-shift study, or a matched local baseline. See the [indexed-text audit](../../experiments/literature_audits/amieva_indexed_fulltext_update_20261024_v1/report.md) and [D-2026-10-24-10](DECISION_LOG.md#d-2026-10-24-10--update-amieva-evidence-to-indexed-method-and-results-text).
- Interpretable model unfolding is also established for SAR despeckling: 2025 SAR-CDL combines convolutional dictionary learning, a multiplicative-noise variational model, and ADMM-based learned parameterization. Its publisher excerpt describes PatternNet (Google Maps-derived imagery) with synthetic Gamma corruption and simulated PSNR/SSIM evaluation; the abstract separately claims real-SAR evaluation, whose sensor/source and reference protocol remain inaccessible here. This is relevant structured-restoration prior art, but it is neither joint SR nor optical guidance and its synthetic-image evidence alone does not establish sensor-native SAR noise validity.
- The closest protocols are not interchangeable: OMA-SSR BM3D-filters SAR before bicubic SR and uses an optical-path pseudo-input comparison; HSFMamba creates a BM3D-derived SAR reference, bicubic LR, and Gaussian/Gamma-noise variants. HSFMamba indexes Gamma severity with L but does not specify the sampling equation/domain or multiplicative convention in the accessible manuscript, and its registration discussion gives no residual-error measure. OMA-SSR Section 2.4 explicitly assigns the whole test set to the training loss while Section 3.1 gives separate train/test splits. Treat its written protocol as test-contaminated for evidence eligibility; actual implementation behavior and possible wording/translation error remain unverified. See the [2026-10-28 protocol recheck](../../experiments/literature_audits/oma_ssr_test_loss_protocol_recheck_20261028_v1/report.md).
- The active local task uses 8-bit representation-domain data and noisy pseudo-targets. It does not establish real-sensor resolution recovery or clean calibrated SAR restoration.
- A [2023 source paper](https://www.sciencedirect.com/science/article/pii/S1569843223002571) reports 50% overlap between neighboring 256×256 SEN1-2 patches and limited registration accuracy from geographic information alone. The local 2k data also have an exact pixel relationship to a sibling QXS-named cache for 1,626 fixed train/validation pairs, but that cache is Git-ignored and lacks authoritative release, license, source-scene, or acquisition metadata; 174 additional project train/validation names occur in its `test/` directory by filename only. This narrows the likely local file source without establishing official QXS lineage or source groups. Original parent-patch mapping and residual registration remain unresolved; see the [cache crosswalk](../../experiments/data_audits/sar2opt_qxs_cache_crosswalk_20261019_v1/report.md) and [local overlap audit](sen1_2_train_val_spatial_overlap_audit.md).
- B1/B1R/B1F and Phase-1 R/S/T have not yielded an accepted inference-time rule. The pairing diagnostic reveals pair-sensitive output with PSNR improvement but structure/scatterer regressions.

- QDFNet (2025 arXiv preprint) adds learned quality assessment and reliability-weighted optical–SAR feature fusion for object detection with whole-modality dropout. It narrows generic reliability-fusion novelty, but the reviewed protocol does not test geometric offsets or SAR-output reconstruction; its detection results do not establish pixelwise utility or fallback.
- FAF-CD (2026 MONTI workshop, non-archival) combines feature rectification, deformable EO–SAR fusion, frequency branches, and adaptive gating for building-status change detection. Its BRIGHT stress tests alter optical appearance or SAR speckle/radiometry/resolution, not geometric alignment; it reports no SAR-output restoration metrics or SAR-only fallback. This further narrows broad fusion/rectification novelty without resolving optical utility or mismatch-safe SAR reconstruction.

- Joint registration and fusion under synthetic or naturally occurring misalignment is also established in adjacent infrared-visible reconstruction/fusion literature. IMF (IEEE TCSVT 2024) uses progressive dense registration followed by IR/VIS fusion; HMMF (AAAI 2026) jointly models registration and feature fusion. Their output metrics and targets are fused IR/VIS images, not restored SAR. These works rule out treating joint registration-fusion itself as a novel mechanism, while leaving the narrower SAR-output fidelity and SAR-only fallback question open. See the primary-source entries in [literature_review.md](literature_review.md).


C-DiffSET is additional reverse-direction latent-diffusion prior art: it generates EO from SAR and trains a variance/confidence output, but the reviewed public inference path does not use confidence to protect SAR reconstruction or fall back to an SAR-only model. Its public QXS split and checkpoint-selection code also do not provide a source-group map or a verified lineage to the published tables. This narrows generic multimodal-diffusion novelty without resolving the project's SAR-output question; see the [full review](literature_review.md#c-diffset-reverse-sar-to-eo-diffusion-and-confidence-caveat).

Bertrand et al.'s 2025 MEOW study adds large-scale, multi-season SAR–optical registration under controlled blur and speckle. Its matching-rate gains and rotation sensitivity concern navigation registration, not SAR reconstruction; it does not close the restoration-fidelity or SAR-only-fallback gap. Its geographic split direction is internally inconsistent between main text and figure caption, and its temporal protocol reuses geography. It supplies no residual-error estimate for the project's fall-only cohort.

## Candidate gaps to test

Related work now includes direct despeckling-level reliability prior art as well as registration/fusion methods: the 2015 optical-driven nonlocal filter uses multiscale SAR ENL to blend optical-guided bilateral filtering with SAR-BM3D, while 2019 GNLM rejects candidate predictors using a SAR-domain statistical test and qualitatively demonstrates one temporally stale guide; Gaya et al.'s 2023 GRETSI Fuse-MERLIN full text documents single-scene qualitative evidence for early/intermediate optical fusion of complex-SAR MERLIN while explicitly reporting no quantitative validation; their distinct-title 2024 IGARSS paper adds abstract-level self-supervised optical/multimodal cooperation, with its method and version relationship still unresolved; 2025 GCOANet describes conditional-diffusion reference generation during training and test in an optical-assisted despeckling pipeline, but its test-time conditioning inputs remain unclear. These despeckling methods do not establish controlled geometric shifts or quantitative fallback for joint SAR SR. Other neighbors include GDWF (2025), OSR-Net, SOMA, and GUSO/FHReg (2026), VGSRF-Net's Retinex-visible-prior reconstruction of SAR features within an image-fusion pipeline, WEMFusion's discrepancy-aware optical–SAR feature interaction, MHFNet for misaligned ship detection (2026), simulated registration-error sensitivity analysis for land-cover classification (2022), SAG-CR's supervised alignment for SAR-assisted optical cloud removal (2025), and SASRF's real-world optical-optical cross-sensor SR with residual geometry (2026). Corley et al. (CVPRW 2026) provide a registration-only benchmark: their protocol sensitivity is measured on three labeled SpaceNet9 training scenes, and their matcher/reprojection metrics do not establish restoration quality. Huang et al. (2025) estimate uncertainty for correspondence matching. SAG-CR confirms that injected-offset stress tests and alignment-aware multimodal reconstruction are not novel in general; SASRF adds measured landmark geometry in cross-sensor optical SR; WEMFusion adds discrepancy-aware feature gating for image fusion but states it still relies on high-quality co-registration. VGSRF-Net adds Retinex-guided SAR-feature reconstruction and synthetic speckle robustness within fusion, but evaluates a fused output on well-registered pairs. These works narrow broad reliability/fusion claims but do not establish joint SAR SR restoration quality after residual geometric error or whether correspondence uncertainty predicts optical benefit for this task. SOMA's public history has no earlier code implementing the paper's main transform range, and its paper-to-run mapping remains open. A possible narrower downstream question is whether an SAR restoration model preserves reconstruction quality under measured residual alignment error after a fixed registration step; this remains an open candidate question, not an established novelty gap.

An additional secondary patent-index lead (CN120450996A) describes a possible SAR-plus-optical conditional-diffusion reference path and names a QXSLAB_SAROPT dataset. The item-level patent record and its relation to GCOANet were not verified; the index's split claim also differs from the local QXS-named cache's recorded 16k/2k/2k partition. This does not close the inference-time optical, source-lineage, joint-SR, or fallback questions; treat it only as a route to verify if an official patent document becomes accessible.

OSR-Net's publisher citation points to arXiv:2502.01002, a separate MultiResSAR review rather than an OSR-Net preprint. This clarifies a dataset/review pointer but does not close the unknown study subset/split or code/run lineage, nor does it define a restoration tolerance. See D-2026-10-28-059.

| Candidate question | Why it may matter | Evidence needed before calling it a gap |
|---|---|---|
| Can this project obtain an independent development estimate after source-group separation? | An exhaustive fixed-data audit found 580 exact train–validation target-overlap geometries and 440 exact B1F fit–inner-dev geometries; 159/160 inner-dev identities are affected. The old partitions cannot support independent generalization evidence. Original scene/tile/acquisition IDs remain unavailable, and overlap components are not source-group IDs. | Recover authoritative upstream group IDs or create a new prospective group-disjoint split and verify exact/near spatial overlap before any model selection or promotion. Preserve existing runs as historical evidence; keep test inaccessible. See [overlap audit](sen1_2_train_val_spatial_overlap_audit.md). |
| Does correctly paired optical add any full-metric value beyond an exactly matched SAR-only joint model? | The current-source prospective B1 matrix tested the frozen nominal source-matched condition on 15 fall source folders in one ROI-season. It was not promoted: mean ΔPSNR `+0.001617 dB` (source-group bootstrap 95% CI `[+0.000075, +0.003180]`) missed the `+0.05 dB` gate, and mean ΔSSIM `−0.000892` missed zero, although all seed PSNR means were positive and the other guardrails passed. Recomputed group means show negative ΔSSIM in all 45 seed×source-folder cells while the positive PSNR group count varies by seed (7/15, 9/15, 12/15). The sealed C2 objective includes reconstruction and high-frequency residual losses but no direct SSIM/edge/guard term; its validation loss decreases while the selection score declines across all seeds, a possible metric-objective tension rather than a proven cause. All observations are relative to normalized PNG-derived noisy pseudo-targets, not clean SAR. Fine fall pixel-registration error remains unmeasured. Prior papers use different tasks, targets, degradation and training feedback. | Do not repeat the same screen or advance to B2/B3. Resolve source/parent-scene, acquisition, product-level, and target provenance, and determine whether traceable fall registration residuals or a better-specified independent cohort/reference can be obtained. Only then decide whether a materially new, predeclared protocol is justified; keep test data inaccessible and do not describe nominal pairs as pixel-aligned. |
| Which optical signals transfer: geometry/edges versus texture/semantics? | SAR backscatter and optical reflectance do not have the same appearance; feature matching may inject unsupported details. | Predefined cue ablations with parameter/training budget controls; target-free inference signals; structure and scatterer guardrails plus error maps. |
| Can a local reliability estimate identify where optical helps without using target-derived oracle information at inference? | The current B1F checkpoint responds to matched pairing but several metrics regress; Phase-1 proxy screens were not deployable. A fixed diagnostic of its nine-offset matcher-entropy cue on 200 validation images failed the all-eight-positive utility rule (including negative associations for bright-energy proximity and bright-region MAE reduction). Cross-modal matching literature offers correspondence uncertainty, but it has not been shown to predict SAR restoration benefit or safe fallback here. Onat's 2026 quality-scored pixelwise fusion of despeckling outputs adds adjacent selection prior art, but its abstract does not establish optical-conditioned inference or joint-SR fallback. This result tests one cue on one failed-screen checkpoint and does not rule out all target-free cues. | A distinct, specifically defined observable proxy; independent or source-grouped calibration analysis; multi-seed validation; matched and wrong-pair controls; no target inputs at inference; non-regressive normal condition. |
| How does utility depend on degradation strength and task (despeckling, SR, joint)? | These may interact and need not be monotonic; severe noise could either increase structural benefit or increase mismatch risk. | Physically defensible, separately specified degradation; matched fixed inputs across methods; small representative screen before a full matrix; no post-hoc conditions. |
| Can geometric misregistration be tolerated while preserving aligned performance? | It is part of the working thesis, but the aligned-usefulness promotion gate failed and related-work search is incomplete. SAG-CR tests offsets for optical-output cloud removal; SASRF reports landmark alignment under naturally residual optical-optical cross-sensor geometry. Neither tests SAR-output restoration. | Establish a valid question that does not depend on an unsupported optical-gain premise, or first establish a valid aligned baseline; distinguish injected shifts from naturally residual geometry and use paired image-fidelity analysis. |
| Are generative models better suited to uncertainty under severe SAR degradation? | Existing SAR diffusion covers despeckling, SR, and SAR-only joint restoration. Posterior-sampling work addresses multiplicative-noise despeckling and raw/undersampled SAR imaging; the official IGARSS 2025 program also lists a physics-inspired diffusion paper for SAR despeckling, although its manuscript and method were not accessible. Consistency models have been used for SAR-conditioned optical cloud removal and generic natural-image restoration. These tasks do not establish local image-space data consistency, optical-conditioned SAR output, or scatterer preservation. Kuang et al.'s 2026 SAR-only joint method has been reviewed at full-text level, while its code and exact degradation/group-split protocol remain open. Evidence remains mixed and does not establish local unsuitability. | Demonstrate a failure mode of regression before proposing a model; use SAR-only and SAR+optical controls; test data consistency, bright targets, seed/sample variation, runtime and uncertainty calibration. |

The 2026 De Paepe et al. MOCEM study adds full-text-reviewed SAR-only joint despeckling/sidelobe-reduction prior art, but its effective reflectivity target, CAD-focused simulation, and limited real-data metrics do not establish optical-guided restoration or SR. SARLO-80 adds a possible real-SLC/optical geometry source, but it is not a supervised restoration benchmark and its current Hub-visible split/schema differs from claims in the paper and an older card revision. Neither source resolves the local B1 failure or supports a new method gate. Treat SARLO-80 only as a future geometry-diagnostic candidate after its versioned split/group metadata, optical-source terms, and registration residuals are verified.

The 2026 STRATA-S12 collection adds real, metadata-rich Sentinel-1/2 pairs on a reported common grid, but no restoration target or residual-registration measurement. The D_lite v1.0.0 manifest and three example pairs have been audited: the manifest has no split and repeats tile/source-scene IDs; the sample rasters confirm nominal grid identity but not residual alignment, and their value/nodata semantics remain unresolved. The current official card reports the 740,746-pair, 2.91 TB full upload complete and Hub-integrity-verified, but that status was not independently checked by downloading archives. The linked author harness evaluates a frozen pretrained representation on reBEN classification, not SAR restoration. The NLM count of 740,847 remains unexplained. STRATA-S12 is a provenance/geometry candidate only; it does not repair the local B1 evidence or establish a restoration contribution.

SARptical adds a different high-resolution urban pairing route: the paper matches 3D point-cloud centers and applies rotation/spacing corrections, but describes the resulting 2D patches as only approximately aligned and gives no per-pair dense residual. It also lacks a restoration target, a source-group split, and verified reuse terms. It may inform a narrowly scoped scatterer/geometry study if authorized, but cannot substitute for a Sentinel-1/2 aligned-optical B1 cohort or establish restoration value.

Hu et al.'s 2025 DB-CR paper adds adjacent multimodal diffusion for cloud removal, with SAR and cloudy optical inputs but cloud-free optical output. It assumes aligned inputs and does not report residual-shift robustness, SAR-output fidelity, or SAR fallback. Its reported dataset total and split counts also conflict internally; see the [full-text review](literature_review.md). This does not change the local B1/B2 status.

CRDRS (Zhang et al., 2026) adds conditional residual diffusion from coarse pseudo-optical imagery to target optical imagery in the SAR-to-EO direction. This narrows generic residual-diffusion novelty in satellite cross-modal translation, but does not address SAR-output residuals, SAR restoration fidelity, or SAR-only fallback. Its target-variance claim is not evidence for the local noisy SAR pseudo-target setting; see the [review](literature_review.md#crdrs-residual-diffusion-for-sar-to-optical-translation).

ECDM (Guo et al., 2025) is additional conditional-diffusion prior art for SAR despeckling, including synthetic optical-derived supervision and real multitemporal SAR fine-tuning. Its optical images are training targets rather than inference guidance; its task has no SR output, and its real measurements are no-reference. This closes any broad claim that diffusion-based SAR despeckling or this synthetic-to-real pattern is unexplored, but leaves optical utility for SAR output, joint SR/despeckling, and registration-safe fallback unanswered. Source-group separation and whether the input acquisition contributes to the real temporal-average reference remain unresolved in the publisher-indexed text. See the [audit](../../experiments/literature_audits/ecdm_sar_despeckling_fulltext_audit_20261024_v1/report.md).

DualCDM (Ma et al., 2026) adds spatial-frequency conditional diffusion for SAR-to-optical generation. This is reverse-direction translation: it does not test optical input for SAR output, joint despeckling/SR, SAR data fidelity, or registration-safe fallback. Its paper reports random patch-level train/test selection on SEN1-2 and a 15-pair S1S2 dataset; scene-group separation is not established, and the new S1S2 SAR preprocessing includes Refined Lee despeckling. This narrows generic cross-domain diffusion novelty but does not resolve the project's optical-utility question. The linked code/data routes lack a verified revision-to-results lineage and visible dataset-specific reuse terms. See the [audit](../../experiments/literature_audits/dualcdm_sar_to_optical_audit_20261024_v1/report.md).

## SEN12MS-CR-TS as a conditional provenance route

The public release offers 40 training ROI groups and filename-parsed acquisition dates across 30 S1/S2 observations per ROI, but it targets optical cloud removal and provides no clean SAR restoration reference. The 13 ROI holdout and package rights must remain untouched/unresolved until terms and train-side metadata access are established. A temporal SAR reference would need explicit input exclusion, acquisition-stack membership, temporal-change checks, representation-domain limits, and measured registration. The candidate audit found no basis to change the failed local B1 gate; see the [audit](../../experiments/literature_audits/sen12ms_crts_candidate_20261023_v1/report.md).

## Physical SAR observation consistency is unsupported for the current cohort — 2026-10-29

The retained official SEN1-2 document describes stored SAR as 8-bit sigma-nought backscatter in dB, but gives no byte-to-dB transfer table or raw calibrated values. Selected C1 v2 PNGs are byte-matched to the official source; the earlier 1,800-pair B1 v2 representation profile is a separate cohort, and its chain is a controlled representation-domain degradation of a noisy pseudo-target. These sources do not support a calibrated physical likelihood or sensor-speckle claim. Keep physical consistency as a conditional future route; PNG-cohort consistency, if studied with a defined and validated operator, must be described in the representation domain. See D-2026-10-29-024, the [C1 v2 eligibility audit](../../protocols/mmcanet_phase_c1/v2/c1_development_eligibility_20261028.md), the [B1 v2 representation profile](../../experiments/data_audits/mmcanet_phase_c1_representation_profile_20261028_v1/report.md), and the [degradation audit](DEGRADATION_MODEL_AUDIT.md).

## CN122694669A remains a provisional patent lead — official route check (2026-10-29)

The official CNIPA publication-announcement page opened but no item-specific record or claims were retrieved through the text reader; linked PSS search returned HTTP 412 and the official publication portal timed out. The secondary patent index describes aligned optical guidance, edge-gated cross-modal interaction, and wavelet fusion for SAR SR, but this remains a diligence lead rather than verified patent scope or efficacy evidence. It does not establish joint despeckling/SR, controlled mismatch robustness, or SAR-only fallback, and supports no formal change to the candidate's novelty boundary. Revisit only if an item-specific official document becomes accessible. See D-2026-10-29-023 and the [route audit](../../experiments/literature_audits/cn122694669a_official_route_20261029_v1/report.md).

## Novelty disposition

SpaceNet 9 adds direct prior art for tie-point-grounded optical–SAR residual-field estimation at sub-meter urban scale. Its large, spatially varying registration offsets reinforce that a single nominal geolocation label is not a measured residual-error distribution, while its UMBRA/WorldView-2 benchmark does not supply SAR-restoration targets or test whether a restoration network preserves SAR fidelity under those errors. The official SpaceNet 9 release terms are CC BY-SA 4.0, but only three labeled development triples are listed; public-test tie-point labels and the separate-AOI final test are hidden, so accessible data do not provide an independent held-out benchmark. It does not resolve alignment in the prospective fall-only SEN1-2 cohort, and it narrows any claim that cross-modal registration or geometric alignment itself is new.

GFS-Net (Tao et al., 2026) further narrows generic geometry-aware optical–SAR fusion novelty: its publisher abstract reports deformable alignment, frequency-domain amplitude–phase fusion, and gated recalibration for land-cover classification. The accessible evidence is abstract-level; the full article was blocked and the publisher-linked repository returned 404. It does not establish SAR-output restoration quality, controlled residual-shift behavior, or SAR-only fallback.

Current novelty: **not established**. A narrow matched-control question remains scientifically relevant, but it is not yet a novelty claim: OMA-SSR is direct inference-time optical-guided SAR SR prior art, but its own full text assigns the test set to the training loss; treat its reported test metrics as non-independent unless corrected. HSFMamba directly overlaps optics-guided joint restoration, and its full text identifies adaptive optical-quality perception as future work; QDFNet makes generic quality-aware optical–SAR feature fusion an established adjacent idea in object detection, while Onat (2026) adds quality-scored pixelwise output fusion for SAR despeckling. HSFMamba's full-text haze example is qualitative and supplies no controlled residual-shift test or SAR-only fallback ([audit](../../experiments/literature_audits/hsfmamba_fulltext_audit_20261024_v1/report.md)). The CN122694669A patent-index lead also describes edge-gated, wavelet-based optical guidance for SAR SR, but needs official publication/claim verification before it can be used as established prior art. The remaining distinction must be an exact SAR-output protocol and metric question supported by prospective evidence, after full text, data provenance, and downstream robustness work are reviewed. Do not claim a first joint SAR restoration method, first optical-guided SAR restoration method, first local optical rejection, robust optical guidance, or stale-content safety. B1 remains failed and its gate is unchanged.

## WMoE-Net / QXS-SAROPT-SHIP metadata lead (2026-10-24)

The official publisher abstract now confirms WMoE-Net as alignment/quality-gated optical–SAR oriented ship-detection prior art and reports experiments on MSOSD-1.0 and QXS-SAROPT-SHIP. Its full text is inaccessible, so protocol, quantitative metrics, implementation, and controlled geometric-mismatch results remain unreviewed. The linked Zenodo `QXS-SAROPT-SHIP` record has no visible license, source crosswalk, or split manifest, and the original QXS-SAROPT author README does not link it. This narrows generic mismatch-aware detection/fusion novelty but supplies no SAR restoration result and does not identify the local numeric 2k cache. Keep the P0 source/version/group action open; do not download or adopt the archive without lineage and rights. See the [updated audit](../../experiments/literature_audits/wmoenet_qxs_ship_source_screen_20261024_v1/report.md).

## Data-provenance update — 2026-10-21

The named sibling cache does not provide an exact decoded-pixel mapping to the 1,700 permitted numeric local train/validation pairs. A separate predeclared train pair does match both official SEN1-2 source files, but all 30 filename-derived cache groups span train and val. This exposes a concrete alternative-source route, with per-pair official authentication and a new group/spatially audited cohort still required. It establishes no optical utility, registration accuracy, clean-target semantics, or method novelty. See the [local crosswalk](../../experiments/data_audits/sen1_2_sotanet_named_cache_crosswalk_20261019_v1/report.md) and [official-pair probe](../../experiments/data_audits/sen1_2_named_cache_official_pair_probe_20261021_v1/report.md).


## ReFlowSET numeric-name membership update (2026-10-24)

A train-only exact-basename comparison found 1,467/1,800 local numeric development names in the current, unpinned ReFlowSET QXS-SAROPT train list, including 157 local validation names. This is a downstream split-membership clue, not an upstream source/version crosswalk; 333 names absent from the train list remain unclassified because no other ReFlowSET split was accessed. It neither resolves parent-scene groups nor confirms leakage. The local numeric partitions remain unusable for independent model selection due to the separately verified exact source/target overlap. See the [audit](../../experiments/data_audits/reflowset_numeric2k_train_membership_20261024_v1/report.md).


## Prospective source-group split update (2026-10-21)

The local numeric 2k source lineage remains unresolved, but a separate 1,800-pair cohort from a SEN1-2-style sibling cache is now matched pixel-for-pixel to official TUM source files and initially split 24/6, then expanded before any model metrics to 15/15 documented source folders. Its declared 128-grid overlap audit passes. This enables a new development screen after a fresh protocol, while leaving acquisition independence, residual registration, 15-cluster validation uncertainty, clean-target semantics, and local-2k provenance open. See the [cohort audit](../../experiments/data_audits/sen12_scene_dev1800_auth_20261021_v2/report.md).


## B1 v2 outcome and acquisition evidence (2026-10-23)

The source-folder-disjoint 1,800-pair cohort has now completed the frozen six-run B1 v2 screen; its unchanged gate returned `not_promoted`. The full SEN1-2 paper confirms season-filtered S1/S2 collections and per-ROI mosaicking, not pairwise acquisition-time matching or fine registration. A third-party SIFT-list crosswalk found 219 positive coordinates with zero integer offset, but the linked code route uses prepared archives and does not document independent point surveying or label generation; this is not residual-registration ground truth. The current evidence therefore supports only same-season mosaic pairing under nominal georegistration. Product-level timing, per-pixel mosaic provenance, fall residual alignment, and independent target provenance remain open; no B2/B3 experiment follows from the failed gate. See the [source audit](../../experiments/literature_audits/sen12_pair_timing_registration_20261023_v1/report.md), [SIFT-label audit](../../experiments/data_audits/sen12_sift_tiepoint_probe_20261023_v1/report.md), and [current state](CURRENT_STATE.md).

## SEN12TP as a conditional prospective data route (2026-10-23)

SEN12TP reports pair timestamps and ROI IDs, a spatial split, and short S1/S2 time gaps, which could improve provenance and grouping evidence relative to the local numeric subset. It does not provide clean SAR restoration targets, its visible package license field is blank, and the paper's 80/10/10 split is not mapped to Zenodo's ~90/10 train/test release. Official source-component terms suggest attributed reuse routes, but the official Zenodo metadata API/export route was inaccessible and its JSON preview failed; no metadata was downloaded. Component terms do not establish rights for the compiled archive or curated metadata. Repeated dates must be grouped by ROI ID. One article-level aggregate test-metric text surfaced during the audit and was not used; see the [access manifest](../../experiments/literature_audits/sen12tp_candidate_20261023_v1/access_manifest.json). This is a data-audit lead, not an experiment authorization or a novelty claim; see the [candidate audit](../../experiments/literature_audits/sen12tp_candidate_20261023_v1/report.md).

## SAR400 as a conditional SAR-denoising benchmark candidate

SAR400's public description lists four noise variants, but does not identify the `gt` image source or physical domain, exact generator, grouping/split, or package terms. It may be useful as a controlled denoising stress set only after those facts are established. It does not provide described optical/SR inputs or evidence of restoration on authentic SAR references, so it does not address the project's optical-utility or joint-restoration gaps. See the [candidate audit](../../experiments/literature_audits/sar400_candidate_20261023_v1/report.md).

## SOMA narrows registration-mechanism novelty but not SAR restoration evidence

SOMA adds a public, gradient-enhanced dense SAR–optical matcher with coarse-to-fine affine-flow alignment, known-warp supervision, and tests under synthetic geometric transforms. This rules out broad novelty around geometry-aware cross-modal registration or deep gradient cues. Its outputs and metrics are deformation fields/registration error; it does not test restored SAR, negative transfer, or an SAR-only fallback. The unpinned public implementation also differs from the paper's stated nominal perturbation range, so code reproduction is unresolved. See the [audit](../../experiments/literature_audits/soma_sar_optical_registration_20261023_v1/report.md).

ISSMSAR is a concrete multi-temporal SAR-only joint-restoration precedent, but its published training targets are synthetic pseudo-SAR grayscale conversions of GaoFen-1 optical images. The publisher-indexed text does not establish split/group integrity, exact degradation parameters, or the real-scene reference protocol; this narrows the broad joint-task gap without answering the local optical-guidance question. See the [audit](../../experiments/literature_audits/issmsar_fulltext_audit_20261023_v1/report.md).


## SDS-SAR narrows self-supervised denoising scope, not JDSR

SDS-SAR reports single-modality self-supervised despeckling from speckled SAR intensity without clean references. Its currently inspected author-repository test path is only a 3×3 median-filter placeholder and does not load the checkpoint, so the paper is not reproducible from that public main-branch code view. It does not solve joint SR, optical utility, or fallback. Any future use would first require a runnable method implementation, verified input domain/provenance and reuse terms, plus a prospective group-disjoint evaluation and a task-matched SAR-only joint control. This is prior-art classification, not experiment authorization; see the [audit](../../experiments/literature_audits/sds_sar_primary_source_20261023_v1/report.md).


## Temporal-average SAR references remain pseudo-targets

Lattari et al. (2019) show a SAR-only denoising route that fine-tunes on synthetic speckle generated from temporal-average Sentinel-1 references, then evaluates real acquisitions without clean-reference PSNR/SSIM. This is useful precedent for domain adaptation but does not provide an independent clean SAR target, optical/SR input, or a matched local JDSR baseline. It reinforces that temporal averaging can reduce speckle while leaving target independence and source-group lineage as separate audit requirements. See the [primary-source audit](../../experiments/literature_audits/lattari_sar_despeckling_2019_primary_20261023_v1/report.md).

SEN12TS stack-window overlap and stop decision (2026-10-26): The official four-epoch SEN12TS stack dates overlap across repeated triplets: the 2,716-row cohort yields 465 repeated within-tile epoch slots, and 209 date/track/lookpass proxies cross the geographic tile split. The earlier 43+38 train/development pixel audit found positive residual correlations and local-mean differences, retained the mean only as a noisy pseudo-reference, and stopped additional sampling under D-2026-10-25-98. Thus multi-temporal averaging remains a conditional research tool, not an independent clean target or a basis for current local optical-guidance claims. See the [metadata audit](../../experiments/data_audits/sen12ts_stack_window_overlap_20261026_v1/report.md) and [D-2026-10-26-002](DECISION_LOG.md#d-2026-10-26-002--treat-sen12ts-stack-windows-as-overlapping-acquisition-proxies).

SEN12TS remains a possible four-date temporal diagnostic, not a clean reference: the stack spans 36 days and coherence is supplied at roughly 50 m effective resolution. The official channel map and train/development-only mapping were checked; an 81-tile pilot/supplement passed schema and mask gates, but normalized-residual correlations stayed positive and component-level temporal changes varied. Retain the leave-input-date-out average as a noisy pseudo-target and stop further sampling for this question. The screen does not establish independent speckle, clean SAR truth, or model utility. See the [literature feasibility audit](../../experiments/literature_audits/sen12ts_temporal_reference_feasibility_20261025_v1/report.md), [paired data audit](../../experiments/data_audits/sen12ts_temporal_reference_supplement_20261025_v1/report.md), and D-2026-10-25-98.

The full RABASAR article conditions the temporal-mean reflectivity estimate on stable reflectivity and sufficiently decorrelated speckle, with calibrated and accurately registered same-orbit acquisitions. It treats temporal change and spatially varying speckle correlation as separate problems and applies change-aware sample selection. A reduced-speckle mean therefore remains a date- and acquisition-dependent proxy, not clean independent truth. The physical-domain assumptions do not validate the local 8-bit representation or SEN12TS gamma-zero target. See the [RABASAR audit](../../experiments/literature_audits/rabasar_temporal_superimage_assumptions_20261025_v1/report.md).

The temporal geometric mean is a separate candidate estimator, but its assumptions cannot be inferred from the arithmetic-mean analysis. The author/institutional records verify the paper and associated MATLAB repository; the paper body and code files were inaccessible in the bounded review. Its bias, dependence on temporal stability or speckle decorrelation, input domain, and usefulness as a pseudo-reference remain open. See the [source-route audit](../../experiments/literature_audits/temporal_geometric_mean_primary_route_20261025_v1/report.md).

## SAR2SAR full-text and code-route review (2026-10-23)

Full arXiv v3 review confirms a three-stage SAR-only method: Goodman-Gamma synthetic pretraining, followed by two change-compensated multitemporal Sentinel-1 training stages with a log-domain speckle likelihood. The paper has no clean real-image reference; its ENL/visual assessment is limited, and it warns ENL can reward over-smoothing. A related author-group package exposes single-image inference and a checkpoint, but does not establish a reproducible paper-training run. The method is not an optical/SR baseline and its local use is incompatible with the project's unverified 8-bit PNG domain and missing multi-temporal input lineage. See the [audit](../../experiments/literature_audits/sar2sar_primary_fulltext_20261023_v1/report.md).

## OGSFlow repository-level disclosure (2026-10-24)

A newly accessible current OGSFlow README describes reliability-gated optical fusion and optical-conditioned flow matching for UAV-SAR SR. It says the Stage-2 source-noise scale is calibrated on validation after S1 selection, frames the scale as a perception–distortion control, and names HR-trained semantic downstream evaluations. Whether calibration validation is separate from later checkpoint selection/reporting is unknown; this is a split-use question, not a leakage finding. Exact estimator/source, paper citation, and linked evaluation/data documents remain unavailable. The README presents SR, not joint despeckling/SR; it does not document controlled geometric mismatch or safe fallback, and semantic-task scores do not establish SAR-output fidelity. Its OGSRL CC BY-NC 4.0 statement is a repository claim, while the Baidu archive, blind split, and separate OGSSR terms remain unverified. Keep the route as a code-first lead and do not merge the OGSRL/OGSSR identities or use it to revise local gates. See the [updated audit](../../experiments/literature_audits/ogsflow_public_repo_screen_20261024_v1/report.md).

## Attention OffsetNet narrows registration, not restoration, claims (2026-10-24)

The University of Seoul record for Attention OffsetNet adds transfer-learned optical–SAR offset regression and full-scene RANSAC refinement as registration prior art. Its abstract reports patch-level offset RMSE separately from an aggregated full-scene residual; the latter cannot be read as patch-level network accuracy or transferred to the local cohort. The record does not provide a SAR reconstruction objective, matched SAR-only restoration comparison, or fallback under residual misregistration. Geometric registration remains a measurable prerequisite, while the project-specific gap is whether inference-time optical guidance improves SAR output under verified residual alignment and how restoration behaves when the guide is locally wrong. The article's split, label construction, and code/run lineage remain open. See the [bounded audit](../../experiments/literature_audits/attention_offsetnet_author_page_screen_20261024_v1/report.md).

## SAR-conditioned flow-matching translation (2026-10-24)

Ryu et al.'s 2026 work generates optical output from SAR and reports optical-domain metrics; it does not test optical input for SAR output or restoration fidelity. The indexed workshop Table 1 also gives lower PSNR than the latent-diffusion comparison despite all-metric superiority prose. The full IEEE version and its relationship to the workshop manuscript remain unverified. Keep the result reverse-direction and version-bounded; see the [audit](../../experiments/literature_audits/sar_conditioned_flow_matching_s2o_20261024_v1/report.md).

## Task-order prior art narrows H8 (2026-10-24)

Qian et al. (ICCP 2022) explicitly study order effects and sequential versus end-to-end solutions for Bayer RAW denoising, demosaicing, and SR; Xing and Egiazarian (CVPR 2021) compare sequential, partially joint, and fully joint solutions under a fixed camera-task order. Therefore, task-order or joint-versus-pipeline comparisons are not generally unexplored. The remaining local question is whether these effects transfer to the distinct SAR despeckling/SR operators and evaluation constraints. The reviewed camera papers contain no optical guide or SAR measurement, so they do not answer that question; no novelty claim should be made without broader primary-source review. See the [audit](../../experiments/literature_audits/restoration_order_camera_pipeline_20261024_v1/report.md).

## SAR–EO pair curation versus geometry and restoration (2026-10-24)

SEORation adds semantic deduplication and scene-level compatibility filtering for SAR–EO retrieval, with QXS-SAROPT used as an external retrieval evaluation dataset. This supports treating pair compatibility as a data-quality dimension, but the reviewed excerpts provide no pixel-level registration measurement, local patch-to-scene crosswalk, or SAR-output restoration result. The source datasets' held-out validation splits do not establish source-group separation for the local cohort. Keep the local source identity and parent-group question open; see the [audit](../../experiments/literature_audits/seoration_opensep_pair_curation_20261024_v1/report.md).

MultiResSAR does not close the restoration-data gap: its author paper describes point-based registration supervision, and its public release metadata does not expose source groups or licensing. It provides no clean/noisy SAR restoration target and does not establish dense residual alignment. Keep it out of B1 and revisit only if a permitted, versioned release adds source lineage and a task-matched restoration protocol. See [D-2026-10-25-03](DECISION_LOG.md#d-2026-10-25-03--keep-multiresar-unadopted-for-sar-restoration).
## Gaya et al. (2023–2024): optical-guided self-supervised despeckling prior art

The full GRETSI 2023 Fuse-MERLIN paper describes early and intermediate optical fusion for complex-SAR MERLIN despeckling. It reports qualitative fine-road improvements and a preliminary two-pixel registration result on one co-registered TerraSAR-X/Pléiades Neo scene, but explicitly says quantitative validation was not performed. The distinct-title IGARSS 2024 paper by the same six authors is confirmed only at abstract level; the reviewed sources do not establish that it is an extended version of Fuse-MERLIN. These records rule out broad novelty claims for optical-assisted/self-supervised SAR despeckling, but do not establish joint SAR SR, a systematic residual-mismatch study, or quantitative fallback. The local matched optical-versus-SAR-only question remains blocked on valid prospective evidence. See the [2023 full-text audit](../../experiments/literature_audits/gaya_fuse_merlin_gretsi2023_fulltext_20261025_v1/report.md) and [2024 abstract audit](../../experiments/literature_audits/gaya_multimodal_sar_despeckling_2024_screen_20261025_v1/report.md).

## SpeckleDiff-2D narrows SAR-diffusion novelty, not optical-at-inference utility (2026-10-25)

The IEEE abstract describes complex-valued SAR despeckling diffusion trained with synthetic speckle generated from optical imagery. It does not identify the inference inputs or establish joint SR, same-scene optical utility, geometric-mismatch robustness, or fallback. This narrows broad SAR-despeckling-diffusion novelty while leaving the project's optical-versus-SAR-only question unresolved. Keep local diffusion deferred under the unchanged B1 gate; see the [screen audit](../../experiments/literature_audits/specklediff2d_abstract_screen_20261025_v1/report.md) and [D-2026-10-25-06](DECISION_LOG.md#d-2026-10-25-06--record-specklediff-2d-and-gaya-thesis-route-boundaries).

## Physical-domain speckle evidence for the local representation is unresolved (2026-10-25)

The current looks-2 Gamma perturbation is applied after log normalization, filtering, and resizing. Its representation-space moments are known by construction, but they do not identify a calibrated physical intensity-noise law; an unclipped inverse log map can even have divergent moments under explicit conditions. A physical-domain claim remains open until authoritative source units and a pre-normalization degradation protocol are available. See the [conditional derivation](representation_domain_gamma_composition_20261025.md) and D-2026-10-25-12.

## Parent-ROI generalization remains untested (2026-10-25)

The source-authenticated v2 cohort is disjoint by source folder, but all validation groups and most training pairs belong to `ROIs1970_fall`; its sole `ROIs1868_summer` training group contains only 106 pairs. The cohort cannot provide a balanced, multi-cluster parent-ROI/season-disjoint validation split. Cross-ROI generalization and any parent-group uncertainty remain open until an authorized, sufficiently diverse source cohort is available. See the [feasibility audit](../../experiments/data_audits/sen12_scene_dev1800_parent_roi_feasibility_20261025_v1/report.md) and D-2026-10-25-13.

## Standard SEN12MS conditional route (2026-10-25)

Its training list supplies 226 provisional ROI/scene filename keys across four season branches, but no cross-group geospatial audit or restoration-ready split. Dual-pol Sentinel-1 dB / cloud-adaptive Sentinel-2 differs from the local single-channel PNG setting; the reviewed sources provide no pairwise acquisition timing, fine-registration measurement, or clean SAR reference, and release-specific reuse terms remain unresolved. Consider a new development screen only after authorized train-side spatial/source validation, task definition, and prospective split freeze. This does not authenticate the local numeric 2k data or change B1/B2/B3 status. See the [metadata audit](../../experiments/literature_audits/sen12ms_standard_train_metadata_20261025_v1/report.md).

The scene/data numeric token is reused across branches, so it cannot serve alone as a global source key. This does not tell whether branch-specific groups overlap geographically. A train-only geospatial/source crosswalk remains the missing evidence; see the [ID namespace audit](../../experiments/literature_audits/sen12ms_train_id_namespace_20261025_v1/report.md).



## SAR-only subaperture enhancement does not answer optical utility (2026-10-25)

Amieva et al.'s distinct CVPRW 2026 work uses SAR-only Doppler subapertures for same-grid effective-azimuth detail recovery and reports a speckle/detail trade-off against a noisy full-aperture reference. This narrows broad SAR-only joint enhancement/despeckling novelty. It does not establish conventional ×2 SR, optical-at-inference value, residual-mismatch robustness, or fallback. Its preprocessing percentile statement also uses whole-dataset statistics before an acquisition-level split, and only two full-scene test acquisitions are reported. The local H1 question still requires a matched SAR-only joint baseline and a valid prospective cohort; no local run follows from this citation. See [D-2026-10-25-17](DECISION_LOG.md#d-2026-10-25-17--classify-amieva-sm-subaperture-enhancement-as-sar-only-prior-art) and the [audit](../../experiments/literature_audits/amieva_s1_sm_subaperture_enhancement_20261025_v1/report.md).


## Complex-valued SAR SR already uses subaperture learning/fusion (abstract-level; 2026-10-25)

Dong et al. (2025) are cited as complex-valued SAR super-resolution using subaperture/subband learning and fusion; the accessible institutional-index abstract describes a cross-domain hierarchical pipeline. This narrows any novelty claim centered on subaperture fusion or SAR SR alone. The publisher text was unavailable, so exact scale, task construction, evaluation, and whether despeckling is an explicit objective remain unknown. This screen does not establish optical-guided joint restoration, mismatch robustness, or fallback; preserve those as separate questions and verify the full article before making finer claims. See [D-2026-10-25-18](DECISION_LOG.md#d-2026-10-25-18--classify-dong-complex-sar-sr-as-abstract-level-prior-art) and the [audit](../../experiments/literature_audits/dong_complex_sar_sr_subaperture_abstract_20261025_v1/report.md).


## Code-level absent-optical fallback versus geometric rejection (2026-10-25)

MMCANetV2 can return the SAR base when optical presence is false, but its optional bounded alignment field and target-derived edge-consistency gate do not establish that misregistered or semantically wrong optical is detected and rejected. The missing scientific evidence is performance under controlled geometric/content mismatch on a valid prospective split, not merely an absent-input code path. B2 remains gated by the failed B1 result. See the [architecture source audit](../../experiments/diagnostics/mmcanet_v2_architecture_source_audit_20261025_v1/report.md) and D-2026-10-25-19.

## MambaR-ESRGAN adds SAR-only joint-restoration prior art (2026-10-25)

The IEEE-accepted MambaR-ESRGAN author version describes a SAR-only joint SR/despeckling framework built around a Mamba-enhanced Real-ESRGAN generator and synthetic degradation of already-speckled SAR reference observations. This further rules out broad joint-task novelty claims, but does not speak to optical utility or mismatch handling. Its TUM dataset identity, source-group split, exact SR scales, and degradation parameters remain unresolved; HRSID and a small ICEYE set are named for evaluation without enough detail to establish a matched protocol. The official Waterloo portal and author PDF did not reveal a verified code link; code availability remains unverified. See the [full-text audit and route addendum](../../experiments/literature_audits/mambar_esrgan_fulltext_audit_20261025_v1/report.md).

## Copernicus Data Space as a conditional source-ID route (2026-10-25)

Official CDSE documentation exposes Sentinel-1 GRD and Sentinel-2 L2A collections through STAC and OData. Documented searches support spatial/time filters, and catalog examples expose product identifiers, geometries, footprints, and data assets. This is a candidate route for constructing a source-grouped pair inventory, subject to an accessible live query and manageable acquisition policy. It is not a curated restoration dataset: matching S1/S2 products still requires an explicit time-gap rule and footprint intersection, and S1 GRD is not an independent clean SAR reference. Sentinel-2 L2A is surface reflectance, so SAR/optical correspondence must be measured rather than presumed. Direct API queries could not be retrieved through the current reader; the route remains conditional. See D-2026-10-25-84 and the [route audit](../../experiments/literature_audits/copernicus_data_space_pairing_route_20261025_v1/report.md).

## Gamma sampler math is verified; physical-domain evidence remains open (2026-10-25)

The local canonical sampler passes moment checks at candidate L=1,4,8, including amplitude-power moments. The open gap is no longer the Gamma draw implementation: local 8-bit PNG calibration, whether the source variable is amplitude or intensity, and the validity of applying another multiplier to an already-speckled pseudo-target remain unresolved. Do not translate representation-domain looks into physical ENL or use this audit to support real-SAR restoration claims. See D-2026-10-25-85 and the [audit](../../experiments/diagnostics/gamma_sampler_moments_20261025_v1/report.md).


## 2026-10-25 — SAR target semantics remain an open data gap

The current fixed development target is a log-compressed representation derived from the local 8-bit SAR PNG, not a clean independent SAR reference. The code/config establishes the transform but not whether source pixels are calibrated amplitude, intensity/power, or display values. This blocks physical interpretation of the configured representation-domain Gamma degradation and ENL. See the [audit](../../experiments/data_audits/fixed_val_sar_representation_contract_20261025_v1/report.md).


## 2026-10-25 — Candidate lineage does not recover source groups

A QXS-compatible overlap ratio is not a source manifest. Local basenames and overlap components do not recover original scenes, acquisitions, or geospatial groups. A versioned archive/crosswalk or independently verifiable source metadata remains necessary before claiming source identity or forming a group-disjoint split. See the [lineage audit](../../experiments/data_audits/local_2k_source_lineage_candidate_20261025_v1/report.md).


## 2026-10-25 — Exact SEN1-2 byte identity not observed

The historical upstream checksum crosswalk found zero exact file matches for local train/validation sources, but the result does not resolve whether these are re-encoded/re-tiled SEN1-2 data or another source. Current metadata manifests remain bound to that audit; current image payloads were not rehashed. A source archive/crosswalk remains missing. See the [lineage audit](../../experiments/data_audits/local_2k_source_lineage_candidate_20261025_v1/report.md).


## 2026-10-25 — Generated artifacts must not promote the project label

The source identity of the local 2k subset remains unknown; future manifests and reports now say so explicitly. Existing historical output wording remains a possible stale claim and should not be reused as verified source attribution. See D-2026-10-25-91.


## 2026-10-25 — Local QXS-named cache is not an authoritative archive

A pixel crosswalk links 1,626 fixed train/validation pairs to a sibling QXS-named ignored cache, but the cache has no verified official release lineage, version, license, or source-group metadata. The match does not resolve the local subset's upstream source. See the [lineage audit](../../experiments/data_audits/local_2k_source_lineage_candidate_20261025_v1/report.md).

## General misregistration prior art and the remaining SAR-specific question (2026-10-25)

General cross-modal guided filtering under residual shifts and joint inverse-problem reconstruction/registration are established prior art (Shibata et al., ICCV 2017; Bungert and Ehrhardt, IEEE Access 2020). Hughes and Schmitt (ISPRS Annals 2019) add SAR–optical matching prior art and identify paired-data scarcity as a learning challenge, but their abstract is not a restoration evaluation. These sources demonstrate that generic misalignment-aware matching, filtering, or reconstruction is not a novel claim by itself. Their evaluated settings do not establish speckle-aware SAR output fidelity, optical-guided joint SAR despeckling/SR, or an inference-time SAR-only fallback. The remaining research question is task-specific: whether an optical-guided mechanism can add stable value over a matching SAR-only joint baseline and avoid harmful optical structure under controlled geometric error. This remains unverified while B1 is not promoted and no eligible prospective source-group evaluation is available. See the [misalignment audit](../../experiments/literature_audits/misalignment_robust_reconstruction_prior_art_20261025_v1/report.md) and [bibliography crosswalk](../../experiments/literature_audits/bibliography_matrix_crosswalk_20261028_v1/report.md).

Official Sentinel-1/2 product geolocation documentation does not close the local registration gap: its absolute S2 accuracy and within-S2 registration metrics cannot substitute for cross-sensor tie-point residuals on the SEN1-2 fall mosaics. Exact product IDs, processing baselines, and independent local control points are still missing. See the [specification audit](../../experiments/literature_audits/sentinel12_official_geolocation_specs_20261025_v1/report.md) and D-2026-10-25-126.

An independent-checkpoint precedent exists for high-resolution GF-03/GF-07/ZY-3 orthorectification: Liao et al. report spatially distributed manual checks held separate from adjustment controls. This does not resolve SEN1-2 because source products, a suitably accurate external reference, and fall-scene check points are absent. The article's full reference-map accuracy and check-point uncertainty also remain to be verified. See [D-2026-10-25-127](DECISION_LOG.md#d-2026-10-25-127--treat-independent-saroptical-checkpoints-as-a-validation-template-only).

The official SEN1-2 paper describes GEE seasonal selection, per-ROI mosaicking, and visual screening, but does not give exact fall product IDs or independent S1-to-S2 check-point residuals. The local reference-accuracy question therefore remains open; collection-level geolocation statements cannot supply a B2 offset. See [D-2026-10-25-128](DECISION_LOG.md#d-2026-10-25-128--keep-sen1-2-paper-evidence-at-collection-level).

The 2015 Schubert et al. study reports StripMap calibration and leaves IW unquantified; a distinct 2017 S1A/B study quantifies IW SLC and GRDH absolute ALE on surveyed calibration time series, including a subswath-dependent azimuth bias. Neither paper measures an S1/S2 pair residual or identifies the local SEN1-2 source products. Exact local product/baseline mapping and independent common-reference checkpoints remain unavailable. See [D-2026-10-25-129](DECISION_LOG.md#d-2026-10-25-129--keep-sentinel-1a-absolute-geolocation-calibration-separate-from-local-s1s2-residuals) and [D-2026-10-25-130](DECISION_LOG.md#d-2026-10-25-130--record-quantified-iw-absolute-geolocation-without-transferring-it-to-local-s1s2-registration).

## SAR-only self-supervised despeckling does not close the optical-JDSR gap (2026-10-25)

Yang et al.'s GLCNet adds 2026 self-supervised real-SAR despeckling prior art using blind-spot, global frequency, and local detail branches. This narrows broad claims about no-clean-reference SAR denoising, but it does not test optical utility, SR, or joint restoration and is not a matched baseline for the local task. The author repository's configured iteration count differs from the publisher-indexed paper description, and its 20-image validation path is annotated as test data; the inspected validator saves outputs without calculating metrics. This creates reproducibility and protocol questions without proving test leakage. See the [audit](../../experiments/literature_audits/glcnet_self_supervised_sar_denoising_20261025_v1/report.md).

## Sentinel-1/2 registration accuracy remains pair- and reference-specific (2026-10-25)

Ye et al. provide a quantitative direct-S1/S2 registration study and hold out correspondences as checkpoints after fitting geometric transforms. Their result shows terrain-dependent residuals, but those check points are not surveyed external ground truth and their six product pairs are not the local SEN1-2 mosaics. This sharpens the required local evidence: recover exact source products/baselines and use spatially separate checks against a documented common reference whose accuracy and annotation uncertainty are known. Until then, local fine alignment is open, no B2 shift is justified, and the B1 stop remains unchanged. See [D-2026-10-25-133](DECISION_LOG.md#d-2026-10-25-133--use-sentinel12-registration-checkpoints-as-a-method-template-only) and the [audit](../../experiments/literature_audits/sentinel12_measured_registration_checkpoints_20261025_v1/report.md).

## SpaceNet 6 offers a high-resolution cross-sensor case, not an independent restoration benchmark (2026-10-25)

SpaceNet 6 provides a possible auxiliary real-data case with overlapping 0.5 m airborne X-band SAR strips and WorldView-2 optical imagery over Rotterdam. It does not close the restoration evidence gap: there is one AOI and one optical acquisition, the optical date is 7–27 days after the SAR acquisitions, the SAR is multilooked/log-scaled, and no clean SAR target or measured SAR–optical residual is documented. A later screen would need acquisition/footprint grouping and independently referenced checkpoints; it must keep the original challenge test/final-scoring regions unopened. See [D-2026-10-25-134](DECISION_LOG.md#d-2026-10-25-134--keep-spacenet-6-as-a-conditional-auxiliary-candidate) and the [audit](../../experiments/literature_audits/spacenet6_expanded_candidate_screen_20261025_v1/report.md).


## Scattering-aware PolSAR SR is adjacent to, but does not answer, optical-guided JDSR (2026-10-25)

The IEEE indexed abstract for DP-SAR reports complex PolSAR super-resolution with point-target, main-lobe, and Pauli-domain constraints. This makes broad claims that scattering-sensitive SAR SR is unexplored unsafe, while leaving the narrower optical-guided joint-restoration question open. The abstract does not establish optical-at-inference value, controlled cross-modal misregistration, optical rejection, or SAR-only fallback. Its complex/polarimetric evaluation is not applicable to the current normalized single-channel PNG cohort. Author metadata, full text, and reproducible protocol remain unverified; do not use its abstract-reported metrics as a baseline or local claim. See the [audit](../../experiments/literature_audits/dp_sar_pol_sar_sr_abstract_screen_20261025_v1/report.md).


## Dual-channel registration results do not resolve the local alignment gap (2026-10-25)

The 2026 AIP Advances dual-channel method adds current SAR–optical registration prior art, including a 200-pair SEN1-2 transfer evaluation. Its article does not publish the sampled SEN1-2 identities, source-group mapping, or independent surveyed correspondence truth. Its own Data-R split is random at pair level and parent-scene independence is unspecified. Thus it neither establishes the local fall cohort's alignment nor supplies a source-valid local B2 shift; local product crosswalk and independently referenced check points remain open. It also does not test restored-SAR fidelity or fallback. See [D-2026-10-25-140](DECISION_LOG.md#d-2026-10-25-140--treat-the-dual-channel-registration-article-as-prior-art-only).
## Classification robustness does not set a restoration mismatch threshold (2026-10-25)

Wu et al. (2022) provide a full-text quantitative study of simulated SAR–optical registration shifts for land-cover classification. It shows that sensitivity changes with fusion level, reference modality, spatial heterogeneity, and resolution; the paper's reported sub-pixel GCP fit errors are not held-out alignment accuracy. Its injected translations therefore cannot establish local SEN1-2 fine alignment, restored-SAR robustness, or a B2 perturbation level. The local evidence gap remains exact source-product/baseline lineage and independently referenced spatial checkpoints. See [D-2026-10-25-157](DECISION_LOG.md#d-2026-10-25-157--bound-registration-error-classification-evidence-to-its-task).

## Mamba-SCR remains adjacent optical-output prior art (2026-10-25)

Mamba-SCR adds a frequency/state-space SAR-assisted cloud-removal method, with a publisher-reported 49-ROI summer subset split 40/4/5. Its output is cloud-free optical imagery. The full-text method describes frequency-enhanced SAR features and feature-level optical–SAR fusion; the term alignment describes feature interaction, not a measured geometric registration step. The reviewed robustness analyses vary cloud-cover levels and land-cover categories, and no explicit geometric-shift/registration stress or SAR-only fallback was located. This adjacent evidence does not answer SAR-output restoration under mismatch. The split's source-group mapping to the original SEN12MS-CR holdout is unverified, so it also cannot establish a clean local train/development cohort. See [D-2026-10-25-174](DECISION_LOG.md#d-2026-10-25-174--treat-mamba-scr-split-metadata-as-non-authoritative), [D-2026-10-25-176](DECISION_LOG.md#d-2026-10-25-176--classify-mamba-scr-as-optical-output-fusion-without-explicit-geometric-stress-evidence), and the [audit](../../experiments/literature_audits/mamba_scr_sen12ms_cr_split_route_20261025_v1/report.md).

## Noisy-target self-supervision condition remains unverified locally (2026-10-25)

Noisier2Noise shows a single-realization route only when the source corruption distribution is known and can be sampled so the added noise matches the source noise; its non-additive formula is for multiplicative Bernoulli masking. The local representation-domain Gamma multiplier is applied as an explicit synthetic LR degradation and does not identify the noise law already present in the normalized PNG source. Thus it cannot supply the missing clean-target or source-noise assumption. See D-2026-10-25-179 and the [known-noise audit](../../experiments/literature_audits/noisier2noise_known_noise_boundary_20261025_v1/report.md).

Noise2Noise Eq. 6 states an indexed clean-target condition. In population form, unrestricted squared-loss estimators match when E[Z|X]=E[S|X]; target noise with zero conditional mean given S and independent of X given S is sufficient, and this population conditional mean need not equal a sample-specific S. The local builder derives LR and HR pseudo-target from the same preprocessed SAR observation, and neither the latent target nor this population relation is identified. SAR2SAR and multi-temporal MERLIN are useful assumption references because they construct or model separate observations and address speckle dependence; they do not validate the local PNG pipeline. Before any clean-SAR or Noise2Noise interpretation, establish a target/noise model or an independent target construction under a predeclared protocol. See D-2026-10-25-178 and the population-mean audit.
## Training-time optical supervision is distinct from inference-time optical utility (2026-10-25)

OGRN's publisher abstract describes optical-derived feature guidance during SAR SR training, followed by SAR-only inference. OGSRN likewise describes optical-space feedback during SAR SR training and SAR-only inference. SciOpen labels it Open Access (CC BY-NC-ND 4.0), but the extracted page has no PDF body/link; direct ScienceDirect and guessed PDF routes remain inaccessible through the current reader. The detailed protocol is still unverified; see the [OGSRN route audit](../../experiments/literature_audits/ogsrn_publisher_abstract_boundary_20261025_v1/report.md). Together these records rule out broad claims that optical information has not previously been used to train SAR SR. They do not answer whether the local paired optical input improves inference-time joint SAR restoration, and their abstract-level protocols are insufficient for matched baselines. Keep H1 focused on matched inference-time optical utility over a task-matched SAR-only joint baseline. See [D-2026-10-25-181](DECISION_LOG.md#d-2026-10-25-181--classify-ogrn-as-training-time-optical-guidance), [D-2026-10-25-183](DECISION_LOG.md#d-2026-10-25-183--keep-ogsrn-at-the-publisher-abstract-boundary), and the [OGRN](../../experiments/literature_audits/ogrn_publisher_abstract_boundary_20261025_v1/report.md) and [OGSRN](../../experiments/literature_audits/ogsrn_publisher_abstract_boundary_20261025_v1/report.md) audits.

## Distinguish OGSRN article claims from its author-group patent embodiment (2026-10-26)

The CJA OGSRN publisher abstract describes SAR-only reconstruction at test time. A Shenzhen University patent with the same inventor roster specifies a related embodiment in which bicubic-upsampled, channel-expanded LR SAR supplies the optical branch. No inspected source explicitly equates the patent and paper implementations. Neither source establishes direct real-optical inference-time value for joint despeckling/SR, controlled geometric-mismatch handling, or a fallback guarantee. Keep the 2022 JARS residual-learning paper separate; its SSRN record lists a different fourth author.

## 2026-10-26 optical-guided despeckling prior-art boundary

**Fact:** The 2015 Optical-Driven Nonlocal method gates optical use with a homogeneity classifier; the 2019 Guided patchwise nonlocal method uses an SAR-domain test to reject risky predictors; Gaya et al.'s IGARSS 2024 abstract describes self-supervised optical-assisted SAR despeckling. **Inference:** These sources establish prior art for generic optical guidance and predictor safeguards, so those mechanisms alone cannot support a novelty claim. **Open:** The reviewed records do not establish task-matched joint SAR SR or controlled geometric-mismatch robustness; those questions remain open under the project's frozen evidence gates. See the 69-row [related-work matrix](related_work_matrix.csv) and [D-2026-10-26-046](DECISION_LOG.md#d-2026-10-26-046--add-three-optical-guided-sar-despeckling-records-with-unresolved-historical-membership).

## 2026-10-26 multitemporal SAR-only prior-art boundary

Meraoumia et al. (2023) extends self-supervised despeckling to multitemporal SLC SAR. This is relevant SAR-only denoising prior art, but the reviewed abstract does not establish optical utility, joint SR, or a matched single-input JDSR result. The article's TerraSAR-X stacks are not evidence that it uses the separate SEN12TS dataset. Keep the B1 optical-vs-SAR-only joint comparison task-matched; see [D-2026-10-26-047](DECISION_LOG.md#d-2026-10-26-047--record-multitemporal-sar-despeckling-without-binding-it-to-sen12ts).


## SEN12MS-CR does not close the SAR restoration data gap (2026-10-26)

The dataset paper and author page are now identified, but SEN12MS-CR is an optical cloud-removal task with cloud-free Sentinel-2 targets. It supplies adjacent SAR–optical restoration context, not a clean SAR reference or SAR super-resolution benchmark. The 169/175 ROI discrepancy, version-pinned train-only split, SAR-domain details for a selected release, and local numeric-2k provenance remain open; do not promote it to a local training/evaluation source.


## Additional prior art from the 2026-10-18 matrix update (2026-10-26)

The restored records sharpen task boundaries: RSDM/LSIR is SAR-only joint SR/despeckling; SMSDNet is SAR-only despeckling; GUSO/FHReg estimates SAR–optical geometric registration; Onat fuses outputs from despeckling methods using local quality maps. These works do not establish inference-time optical benefit for SAR-output restoration under residual misregistration, nor do they replace the matched SAR-only joint baseline. No local gate or experiment changes. See [D-2026-10-26-049](DECISION_LOG.md#d-2026-10-26-049--restore-four-rows-explicitly-recorded-in-the-pre-corruption-matrix-update).

## Official QXS pages do not recover local parent-scene groups (2026-10-26)

The current author repository and issue history expose neither a per-file city/source-group crosswalk nor a public alternate mirror. The owner's 2021 comments say city mapping was not completed then and raw SAR could only be released as authorized processed/cropped data; the 2026 mirror request remains unanswered on the reviewed page. This leaves the neighboring-cache link as local pixel-equivalence evidence only. Exact local cohort lineage, rights, and fine SAR–optical registration remain unresolved. Do not use the contaminated fixed partitions for model selection or enter B2/B3. See [the source-route audit](../../experiments/data_audits/qxs_author_issue_lineage_recheck_20261026_v1/report.md) and [D-2026-10-26-126](DECISION_LOG.md#d-2026-10-26-126--recheck-official-qxs-saropt-author-source-routes).

## Sentinel-1 IW complex self-supervision and optical registration (2026-10-26)

The candidate S1 IW metadata cohort does not resolve whether complex-component self-supervision is statistically valid after TOPSAR processing, nor whether its optical matches can be geocoded and registered at a defensible residual. MERLIN explicitly requires deramping for S1 IW and leaves further I/Q decorrelation open. Product-bound processing, target validity, source groups, and S1/S2 registration remain open prerequisites; no split or experiment is authorized. See the [protocol review](../../experiments/data_audits/cdse_slc_iw_aoi_group_feasibility_20261026_v1/protocol_review.md).

## Dual-channel learned registration is adjacent prior art only (2026-10-27)

Zhang and Wang's AIP Advances method uses learned keypoint/descriptor matching, SuperGlue, and affine warping for SAR–optical registration, with synthetic scale/rotation stress and a SEN1-2 transfer screen. The publisher record does not provide parent-group mapping or the transfer identities/reference-point provenance. It does not evaluate residual-error propagation into SAR restoration, a SAR-only fallback, or a locally justified mismatch threshold. This narrows registration novelty claims but does not supply B2 protocol values. See [D-2026-10-27-008](DECISION_LOG.md#d-2026-10-27-008--add-dual-channel-sar-optical-registration-as-current-evidence) and the [existing audit](../../experiments/literature_audits/dual_channel_sar_optical_registration_20261025_v1/report.md).


### Matrix indexing update — 2026-10-27

The related-work matrix now includes SAG-CR and CGD-Net as reverse-task optical-output sources. This closes a documentation/indexing gap only; the open question remains task-matched SAR-output restoration under residual registration error, and B1 remains the active stop point. See the [matrix audit](../../experiments/literature_audits/related_work_matrix_sagcr_cgdnet_completion_20261027_v1/report.md).

### Reverse-task source review — 2026-10-27

SAG-CR and CGD-Net address SAR-assisted optical cloud removal, with alignment supervision or cloud/mask reliability in the optical reconstruction path. Their experiments do not answer whether optical helps produce a faithful SAR output. This sharpens the task boundary but does not change the failed B1 promotion or open B2/B3. Any future mechanism claim still needs a task-matched SAR-only baseline, verified target/input provenance, and SAR-specific fidelity measures. See the [source audit](../../experiments/literature_audits/reverse_task_cloud_removal_alignment_review_20261027_v1/report.md).


## HSFMamba resource and rights status — 2026-10-27

The author-linked catalog confirms an OGSSR download route, but the page exposes no archive listing or model-code link. Its repository-level license states research-only/noncommercial terms; whether it governs each OGSSR archive component or upstream Sentinel asset rights is unresolved. This does not identify the local numeric-name 2,000-pair subset or change the existing novelty boundary. Keep local source-group and archive-level rights questions open; see the [resource screen](../../experiments/literature_audits/hsfmamba_resource_license_code_screen_20261027_v1/report.md).

## Direct-fusion bypass remains sensitivity evidence after CUDA repeat — 2026-10-27

The direct optical-HR/context bypass has now been executed on CPU and on `cuda:0` with identical frozen input/checkpoint bindings; the output-sensitivity summaries are numerically very close. Neither run uses target values or quality metrics, and both use the repeatedly reused development cohort. This does not establish optical utility, safe mismatch rejection, or independent generalization. Keep B1 `not_promoted` and B2/B3 gated; see [D-2026-10-27-014](DECISION_LOG.md#d-2026-10-27-014--record-the-cuda-repeat-as-interpretation-only-hardware-consistency-evidence).

## IGARSS 2025 physics-inspired SAR diffusion manuscript remains unavailable (2026-10-27)

The official program confirms the paper's title, authors, and oral slot; its manuscript control is not actionable in the available reader. A secondary DOI candidate is unverified and has inconsistent author rendering. This remains existence-level SAR despeckling prior art only; method, data, degradation, results, code, optical use, and joint SR remain unknown. See the [route recheck](../../experiments/literature_audits/igarss25_physinspired_sar_diffusion_route_recheck_20261027_v1/report.md) and D-2026-10-27-021.

The direct joint-SAR title *Frequency-enhanced diffusion prior network for joint SAR image despeckling and super-resolution* has bibliographic metadata confirmed by Crossref, which exposes official IOP HTML/PDF links. Current metadata-only requests reach a publisher bot-manager challenge; bounded author-repository searches found no manuscript or code. OpenAlex lists only the IOP PDF, no repository full text, and a CC BY-NC-ND tag not verified against the article-specific IOP terms; Crossref's license URI points to IOP's general copyright/permissions page, so rights remain unresolved. Secondary method/result text remains excluded, and the method, data, protocol, and claims are unverified. See D-2026-10-28-011/014/015/016 and the [route audit](../../experiments/literature_audits/frequency_enhanced_joint_sar_diffusion_lead_20261026_v1/report.md).


## 2026-10-28 光学派生训练参考未回答推理时效用

MONet 展示了从灰度光学影像构造合成训练数据的路线，但推理时模型只接收 SAR。其后续工作比较了不同训练参考来源，却没有回答配准光学影像是否能优于匹配的 SAR-only 联合恢复基线。因此，已有光学训练参考会收窄宽泛的新颖性表述，但本地 H1、联合超分、几何错配容忍度和回退能力仍未检验。见 D-2026-10-28-049 和[审查记录](../../experiments/literature_audits/monet_optical_training_reference_20261028_v1/report.md)。
## 2026-10-30 补充缺口：物理先验与 SAR 后验之间的桥接

已找到 PDE 生成的物理约束先例（CoCoGen、PISD）和精确硬约束后验测度的预印本讨论（CoCoS），但尚无本项目任务下的直接证据。仍待回答：当前归一化 PNG 对应什么可核验的观测模型；方程残差能否表示 SAR 成像/退化约束；约束引导是否保持亮散射点和结构；光学条件在约束生成中是否造成负迁移。上述问题在既有数据来源、C2 验收和 B1 晋级条件完成前不转成训练计划。

## 2026-10-30 补充缺口：直接恢复先例后的可检验差异

已有 SAR-only 联合去斑/超分、光学引导 SAR 联合恢复、自然图像参考可靠性扩散和通用少步求解先例。仍需解决的开放问题是：正确 optical 在可信来源组上是否产生独立增益；生成式模型是否优于确定性 SAR-only/JDSR 控制；哪些光学信号在错配时可安全抑制；当前表示域能否支持有根据的观测一致性；效率收益是否不损害 SAR 结构。另有 RSDM/LSIR 的 2026 年 DOI 10.1109/JSTARS.2026.3655710 线索，DOAJ 二手索引将其描述为区域专用扩散的 SAR 联合超分/去斑框架；项目既有记录已审阅 ResearchGate 作者稿并描述其作者报告级方法/结果；本轮未重开作者稿，IEEE/DOI 正式正文与版本对应仍未核实。arXiv 有界搜索未命中且官方搜索页/API 受限，不能据此排除预印本。该条目保持为已读作者稿、正式出版来源未核实的先例。详见[来源复核](../../experiments/literature_audits/region_specific_sar_jdsr_source_recheck_20261107_v1/report.md)。


## 2026-10-30 新增数据证据缺口

C1 v2 尚缺训练—开发跨组的任意位移/窄条像素审计，以及 `source_group_id` 到地理足迹、轨道或采集时间的可核验交叉表。当前仅有来源组 ID 互斥和有限网格扫描证据；不满足独立泛化或模型选择要求。见[审计报告](../../experiments/data_audits/mmcanet_phase_c1_train_dev_metadata_boundary_20261030_v1/report.md)。


## 总纲采纳后的首要开放缺口 — 2026-10-30

C1/C2 的载荷/来源证明及 C2 执行 runner 是进入后续方法比较的前置缺口；Q1–Q6 已正式采纳为问题框架，但所有假设仍待对应证据检验。

## 2026-11-05 补充缺口：算子条件流的 SAR 迁移证据

近期通用逆问题工作已研究算子感知条件流和条件样本欠离散，但尚未解决当前 SAR 表示域下的 forward operator、噪声 likelihood 与 noisy pseudo-target 关系。仍缺：可核验的观测量与退化链路、SAR 输出上的 task-matched flow 比较、保散射体的结构评估，以及多 seed 稳定性证据。C3-A 只在冻结 C1 v2 train/development 上筛查 SAR-only 表示域拟合；若 GPU 资源不可用则等待，不重划分或访问 confirmation/test。见[文献审查报告](../../experiments/literature_audits/flow_operator_posterior_support_20261105_v1/report.md)及[最新 GPU 预检](../../experiments/diagnostics/c3a_gpu_preflight_20261105_v6/manifest.json)。

## 2026-11-06 补充：C3-A 等待恢复但仍无方法结果

v7 等待会话已不存在，训练没有启动；旧入口固定写入既有目录，现已加入唯一运行编号并以 v8 恢复等待。最新 GPU 快照仍低于门槛，train/development 影像载荷未读取，故关于 SAR-only Flow 的质量、采样稳定性和效率仍没有本地观察。FIRM 当前 v2 题名校订不改变该方法缺口。见[实验登记](EXPERIMENT_REGISTRY.md)、[v8 等待 manifest](../../experiments/diagnostics/c3a_gpu_wait_20261106_v8/manifest.json)和[条件流文献审计](../../experiments/literature_audits/flow_operator_posterior_support_20261105_v1/report.md)。


## 通用 Flow Matching 后验路线的先例范围已更新 — 2026-11-07

FlowSGS 与 FMPS 的一手全文已补入相关工作矩阵。两者覆盖通用 flow 先验后验求解、似然/先验分步采样或速度场条件校正，但均未解决本项目 SAR 表示域观测模型、配对光学对 SAR 输出的独立价值及散射结构保真。研究缺口应限定在经数据协议验证的任务条件 SAR 重建与光学增量证据，不再把通用 flow 后验或数据一致性作为独立创新。此次文献审查不改变 Q1–Q6 假设状态、C2 gate 或 C3-A 结果。详见[审查记录](../../experiments/literature_audits/flow_inverse_methods_update_20261107_v1/report.md)。


## 2026-11-07 补充缺口：乘性噪声 SDE 与本地退化的统计桥接

已核实一项以对数正态乘性噪声为假设的扩散去噪先例，但其数据不是 SAR，也不研究 optical guidance 或联合超分。即使在 `L=8` 下匹配 Gamma 与对数正态乘子的均值、方差，两者偏度和尾部仍不同。尚无证据把该 SDE 解释为本地 normalized PNG Gamma 退化的似然或真实 SAR 观测模型；本地表示与物理量关系仍开放。详见[全文审查](../../experiments/literature_audits/multiplicative_noise_sde_fulltext_20261107_v1/report.md)及[纯合成对照](../../experiments/diagnostics/multiplicative_noise_distribution_cpu_20261107_v1/report.md)。

## 2026-11-09 补充缺口：Flow 逆问题控制的 SAR 迁移与真实后验校准

ICML 2026 MPC-Flow 在通用图像逆问题中已研究训练后 Flow 轨迹控制，并含超分任务；现有可读证据为出版方摘要，不能写成 SAR 物理一致性或光学引导先例。仍缺的是具备资格的 SAR 表示域观测似然、SAR 输出匹配任务的 Flow 比较，以及该方法能否保留亮散射结构。

ICLR 2026 后验统计基准表明，分布采样质量可在精确后验可得的合成问题中直接检验。本地六维稀疏高斯混合 CPU 诊断已经验证部分评分工具，但并未覆盖空间图像、乘性噪声、长尾散射结构或训练模型。如何在不把通用线性高斯结果外推至 SAR 的前提下建立适当的表示域后验校准方案，仍是开放问题。见[MPC-Flow/后验基准审查](../../experiments/literature_audits/posterior_sampling_statistical_benchmark_20261109_v1/报告.md)和[已知后验 CPU 诊断](../../experiments/synthetic_cpu/posterior_score_calibration_cpu_20261109_v1r1/报告.md)。

## 2026-11-23 SAR-only Flow 负结果与新独立 development 缺口

冻结的 C3-A 像素域 Flow 在已复用 development 上未达到任何第二 seed 继续条件，且 4-draw 推理显著慢于固定 SAR-only 确定性基线。该观察削弱了当前这一具体实现继续投入的理由，但不判断其他生成参数化。更直接的未解问题仍是匹配 Optical 的增量价值：C2 v2 gate 未判定，当前 development 已被复用，confirmation 已访问后封存。本地数字命名 2,000 对仍无 C1 身份映射。C3-B 前必须取得来源组身份和配准均可核验的新 development 数据，并冻结比较与停止规则；详见 [决策复核](C3-A%20SAR-only%20Flow%20决策复核_20261123.md)。

## 2026-11-24 SAR-only DDPM 探索新增的实证缺口

本地 30 轮 Conditional DDPM 和 SwinIR-centered Residual DDPM 在复用的 C1 v2 development 上均未超过确定性 SwinIR 任务适配；Residual 条件显著改善直接 SAR 条件的退化，但其 pixel-mean 仍落后于 SwinIR。4 draws 的 spread/CRPS/energy/variogram 没有已知后验或可信真分布作校准参照，因此“随机样本对任务有额外价值”仍未验证。当前负结果只停止这两个具体设置，不否定所有生成参数化。C3-B 的首要缺口仍是来源组与配准可核验的新 development，以及未判定的 C2 v2 gate；完整结果见[决策复核](SAR-only%20Published%20Baseline%20与%20Diffusion%20决策复核_20261124.md)。


## 2026-12-02 Phase H：真实 SAR 参考与来源组资格仍未建立

IW→SM 联合恢复已有直接先例，但跨模式观测、1–12 天时间差、Lee 参考残余 speckle、公开处理数据可得性和独立 footprint 分组限制了其作为干净 ground truth 或可直接复现 benchmark 的用途。项目当前已知 2k PNG 不含可恢复的 SLC/定标物理量；现有历史数据源也不能作为新 cohort。值得继续的窄问题是：在已授权、来源组可审计的真实 SAR 产品上，controlled operator 的结构恢复与多时相 noisy pseudo-target 是否能提供互补证据；在此之前不声称真实 SAR 联合去斑质量。详见[H5 数据资格报告](PHASE_H_REAL_SAR_DATA_QUALIFICATION.md)。
## 2026-12-03 Phase I 结果后的研究缺口

- **独立算法证据：** TE1 edge=0.05 与观测驱动 N4 都仅有单 seed/已消费 Selection 或 Screen 结果，没有新 cohort 的多 seed 复核。I4 双分支/多尺度和两种学习级联未通过当前 Screen；不得扩写成稳定机制结论。
- **基线充分性：** 40k EDSR 的末段 Selection 曲线趋缓，但 D3 仍只有一个训练 seed；SwinIR 与级联训练预算较短。没有等成本、完整多 seed 的最终比较。
- **真实 SAR 数据/参考：** OPERA 与 CDSE 目前只有元数据候选；无实际 raster、许可确认、来源组/footprint crosswalk、线性单位核验、时序稳定性和输入/参考成员独立性证据。I6 因用户暂不能配置两套认证而阻塞。

### 2026-12-03 I6-R 公开数据审查更新

DE Africa 的公开 `s1_rtc` 已完成一组 12 日期窗口级获取，但该单 tile 的统计参考资格未通过：最大时序趋势 3.606，A/B 相关 0.895，ENL 缺独立同质 ROI。它解除“无实际公开 raster”这一局部缺口，但没有建立合格低斑参考、跨场景来源组独立性或算法 pilot 资格；OPERA/CDSE 凭据暂不可配置不再阻塞此 DE Africa 路径。
- **跨域迁移：** 当前所有性能结果均为程序生成归一化强度与受控 Gamma 噪声，真实 SAR 适用性未知。

## 2026-11-30 F5 效用门槛失败后的剩余缺口

## 2026-12-07 Phase J-R 证据更新

JR1–JR5 缩小了含噪时序参考研究的统计缺口，但没有消除真实数据资格缺口：JR1 的 M1/M2/M4 尚不构成可用资格器，JR5 新增合格地理组为 0。受控 JR2 模拟支持固有纹理压低空间 ENL 增益；S23E015 的单组 A/B spread 与 ENL 描述不能分离纹理、时间变化、产品处理及残余噪声。JR3 尚无可部署且无真值的时相关估计器。JR4 证明可在开发组做同一含噪参考下的配对算法诊断，但不提供 clean-truth 或独立泛化证据。JR6 TE1 的独立多 seed Screen 尚待运行；TE1 能否保留仍开放。
## 2026-12-09 Phase J-R 结项后缺口

- **独立结构收益：** JR6 三 seed TE1 Screen gate=`FAIL`，主要边缘幅值 MAE 未改善；不保留 TE1 候选，不基于当前 Screen 追加训练。未来结构研究需另行提出机制与新协议。
- **真实数据资格：** JR1 没有形成真实组资格器，JR5 新合格地理组为 0。仍缺少有可追溯 footprint/source group、配准和独立参考的真实 development cohort。
- **参考噪声估计：** S2 仅在独立无偏等方差模拟假设下呈现较小偏差；没有验证过的无真值 RTC 噪声/时间相关估计器，N2 和 GLS 保持暂停。
- **真实恢复结论：** JR4 的 Bicubic 与 Lee7+Bicubic 只支持单组 noisy-reference consistency 对比。尚无 clean truth 或多来源组支持恢复质量与泛化主张。

## 2026-12-18 Phase L L2/L3与真实数据缺口

- **多参考模型证据：** L2 clean控制、noisy M=1和M=2 fixed/dynamic四臂已完成20,000更新。M=2 dynamic best/final clean-development_l2为30.5667045/30.5068345 dB（step7,500/20,000），相对clean控制best低0.1080731 dB；相对M=1与M=2 fixed best高0.6080705与0.2991244 dB。elapsed 6,694.47秒、峰值allocated/reserved 491.7/880.8 MB；独立哈希与日志完整性审计通过。M=4 fixed完成20,000步，best/final为30.4935364/30.3330763 dB，best相对clean控制低0.1812412 dB，独立审计通过。M=4 dynamic完成20,000步，best/final为30.5910/30.4908 dB，较clean控制best低0.0837853 dB，独立审计通过。当前M=8 fixed截至22:10的train log到1,100/20,000、manifest/selection到1,000/20,000；之后仅余M=8 dynamic。均为单seed development观察；尚无完整矩阵配对结果，Monte Carlo不能替代训练梯度、收敛曲线及恢复质量。L2完成前不启动L3。
- **RRNS候选：** 当前解析/Monte Carlo结果已显示样本离差加权可能偏置目标，变化mask检出能力不足。冻结的L3 screen将联合报告target bias/MSE/variance、mask覆盖与逐组结构/辐射评价；仍缺模型级观察和多seed确认。oracle使用已知参考clean值，不是推理可用算法。
- **评价设施：** 统一评价器原先拒绝已冻结的`development_l3`角色，现已按角色注册表修复并通过定向测试；尚未对该cohort运行任何模型评价。
- **真实数据：** Planetary Computer v1t已补足12组公开RTC窗口载荷、同组轨道/极化/网格和有效值资格，WorldCover 2021辅助多样性检查通过；v1u增加图像空间关联、四时相变化和局部异质性描述。仍缺真实RTC噪声相关性/无真值噪声估计、完整影像配准误差、clean SAR参照与模型恢复结论。CDSE匿名内容仍HTTP401；AWS Requester Pays冲突路径未请求。

### L5真实RTC窗口后的剩余缺口（2026-12-18）

- 12个空间分离地理组满足受限256×256 RTC窗口和同组网格对齐要求，可支持探索性试验设计；不能代表完整影像级配准质量或所有Sentinel-1产品。
- 两时相空间Pearson相关反映场景像素结构相似性；四时相CV混合噪声、地物变化、残余配准和采集差异，不识别noise-only correlation。
- WorldCover 2021与2026 RTC采集有时间差且属于辅助产品，不是同期真值；候选ID不可作为训练/评价标签。
- 无clean reference；v1x角色、v1y训练组全局尺度和v1z输入退化/target/baseline/指标语义现已冻结，真实模型训练和pseudo-target一致性报告仍未运行。全部12组此前已读像元，所有结果仍属探索性，不作clean恢复或阶段gate。
- 线性RTC窗口最大有效值达1,191.6078，而窗口中位数的跨窗中位数约0.08962。v1y已用训练组冻结VV/VH p99.9尺度42.8465253/8.03979567，未裁剪尾部；MSE对亮点的敏感性和预测辐射误差仍待v1z训练结果分析。

## 2026-12-30 07:56 CST Phase L L6最终缺口

EDSR noisy-M1非劣门未通过（−1.0930 dB，对−0.15 dB门）；randomized-M8 stress质量与容量匹配门也失败（均值−0.3743 dB），尽管SSIM及预登记辐射/结构误差护栏通过。现有L6评价不支持clean SAR真实恢复或跨地理泛化。下一步缺口是以新预登记development groups区分目标污染、优化过程和模型容量作用；已访问L6 evaluation/stress不能充当新的选模数据，project test仍封存。
