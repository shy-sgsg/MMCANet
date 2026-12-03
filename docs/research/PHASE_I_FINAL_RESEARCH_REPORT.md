# Phase I 最终研究报告

- **日期：** 2026-12-03
- **起点：** `d27c7833cfb150d9439bf2d22ab8bfde63b63b95`
- **分支：** `codex/phase-i-structure-speckle-restoration`
- **总体状态：** I0–I5 可执行的合成研究与 I7 汇总已完成；I6 受外部认证阻塞，真实 SAR 获取、参考与 pilot 未完成。

## 结论摘要

Phase I 在固定退化、全局归一化的合成强度域中完成了误差机制诊断、训练数据/噪声对照、损失筛查、条件恢复、网络消融及基线/级联 Screen。工作产生了可复核的负结果和两个有限的探索信号：I2 单因素边缘损失 TE1，以及 I3 的观测驱动 looks 估计与恢复接入。两者都只使用单一训练轨迹或已消费 Screen，不能晋级为经过独立验证的方法。SSDC 双分支和学习级联未胜过训练更充分的 EDSR D3。当前没有候选具备进入独立 A/B Final 的充分证据，因此 Final 未开启；正式 A/B 规则没有在独立 cohort 上判定。

I6 完成了真实产品级元数据候选检索、匿名访问探测和下载/资格检查代码，但没有取得栅格。用户于 2026-12-03 表示暂时无法配置 Earthdata 与 Copernicus Data Space 认证。没有真实数据、低散斑参考或真实 SAR 恢复结果；这是一项外部阻塞，不是算法负结果。

## 证据与适用范围

合成参考是已知潜在强度场，输入为固定模糊、×2 面积下采样及 `Gamma(L, rate=L)` 乘性噪声。目标为全局归一化强度，不是定标幅度、强度/功率产品或真实 SAR 观测模型。样本按基础场景组统计，固定 Screen 噪声副本在组内先聚合。PSNR/SSIM 和结构指标只衡量此合成目标的一致性。

证据类型按项目规则区分：

- **事实：** 协议、数据/源码快照、运行日志、checkpoint 和结果清单可直接核验的实验设计与数值。
- **观察：** 下述单 seed、Selection 或 Screen 上、仅对相应生成器、组和训练预算成立的统计结果。
- **假设：** 边缘损失或可推理噪声条件可能值得在新 cohort 独立检验。
- **开放问题：** 独立训练 seed 稳定性、跨生成器表现、正式候选门槛、真实 SAR 参考及迁移均未解决。
- **无支持主张：** 本阶段不支持“真实 SAR 物理一致”“已证明光学/双分支增益”“新方法优于强基线”“已验证稳健/泛化”或任何投稿级算法贡献。

Phase G/H 的既有决策和门槛未改写。Phase I 的历史 test 与受保护 confirmation payload flags 均为 false；Phase H 文本搜索访问范围的既有披露继续保留，见[访问披露](PHASE_I_ACCESS_DISCLOSURE.md)。

## I0–I6 结果总览

| 阶段 | 实际结果 | 研究决策 |
|---|---|---|
| I0 误差机制 | 384 个基础场景（6 类×64），L=1/2/4/8、每条件16次噪声实现。多 draw 像素均值与单次 draw PSNR 明显不同；亮点局部积分约低18%–20%，峰值位置误差约2 px；边缘幅值、高频相关及修正后位置误差共同显示平滑/偏移问题。 | 证据支持检查亮结构和边缘目标；clean-LR EDSR 不是恢复上界。边缘定位错误阈值已用独立 known-case 复核修正，旧结果保留。见[误差诊断](PHASE_I_RESTORATION_ERROR_DIAGNOSIS.md)。 |
| I1 数据与收敛 | D0–D3 均40k updates、单 seed。末5k Selection PSNR 增量为+0.0168至+0.0325 dB，低于冻结+0.05延长阈值。D1−D0=+0.1037 dB；D2−D0=+0.1621；D3−D1=+0.0323；D3−D2=−0.0261。 | 当前预算末段趋缓；扩数据与在线噪声的交互未知。不能称最佳 checkpoint 为充分收敛最优，也不能把单 seed Selection 差异泛化。后续统一使用 D3 作当前 Screen 强 EDSR 参考，不宣称 D3 优于固定噪声。见[数据与收敛报告](PHASE_I_DATA_AND_CONVERGENCE_STUDY.md)。 |
| I2 损失 | 单 seed、5k updates、Selection 选择。TE1（edge=0.05）相对 T0 的 PSNR +0.2253 dB，边缘幅值 MAE −0.00469、亮点 pixel MAE −0.00571；TB2 亮点项的 PSNR +0.00768 dB。T4 edge+bright 组合的 PSNR −0.01691 dB，虚假亮结构恶化。 | TE1 是值得验证的探索信号，不是已验证损失；组合停止。没有证据支持观测似然或“辐射保真”主张。见[损失研究](PHASE_I_STRUCTURE_RADIOMETRIC_LOSS_STUDY.md)。 |
| I3 噪声条件 | 单 seed、7k updates。N3 oracle 条件相对 N2 无条件在六个 L 上 PSNR +0.146至+0.217 dB；但 N3 在 L1 比 L1 专项 N0 低0.345 dB，在 L4 PSNR 与 N1 接近但边缘 MAE高0.00889、亮点 MAE高0.00674。N4 estimator 仅用观测特征训练；后续已接入 N3 并完成同 Screen 的恢复评价。 | oracle 条件有 Screen 信号，但共享模型仍未接近各专项模型的完整质量。N4 结果见下一节，尚无独立验证。见[条件恢复报告](PHASE_I_NOISE_CONDITIONED_RESTORATION.md)。 |
| I4 SSDC-Net | 7k 单 seed。C0 EDSR 194,817参数，L1/L4 PSNR 29.134/32.492 dB；C1 多尺度 195,034参数为28.312/31.599；C2 双分支192,934参数为25.896/29.512；C3 oracle 条件193,231参数为26.185/29.014。 | 当前多尺度、双分支、oracle 调制未胜过普通容量匹配基线；不训练 C4。该 Screen 不足以证明各机制普遍无效。见[SSDC 设计与结果](PHASE_I_SSDC_NETWORK_DESIGN.md)。 |
| I5 基线与级联 | D3 EDSR 40k、单 seed 是当前最强可执行 EDSR 参考。三 seed×5k 的 SwinIR 与 DN→SR、SR→DN 都低于 D3；两种学习级联在 L1/L4 分别比 D3 低约1.12/1.39 dB，并且边缘和亮点误差更高。SwinIR 训练预算显著短于 D3。 | 没有候选具备进入独立 A/B Final 的充分证据；Final 未开启，正式 A/B 规则未判定。级联与短预算 SwinIR 不作公平充分训练排名。未运行 SAR-BM3D/DSRKD：Phase I 运行环境中没有已核验可执行实现/权重；不以论文数值替代实测。见[基线与消融结果](PHASE_I_BASELINE_AND_ABLATION_RESULTS.md)。 |
| I6 真实 SAR | OPERA 查询取得60景元数据候选，分属5个候选时间序列，并非60个独立地理组；CDSE 得到10个 SM 产品及其 IW 元数据候选。匿名 OPERA 请求未取回栅格；CDSE 1-byte 请求为401 `Token not found`。 | 用户暂不能配置两套凭证；未下载真实产品、未验证产品 raster/单位/配准/空间组、未构建参考或运行 pilot。状态 `BLOCKED_EXTERNAL_AUTH`。详见[获取记录](PHASE_I_REAL_SAR_DATA_ACQUISITION.md)和[pilot 状态](PHASE_I_REAL_SAR_PILOT_RESULTS.md)。 |

### N4 盲恢复接入的定量结果

冻结协议 `phase_i_n4_blind_restoration_screen_v2` 使用同一512组 Screen、6个 looks、3份固定噪声副本，比较 N3 oracle、N4 estimated、固定 L4 和错误条件。N4 估计 looks 均值在 L=1/2/3/4/6/8 分别为1.006/2.000/3.241/3.996/6.237/7.917。N4 相对 oracle 的组均值 PSNR 差在 L=1/2/3/4/6/8 为 −0.0006/+0.0010/−0.0452/−0.0014/−0.0451/+0.0040 dB；L=3、6 的区间分别为[−0.0534,−0.0374]和[−0.0533,−0.0371]。相对固定 L4，N4 的 L1/2 PSNR 分别提高2.594/0.974 dB，但边缘幅值及亮点 pixel MAE同时变差；L6 的 PSNR低0.096 dB；L8的PSNR高0.089 dB且两项误差降低。它呈现条件依噪声水平变化的权衡，不是全面优越。

该 Screen 条件于单一恢复 seed 和估计器，且已消费作探索判读。逐 draw 36,864行、逐组12,288行、24行汇总和90个组 bootstrap 已完成；运行时间520.08秒、GPU峰值80,888,320 bytes。评价源快照与冻结协议哈希一致；末尾 manifest 因 `PosixPath` 序列化失败，原 `failure.json` 保留，哈希绑定的 [`completion_addendum.json`](../../experiments/phase_i_structure_speckle_20261202_run02/runs/i3_n4_blind_restoration_screen_v2/completion_addendum.json) 记录完整输出与失败边界。没有重跑评价或写入伪成功 manifest。

## I7：对十三个研究问题的回答

1. **扩大训练场景和在线重采样是否有效？** 单 seed Selection 上，512组在线相对固定为+0.1037 dB，固定噪声下扩至8,192组为+0.1621 dB；8,192组在线反而比固定低0.0261 dB。存在规模与采样方案交互的迹象，不能归结为“在线重采样有效”。
2. **现有基线是否训练不足？** D0–D3 的末5k Selection 增量均低于冻结停止线，表明40k预算附近指标趋缓；7k/5k模型仍是短程 Screen。没有多 seed 或更高预算证据证明任何模型已达最优。
3. **PSNR 与亮结构保真冲突主要在哪里？** I0 中亮点峰值与局部积分偏低、结构展宽/偏移；边缘强度和高频结构相关下降。提高 L 时 PSNR/单次输出稳定度上升，但边缘定位误差和亮结构误差变差。输出方差不是经校准的不确定性。
4. **结构/辐射损失是否改善冲突？** TE1 的同一 Selection 上 PSNR、边缘幅值 MAE、亮点 MAE均改善；但只有一个 seed，且该 Selection 用于选权重。TB2收益小；T4组合失败。独立组、seed及多终点校正不足，当前不能判定损失有效。
5. **噪声条件输入是否有价值？** oracle 条件 N3 相对无条件 N2 在 Screen 有稳定 PSNR差；N4 估计器接入后，已见 L 接近 oracle，且对固定 L4 在部分 L 上提高 PSNR。它在插值 L=3/6、结构护栏及单 seed稳健性方面仍有缺口；只构成筛查价值。
6. **共享网络能否接近各噪声专项模型？** 未证明。N3 在 L1落后 L1专项模型0.345 dB；L4虽PSNR接近专项模型，边缘和亮点误差却更高。N4尚无独立确认。
7. **双分支是否超过等容量普通网络？** 未观察到。C2/C3在 L1/L4均低于C0，差值受单 seed、7k训练和Screen筛选限制，不能推广为机制定论。
8. **是否优于充分训练 EDSR、SwinIR？** 没有足够证据把候选推进独立 Final；正式A/B规则仍未判定。级联低于单seed 40k EDSR，短预算三seed SwinIR也低于D3；由于训练量与成本不匹配，结果不支持最终架构优越性结论。I5 Final 未打开。
9. **是否存在可靠、值得写论文的算法创新？** 尚未。TE1和N4是可证伪的后续候选，不是已确认创新；SSDC双分支和级联不晋级。
10. **是否取得新真实 SAR？** 否。只有产品级元数据候选和无凭证访问探测，没有栅格字节。
11. **是否建立低散斑参考和独立观测？** 否。没有时间序列栅格、配准/稳定性审查、输入与参考独立划分或多时相融合。
12. **合成方法能否迁移到真实 SAR？** 未知。当前表示是合成归一化强度，真实 OPERA/IW/SM 任务尚未取得资格，不作迁移判断。
13. **下一阶段至多两个方向是什么？** （一）认证恢复后，先下载一个冻结 OPERA VV 小堆栈，完成网格、单位、掩膜、来源组及输入/参考独立性资格审查，再决定是否扩展；（二）仅在可冻结全新 cohort、至少三个新 seed 与多重比较规则后，独立复核 TE1 对训练充分 EDSR 的结构/PSNR权衡。当前不扩展 SSDC 或级联。

## 研究决策与交付

### 资源和验证范围

I4 C0–C3 单次 run elapsed 分别为454.5、737.3、872.1、965.9秒，峰值 CUDA 分配约65.7–70.7 MiB；参数量约193–195k。I5 SwinIR 每 seed 509–543秒、峰值约219 MiB、80,556参数；DN→SR 约492–504秒/seed、峰值约103 MiB；SR→DN 约947–1,052秒/seed、峰值约231 MiB，两种级联各352,642参数。以上 `runtime.json.elapsed_s` 是 run 级 elapsed，不等同纯模型推理时延。

Phase I 的46份 `runtime.json` 合计29,390.103秒（8小时9分50秒），比实施计划冻结的28,800秒 GPU run 总量上限多590.103秒（9分50秒）。其中5个预检合计99.538秒，N4盲恢复推理评价520.082秒；扣除这些非训练/诊断前置和推理条目后，其余40个训练/诊断 run elapsed 合计28,770.483秒（7小时59分30秒），低于8小时29.517秒。训练 run elapsed 仍含 Selection/训练期评价、失败的局部诊断等，故不是纯 optimizer kernel time。按已冻结的“总 GPU run elapsed”口径，本阶段存在明确预算超限；这项偏差如实保留，不重新解释成预算内。预算核对完成后没有再启动 GPU 任务。没有可靠 MAC/FLOPs 估计或统一单图推理 latency，本轮不作算力/部署排名；未进行 256×256 尺寸泛化 Screen。

Phase I 专项测试为110 passed、1 skipped。最初沙箱运行中，一个只绑定 `127.0.0.1` 的下载重试 fixture 因网络隔离无法创建 socket；在授权的本地隔离验证中该单项通过。Phase I Python 源文件和测试均 `py_compile` 通过；128 个配置/协议/决策 JSON 可解析。81 个冻结协议的 canonical self-hash 中80个通过；唯一未通过项是未被运行证据引用、已被 v3 替代的 SwinIR rep01 v1；该字节文件保留在本地且不纳入提交。代码/测试与本阶段新增文档链接检查通过；已发现的 legacy README 链接不属于 Phase I 新增入口，本轮不改。

- 保持 M3 H1=`FAIL`、H2/H3=`NOT_ADJUDICATED`、H4=`FAIL`、B1/B1R/B1F=`NOT_PROMOTED`、C2 v2=`UNJUDGED`、C3-B=`CLOSED`；不改变总纲 v1.9。
- Phase I 合成筛查与决策记录完成，但完整研究目标因 I6 外部凭证条件未满足而未完成。任何正式论文结论、真实数据结论和候选晋级继续开放。
- 核心实现、冻结配置、结果与报告索引见[实施与运行记录](PHASE_I_IMPLEMENTATION_PLAN.md)、[实验登记](EXPERIMENT_REGISTRY.md)和[机器决策](../../experiments/phase_i_structure_speckle_20261202_run02/phase_i_decision.json)。权重和完整运行输出保留在隔离 worktree 本地 run 目录，不提交到 Git。
- **协议完整性：** 81 个 `protocols/mmcanet_phase_i/*.json` 中，80 个 canonical self-hash 通过。一个已被 v3 替代的 SwinIR rep01 v1 文件哈希不匹配，且没有运行/分析证据引用该 v1；权威 rep01 评价 manifest 与分析使用的是通过 hash 的 v3。为保留失败记录，v1 留在本地 worktree、不纳入提交。详见[协议完整性审计](../../experiments/phase_i_structure_speckle_20261202_run02/phase_i_protocol_integrity_audit.json)。
- 独立审查、提交和远端核验作为本阶段交付步骤执行；其状态须与仓库提交记录一致，不得由本报告中的研究结论推定。
