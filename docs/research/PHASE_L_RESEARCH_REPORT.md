# Phase L 研究报告（最终结果与完整执行记录）

日期：2026-12-30
分支：`codex/phase-l-robust-noisy-supervision`
基线：`f41ade96b80b12a0a879a99dbd0742e75c399e36`
最终状态：**L0–L6执行与交付证据已完成。L6 21/21训练run和全矩阵独立审计通过；evaluation/stress 42/42 bundle完成。含噪监督非劣门与randomized-M8质量/容量门失败；Phase L裁决为REFINE。项目test未访问，仍封存。**



## 1. 研究问题与证据边界

Phase L 承接 Phase K 的 `CONTINUE_NOISY_SUPERVISION` 决定，研究独立含噪监督能否迁移到更高容量联合恢复网络，以及多参考噪声相关、场景变化和配准误差会怎样改变监督偏差、梯度方差和结构恢复。Phase K 的数值、门槛、冻结协议、结果和最终裁决均未改变。

本报告中的合成数据是程序化生成的 normalized intensity。它不代表经辐射定标的幅度、强度或功率 SAR，也不支持真实散斑或真实地理泛化结论。L1单seed development、L2/L3探索、L4组合screen及L5真实RTC探索screen已完成；L6三配对seed矩阵与唯一evaluation/stress均完成。当前正式门槛不支持含噪M1非劣或randomized-M8晋级，不能报告候选方法优胜。

## 2. L0：Phase K 收尾审计与流水线修复

独立审计器仅读取 Phase K 协议、清单、配置、训练日志归档、summary、源码标记与哈希，不打开 Phase K Screen 预测数组、历史 test/confirmation 载荷或图像。审计得到 228 项检查通过：

- 26 个冻结 checkpoint、82 份归档日志和源清单闭合；39,936 条 canonical 方法-seed-cohort-group 记录与身份覆盖一致。
- 原 writer CSV 有 658,944 行，其中 619,008 行是按全部字段完全相同的重复写入；唯一键数量 39,936，重复 multiplicity 1–32 各 1,248 个。canonical CSV 与原始唯一行逐字段一致。
- 独立复算 Route B：Screen-A `−0.0170852656 dB`，q05 `−0.0465043996`、q95 `+0.0126307373`；Screen-B `+0.0000643784 dB`，q05 `−0.0076979199`、q95 `+0.0075427877`；Screen-C `−0.0604264852 dB`，q05 `−0.1616771959`、q95 `+0.0386439050`。q05–q95 是双侧 90% 百分位区间；q05 也对应单侧 95% 下置信界。Phase K 原门槛和 `CONTINUE_NOISY_SUPERVISION` 结论保持不变。
- Screen writer 已改为每批只写一次，并拒绝冻结集合以外、重复、缺失和非法数值记录。边缘指标适用性只由参考确定；参考无边缘时返回 `NOT_APPLICABLE`，参考存在边缘而预测完全消失时施加预定义惩罚，不删除失败样本。
- 虚拟 CPU 流水线覆盖训练、checkpoint 冻结、strict load、推理、逐组写入、配对统计和绘图；未将该虚拟流程解释成模型实验。

历史术语更正只发生在 Phase L 分支的报告文字中，没有修改 Phase K 的数字、gate、协议或原始运行产物。

## 3. L1：架构迁移训练入口

已实现 `Direct-HR`、`EDSR-Joint` 与两阶段 `DN→SR` 六臂训练编排。Clean 和 noisy 路线共用 group IDs、输入场景、输入噪声和 clean development 选模规则。DN→SR 的 noisy 路线使用独立 noisy LR 参考训练去噪器，再用冻结去噪器产生 SR 输入，并以独立 noisy HR 参考训练 SR；没有 clean 中间标签。

训练器记录 seed、配置、环境、源码指纹、输入数组 SHA256、loss、梯度范数、学习率、Selection 过程、资源、失败状态和 checkpoint SHA256；支持严格恢复、不可覆盖的唯一 run 路径及 checkpoint freeze。Cascade 内部网络预测可含有限负值，已显式作为内部表示处理；原始强度输入与监督目标仍执行各自数值范围契约。

CPU 小样本虚拟训练验证了 L1-A/L1-B 目标分离、L1-F noisy cascade 阶段目标、冻结、恢复与覆盖拒绝。代码审查发现模型在 `train_phase_l_stage` 设置 seed 之前已构造，导致 runner 的初始化未受 run seed 控制；现已在 L1 构建模型前绑定 seed，并用同一 seed 的重复 CPU 训练对 checkpoint 参数逐项验证一致。另增加矩阵级 `--resume`：恢复前比较矩阵配置与完整数据 manifest；完整 arm 只在目标角色、输入指纹、seed、updates、源码/config/checkpoint SHA 和 false test flags 全部匹配时跳过；未完成阶段继续由训练器恢复 optimizer/scheduler/scaler/RNG 状态，resume state 也绑定源码 SHA。恢复时忽略会因输出文件增长而变化的 Git dirty 计数，但仍核对 commit、硬件/软件环境和源码 SHA。CPU 故障注入确认已完成 arm 不会重训，剩余 arm 能续跑。静态审查确认 `--resume` 只适合同预算中断恢复；收敛规则现规定若扩展触发，就用相同 seed/初始化和数据清单，在唯一新目录重跑整组配对矩阵至 25,000、必要时 30,000 updates，保留更短预算产物。以上只验证可复现与恢复软件合同，不代表收敛或恢复质量。2026-12-17在并发负载下完成16项CUDA profile；据此锁定初始development screen为batch64、每臂20,000 updates、seed20261217。profile速度不代表空闲设备性能。

## 4. L2：参考数量、相关性与方差

已实现单参考、固定前 M 个参考均值、每次更新重新采样 M 个参考均值的训练矩阵（M=1/2/4/8）。模型初始化、输入、group IDs、更新数和 clean development Selection 被绑定到同一 run manifest。理论函数实现等方差、等相关条件下 `Var(mean)=σ²(1+(M−1)ρ)/M`；新增独立 CPU Monte Carlo 对 M=1/2/4/8、ρ=0/0.3/0.8 的 12 种条件各抽样 100,000 次，12 项均在预设 5 个 Monte Carlo 标准误内，最大相对误差 1.090%。例如 M=8 时，ρ=0 的理论/实测方差为 0.031250/0.030909，ρ=0.3 为 0.096875/0.096015，ρ=0.8 为 0.206250/0.204941。曲线和逐条件 JSON 见[方差 Monte Carlo 结果](../../experiments/phase_l_robust_noisy_supervision_20261216/l2_reference_variance_mc_20261216_v1/monte_carlo_results.json)与[图件](../../experiments/phase_l_robust_noisy_supervision_20261216/l2_reference_variance_mc_20261216_v1/figures/l2_reference_mean_variance.png)。这组模拟使用加性高斯噪声，只核验公式和代码，不代表 Gamma 强度退化或 SAR 模型性能。另实现固定模型和输入 batch 下重采样参考子集的经验梯度坐标方差与梯度范数统计。

参考噪声相关性不再和输入—参考相关性混在一个量里。潜在高斯协方差受 `rho_reference_reference ≥ rho_input_reference²` 约束并执行验证；Gamma 变换后的经验相关另行记录。输入空间相关噪声也可以单独平滑 latent field 并记录观测 lag-1 相关。本节只有单元与 Monte Carlo 测试证据，尚无 GPU 梯度方差或实际模型学习观察。

## 5. L3：RRNS 候选

已实现六臂编排：单参考、等权均值、像素中位数、跨参考一致性权重、带变化区 loss mask 的一致性权重，以及使用已知 clean reference/noise variance 的 oracle 上限诊断。训练输入始终为单张 noisy LR；多参考只参与训练期目标构造。RRNS 权重和变化区掩码目前是候选定义，可能有偏；oracle 只用于机制诊断。

新增 9 条件 CPU 机制模拟：对 100,000 个场景组、M=8、L=4 的独立 Gamma 乘性强度参考，构造精确边缘 `Gamma(L, rate=L)` 且 pairwise 相关 ρ=0/0.3/0.8 的参考。clean intensity x=0.05/0.5/0.9。等权均值符合无偏预期；但当前 MAD 距离可靠性权重和偶数样本下中位数都出现随 x 放大的负偏差。在 x=0.5 时，RRNS 偏差为 −0.06583/−0.05952/−0.04477（ρ=0/0.3/0.8），等权均值偏差为 +0.00005/+0.00103/−0.00044；RRNS 的目标 MSE 分别为等权均值的 1.91/1.21/1.03 倍。经验参考相关系数为 0.0006/0.3042/0.7992。逐条件结果见 [L3 Gamma 目标偏差 JSON](../../experiments/phase_l_robust_noisy_supervision_20261216/l3_rrns_gamma_bias_mc_20261216_v2/monte_carlo_results.json)；[白底图](../../experiments/phase_l_robust_noisy_supervision_20261216/l3_rrns_gamma_bias_mc_20261216_v2/figures/l3_rrns_gamma_target_bias.png)。原始 v1 图件图例与总标题重叠，保留作图记录；v2 以相同固定 seed 重跑后修正布局，逐条件统计相同。

该结果暴露当前可靠性权重的机制风险：其依赖本批参考偏离中位数来降权，可能把偏高的无噪声参考拉向 Gamma 样本中位数，不能称为无偏估计或偏差校正。该试验只有单像素固定强度，没有空间结构、场景变化、错位、网络拟合或真实 SAR；它足以阻止将当前 RRNS 权重写成已解决参考偏差的方案，但不能替代后续模型级配对诊断。CPU 单步小样本仍覆盖目标来源、掩码摘要和 oracle 标记，未评价恢复性能。L1 选定骨干后开展 L3 配对训练，须把加权臂作为候选机制对照，与等权/稳健基线共同评估，并保留亮点、边缘、辐射偏差护栏；还需检查变化检测误报/漏报，再决定是否保留候选。

**替代方向的解析界限：** 在本节等方差、等 pairwise covariance 的 M 个参考下，协方差矩阵满足 Σ1 = λ1，因此线性无偏估计的广义最小二乘权重为 wᵢ=1/M；仅知道共同相关系数不会产生优于等权均值的非均匀权重。其方差仍为 σ²(1+(M−1)ρ)/M，当 ρ 增大时包含共同噪声底限；M=8、ρ=0.8、σ²=0.25 时为 0.20625，仅比单参考方差低 17.5%。这是由当前协方差假设得到的解析结论，不是新增恢复实验，也不证明实际 SAR 的协方差满足该模型。若要让参考权重有增益，下一项方法必须引入从独立校准估计的异方差，或用可核验采集元数据选择相关性较低的参考；不能仅凭同一 noisy reference batch 的离散程度调权。

**独立 looks 噪声统计机制筛查：** 新冻结协议构造 M=8、有效 looks 为 [1,1,2,2,4,4,8,8] 的独立 Gamma 参考，并在 x=0.05/0.5/0.9、每条件 100,000 次模拟中比较等权均值、中位数、当前 MAD 离差权重和按已知 looks 的精度权重。等权与 looks 权重在全部 6 个预登记 5-SE 无偏性检查中通过；looks 权重的实测目标 MSE 为等权均值的 0.56837，解析方差比例为 0.56889。当前 MAD 权重在三个强度下均约 −17.14% 相对偏差，目标 MSE 为等权的 1.36823 倍。该精度权重使用生成器给出的 looks，属于噪声统计已知的 oracle 机制诊断；没有验证从 SAR 影像估计 looks 的准确度、参考间相关/场景变化/错位或网络训练收益。v1 图的数学负号有缺字警告并保留诊断记录；当前使用中文轴标签的 v3 图。详见[冻结协议](../../protocols/phase_l/phase_l_l3_heteroskedastic_look_weights_mc_v1.json)、[逐条件结果](../../experiments/phase_l_robust_noisy_supervision_20261216/l3_heteroskedastic_look_weights_mc_20261216_v3/monte_carlo_results.json)和[偏差/MSE 图](../../experiments/phase_l_robust_noisy_supervision_20261216/l3_heteroskedastic_look_weights_mc_20261216_v3/look_weight_bias_mse.png)。

固定变化掩码的另一项单因素筛查使用 256 个 64×64 场景复制、M=8、L=4、独立逐像素 Gamma 噪声和固定 `robust_z=4`/3×3 dilation/epsilon=0.02；在一个参考的中心 16×16 区域施加 0%、5%、10%、20% 强度变化，未调阈值。无变化误报率为 13.26%；5%/10%/20% 变化下检出率仅 13.58%/13.85%/15.34%，漏报率为 86.42%/86.15%/84.66%，pooled precision 仅 6.41%/6.54%/7.23%。这表明当前 mask 同时有高误报、低检出，不能用来支撑“变化区可靠拒绝”或“可靠性回退”。结果见[变化掩码逐条件 JSON](../../experiments/phase_l_robust_noisy_supervision_20261216/l3_change_mask_mc_20261216_v1/change_mask_results.json)和[检测曲线](../../experiments/phase_l_robust_noisy_supervision_20261216/l3_change_mask_mc_20261216_v1/figures/l3_change_mask_detection.png)。试验未包含空间相关噪声、地理独立场景、配准误差、网络训练或真实 SAR；256 个复制不是 256 个独立来源组，指标只用于机制筛查。

**校准异质/空间相关敏感性：** 为检查独立校准假设的脆弱点，冻结 Ncal=1024、x=0.5、M=8、每条件 2,000 次的六条件 screen：共享校准场景在 lognormal 像元场 CV=0/0.3/0.6 间变化，逐参考 Gamma multiplier 使用 block size=1 或 16 形成受控像元内相关；待融合目标噪声与校准块独立。18/18 方法偏差检查通过，6/6 条件在预登记规则下仍优于等权。估计权重 MSE/等权在 CV=0、block 1/16 时为 0.57078/0.60447；CV=0.3 时为 0.59233/0.57939；CV=0.6 时为 0.65228/0.65792。CV=0.6、block=16 时 MSE/oracle=1.15781；平均权重向等权收缩。说明该简化纹理/块相关设定中仍有收益，但随强度异质增加而减弱且离 oracle 更远。块复制噪声是极端控制压力，不是 SAR speckle 空间协方差模型；lognormal 场也没有真实散射几何、时序变化、配准误差、参考间噪声相关或网络训练。结果仅定义后续真实 SAR/模型验证问题。详见[冻结协议](../../protocols/phase_l/phase_l_l3_calibration_sensitivity_mc_v1.json)、[逐条件结果](../../experiments/phase_l_robust_noisy_supervision_20261216/l3_calibration_sensitivity_mc_20261216_v1/results.json)与[敏感性图](../../experiments/phase_l_robust_noisy_supervision_20261216/l3_calibration_sensitivity_mc_20261216_v1/figures/l3_calibration_sensitivity.png)。

**参考间相关噪声敏感性：** 冻结的共同 Gamma 分量模型用 `k=0/0.3/0.8` 构造边际严格为 `Gamma(L_i, rate=L_i)` 的 M=8 参考，Ncal=1,024、x=0.5、每条件 3,000 次；校准块和目标像元独立。独立估计 looks 的 MSE/等权为 0.5762/0.4663/0.4064，三种 k 均通过偏差检查且低于等权 MSE。与已知协方差 GLS 相比，估计权重的 MSE 比为 1.0002/1.1433/1.7345；在 k=0.8 时分别为 0.02049 与 0.01181。此处 `k` 是共享 Gamma 分量 shape，对应 `L=1` 参考对的相关系数；不同 looks 的相关系数为 `k/√(L_iL_j)`。结果说明边际噪声方差加权仍能在该模型中获益，却没有利用参考间协方差；GLS 又依赖完全已知协方差，不能作为现实部署方法。共享 Gamma 是一种便于保持精确边缘的合成相关模型，不代表真实多时相 SAR。

**局部变化与亚像素错位：** 新冻结 screen 在四类解析场景表面（均匀区、斜坡、边缘、亮散射点）上比较无扰动基线、两个参考分别出现 5%/10%/20% 正向局部强度变化，以及独立方向 0.25/0.5/1 px 错位；每条件 M=8、3,000 次，噪声仍为独立 Gamma，looks 校准块独立。21 项方法偏差检查中仅 4 项通过，且只有基线满足三种方法的全部偏差条件。尽管独立 looks 权重在六个扰动条件的目标 MSE 均低于等权（相对值：局部变化 0.581/0.562/0.603；错位 0.625/0.720/0.874），目标偏差未被消除；估计加权结果在 20% 局部变化下偏高 `+0.0259`，1 px 错位下偏低 `−0.0737`。所以噪声方差加权的随机误差下降不足以证明目标可靠，且单看 MSE 会掩盖结构偏差。该 screen 不是空间变化检测器、配准器或真实 SAR 数据，也没有检验 mask 和网络是否能修复偏差。结果见[冻结协议](../../protocols/phase_l/phase_l_l3_change_shift_mc_v1.json)、[逐条件结果](../../experiments/phase_l_robust_noisy_supervision_20261216/l3_change_shift_mc_20261216_v1/results.json)与[图件](../../experiments/phase_l_robust_noisy_supervision_20261216/l3_change_shift_mc_20261216_v1/figures/l3_change_shift_mse.png)。

## 6. L4：退化泛化协议草案

数据生成器支持 Gamma looks、PSF、强度缩放、输入空间噪声相关、输入—参考相关、参考—参考相关、参考独立位移和参考特定局部强度变化。探索按单因素，不运行全因子。已有 train/development/evaluation/stress 程序化命名空间为 1,024/256/512/4,096 组，含 8 种 scene types。协议草案另预留不重叠的 L4 development 256 组（ID `[1015000000,1015000256)`）和 L4 evaluation 512 组（`[1025000000,1025000512)`），与 L1 development、L6 evaluation/stress 分开；代码角色表尚未实现这些新角色。压力队列只按预先确定的小子集实例化，避免一次物化全部数据。

`scripts/phase_l_robustness_runner.py` 已实现 fixed、random、退化条件输出仿射候选和 RRNS 四模式的微型编排。条件候选只用 8 维退化向量调节 backbone 输出的全局增益/偏置，不能泛称为已验证的“参数条件模型”。旧 `looks` CPU 微型 screen 使用 2 个 train groups、与 L1 共用的 2 个 development groups、每臂 1 update；它只验证软件链，不提供独立评价或泛化结论。L4 因子选择与新角色实现尚未冻结，GPU 筛选未启动。

**独立队列核验发现的缺口：** 当前 L4 runner 使用 `development` role 中与 L1 相同的 256 个组，逐模式在该队列上做 development 评价；尚未定义新的 L4 development/evaluation group namespace，也没有单独的 L4 independent evaluation。当前 `looks` 因素同时改变输入和参考噪声等级，不能把差异归因于输入退化或监督污染中的任一项。条件模型收到的 8 维向量还包括输入—参考相关、参考间相关、参考错位和局部参考变化；这些目标专属量在推理时不可得，不能作为 inference-available 条件。L4 因而仍是未冻结的 CPU 软件微型 screen，不可作为独立鲁棒性或可部署条件建模证据。当前 L1 runner 的源码闭包包含 `phase_l_data.py` 与 `phase_l_robustness_runner.py`；须等本轮六臂完成并锁定其源码指纹后，再拆分 L4 专用 development/evaluation 队列、将输入与参考 looks 作为分开的单因素、从条件向量移除目标专属字段，并在全部候选 checkpoint 冻结后一次性评价预登记的四种模式。L4 evaluation 与 Phase L 后续 formal evaluation/stress 使用不同组命名空间。

新增 `scripts/phase_l_cuda_profile.py`，按 8/16/32/64 顺序 profile Direct-HR、EDSR-Joint 和 DN→SR 两阶段，使用 Adam 与 FP16 autocast/GradScaler；计时包含 CPU batch selection 与 H2D copy，排除退化生成和 Selection。默认入口对外部CUDA进程fail-closed；本次仅通过显式`--allow-foreign-pid 26469`放行命令行已核验的`score_d2a_r10.py`，其他进程仍阻止，且记录竞争PID/命令和GPU行。真实profile已在该并发条件下完成16/16项，batch8/16/32/64均通过；batch64各模型测得吞吐最高，峰值reserved 578 MiB。测时受外部任务影响，不能当作空闲设备性能。

最近的 Phase L 定向套件为 **91 passed**；收敛审查器测试核验 OLS slope、20k→25k 延长决策、单阶段和 DN→SR 两阶段曲线、输入组 SHA 与 evaluation 角色拒绝。其余覆盖训练合同、同 seed 初始化、L1 矩阵恢复、恢复环境比较、L3 机制 screens、profile CLI、CUDA 并发分类，以及 L6 数据角色/组 ID/输入内容哈希/条件哈希和评价 manifest。Phase L Python 入口和相关 tests 的 `py_compile` 通过（编译缓存写入 `/tmp`）；`git diff --check` 和 Phase L 协议 JSON 解析通过。CPU 测试只验证实现合同，不替代 CUDA 运行或模型证据。

`protocols/phase_l/phase_l_protocol_v1_draft.json` 整体仍是草案；L1 初始六臂 screen 已单独冻结为 20,000 updates/arm、batch64、seed20261217。其余 L2/L3/L4 条件待 L1 骨干选择和后续预登记后确定。

## 7. L5：Copernicus Sentinel-1 实际访问

2026-12-16 无凭据访问官方 Copernicus Data Space API 成功检索到一个 `IW_SLC__1S` 元数据产品，并列出产品顶层 SAFE 节点：

- 产品：`S1C_IW_SLC__1SDV_20261216T015216_20261216T015249_010793_0159AB_1E5C.SAFE`
- ID：`caf95e79-4461-4586-9e76-219d7af774a5`
- 获取时间：`2026-12-16T01:52:16Z` 至 `2026-12-16T01:52:49Z`
- Catalogue API HTTP 200；Nodes API HTTP 200；匿名产品内容端点的 `Range: bytes=0-0` 请求 HTTP 401。

请求没有 Authorization 头；未跟随重定向、未读取 response body、未保存产品字节。该试点证明目录和节点元数据可达，且产品内容匿名下载被认证边界阻止；一个产品的元数据不满足 12–24 地理组、每组至少 4 个时相的资格，也不能核验产品像元、轨道、辐射域或配准。详细响应保存在 `experiments/phase_l_robust_noisy_supervision_20261216/l5_cdse_anonymous_probe.json`。Copernicus 官方 [OData 文档](https://documentation.dataspace.copernicus.eu/APIs/OData.html)说明节点清单可匿名列出，而数据产品下载使用访问 token；Sentinel-1 官方[产品页面](https://dataspace.copernicus.eu/data-collections/copernicus-sentinel-missions/sentinel-1)说明 RAW/GRD/SLC 产品形态与访问方式。

### 7.1 Planetary Computer RTC 四时相双极化窗口试点（2026-12-18）

根据已冻结的柏林v1p协议，通过官方Planetary Computer STAC元数据与匿名SAS临时授权，逐项读取四个sentinel-1-rtc产品的VV/VH 256×256窗口；未保存访问令牌或签名URL，未下载完整COG。产品目录将RTC描述为从Sentinel-1 Level-1 GRD派生的radiometrically terrain-corrected SAR；目录文档列明开放许可CC-BY-4.0。[Planetary Computer Sentinel-1目录](https://planetarycomputer.microsoft.com/dataset/group/sentinel-1)、[官方产品说明](https://planetarycomputer.microsoft.com/docs/changelogs/history)。

| 采集日期（UTC） | 相对轨道/方向/模式 | VV/VH有效像元比例 | VV中位数 | VH中位数 |
|---|---|---:|---:|---:|
| 2026-11-11 | 44 / ascending / IW | 95.125% | 0.4491 | 0.1085 |
| 2026-11-23 | 44 / ascending / IW | 95.520% | 0.4957 | 0.1139 |
| 2026-12-05 | 44 / ascending / IW | 95.767% | 0.4555 | 0.1099 |
| 2026-12-17 | 44 / ascending / IW | 95.631% | 0.4972 | 0.1178 |

全部窗口为float32、10m像元、EPSG:32632、NoData −32768；有效值有限且非负。基于每个窗口的pixel_window_xy和源仿射变换重建窗口网格后，四时相及每景VV/VH的六参数仿射变换完全相同（最大绝对差0）。值域、hash、有效比例和网格证据见v2窗口审计及资产索引。

7个新增资产的受监控TCP接收量合计13,204,116 bytes，连同先前v1o首个VV样本总计15,090,785 bytes；单资产均低于12 MiB上限。每项Range预检均为精确64 KiB、HTTP 206。

保留的早期grid_value_audit.json比较整幅COG左上角，报告170m差异；这不是所读窗口的对齐误差。后续v2审计把窗口像素偏移加入仿射变换，纠正了比较对象，没有重读像元。首个v1p窗口成功后，父索引器因相对路径计算异常退出；其已完成的manifest、样本hash与TCP计数保留，索引修复后以这些证据恢复索引，没有重复访问。

这只是**一个柏林候选地理组**。地表类型未用独立土地覆盖图层核验；四个时相的真实散斑相关性、场景变化、绝对配准精度及参考独立性均未测。RTC目录中的gamma-naught产品标签不等于本项目已验证的定标/校准，四时相均值不能称为clean ground truth。当前结果只证明此坐标处可按边界读取像元并核验其网格/值域，不支持真实SAR恢复性能结论；训练、test、evaluation与stress均未访问。

## 8. L6：正式评价、结构/辐射护栏与最终门槛

冻结协议`phase_l_l6_formal_v1a.json`的SHA256为`fe4d31475d7bdaf5da0d17b24f5856f5a7cf3e66f19020eb31f3eea9583f6f18`。7方法×3配对seed的21/21 run均完成20,000 updates；DN→SR两阶段计入后共27个checkpoint stage。训练退出后，独立闭合审计通过日志步序及有限值、冻结配置、12项源码指纹、config/manifest/checkpoint SHA和完整stage覆盖；审计SHA256为`e69150f16b8ef6af625f83eccbfd012f24679cbe28ecfdf9644e0bfa75cc5033`。checkpoint冻结manifest的freeze时SHA256为`646dd55306c7ce154b459631b0309800666179fbf05e97d49733ae53764b7d07`。

唯一evaluation/stress watcher在冻结后启动并完成42/42 bundle。evaluation覆盖512固定组，stress覆盖4,096固定组；formal方法逐组记录96,768行，baseline逐组记录9,216行，runtime/cost表46行。主summary SHA256 `171c328fbaaafd13581c69e15b7c02adfe64c5d73cb425be6f105b1b78c2fa56`；独立统计analysis SHA256 `27743bf0f4b7acb38b0752606a6193eee3a4855efcbbcdf132daa2e650f75225`。development阶段选择的压力参考为`edsr_noisy_m8_fixed`。

| 冻结比较 | 点差 | bootstrap第5/95百分位 | 预登记门槛 | 结果 |
|---|---:|---:|---|---|
| EDSR noisy-M1−clean-M1 nominal PSNR | −1.0930 dB | −1.8848 / −0.3535 dB | 下界须高于−0.15 dB | 失败 |
| DN→SR noisy-M1−clean-M1 nominal PSNR（次要） | −0.9112 dB | −1.7257 / −0.1853 dB | 仅次要描述 | 不晋级 |
| Randomized M8−selected fixed-M8 stress PSNR | −0.3743 dB | −0.5269 / −0.2211 dB | 点估计≥+0.05 dB且下界>0 | 失败 |
| Randomized M8−capacity-matched fixed-M8 stress PSNR | −0.3743 dB | −0.5280 / −0.2214 dB | 点估计≥0且下界>−0.05 dB | 失败 |

按冻结10,000次层级bootstrap，随机M8相对所选压力基线的SSIM差为+0.04660（p05 +0.04032）；绝对辐射偏差增量为+0.00722（p95 +0.00896，对照上限0.02）；亮区积分相对误差增量为+0.01833（p95 +0.03406，上限0.10）；边缘幅值MAE增量为+0.00939（p95 +0.01027，适用配对3,490组，上限0.02）。这四项护栏通过，但不能抵消PSNR和容量匹配主门失败；analysis中的所有晋级gate为false。

正式矩阵描述性均值（evaluation/stress PSNR，dB）为：Bicubic 19.238/17.382；Lee+Bicubic 25.145/21.909；EDSR clean-M1 30.412/23.367；EDSR noisy-M1 29.319/23.108；DN→SR clean-M1 30.599/23.380；DN→SR noisy-M1 29.688/23.180；EDSR noisy-M8 fixed 30.638/23.364；randomized 25.965/22.990；conditioned 29.742/26.152。该汇总用于描述，不增加或替代预登记门。Conditioned-M8在压力分布上的表现与名义质量存在权衡，不能事后代替randomized-M8通过原gate。

这些结论限于程序化normalized intensity、固定合成scene groups及冻结退化分布，不能解释为真实定标SAR质量或跨地理泛化。冻结training manifest后来登记evaluation/stress访问；其最终SHA256为`fdc82b118d2592c820bea07d31dbaab2ac77b5dcefffc6f927a28c64d1452c01`。`test_set_accessed=false`、`test_set_used=false`，project test继续封存。

## 9. 资源、复现与交付状态

L6训练run记录环境为Python 3.13.7、PyTorch 2.8.0+cu128、RTX 3050 Laptop 4 GiB。训练当前已退出；此时sandbox的`nvidia-smi`查询无法连接NVIDIA driver，故不据该查询否定已归档的训练设备记录，也没有重启训练的需要。系统分区当前约4.4 GiB可用、使用率约100%；未确认任何可安全删除的历史或当前实验文件。后续长训练启动前需先解决磁盘余量。

源码、协议、测试和研究记录已在Phase L隔离分支中整理。正式结果逐组CSV 115,609,642 bytes另生成46,922,900 bytes gzip副本，manifest确认解压回环SHA与原始CSV一致。图件脚本`py_compile`通过，`tests/test_phase_l_l6_figures_v1.py`两项通过；PNG/PDF检查未发现图例/脚注重叠，PDF共14页（一图一页）并已实际渲染检查。完整来源、命令和哈希在run artifacts及第323节索引中。

## 10. 可视化图件、机制证据与结果入口

Phase L已有白底网络结构图、多参考监督原理图和训练/评价流程图；L2多参考方差与L3 RRNS偏差/掩码/异质性/错位机制图继续明确标为机制模拟，不当作模型效果。L4组合分析与L5真实RTC探索图分别按其单seed/已访问组边界解释。

L6 v2正式图件从冻结summary、per-group CSV、baseline CSV、runtime/cost和预登记定性manifest生成，包含训练收敛曲线、指标比较、压力分层PSNR、质量—成本、定性恢复、误差图及边缘/亮峰剖面。PNG/PDF和hash见[figure_manifest.json](../../experiments/phase_l_robust_noisy_supervision_20261216/l6_formal_20261221_v1a/evaluation_l6_once/figures_l6_v2/figure_manifest.json)；全部图件见[figures_l6_v2](../../experiments/phase_l_robust_noisy_supervision_20261216/l6_formal_20261221_v1a/evaluation_l6_once/figures_l6_v2/)。逐组大CSV与便携gzip副本见该目录下`per_group_metrics.csv`、`per_group_metrics.csv.gz`和`portable_results_manifest.json`。报告第323节提供最终结果、裁决及完整证据索引。

## 11. L1 当前训练进度（2026-12-17 05:18:08 CST）

L1唯一矩阵run `l1_dev_seed20261217_u20000_b64_v1` 仍在运行。L1-A（Direct-HR，clean）已完成20,000/20,000 updates；clean-development Selection PSNR最佳30.4336 dB（step16,000），终点step20,000为30.4226 dB。该run elapsed 13,413.7秒，峰值allocated/reserved显存分别约369.6/426.0 MiB，实际吞吐约1.491 updates/s。checkpoint freeze记录SHA256 `622c37b27b96ce6ce183cf0b709a313530a83e7a623b91395ffe7457423d0872`，config SHA256 `cd2ddda780d51d35f7c1d49fdb0d9e4dcf4320ba6110fc3b67dafc24d8431319`，manifest SHA256 `fb05a097f7079b1fd107c20b1b343a09b6b56a7f1ad6d9743e534a95668c8c0d`。

L1-B（Direct-HR，noisy target）已自动启动并到500/20,000 updates；训练日志step500 loss为0.017423、grad_norm为0.006377。其余四臂尚未开始。当前矩阵仍是开发训练观察，未作方法优胜或阶段晋级判断；`test_set_accessed=false`、`test_set_used=false`。05:18:08 CST RTX 3050利用率100%、59°C、显存1,328/4,096 MiB；Phase L PID125148占518 MiB，外部PID26469占232 MiB。NVMe余量24 GiB。完整进程、GPU、磁盘、内存及日志快照见[r24](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r24.txt)。

## 12. L1-B 训练进度（2026-12-17 06:12:13 CST）

L1-A（Direct-HR，clean）已完成20,000 updates；best/终点 clean-development Selection PSNR为30.4336/30.4226 dB，best step16,000。L1-B（Direct-HR，noisy target）正在同一冻结矩阵中训练，已到5,300/20,000 updates；step5,000 Selection PSNR为29.5831 dB，step5,300训练loss为0.026046、grad_norm为0.006339。这个单臂中途数字不构成方法排序或晋级依据；L1-C至L1-F尚未完成。当前矩阵 `test_set_accessed=false`、`test_set_used=false`。

06:12:13 CST资源快照显示RTX 3050利用率100%、57°C、显存1,324/4,096 MiB，Phase L PID125148占518 MiB，外部PID26469占232 MiB；NVMe可用24 GiB、系统内存available约10 GiB。矩阵目录约8 MB。外部GPU任务保持运行，未被干预。训练日志、Selection曲线、矩阵状态和环境快照见[r25](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r25.txt)。

## 13. L1-B 训练中点（2026-12-17 07:05:13 CST）

L1-B（Direct-HR，noisy target）到10,000/20,000 updates；step10,000 clean-development Selection PSNR为30.0095 dB，训练loss为0.020947、grad_norm为0.003624。L1-A继续保持完成状态，best/终点 Selection PSNR为30.4336/30.4226 dB。剩余L1-C至L1-F尚未完成，因此不能进行完整矩阵比较或阶段晋级。`test_set_accessed=false`、`test_set_used=false`。

07:05:13 CST RTX 3050利用率100%、58°C、显存1,324/4,096 MiB；Phase L PID125148占518 MiB，外部PID26469占232 MiB。NVMe余量24 GiB、系统内存available约10 GiB。完整资源与中点训练/Selection日志见[r26](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r26.txt)。

## 14. L1-B 15,000 步进度（2026-12-17 08:01:17 CST）

L1-B（Direct-HR，noisy target）到15,000/20,000 updates；step15,000 clean-development Selection PSNR为30.1053 dB，训练loss为0.022459、grad_norm为0.003790。L1-A已完成20,000 updates，best/终点 Selection PSNR为30.4336/30.4226 dB。L1-C至L1-F还未完成，故不形成完整矩阵比较、收敛判断或阶段晋级结论；`test_set_accessed=false`、`test_set_used=false`。

08:01:17 CST RTX 3050利用率100%、温度58°C、显存1,324/4,096 MiB；Phase L PID125148占518 MiB，外部PID26469占232 MiB，未干预外部任务。NVMe余量23 GiB、系统内存available约9.9 GiB。进程、资源和训练/选择日志证据见[r27](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r27.txt)。

## 15. L1-B 完成并启动 L1-C（2026-12-17 08:47:36 CST）

L1-B（Direct-HR，noisy target）完成20,000/20,000 updates。其 clean-development Selection PSNR 最佳30.1254 dB（step16,000），终点30.1054 dB；elapsed12,768.5秒，peak allocated/reserved约370.9/428.0 MiB，实测吞吐1.566 updates/s。冻结记录SHA256：checkpoint `ffe12089d100b8cf766cb29a3e9ff7d2c3f94fab98719f922f59333e9e900ce7`，config `9326ac702e871ab7531b613dc1058117018b709b13b9dba54e0f82440510ac84`，manifest `eae3c11e2b9154a825054fefee85df4ac4c4842fe707e76f5f962028e7a45d87`。`test_set_accessed=false`、`test_set_used=false`。

矩阵runner已自动启动L1-C（EDSR-Joint，clean target），08:47:36 CST日志到400/20,000 updates；L1-A与L1-B均完成，L1-D至L1-F仍未完成。A/B数字仅用于development screen及后续预登记收敛审查，尚不能作完整方法结论。该时刻 RTX 3050利用率100%、58°C、显存1,315/4,096 MiB，Phase L PID125148占746 MiB；NVMe余量23 GiB，RAM available约11 GiB。资源、矩阵状态、B冻结记录与C训练日志见[r28](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r28.txt)。

**臂标签更正：** 本报告第11–15节早期稿和决策记录D-2026-12-17-008至-012曾将L1-B误标为EDSR-Joint/clean，并将L1-C误标为noisy。复核L1-B/L1-C各自的run manifest、`matrix_status.json`与冻结协议后确认：L1-B为Direct-HR/noisy target；L1-C为EDSR-Joint/clean target。训练步数、日志指标、checkpoint哈希与test flags没有变化；以上各节标签已更正。更正原因和核验证据见D-2026-12-17-013。

## 16. L1-C 5,000 步检查点（2026-12-17 09:14:01 CST）

L1-C（EDSR-Joint，clean target）到5,200/20,000 updates；step5,000 clean-development Selection PSNR为30.4114 dB，step5,200训练loss为0.001530、grad_norm为0.003751。L1-A与L1-B保持完成状态；B对应Direct-HR/noisy target，best/终点Selection PSNR为30.1254/30.1054 dB。D–F仍未完成，故不作完整方法排序、收敛裁决或阶段晋级；`test_set_accessed=false`、`test_set_used=false`。

09:14:01 CST RTX 3050利用率100%、温度60°C、显存1,571/4,096 MiB；Phase L PID125148占1,002 MiB。NVMe余量23 GiB，RAM available约11 GiB。r29快照包含 C 的 manifest、5k selection curve、训练日志及系统资源；未访问 evaluation/stress。见[r29](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r29.txt)。

## 17. L1-C 12,000 步检查点（2026-12-17 09:52:26 CST）

L1-C（EDSR-Joint，clean target）训练日志到12,200/20,000 updates；step12,000 clean-development Selection PSNR为30.7119 dB，当前已记录的最高值为step11,000的30.7539 dB。step12,200训练loss为0.0012077、grad_norm为0.016414。L1-A/B维持完成；L1-D至F未开始，矩阵仍无完整比较，不能作胜负、收敛或晋级判断。`test_set_accessed=false`、`test_set_used=false`。

09:52:26 CST资源快照：RTX 3050利用率100%、59°C、显存1,579/4,096 MiB；Phase L PID125148占1,002 MiB；NVMe余量23 GiB、RAM available约11 GiB。r31保存GPU、进程、文件系统、内存与L1日志状态；未访问evaluation/stress，见[r31](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r31.txt)。

## 18. L1-C 15,000 步中段快照（2026-12-17 10:09:29 CST）

L1-C（EDSR-Joint，clean target）日志到15,300/20,000 updates；step15,000 clean-development Selection PSNR为30.7026 dB，已记录最高仍为step11,000的30.7539 dB。step15,300训练loss为0.0010647、grad_norm为0.003946。L1-A/B完成，L1-D–F未完成；本矩阵不作最终方法比较或晋级。`test_set_accessed=false`、`test_set_used=false`。

10:09:29 CST资源快照：RTX 3050利用率97%、60°C、显存1,579/4,096 MiB；Phase L PID125148占1,002 MiB；NVMe余量23 GiB、RAM available约11 GiB。r32记录训练进程、GPU、磁盘、内存及矩阵日志；evaluation/stress保持未访问，见[r32](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r32.txt)。

## 19. L1-C 完成并启动 L1-D（2026-12-17 10:36:38 CST）

L1-C（EDSR-Joint，clean target）完成20,000/20,000 updates；clean-development Selection PSNR best/final为30.7539409/30.7109032 dB，最佳step11,000。elapsed6,596.456秒、peak allocated/reserved 488,270,336/956,301,312 bytes（约466/912 MiB）、吞吐3.032 updates/s。checkpoint/config/manifest SHA分别为`a02572eedbf5d2c79441df2b8cce639181c5cdb99a6c09b67ac813a65d97dded`、`8d304dcce752b881bea1a58a2d78a4dff6a8d4e779a14b0332ea6a6ba16464cc`、`dc1c9ecb2cffaff20dadb8089798042e8187cf03da2fd9cc3ec3330814a04eb8`；freeze与manifest均将test flags记为false。L1-D（EDSR-Joint，noisy target）由runner自动启动，快照时到200步；E/F尚未开始。C的单臂曲线不构成矩阵比较或晋级结果。

10:36:38 CST RTX 3050利用率100%、62°C、显存2,108/4,096 MiB；Phase L PID125148占1,004 MiB；NVMe余量23 GiB、RAM available约9.7 GiB。r33保存完整资源与训练状态，evaluation/stress仍未访问，见[r33](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r33.txt)。


## 20. L1-D 并发训练快照（2026-12-17 11:06:28 CST）

L1-D（EDSR-Joint，noisy target）仍由原矩阵进程训练。该时刻 durable `resume_state.pt` / checkpoint 到1,500 updates，最近训练日志记录到1,800 updates；step1,500 clean-development Selection PSNR为29.2178895 dB。该值是中途选择记录，不作臂间排序。L1-A/B/C保持20,000/20,000 updates完成；L1-E/F尚未开始。六臂预算、seed20261217、batch64、学习率3e-4、features32、blocks8均未变。

r35显示RTX 3050利用率100%、58°C、总显存2,790/4,096 MiB；L1 PID125148占1,004 MiB。另有两个外部SAR训练进程PID335003/335005各占416/442 MiB；只读记录命令行，未发送信号或改变其任务。NVMe可用23 GiB，RAM available约9.3 GiB。`test_set_accessed=false`、`test_set_used=false`，evaluation/stress仍未访问。完整资源和进程快照见[r35](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r35.txt)。

## 21. L1-D 2,500 步进度与并发快照（2026-12-17 11:28:08 CST）

L1-D（EDSR-Joint，noisy target）仍在原冻结矩阵进程内训练；耐久 checkpoint 到2,500 updates，train log 到2,900 updates。step2,500 clean-development Selection PSNR为29.8164743 dB；它是中途选择值，不作最终方法比较。A/B/C已完成20,000 updates，E/F尚未开始。seed、共同预算、batch64、学习率及模型规模保持不变。

r36显示RTX 3050利用率100%、56°C、总显存3,084/4,096 MiB；Phase L PID125148占1,004 MiB。另有外部CUDA训练 PID335003/335005，分别占418/442 MiB，未干预。NVMe可用23 GiB，RAM available约8.8 GiB。`test_set_accessed=false`、`test_set_used=false`，evaluation/stress未访问。详见[r36](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r36.txt)。

## 22. L1 训练曲线生成器成功路径验证（2026-12-17）

新增临时六臂矩阵夹具验证：六种预期架构/监督配对均可生成白底 PNG/PDF、六行 summary CSV 与包含输入/字体/脚本 SHA256 的 manifest；test flags 保持 false；DN→SR 第2阶段曲线按第1阶段1,000步正确偏移，累计末步为2,000。配套错误架构映射拒绝测试也通过。定向测试共2项通过，`py_compile` 与 `git diff --check` 通过。此次只使用 pytest 临时目录中的合成日志/manifest，没有访问项目训练图像、checkpoint、evaluation/stress或运行GPU。

测试开发过程保留两次夹具失败原因：首轮缺少模拟 DN→SR stage1 runtime 文件，后续补全两阶段目录；第二轮在断言代码中遗漏 `csv` 导入，随后补齐。两项都是测试夹具问题；修复后的两项测试全部通过，不涉及L1实验结果或训练源码闭包。

## 23. L1-D 4,000 步与并发资源快照（2026-12-17 11:52:42 CST）

L1-D（EDSR-Joint，noisy target）checkpoint、训练日志和clean-development Selection均到4,000 updates；Selection PSNR为29.9700583 dB。A/B/C已完成20,000 updates，E/F仍待执行。该值仍是中途选择结果；六臂共同矩阵未完成，不作方法优胜或晋级结论。

r37显示RTX 3050利用率100%、57°C、总显存2,622/4,096 MiB；L1 PID125148占1,004 MiB。两个外部CUDA训练PID335003/335005各占418/442 MiB，均未干预。NVMe余量23 GiB、RAM available约9.4 GiB、swap已用约6.7 GiB。`test_set_accessed=false`、`test_set_used=false`，evaluation/stress未访问。资源和进程快照见[r37](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r37.txt)。


## 24. L1-D 4,700 步与 GPU r38 并发快照（2026-12-17 12:08:18 CST）

L1-D（EDSR-Joint，noisy target）train log推进到4,700 updates；clean-development Selection最新为step4,500的29.8531810 dB，耐久checkpoint仍为step4,000。此处的Selection是中途状态，不用于方法比较。L1-A/B/C已完成共同20,000 updates，L1-E/F尚未开始。矩阵状态仍为running，`test_set_accessed=false`、`test_set_used=false`。

r38确认RTX 3050利用率100%、60°C、总显存3,287/4,096 MiB；L1 PID125148占1,004 MiB，两个外部CUDA训练PID335003/335005分别占418/444 MiB，未干预。NVMe可用23 GiB、RAM available约9.1 GiB、swap已用约6.9 GiB。资源、进程和磁盘快照见[r38](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r38.txt)。


## 25. L1-D step 5,000 与 GPU r39 快照（2026-12-17 12:15:17 CST）

L1-D（EDSR-Joint，noisy target）训练日志、clean-development Selection与耐久checkpoint均到5,000 updates；step5,000 Selection PSNR为29.9644202 dB。该值是共同矩阵未完成时的开发中途观察，不作方法排序。A/B/C已完成20,000 updates，E/F仍待执行；matrix status为running，test/evaluation/stress flags保持false。

r39显示RTX 3050利用率100%、61°C、总显存3,156/4,096 MiB；L1 PID125148占1,004 MiB，外部CUDA训练PID335003/335005各占418/444 MiB，未干预。NVMe可用23 GiB、RAM available约9.2 GiB、swap已用约6.9 GiB。详见[资源与运行快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r39.txt)。


## 26. L1-D step 6,000 与 GPU r40 快照（2026-12-17 12:35:19 CST）

L1-D（EDSR-Joint，noisy target）训练日志、clean-development Selection与耐久checkpoint均到6,000 updates；step6,000 Selection PSNR为29.8497643 dB。这一中途Selection只记录训练轨迹，不作方法比较。A/B/C已完成20,000 updates，E/F尚未开始；矩阵状态为running，test/evaluation/stress flags仍为false。

r40显示RTX 3050利用率100%、62°C、总显存2,784/4,096 MiB；L1 PID125148占1,004 MiB，外部CUDA训练PID335003/335005各占418/444 MiB，未干预。NVMe可用23 GiB、RAM available约9.6 GiB、swap已用约7.1 GiB。详见[资源与运行快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r40.txt)。


## 27. L1-D step 7,000 与 GPU r41 快照（2026-12-17 12:57:08 CST）

L1-D（EDSR-Joint，noisy target）训练日志、clean-development Selection与耐久checkpoint均到7,000 updates；step7,000 Selection PSNR为29.8793611 dB。它只是development run的中途记录，不作为方法比较。A/B/C已完成20,000 updates，E/F尚未开始，矩阵仍为running；test/evaluation/stress flags均为false。

r41显示RTX 3050利用率100%、61°C、总显存2,784/4,096 MiB；L1 PID125148占1,004 MiB，外部CUDA训练PID335003/335005各占418/444 MiB，未干预。NVMe可用23 GiB、RAM available约9.7 GiB、swap已用约7.2 GiB。资源快照见[GPU与训练记录](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r41.txt)。


## 28. L1-D step 8,000 与 GPU r42 快照（2026-12-17 13:19:08 CST）

L1-D（EDSR-Joint，noisy target）训练日志、clean-development Selection和耐久checkpoint均到8,000 updates；step8,000 Selection PSNR为29.6092774 dB。这是开发训练中途值，不用来排序方法。A/B/C已完成20,000 updates，E/F未开始，矩阵仍running；test/evaluation/stress flags均为false。

r42显示RTX 3050利用率100%、61°C、总显存2,784/4,096 MiB；L1 PID125148占1,004 MiB，外部CUDA训练PID335003/335005分别占418/444 MiB，未干预。NVMe可用23 GiB、RAM available约9.6 GiB、swap已用约7.2 GiB。详见[GPU与训练快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r42.txt)。


## 29. L1-D step 9,000 与 GPU r43 快照（2026-12-17 13:40:17 CST）

L1-D（EDSR-Joint，noisy target）训练日志、clean-development Selection与耐久checkpoint均到9,000 updates；step9,000 Selection PSNR为29.5564342 dB。它是尚未完成的development训练中途值，不作为方法排序。A/B/C已完成20,000 updates，E/F尚未开始，矩阵状态仍为running；test/evaluation/stress flags为false。

r43显示RTX 3050利用率100%、61°C、总显存2,784/4,096 MiB；L1 PID125148占1,004 MiB，外部CUDA训练PID335003/335005各占418/444 MiB，未干预。NVMe可用23 GiB、RAM available约9.6 GiB、swap已用约7.2 GiB。资源快照见[GPU并发记录](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r43.txt)。


## 30. L1-D step 10,000 与 GPU r44 快照（2026-12-17 14:01:02 CST）

L1-D（EDSR-Joint，noisy target）训练日志、clean-development Selection和耐久checkpoint均到10,000 updates；step10,000 Selection PSNR为29.4239787 dB。此中途值只作训练日志，不用于方法比较。A/B/C已完成20,000 updates，E/F尚未开始，矩阵仍running；test/evaluation/stress flags保持false。

r44显示RTX 3050利用率100%、60°C、总显存3,046/4,096 MiB；L1 PID125148占1,004 MiB，外部CUDA训练PID335003/335005分别占418/444 MiB，未干预。NVMe可用23 GiB、RAM available约9.6 GiB、swap已用约7.2 GiB。资源记录见[GPU与训练快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r44.txt)。


## 31. L1-D step 11,000 与 GPU r45 快照（2026-12-17 14:23:24 CST）

L1-D（EDSR-Joint，noisy target）训练日志、clean-development Selection与耐久checkpoint均到11,100 updates；step11,000 Selection PSNR为29.3799467 dB。该中途值只作为训练过程记录，不作方法排序。A/B/C已完成20,000 updates，E/F尚未开始；矩阵仍running，test/evaluation/stress flags为false。

r45显示RTX 3050利用率100%、61°C、总显存2,945/4,096 MiB；L1 PID125148占1,004 MiB，外部CUDA训练PID335003/335005各占418/444 MiB，未干预。NVMe可用23 GiB、RAM available约9.4 GiB、swap已用约6.9 GiB。资源记录见[GPU与训练快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r45.txt)。


## 32. L1-D step 12,000 与 GPU r46 快照（2026-12-17 14:45:36 CST）

L1-D（EDSR-Joint，noisy target）训练日志、clean-development Selection和耐久checkpoint均到12,000 updates；step12,000 Selection PSNR为29.3438542 dB。该数值仅用于记录development运行过程，不作方法比较。A/B/C已完成20,000 updates，E/F尚未开始，矩阵仍running；test/evaluation/stress flags均为false。

r46显示RTX 3050利用率100%、60°C、总显存2,905/4,096 MiB；L1 PID125148占1,004 MiB，外部CUDA训练PID335003/335005各占418/444 MiB，未干预。NVMe可用23 GiB、RAM available约9.3 GiB、swap已用约6.9 GiB。资源记录见[GPU并发与训练快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r46.txt)。


## 33. L1-D step 13,000 与 GPU r47 快照（2026-12-17 15:06:48 CST）

L1-D（EDSR-Joint，noisy target）训练日志、clean-development Selection与耐久checkpoint均到13,000 updates；step13,000 Selection PSNR为29.2233728 dB。该值只记录未完成的development训练过程，不参与方法比较。A/B/C已完成20,000 updates，E/F尚未开始；矩阵仍running，test/evaluation/stress flags均为false。

r47显示RTX 3050利用率100%、60°C、总显存2,864/4,096 MiB；L1 PID125148占1,004 MiB，外部CUDA训练PID335003/335005各占418/444 MiB，未干预。NVMe可用23 GiB、RAM available约9.4 GiB、swap已用约7.0 GiB。详见[GPU与训练快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r47.txt)。


## 34. L1-D step 14,000 与 GPU r48 快照（2026-12-17 15:28:37 CST）

L1-D（EDSR-Joint，noisy target）训练日志、clean-development Selection和耐久checkpoint均到14,000 updates；step14,000 Selection PSNR为29.1909161 dB。该值只记录development训练中途状态，不作方法比较。A/B/C已完成20,000 updates，E/F尚未开始；矩阵仍running，test/evaluation/stress flags为false。

r48显示RTX 3050利用率100%、61°C、总显存3,236/4,096 MiB；L1 PID125148占1,004 MiB，外部CUDA训练PID335003/335005分别占418/444 MiB，未干预。NVMe可用23 GiB、RAM available约8.5 GiB、swap已用约7.4 GiB。资源记录见[GPU与训练快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r48.txt)。


## 35. L1-D step 15,000 与 GPU r49 快照（2026-12-17 15:50:31 CST）

L1-D（EDSR-Joint，noisy target）训练日志、clean-development Selection与耐久checkpoint均到15,000 updates；step15,000 Selection PSNR为29.1914329 dB。该中途值仅是development训练轨迹，不作方法比较。A/B/C已完成20,000 updates，E/F尚未开始，矩阵仍running；test/evaluation/stress flags均为false。

r49显示RTX 3050利用率100%、61°C、总显存3,232/4,096 MiB；L1 PID125148占1,004 MiB，外部CUDA训练PID335003/335005各占418/444 MiB，未干预。NVMe余量22 GiB、RAM available约9.4 GiB、swap已用约8.4 GiB。详见[GPU与训练快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r49.txt)。


## 36. L1-D step 16,000 与 GPU r50 快照（2026-12-17 16:12:39 CST）

L1-D（EDSR-Joint，noisy target）训练日志、clean-development Selection和耐久checkpoint均到16,000 updates；step16,000 Selection PSNR为29.1708593 dB。该中途值只作为开发训练记录，不用于臂间比较。A/B/C已完成20,000 updates，E/F仍待执行，矩阵仍running；test/evaluation/stress flags为false。

r50显示RTX 3050利用率100%、61°C、总显存3,184/4,096 MiB；L1 PID125148占1,004 MiB，外部CUDA训练PID335003/335005各占418/444 MiB，未干预。NVMe余量22 GiB、RAM available约9.4 GiB、swap已用约8.5 GiB。资源记录见[GPU与训练快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r50.txt)。

## 37. L1-D step 17,000 与 GPU r51 快照（2026-12-17 16:34:03 CST）

L1-D（EDSR-Joint，noisy target）训练日志、clean-development Selection和耐久checkpoint均到17,000 updates；step17,000 Selection PSNR为29.1344816 dB。该中途值仅记录训练轨迹，不作臂间比较。A/B/C已完成20,000 updates，E/F尚未开始，矩阵仍running；test/evaluation/stress flags为false。

r51显示RTX 3050利用率100%、61°C、总显存3,161/4,096 MiB；L1 PID125148占1,004 MiB，外部CUDA训练PID335003/335005各占418/444 MiB，未干预。NVMe余量22 GiB、RAM available约9.3 GiB、swap已用约8.4 GiB。资源记录见[GPU与训练快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r51.txt)。

## 38. L1-D step 18,000 与 GPU r52 快照（2026-12-17 16:55:46 CST）

L1-D（EDSR-Joint，noisy target）训练日志、clean-development Selection和耐久checkpoint均到18,000 updates；step18,000 Selection PSNR为29.1488067 dB。该中途值仅记录训练轨迹，不作臂间比较。A/B/C已完成20,000 updates，E/F尚未开始，矩阵仍running；test/evaluation/stress flags为false。

r52显示RTX 3050利用率100%、61°C、总显存3,323/4,096 MiB；L1 PID125148占1,004 MiB，外部CUDA训练PID335003/335005分别占434/444 MiB，未干预。NVMe余量22 GiB、RAM available约8.8 GiB、swap已用约8.4 GiB。资源记录见[GPU与训练快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r52.txt)。

## 39. L1-D 20,000 updates 完成与 GPU r53 快照（2026-12-17 17:42:37 CST）

L1-D（EDSR-Joint，noisy target）完成20,000 updates。best/final clean-development Selection PSNR为30.0772069/29.1522021 dB（best step5,500），final 25% Selection点OLS slope为−0.00964097 dB/1,000 updates，未超过预登记+0.02延长阈值。best checkpoint SHA256为`1b7a81abc7af775aa8642a524f58d008e2c31ff00a3990aabdf0b08f3b9fc851`。A/B/C/D已完成；E/F尚未开始，矩阵状态仍running；test/evaluation/stress flags为false。该结果只报告单seed development run，不作正式方法排序。

r53显示RTX 3050利用率100%、61°C、总显存3,264/4,096 MiB；L1调度器PID125148占1,008 MiB，外部CUDA训练PID335003/335005各占434/444 MiB，未干预。NVMe余量22 GiB、RAM available约9.1 GiB、swap已用约9.2 GiB。资源记录见[GPU与训练快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r53.txt)。

## 40. L1-E clean DN→SR 第一阶段 step 1,000 与 GPU r54（2026-12-17 18:00:06 CST）

L1-E `stage1_denoiser`完成1,100/10,000 updates，使用seed20261217、batch64及`training_target_role=clean_lr_reference`。step1,000 clean-development LR Selection PSNR为30.8315644 dB。该值仅是clean LR denoiser阶段轨迹；stage1未完成，不能代表E最终结果。E的SR第二阶段尚未开始，F尚未开始；矩阵仍running，test/evaluation/stress flags为false。

r54显示RTX 3050利用率100%、60°C、总显存3,283/4,096 MiB；L1 PID125148占1,008 MiB，外部CUDA训练PID335003/335005各占434/444 MiB，未干预。NVMe余量22 GiB、RAM available约8.4 GiB、swap已用约8.8 GiB。资源记录见[GPU与训练快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r54.txt)。

## 41. L1-E clean DN→SR 第一阶段 step 2,000 与 GPU r55（2026-12-17 18:18:06 CST）

L1-E `stage1_denoiser`到2,000/10,000 updates，使用seed20261217、batch64及`training_target_role=clean_lr_reference`。step2,000 clean-development LR Selection PSNR为31.1251870 dB。该值只表示clean LR denoiser阶段轨迹，不与HR输出臂比较；stage1未完成，SR第二阶段尚未开始，F尚未开始。矩阵仍running，test/evaluation/stress flags为false。

r55显示RTX 3050利用率100%、61°C、总显存3,021/4,096 MiB；L1 PID125148占1,008 MiB，外部CUDA训练PID335003/335005各占434/444 MiB，未干预。NVMe余量22 GiB、RAM available约8.3 GiB、swap已用约8.6 GiB。资源记录见[GPU与训练快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r55.txt)。

## 42. L1-E clean DN→SR 第一阶段 step 3,000 与 GPU r56（2026-12-17 18:36:32 CST）

L1-E `stage1_denoiser`到3,000/10,000 updates，使用seed20261217、batch64及`training_target_role=clean_lr_reference`。step3,000 clean-development LR Selection PSNR为31.8400783 dB。该值仅描述clean LR denoiser阶段，stage1尚未完成，不与HR输出臂比较；E的SR第二阶段与F尚未开始。矩阵仍running，test/evaluation/stress flags为false。

r56显示RTX 3050利用率100%、60°C、总显存3,021/4,096 MiB；L1 PID125148占1,008 MiB，外部CUDA训练PID335003/335005各占434/444 MiB，未干预。NVMe余量22 GiB、RAM available约8.5 GiB、swap已用约8.8 GiB。资源记录见[GPU与训练快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r56.txt)。

## 43. L1-E clean DN→SR 第一阶段 step 4,000 与 GPU r57（2026-12-17 18:54:13 CST）

L1-E `stage1_denoiser`到4,000/10,000 updates，使用seed20261217、batch64及`training_target_role=clean_lr_reference`。step4,000 clean-development LR Selection PSNR为31.8514320 dB。该值只描述clean LR denoiser阶段；E的SR第二阶段与F尚未开始，矩阵仍running，test/evaluation/stress flags为false。

r57显示RTX 3050利用率100%、59°C、总显存3,362/4,096 MiB；L1 PID125148占1,008 MiB，外部CUDA训练PID335003/335005各占434/444 MiB，未干预。NVMe余量22 GiB、RAM available约9.2 GiB、swap已用约9.3 GiB。资源记录见[GPU与训练快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r57.txt)。

## 44. L1-E clean DN→SR 第一阶段 step 5,000 与 GPU r58（2026-12-17 19:12:25 CST）

L1-E `stage1_denoiser`到5,000/10,000 updates，使用seed20261217、batch64及`training_target_role=clean_lr_reference`。step5,000 clean-development LR Selection PSNR为32.0701511 dB。该值只描述clean LR denoiser阶段，E的SR第二阶段与F尚未开始；矩阵仍running，test/evaluation/stress flags为false。

r58显示RTX 3050利用率100%、59°C、总显存2,665/4,096 MiB；L1 PID125148占1,008 MiB，外部CUDA训练PID335003/335005各占434/444 MiB，未干预。NVMe余量22 GiB、RAM available约8.7 GiB、swap已用约8.1 GiB。资源记录见[GPU与训练快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r58.txt)。

## 45. L1-E clean DN→SR 第一阶段 step 6,000 与 GPU r59（2026-12-17 19:31:07 CST）

L1-E `stage1_denoiser`到6,000/10,000 updates，使用seed20261217、batch64及`training_target_role=clean_lr_reference`。step6,000 clean-development LR Selection PSNR为32.3575318 dB。该值仅描述clean LR denoiser阶段；E的SR第二阶段与F尚未开始，矩阵仍running，test/evaluation/stress flags为false。

r59显示RTX 3050利用率100%、59°C、总显存2,978/4,096 MiB；L1 PID125148占1,008 MiB，外部CUDA训练PID335003/335005各占434/444 MiB，未干预。NVMe余量22 GiB、RAM available约9.0 GiB、swap已用约10 GiB。资源记录见[GPU与训练快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r59.txt)。

## 46. L1-E clean DN→SR 第一阶段 step 7,000 与 GPU r60（2026-12-17 19:48:42 CST）

L1-E `stage1_denoiser`到7,000/10,000 updates，使用seed20261217、batch64及`training_target_role=clean_lr_reference`。step7,000 clean-development LR Selection PSNR为32.3984898 dB。该值只描述clean LR denoiser阶段；E的SR第二阶段与F尚未开始，矩阵仍running，test/evaluation/stress flags为false。

r60显示RTX 3050利用率100%、58°C、总显存2,729/4,096 MiB；L1 PID125148占1,008 MiB，外部CUDA训练PID335003/335005各占434/444 MiB，未干预。NVMe余量22 GiB、RAM available约9.5 GiB、swap已用约9.7 GiB。资源记录见[GPU与训练快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r60.txt)。

## 47. L1-E clean DN→SR 第一阶段 step 8,000 与 GPU r61（2026-12-17 20:07:26 CST）

L1-E `stage1_denoiser`到8,000/10,000 updates，使用seed20261217、batch64及`training_target_role=clean_lr_reference`。step8,000 clean-development LR Selection PSNR为32.3890179 dB。该值只描述clean LR denoiser阶段；E的SR第二阶段与F尚未开始，矩阵仍running，test/evaluation/stress flags为false。

r61显示RTX 3050利用率100%、59°C、总显存2,745/4,096 MiB；L1 PID125148占1,008 MiB，外部CUDA训练PID335003/335005各占434/444 MiB，未干预。NVMe余量22 GiB、RAM available约9.3 GiB、swap已用约9.6 GiB。资源记录见[GPU与训练快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r61.txt)。

## 48. L1-E clean DN→SR 第一阶段 step 9,300 与 GPU r62（2026-12-17 20:43:47 CST）

L1-E `stage1_denoiser`到9,300/10,000 updates；最近一次clean-development LR Selection为step9,000、32.4340214 dB，监督角色为`clean_lr_reference`。step8,600至9,300间日志刷新间隔异常延长，调度器和GPU检查仍显示活跃，之后日志已恢复。该记录不代表阶段完成。E的SR第二阶段与F尚未开始，矩阵仍running，test/evaluation/stress flags为false。

r62显示RTX 3050利用率100%、64°C、总显存2,698/4,096 MiB；L1 PID125148占1,008 MiB，外部CUDA训练PID335003/335005各占434/444 MiB，未干预。NVMe余量22 GiB、RAM available约8.6 GiB、swap已用约8.6 GiB。资源记录见[GPU与训练快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r62.txt)。

## 49. L1-E clean DN→SR 第一阶段完成并启动 SR 第二阶段（2026-12-17 20:56:24 CST）

E的`stage1_denoiser`完成10,000 updates；best/final clean-development LR Selection PSNR为32.4465126/32.4388634 dB，best step9,500。冻结best checkpoint SHA256为`d76b60dbaa20ebe0c4ca1671f97214135b3f54bc942b74b4c7391e8ffb02e409`。第二阶段`stage2_super_resolution`已启动，step1/10,000，seed20261218，`training_target_role=clean_hr_reference_after_frozen_denoiser`，`selection_target_role=clean_development_hr`。该分支明确在冻结denoiser后以HR参考训练；目前只有一个训练step，不能解释为E的最终结果。F尚未开始，矩阵仍running，test/evaluation/stress flags为false。

r63显示RTX 3050利用率100%、65°C、总显存2,670/4,096 MiB；L1 PID125148占1,008 MiB，外部CUDA训练PID335003/335005分别占434/462 MiB，未干预。NVMe余量22 GiB、RAM available约8.3 GiB、swap已用约8.2 GiB。资源记录见[GPU与训练快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r63.txt)。


## 50. L1-E clean DN→SR 第二阶段 step 1,200 与 GPU r65（2026-12-17 21:27:22 CST）

E的`stage2_super_resolution`到1,200/10,000 updates；step1,000 clean-development HR Selection PSNR为30.3974747 dB。阶段采用seed20261218、batch64、冻结denoiser及`clean_hr_reference_after_frozen_denoiser`训练目标，Selection目标为`clean_development_hr`。这只是阶段内Selection观察，不是L1-E最终分数、跨臂比较或晋级证据。F尚未启动，六臂矩阵仍在运行，evaluation/stress flags为false。

r65资源快照记录RTX 3050利用率100%、61°C、总显存2,987/4,096 MiB，Phase L PID125148占1,008 MiB；外部CUDA训练进程PID335003/335005分别占434/462 MiB且未干预。NVMe余量22 GiB、RAM available约8.5 GiB、swap已用约8.1 GiB。详见[GPU与训练快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r65.txt)。


## 51. L1-E clean DN→SR 第二阶段 step 2,000 与 GPU r66（2026-12-17 21:44:05 CST）

E的`stage2_super_resolution`完成2,000/10,000 updates；clean-development HR Selection PSNR为30.4378795 dB（step2,000）。阶段使用seed20261218、batch64、冻结denoiser及`clean_hr_reference_after_frozen_denoiser`训练目标，Selection目标为`clean_development_hr`。该值只是阶段内Selection观察，不代表L1-E最终分数、方法间比较或晋级证据。F尚未启动，六臂矩阵仍在运行，evaluation/stress flags为false。

r66资源快照显示RTX 3050利用率100%、60°C、总显存2,942/4,096 MiB，Phase L PID125148占1,008 MiB；外部CUDA训练进程PID335003/335005分别占434/462 MiB且未干预。NVMe余量22 GiB、RAM available约9.0 GiB、swap已用约7.9 GiB。详见[GPU与训练快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r66.txt)。


## 52. L1-E clean DN→SR 第二阶段 step 3,000 与 GPU r67（2026-12-17 22:05:42 CST）

E的`stage2_super_resolution`到3,000/10,000 updates；step3,000 clean-development HR Selection PSNR为30.4810764 dB。阶段使用seed20261218、batch64、冻结denoiser及`clean_hr_reference_after_frozen_denoiser`目标，Selection目标为`clean_development_hr`。该值仅是阶段内Selection观察，不代表E最终结果、方法比较或晋级证据。F尚未启动，六臂矩阵仍运行，evaluation/stress flags为false。

r67资源记录RTX 3050利用率100%、62°C、总显存2,723/4,096 MiB，Phase L PID125148占1,008 MiB；外部CUDA训练PID335003/335005分别占434/462 MiB且未干预。NVMe余量22 GiB、RAM available约9.0 GiB、swap已用约7.8 GiB。详见[GPU与训练快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r67.txt)。


## 53. L1-E clean DN→SR 第二阶段 step 4,000 与 GPU r68（2026-12-17 22:27:41 CST）

E的`stage2_super_resolution`到4,000/10,000 updates；step4,000 clean-development HR Selection PSNR为30.5372002 dB。阶段使用seed20261218、batch64、冻结denoiser及`clean_hr_reference_after_frozen_denoiser`训练目标，Selection目标为`clean_development_hr`。这是阶段内Selection观察，不代表E最终结果、方法间比较或晋级证据。F尚未启动，六臂矩阵仍运行，evaluation/stress flags为false。

r68快照显示RTX 3050利用率100%、60°C、总显存2,885/4,096 MiB，Phase L PID125148占1,008 MiB；外部CUDA训练PID335003/335005分别占434/462 MiB且未干预。NVMe余量22 GiB、RAM available约9.0 GiB、swap已用约8.2 GiB。详见[GPU与训练快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r68.txt)。


## 54. L1-E clean DN→SR 第二阶段 step 5,000 与 GPU r69（2026-12-17 22:49:30 CST）

E的`stage2_super_resolution`完成5,000/10,000 updates；step5,000 clean-development HR Selection PSNR为30.5717379 dB。阶段使用seed20261218、batch64、冻结denoiser及`clean_hr_reference_after_frozen_denoiser`目标，Selection目标为`clean_development_hr`。这只是阶段内Selection观察，不代表E最终分数、方法间比较或晋级证据。F尚未启动，六臂矩阵仍运行，evaluation/stress flags为false。

r69资源快照记录RTX 3050利用率100%、62°C、总显存2,638/4,096 MiB，Phase L PID125148占1,008 MiB；外部CUDA训练PID335003/335005分别占434/462 MiB且未干预。NVMe余量22 GiB、RAM available约9.3 GiB、swap已用约7.9 GiB。详见[GPU与训练快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r69.txt)。


## 55. L1-E clean DN→SR 第二阶段 step 6,000 与 GPU r70（2026-12-17 23:10:46 CST）

E的`stage2_super_resolution`到6,000/10,000 updates；step6,000 clean-development HR Selection PSNR为30.5781846 dB。阶段使用seed20261218、batch64、冻结denoiser及`clean_hr_reference_after_frozen_denoiser`训练目标，Selection目标为`clean_development_hr`。这只是阶段内Selection观察，不代表E最终结果、方法比较或晋级证据。F尚未启动，六臂矩阵仍运行，evaluation/stress flags为false。

r70快照记录RTX 3050利用率100%、61°C、总显存2,647/4,096 MiB，Phase L PID125148占1,008 MiB；外部CUDA训练PID335003/335005分别占458/462 MiB且未干预。NVMe余量22 GiB、RAM available约9.6 GiB、swap已用约8.1 GiB。详见[GPU与训练快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r70.txt)。

## 56. L1-E clean DN→SR 第二阶段 step 7,000 与 GPU r71（2026-12-17 23:32:36 CST）

E的`stage2_super_resolution`完成7,000/10,000 updates；step7,000 clean-development HR Selection PSNR为30.6258846 dB。阶段使用seed20261218、batch64、冻结denoiser及`clean_hr_reference_after_frozen_denoiser`训练目标，Selection目标为`clean_development_hr`。这只是阶段内Selection观察，不代表E最终分数、方法间比较或晋级证据。F尚未启动，六臂矩阵仍运行，evaluation/stress flags为false。

step7,000训练日志记录loss 0.0014288253、gradient norm 0.0014696726、LR 6.18322e-5、累计elapsed 9,423.6秒；无非有限值。r71快照记录RTX 3050利用率100%、60°C、总显存2,647/4,096 MiB，Phase L PID125148占1,008 MiB；外部CUDA训练PID335003/335005分别占458/462 MiB且未干预。NVMe余量22 GiB、RAM available约9.4 GiB、swap已用约8.1 GiB。详见[GPU与训练快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r71.txt)。

## 57. L1-E clean DN→SR 第二阶段 step 8,000 与 GPU r72（2026-12-17 23:54:15 CST）

E的`stage2_super_resolution`完成8,000/10,000 updates；step8,000 clean-development HR Selection PSNR为30.6766541 dB。阶段使用seed20261218、batch64、冻结denoiser及`clean_hr_reference_after_frozen_denoiser`训练目标，Selection目标为`clean_development_hr`。这仅是阶段内Selection，不代表E最终分数、方法间比较或晋级证据。F尚未启动，六臂矩阵仍运行，evaluation/stress flags为false。

step8,000训练日志记录loss 0.0014454764、gradient norm 0.0016918181、LR 2.86475e-5、累计elapsed 10,730.4秒；无非有限值。r72快照记录RTX 3050利用率100%、61°C、总显存2,649/4,096 MiB，Phase L PID125148占1,008 MiB；外部CUDA训练PID335003/335005分别占458/462 MiB且未干预。NVMe余量22 GiB、RAM available约9.4 GiB、swap已用约8.1 GiB。详见[GPU与训练快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261217_r72.txt)。

## 58. L1-E clean DN→SR 第二阶段 step 9,000 与 GPU r73（2026-12-18 00:16:47 CST）

E的`stage2_super_resolution`到9,000/10,000 updates；step9,000 clean-development HR Selection PSNR为30.6664710 dB。阶段使用seed20261218、batch64、冻结denoiser及`clean_hr_reference_after_frozen_denoiser`训练目标，Selection目标为`clean_development_hr`。该值仅是阶段内Selection观察。F尚未启动，六臂矩阵仍运行，evaluation/stress flags为false。

step9,000训练日志记录loss 0.0012542737、gradient norm 0.0019819193、LR 7.34152e-6、累计elapsed 12,040.1秒；无非有限值。r73快照记录RTX 3050利用率100%、60°C、总显存2,649/4,096 MiB，Phase L PID125148占1,008 MiB；外部CUDA训练PID335003/335005分别占458/462 MiB且未干预。NVMe余量22 GiB、RAM available约9.5 GiB、swap已用约8.2 GiB。详见[GPU与训练快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261218_r73.txt)。

## 59. L1-E clean DN→SR 完成并自动进入 F noisy denoiser（2026-12-18 00:38:29 CST）

L1-E `stage2_super_resolution`完成10,000/10,000 updates。clean-development HR Selection的best与终点均为30.6842821 dB，best step10,000；`checkpoint_freeze.json`记录best checkpoint SHA256 `5b16f17d966d5b2ad0c5e0905b596f2ef432a71fd4ad9e163e7316322b62a363`，config SHA256 `ffd4d058c92b9f0bbf98d54d1eb289289be2d4553d18bf9f11c835a6e51c36f4`，manifest SHA256 `90b133907c0a3f4cfe862be8b7526efa2023298c22858d594776cf92a6b7bbea`。Stage2 runtime为13,350.8秒，peak allocated/reserved为490.8/962.6 MiB，吞吐0.749 updates/s。该Selection只作为开发阶段checkpoint选择指标，不代表方法比较或晋级结论；test flags为false。

矩阵runner自动启动L1-F `stage1_denoiser`。首个train log为step1、loss 0.1089692、gradient norm 3.39713；配置seed20261217、batch64、10,000 updates，目标角色`noisy_lr_reference`，Selection角色`clean_development_lr`。尚无Selection记录。该noisy路线使用noisy LR reference作为第一阶段监督；后续SR阶段也须使用noisy HR reference，不能偷用clean中间标签。F stage1冻结后才能进入F stage2。

r74快照记录RTX 3050利用率100%、59°C、总显存2,649/4,096 MiB，Phase L PID125148占1,008 MiB；外部CUDA训练PID335003/335005分别占458/462 MiB且未干预；NVMe余量22 GiB、RAM available约9.3 GiB、swap已用约8.1 GiB。矩阵`completed_arms`为L1-A至L1-E，状态`running`，test_set_accessed/test_set_used均为false。详见[GPU与训练快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261218_r74.txt)。

## 60. L1-F noisy DN→SR 第一阶段 step 1,000 与 GPU r75（2026-12-18 00:57:02 CST）

L1-F `stage1_denoiser`到1,100/10,000 updates，step1,000 clean-development LR Selection PSNR为30.5432849 dB。配置seed20261217、batch64、单参考MSE；训练目标`noisy_lr_reference`，Selection目标`clean_development_lr`。elapsed为1,099.8秒；阶段仍在训练，best checkpoint当时SHA256 `e2006a8ce21c30ef1b0cd88b4aca64c050b8a2ee6b304c2d2b8efc0115ad52a5`，尚未freeze。该阶段分数仅为开发集Selection，不构成最终方法结果。

F noisy级联第一阶段与第二阶段必须分别使用noisy LR/reference与noisy HR/reference监督，禁止使用clean中间标签。r75时矩阵A–E已完成，F stage1在运行，test_set_accessed/test_set_used均为false。GPU、内存、磁盘和并发进程状态见[资源快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261218_r75.txt)。

## 61. L1-F noisy DN→SR 第一阶段 step 3,000 与 GPU r76（2026-12-18 01:33:25 CST）

L1-F `stage1_denoiser`到3,000/10,000 updates；step3,000 clean-development LR Selection PSNR为30.4353558 dB。训练目标为`noisy_lr_reference`，Selection目标为`clean_development_lr`；训练日志记录loss 0.0223989、gradient norm 0.0091385、LR 2.38168e-4、elapsed 3,303.2秒。阶段仍进行中，本记录不表示F阶段结果或方法比较。

r76资源快照记录RTX 3050利用率100%、58°C、总显存2,651/4,096 MiB；Phase L PID125148占1,010 MiB，外部CUDA训练PID335003/335005分别占458/462 MiB且未干预；NVMe余量22 GiB、RAM available约9.5 GiB、swap已用约8.3 GiB。A–E已完成，F stage1仍在运行，test/evaluation/stress flags均为false。详见[资源快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261218_r76.txt)。

## 62. L1-F noisy DN→SR 第一阶段 step 5,000 与 GPU r77（2026-12-18 02:10:54 CST）

L1-F `stage1_denoiser`到5,000/10,000 updates；step5,000 clean-development LR Selection PSNR为29.8936944 dB，当前best为30.8650675 dB（step1,500）。训练目标`noisy_lr_reference`，Selection目标`clean_development_lr`；step5,000日志为loss 0.0222936、gradient norm 0.0129147、LR 1.5e-4、elapsed 5,508.5秒。best checkpoint当时SHA256 `5859166882f1d5a4563b684b8aefff714410aabe28959bac890e0f1991b70092`，尚未冻结。该波动是开发Selection轨迹，不表示最终效果。

r77快照记录RTX 3050利用率100%、57°C、总显存2,651/4,096 MiB，Phase L PID125148占1,010 MiB；外部CUDA训练PID335003/335005各占458/462 MiB且未干预；NVMe余量22 GiB、RAM available约9.7 GiB、swap已用约8.4 GiB。test/evaluation/stress flags为false。详见[资源快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261218_r77.txt)。

## 63. L1-F noisy DN→SR 第一阶段 step 8,000 与 GPU r78（2026-12-18 03:10:28 CST）

L1-F `stage1_denoiser`到8,000/10,000 updates；step8,000 clean-development LR Selection PSNR为29.5437533 dB，当前best为30.8650675 dB（step1,500）。训练目标`noisy_lr_reference`，Selection目标`clean_development_lr`；r78快照时train log已到step8,300。该阶段仍在训练，Selection仅用于阶段内选择，不构成最终方法结论。

r78快照记录RTX 3050利用率100%、56°C、总显存2,657/4,096 MiB；Phase L及两项外部CUDA进程仍在运行且未干预；NVMe余量22 GiB、RAM available约9.7 GiB、swap已用约8.4 GiB。矩阵已完成A–E，test/evaluation/stress flags均为false。详见[GPU与训练快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261218_r78.txt)。


## 64. L1-F noisy DN→SR 第一阶段完成并推进第二阶段（2026-12-18）

F的`stage1_denoiser`完成10,000/10,000 updates。clean-development LR Selection best/final为30.8650675/29.5162499 dB，best step为1,500；`checkpoint_freeze.json`确认冻结best checkpoint SHA256 `5859166882f1d5a4563b684b8aefff714410aabe28959bac890e0f1991b70092`、config SHA256 `e068251586dfb675d6e5354bd330705873fbf8aaf9ee8015d03e25c2eb9267a7`、manifest SHA256 `ea3d457ddee79fa81a4da815f593c345abb92662c0e132b942936c83fd797088`。训练角色为`noisy_lr_reference`，Selection角色为`clean_development_lr`；runtime 11,019.0秒，峰值allocated/reserved 490.8/964.7 MiB，吞吐0.908 updates/s。best与final Selection差距是阶段内开发轨迹，不作为架构比较或晋级证据。

runner随后启动F `stage2_super_resolution`，使用冻结stage1 denoiser；训练目标`noisy_hr_reference_after_frozen_denoiser`，clean-development Selection目标`clean_development_hr`，seed20261218、batch64、预算10,000 updates。截至03:45:44 CST训练到step200（loss 0.0245456、gradient norm 0.0228132、LR 2.99704e-4、elapsed 261.2秒），Selection日志仍为空。实现与配置指纹沿用runner冻结的源码；该阶段按noisy HR监督运行，未使用clean中间标签。当前还没有F级联最终分数。

r79资源快照时间为03:42:03 CST：RTX3050利用率100%、56°C、总显存2,651/4,096 MiB；Phase L PID125148与外部CUDA PID335003/335005均运行且未干预；NVMe可用22 GiB、RAM available 9.6 GiB、swap已用8.6 GiB。矩阵A–E完成、F stage2继续运行，test/evaluation/stress flags均false。GPU设备在具备权限的运行环境中可见；本记录未触发额外训练或数据评价。资源明细见[快照r79](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261218_r79.txt)。

**边界：** 本节只记录F stage1冻结与stage2早期训练状态；clean-development Selection仅用于阶段内checkpoint选择。完整六臂比较、收敛审查、L4独立压力cohort、L6正式评价和阶段裁决仍未完成。


## 65. L1-F noisy DN→SR 第二阶段 step 1,000 与 GPU r80（2026-12-18 04:04 CST）

F `stage2_super_resolution`完成1,100/10,000 updates；step500与step1,000 clean-development HR Selection分别为29.1187080和29.2255051 dB。step1,000训练loss 0.0226857、gradient norm 0.0127408、LR 2.92658e-4、累计elapsed 1,308.1秒。该阶段使用冻结F stage1 denoiser；监督角色为`noisy_hr_reference_after_frozen_denoiser`，Selection角色为`clean_development_hr`。当前值仅属阶段内开发轨迹，不作F最终成绩、方法比较或晋级证据。

r80（04:04:08 CST）资源快照记录RTX3050利用率100%、55°C、总显存2,651/4,096 MiB；Phase L进程PID125148占1,010 MiB，外部CUDA PID335003/335005分别占458/462 MiB且未干预；NVMe余量22 GiB、RAM available 9.9 GiB、swap已用8.8 GiB。矩阵A–E与F stage1完成，F stage2继续；test/evaluation/stress flags均false。详见[GPU资源快照r80](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261218_r80.txt)。

**边界：** 此处只记录stage2早期开发Selection。F级联最终指标、共同预算收敛检查、L4独立压力队列和L6正式评价尚未完成。


## 66. L1-F noisy DN→SR 第二阶段 step 2,000 与 GPU r81（2026-12-18 04:26 CST）

F `stage2_super_resolution`完成2,000/10,000 updates；step500、1,000、1,500、2,000的clean-development HR Selection分别为29.1187080、29.2255051、29.3555871、29.5530070 dB。step2,000训练loss 0.0238418、gradient norm 0.0046584、LR 2.71353e-4、累计elapsed 2,618.2秒。该阶段以冻结denoiser后的`noisy_hr_reference_after_frozen_denoiser`为训练目标，Selection目标为`clean_development_hr`。所有数值仅描述开发Selection轨迹，不能当作F最终结果或方法比较。

r81（04:26:22 CST）记录RTX3050利用率100%、55°C、总显存2,651/4,096 MiB；Phase L PID125148占1,010 MiB，外部CUDA PID335003/335005分别占458/462 MiB且未干预；NVMe余量22 GiB、RAM available 10 GiB、swap已用8.9 GiB。矩阵A–E与F stage1完成，F stage2继续；test/evaluation/stress flags均false。详见[GPU资源快照r81](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261218_r81.txt)。

**边界：** 此处仅报告stage2开发Selection；F最终成绩、共同收敛审查、L4独立压力队列和L6正式评价尚未完成。


## 67. L1-F noisy DN→SR 第二阶段 step 3,000 与 GPU r82（2026-12-18 04:47 CST）

F `stage2_super_resolution`完成3,000/10,000 updates；step500/1,000/1,500/2,000/2,500/3,000 clean-development HR Selection分别为29.1187080、29.2255051、29.3555871、29.5530070、29.5669169和29.7385251 dB。step3,000训练loss 0.0272498、gradient norm 0.0147103、LR 2.38168e-4、累计elapsed 3,927.5秒。该阶段使用冻结stage1 denoiser及`noisy_hr_reference_after_frozen_denoiser`监督；Selection目标为`clean_development_hr`。这些数值仅用于开发阶段checkpoint选择，不作为F最终指标或跨臂结论。

r82（04:47:50 CST）记录RTX3050利用率100%、55°C、总显存2,651/4,096 MiB；Phase L进程PID125148占1,010 MiB，外部CUDA PID335003/335005分别占458/462 MiB且未干预；NVMe余量22 GiB、RAM available 10 GiB、swap已用9.1 GiB。矩阵A–E及F stage1完成，F stage2仍运行；test/evaluation/stress flags均false。详见[GPU资源快照r82](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261218_r82.txt)。

**边界：** 当前只报告F stage2的开发Selection；共同收敛审查、L4独立压力队列和L6正式评价尚未完成。


## 68. L1-F noisy DN→SR 第二阶段 step 4,000 与 GPU r83（2026-12-18 05:06 CST）

F `stage2_super_resolution`完成4,000/10,000 updates；step500至step4,000的clean-development HR Selection依次为29.1187080、29.2255051、29.3555871、29.5530070、29.5669169、29.7385251、29.9155298、29.8793922 dB，当前best为step3,500。step4,000训练loss 0.0217039、gradient norm 0.0106160、LR 1.96353e-4、累计elapsed 5,049.3秒。监督由冻结denoiser输出的noisy HR参考提供；Selection目标为clean development HR。上述数据只支持阶段内checkpoint选择，不代表F最终恢复质量。

r83（05:06:58 CST）记录RTX3050利用率100%、56°C、总显存2,188/4,096 MiB；Phase L PID125148占1,010 MiB，外部CUDA PID335005占462 MiB且未干预；NVMe余量22 GiB、RAM available 10 GiB、swap已用7.8 GiB。矩阵A–E与F stage1完成，F stage2继续，test/evaluation/stress flags均false。GPU资源快照见[r83](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261218_r83.txt)。

**边界：** L1完整比较、共同收敛审查、L4独立压力队列和L6正式评价仍未完成。


## 69. L1-F noisy DN→SR 第二阶段 step 5,000 与 GPU r84（2026-12-18 05:21 CST）

F `stage2_super_resolution`完成5,000/10,000 updates；step500至step5,000的clean-development HR Selection（dB）依次为29.1187080/29.2255051/29.3555871/29.5530070/29.5669169/29.7385251/29.9155298/29.8793922/30.1026644/30.0752706，当前best为step4,500的30.1026644 dB。step5,000训练loss 0.0195788、gradient norm 0.0095958、LR 1.5e-4、累计elapsed 5,915.95秒。该阶段使用冻结denoiser后的`noisy_hr_reference_after_frozen_denoiser`监督；clean-development HR仅作为Selection目标。此处为开发阶段内的checkpoint选择轨迹。

r84（05:21:02 CST）记录RTX3050利用率98%、57°C、总显存2,188/4,096 MiB；Phase L PID125148占1,010 MiB，外部CUDA PID335005占462 MiB且未干预；NVMe余量22 GiB、RAM available 10 GiB、swap已用7.8 GiB。矩阵A–E及F stage1完成、F stage2继续；test/evaluation/stress flags均false。详见[GPU资源快照r84](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261218_r84.txt)。

**边界：** F尚未完成，当前Selection不能代表级联最终性能；共同收敛审查、L4独立压力队列和L6正式评价仍未完成。


## 70. L1-F noisy DN→SR 第二阶段 step 6,000 与 GPU r85（2026-12-18 05:34 CST）

F `stage2_super_resolution`完成6,000/10,000 updates；step500至step6,000的clean-development HR Selection（dB）依次为29.1187080/29.2255051/29.3555871/29.5530070/29.5669169/29.7385251/29.9155298/29.8793922/30.1026644/30.0752706/30.1367568/30.1796177，当前best为step6,000的30.1796177 dB。step6,000训练loss 0.0228164、gradient norm 0.0111090、LR 1.03647e-4、累计elapsed 6,781.6秒。该stage2使用冻结denoiser后的noisy HR reference训练，并以clean development HR执行checkpoint Selection；数据不含test观察。

r85（05:34:45 CST）记录RTX3050利用率100%、57°C、总显存2,188/4,096 MiB；Phase L PID125148占1,010 MiB，外部CUDA PID335005占462 MiB且未干预；NVMe余量22 GiB、RAM available 10 GiB、swap已用7.8 GiB。矩阵A–E与F stage1完成，F stage2继续；test/evaluation/stress flags均false。资源记录见[GPU快照r85](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261218_r85.txt)。

**边界：** 六臂比较、共同收敛审查、L4独立压力队列和L6正式评价尚未完成。


## 71. L1-F noisy DN→SR 第二阶段 step 8,000 与 GPU r86（2026-12-18 06:03 CST）

F `stage2_super_resolution`完成8,000/10,000 updates；step500至step8,000的clean-development HR Selection（dB）依次为29.1187080/29.2255051/29.3555871/29.5530070/29.5669169/29.7385251/29.9155298/29.8793922/30.1026644/30.0752706/30.1367568/30.1796177/30.1822943/30.2359163/30.3164002/30.3217251，当前best为step8,000的30.3217251 dB。step8,000训练loss 0.0206666、gradient norm 0.0065845、LR 2.86475e-5、累计elapsed 8,514.9秒。该阶段使用冻结stage1 denoiser产生noisy HR训练目标，Selection使用clean development HR。

r86（06:03:49 CST）记录RTX3050利用率100%、57°C、总显存2,188/4,096 MiB；Phase L PID125148占1,010 MiB，外部CUDA PID335005占462 MiB且未干预；NVMe余量22 GiB、RAM available 10 GiB、swap已用7.6 GiB。矩阵A–E与F stage1完成，F stage2继续；test/evaluation/stress flags均false。详见[GPU资源快照r86](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261218_r86.txt)。

**边界：** 六臂比较、共同收敛审查、L4独立压力队列和L6正式评价尚未完成。


## 72. L1-F noisy DN→SR 第二阶段 step 9,000 与 GPU r87（2026-12-18 06:18 CST）

F `stage2_super_resolution`完成9,000/10,000 updates；step500至step9,000的clean-development HR Selection（dB）依次为29.1187080/29.2255051/29.3555871/29.5530070/29.5669169/29.7385251/29.9155298/29.8793922/30.1026644/30.0752706/30.1367568/30.1796177/30.1822943/30.2359163/30.3164002/30.3217251/30.3030251/30.2950468，当前best为step8,000的30.3217251 dB。step9,000训练loss 0.0246340、gradient norm 0.0034641、LR 7.34152e-6、累计elapsed 9,380.0秒。监督角色为冻结denoiser生成的noisy HR reference，Selection角色为clean development HR。

r87（06:18:28 CST）记录RTX3050利用率100%、56°C、总显存2,254/4,096 MiB；Phase L PID125148占1,010 MiB，外部CUDA PID335005占462 MiB且未干预；NVMe余量22 GiB、RAM available 10 GiB、swap已用7.6 GiB。矩阵A–E和F stage1完成，F stage2继续；test/evaluation/stress flags均false。资源明细见[GPU快照r87](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_cuda_preflight_20261218_r87.txt)。

**边界：** F仍未完成；L1比较、共同收敛审查、L4独立压力队列和L6正式评价尚未执行。

## 73. L1六臂20k矩阵收敛审查与development选择曲线（2026-12-18）

初始L1 development矩阵`l1_dev_seed20261217_u20000_b64_v1`的A–F六臂均完成20,000 updates/arm。best clean-development Selection PSNR（dB）为：Direct-HR clean/noisy 30.4335795/30.1253668，EDSR-Joint clean/noisy 30.7539409/30.0772069，DN→SR clean/noisy 30.6842821/30.3317744。每个architecture下noisy单seed相对clean分别低0.3082127/0.6767339/0.3525077 dB。因这批development曾反复用于Selection，该结果只用于研究候选筛选；没有访问evaluation、stress或test。

冻结的final-25% OLS slope规则得到A/B/C/D/E1/E2/F1/F2分别为0.00553/0.00087/0.00083/−0.00964/0.01986/0.01027/−0.01808/0.00266 dB/1,000 updates。所有stage均未严格超过+0.02阈值，决定为`CONVERGED_AT_CURRENT_COMMON_BUDGET`，不扩展共同预算。逐stage数据及matrix哈希见[收敛决策JSON](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_dev_seed20261217_u20000_b64_v1/convergence_decision_20261218_v1.json)。

E/F DN→SR stage1的历史input fingerprint将`clean_development_target_sha256`写为clean-HR hash；训练源码传入的选择target及角色则是clean-LR。收敛JSON单独报告该字段错绑，未重写历史run。今后训练代码应修正后以新run记录一致哈希。选择曲线PNG/PDF、逐臂summary CSV和字体/输入哈希manifest见[曲线目录](../../experiments/phase_l_robust_noisy_supervision_20261216/l1_training_curves_20261218_v1/)。曲线仅可视化development选择历史。

## 74. L2多参考矩阵启动与冻结队列（2026-12-18）

L2预登记协议比较EDSR-Joint下clean-HR控制、单参考noisy MSE、以及M=2/4/8固定均值和动态reference均值。所有臂共用同一训练父组、固定input LR、8参考噪声bank、seed20261219和20,000 updates；development使用新分配的`development_l2` 256组。L2和L3/L4 development、L4 evaluation与L6 evaluation的group ID范围由[辅助cohort登记](../../protocols/phase_l/phase_l_auxiliary_cohorts_v1.json)预先分开。

截至本节记录，clean控制臂到200/20,000 updates，loss为0.0024495、gradient norm为0.0341516；8臂矩阵仍在运行，未作方法比较。矩阵结束后将用固定32组train输入和64次reference draw估计MSE参数梯度协方差迹；该诊断只隔离reference抽样引入的方差，不等同完整训练轨迹的总梯度方差。RTX3050由本任务与外部PID335005共用，资源见[r89快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l2_cuda_preflight_20261218_r89.txt)。测试/评价/stress均未访问。

## 75. L2 clean control step 600与共享GPU状态（2026-12-18 07:14 CST）

L2 `clean_m1_s20261219`到600/20,000 updates；step500在新`development_l2`上的clean-HR Selection PSNR为28.3534046 dB，step600 loss为0.0023687053、gradient norm为0.0112778521。该臂仍在运行，其他七臂尚未开始，不能作L2方法排名或多参考收益结论。train/development_l2是唯一当前数据角色；evaluation、stress、test flags保持false。

r90记录RTX3050利用率100%、55°C、总显存2,126/4,096 MiB；本任务PID875293占926 MiB，外部PID335005占484 MiB且未干预；NVMe余量22 GiB、RAM available约9.7 GiB、swap已用约7.1 GiB。见[资源快照](../../experiments/phase_l_robust_noisy_supervision_20261216/l2_cuda_preflight_20261218_r90.txt)。该设备处于共享负载，不能据此推断空闲GPU吞吐。


## 76. L2训练推进与L4 v2协议冻结（2026-12-18）

L2 clean EDSR-Joint控制臂推进至1,000/20,000 updates；step1,000在独立`development_l2`上的Selection PSNR为29.1118078 dB，loss为0.0019822204、gradient norm为0.0222650693、累计elapsed 874.75秒。其余七个监督臂尚未启动，矩阵尚无L2方法比较结论。

旧L4 v1草案曾将input looks与reference looks绑定，并把输入—参考相关、参考间相关、shift和local change等隐变量一并传入条件模型；该版本仅完成CPU微型链路运行，不作为科学证据。新冻结的[L4 v2协议](../../protocols/phase_l/phase_l_l4_screen_v2.json)先用`development_l4`对同一场景组配对筛查八项退化因素，隔离输入和参考噪声来源。条件模型仅接收假定可来自采集/校准元数据的input looks、PSF、增益与空间噪声参数；隐含参考关系和场景变化不提供给模型。

协议预登记一个固定退化anchor及每因素的random、conditioned、RRNS训练模式，每臂10,000 updates。依据development配对误差门槛选择最多两个最有影响因素，随后冻结四种组合模式。只有全部checkpoint冻结后才一次性读取独立`evaluation_l4`，对名义和联合压力条件作配对确认；不读取L6 evaluation或stress。本阶段仍是归一化合成表示域实验。


## 77. L2 clean control step 3,000与L4 v3方法学冻结（2026-12-18）

L2 clean EDSR-Joint控制臂到3,000/20,000 updates；step2,500 clean-development_l2 Selection PSNR为29.9403891 dB；step3,000训练loss为0.0019097833、gradient norm为0.0128392884、累计elapsed 2,616.20秒。其余七个L2臂尚未启动。

L4 v2设计快照尚无模型run，但复核发现其把参考噪声相关、错位和局部场景变化也画成推理端逐level响应；这些因素只改变训练目标，不改变评价input。为避免不可解释的重复曲线，冻结新协议[L4 v3](../../protocols/phase_l/phase_l_l4_screen_v3.json)：input looks/PSF/gain/spatial correlation分别运行level响应，参考端相关/shift/change在nominal SAR input上比较不同训练的clean恢复表现，并按每level统计ordinary与RRNS target bias、RMSE、variance和mask fraction。v2文件作为未运行快照保留。

v3 runner预登记一个fixed anchor加8因素×random/conditioned/RRNS三臂，每臂10,000 updates。CPU微型全矩阵训练/冻结25个tiny run；六项v3定向测试、Python编译和协议JSON解析通过，test/evaluation/stress flags均false。真实L4模型矩阵尚未启动，独立evaluation_l4仍封存。


## 78. L2恢复续训、L4 v3a组合协议与L5访问路径复核（2026-12-18）

用户恢复GPU额度后，通过提权只读检查重新确认RTX 3050 Laptop与CUDA可用。r92启动前总显存4,096 MiB、已用1,187 MiB、空闲2,574 MiB、利用率100%；同机外部训练PID335005占484 MiB并继续运行。L2恢复工具校验了冻结配置、重新生成的train与`development_l2`清单、来源源码哈希、输入指纹和原step3,500耐久恢复状态。原train log包含step3,600非耐久尾行；工具先将原日志原字节保存到`runs/clean_m1_s20261219/recovery_logs/resume_before_3500_20261218_084140/`，再截断活动日志到step3,500并恢复训练。原始日志SHA256、活动日志SHA256、checkpoint哈希和源码闭包均在[恢复核验记录](../../experiments/phase_l_robust_noisy_supervision_20261216/l2_multireference_seed20261219_u20000_b64_v1/runs/clean_m1_s20261219/resume_recovery_3500_20261218_084140.json)中保存。

截至本节记录时，clean EDSR-Joint控制臂训练日志到step4,200/20,000；step4,000耐久checkpoint的clean-development_l2 Selection PSNR为30.1838626 dB。step4,200 train loss为0.0015966280，gradient norm为0.00481176，累计elapsed为3,650.88秒；其余七臂尚未启动。运行中r93记录本任务PID919123占926 MiB，外部PID335005占484 MiB，整卡总占用2,118/4,096 MiB、可用1,643 MiB、55°C、GPU利用率100%；NVMe余量22.47 GB，主机RAM available约9.15 GiB。资源记录见[r92](../../experiments/phase_l_robust_noisy_supervision_20261216/l2_cuda_preflight_20261218_r92.json)和[r93](../../experiments/phase_l_robust_noisy_supervision_20261216/l2_cuda_runtime_snapshot_20261218_r93.json)。

L4 v3训练前冻结了[组合补充v3a](../../protocols/phase_l/phase_l_l4_combination_amendment_v3a.json)，补充相关因素的可行协方差条件、离散联合level的平衡分配、不同input/reference looks下相关噪声生成和独立`evaluation_l4`的单次访问顺序。实现包括组合训练与一次性确认入口；L4 v3 screen、analysis、组合路径CPU定向测试共12项通过。尚无真实L4模型运行，`evaluation_l4`、L6 evaluation、stress和test均未访问。

L5方面，CDSE产品目录可查但匿名产品正文Range返回HTTP401，当前没有token或产品载荷。替代路径审查发现AWS官方登记描述Sentinel-1 GRD COG并写明可免AWS账户访问；对应数据桶说明同时标记Requester Pays，AWS文档说明Requester Pays下载由请求方承担费用并在请求中确认计费。该访问和计费条件尚未通过资产请求核实，因此没有发起下载，也没有真实产品资格结论。参考：[AWS Sentinel-1登记](https://registry.opendata.aws/sentinel-1/)、[数据桶说明](https://roda.sentinel-hub.com/sentinel-s1-l1c/GRD/readme.html)、[AWS Requester Pays规则](https://docs.aws.amazon.com/AmazonS3/latest/userguide/ObjectsinRequesterPaysBuckets.html)。

**决定：** 按原L2协议和batch64继续共同预算，完成后运行预登记reference-draw梯度协方差分析，再决定L3模型screen；真实SAR数据资格仍受认证/计费条件阻塞。全部test/evaluation/stress flags保持false。


## 79. L3 RRNS模型screen预登记与development_l3评价支持（2026-12-18）

在尚未启动L3模型run时冻结[L3 RRNS模型screen协议](../../protocols/phase_l/phase_l_l3_rrns_screen_v1.json)：EDSR-Joint、seed20261220、batch64、learning rate 3e-4，六个同构训练臂分别使用单参考、八参考均值、中位数、RRNS权重、RRNS加变化mask和oracle目标，每臂共同训练5,000 updates。训练使用固定train组与独立`development_l3`组，输入LR与八参考库在臂间共享。5,000步是初始探索screen，不代表收敛；L2最近测得约1.17 updates/s，对六臂总计30,000步估算约7.12小时，仅用于排程，不构成硬小时上限。协议明确target bias、target MSE/variance和mask fraction须与clean-development模型指标一起报告；oracle臂使用已知参考清洁值，只能作为机制上限。

代码审查发现通用冻结模型评价入口原本只允许`development`、`evaluation`、`stress`，而L3登记的`development_l3`会在评价前被拒绝。已将角色验证改为读取`PHASE_L_GROUP_RANGES`中登记的所有非train角色，并继续逐组核对每个group ID的真实角色；新增`development_l3`完整逐组结果测试。评价定向测试5项通过，`phase_l_evaluation.py`与测试文件`py_compile`通过。该修改仅使已登记cohort能经统一evaluator评价，没有触发任何L3评价，也没有访问`evaluation_l4`、L6 evaluation、stress或test。

**下一步：** 先完成L2八臂20,000步共同矩阵并运行reference-draw梯度协方差诊断；审阅后才按冻结协议运行L3六臂屏幕。若5,000步曲线未稳定，应在任何延长训练前另行冻结共同延长规则。

## 80. L2训练与L5真实RTC小窗口试点进度（2026-12-18）

L2唯一活动run的clean控制train log本次核验至step12,800/20,000；run manifest和耐久checkpoint截至step12,500；clean-development Selection当前最佳为step7,500、30.6747776 dB。其余七个L2监督臂尚未启动，未形成方法差异结论。L2继续使用冻结的batch64、seed20261219和独立development_l2，未访问evaluation、stress或test。

L5按冻结v1p完成四个同轨道RTC时相及VV/VH共八个窗口。8项数组/值域/hash、窗口网格、来源属性与单资产12 MiB传输边界由新增审计脚本核验。只有一个候选地理组，故后续只开展冻结协议后的STAC metadata-only地理候选筛选；暂不开展真实SAR训练。


## 81. L5十二地理组RTC资格与时序稳定性探索（2026-12-18）

### 候选来源与像元资格

v1q在只读取STAC item/footprint/采集属性的前提下，从24个预登记候选中选出12组；每组包含4个同平台、同升降轨方向、同relative orbit、同IW模式和VV/VH的时相，地理组间满足500 km冻结间距（实际最近组间距1,778 km），来源平台与绝对轨道键不重复。该步骤不请求COG资产。候选ID中的URB/AGR/FOR/WAT仅是筛选假设。

第一次WorldCover验证v1r在Iowa候选纬度42°处遇到冻结规则不允许的跨N39/N42瓦片窗口，按协议在读取Iowa像元前停止；原失败证据保留。新冻结的边界拼接v1s共读12个站点、13个3°瓦片片段，全部窗口有效比例为100%，WorldCover broad class diversity检查覆盖urban、agriculture、forest、water并通过。WorldCover Map 2021仅作辅助类别证据，不代表2026年地表真值；候选ID也不是地面标签。

v1t随后按冻结的96资产清单读取12组×4时相×VV/VH。每个窗口为256×256 float32 RTC源值，保持提供方表示、无插值/重采样/拉伸；96/96有效比例均为100%，Range预检与逐资产传输门槛通过，累计TCP接收190,740,747 bytes，零重试。离线独立复算通过全部样本哈希、shape/dtype、NoData mask、有效值、资产集合及网络边界；12/12组的CRS、像素间距、窗口affine及范围在0.01 m规则内一致。审计状态为`PASS_ASSET_READS_AND_SAMPLE_INTEGRITY`。

数据源是Planetary Computer的Sentinel-1 RTC集合；官方描述为Sentinel-1 Level-1 GRD派生、强度校准后进行辐射地形校正的gamma-naught回波，资产为float32、10 m标称间距、NoData为−32768，许可CC-BY-4.0。来源属性和像元值域不等同于原始SLC或独立clean SAR参考。[Planetary Computer Sentinel-1 RTC集合](https://planetarycomputer.microsoft.com/api/stac/v1/collections/sentinel-1-rtc)、[Sentinel-1数据页](https://planetarycomputer.microsoft.com/dataset/group/sentinel-1)。

### 跨时相描述统计

v1u在查看跨时相统计前冻结了探索分析方案，并以v1t独立审计通过、96个样本hash闭合为运行前置条件。12组均对齐，因此完成144条同站点同极化日期对的像素统计，每条使用65,536个共同有效像元；无指标因样本不足或常量数组而未定义。该统计的Pearson相关是两景空间像素值的相关性，主要混合稳定场景纹理、真实地表变化、配准残差和测量变化，**不能解释为斑点噪声之间的相关系数**。

- 72条VV日期对的空间Pearson r中位数为0.668，范围0.104–0.983；72条VH日期对中位数为0.819，范围0.242–0.990。
- 按站点计算四时相逐像素CV，再汇总站点内像素分位数：VV站点中位数的跨站中位数为0.294（范围0.241–0.428），VH为0.288（范围0.250–0.451）。归一化最大–最小范围也较大：站点中位数的跨站中位数分别为0.755和0.741。
- 单景90 m（9×9）邻域CV包含斑点、边缘、纹理和地理异质性。逐资产局部CV中位数再跨资产汇总的中位数为VV 0.592、VH 0.556；这些值不是speckle-only估计，也不能单独作为去斑质量指标。

中文图件最初因默认字体缺少中文字形而产生警告；失败记录保留在`l5_temporal_stability_figure_rerender_20261218_v1v_failure.json`，未读取统计CSV或生成图件。随后v1w绑定系统Noto TTC字体，仅从v1u CSV重绘两图，数值未重算或改变；完成后已视觉检查。[时序相关图](../../experiments/phase_l_robust_noisy_supervision_20261216/l5_temporal_stability_figure_rerender_20261218_v1w/temporal_correlation_by_group.png)、[局部异质性图](../../experiments/phase_l_robust_noisy_supervision_20261216/l5_temporal_stability_figure_rerender_20261218_v1w/local_heterogeneity_by_group.png)。

### 阶段边界与下一步

这批数据通过来源、空间独立性、基本地表类别多样性、RTC值域/有效像元和同组像素网格资格检查，足以支持后续预先冻结的**探索性真实域受控恢复试验设计**。时序相关与CV统计不能识别噪声相关或分离真实变化；没有clean reference，故尚无恢复质量结论。尚未启动真实SAR模型训练或模型评价；需要另行冻结真实数据输入/目标构造、地理组角色、退化算子、对照与参考语义匹配的指标协议。test、evaluation_l4、l6_evaluation、stress仍未访问。


## 82. L5探索性训练/开发地理组角色冻结（2026-12-18）

在启动任何真实RTC模型训练前，冻结了[v1x地理组角色协议](../../protocols/phase_l/phase_l_l5_real_data_group_roles_v1x.json)，并从采集manifest与独立审计生成[角色manifest](../../experiments/phase_l_robust_noisy_supervision_20261216/l5_real_data_group_roles_20261218_v1x/group_role_manifest.json)。协议以candidate_id为单位整体分配四日期和VV/VH：8组/64资产进入`exploratory_train`，4组/32资产进入`exploratory_development`；两个角色互斥、覆盖全部12组并绑定全部96个样本hash。

这不是未触碰留出集：全部12组已因数据资格与时序探索读取像元。因此后续train/development分离仅用于避免同一地理组跨训练/选择，所有模型观察仍属已访问面板的探索性结果；没有test、confirmation、evaluation或stress角色，也没有开始训练。产生角色manifest的脚本只读取协议、采集/审计manifest及hash字符串，不打开NPZ像元。

补充发现，96个窗口manifest记录的最大有效RTC值为1,191.6078，69/96窗口至少一个像元大于1；窗口中位数的中位数为0.08962。线性强度域具有明显长尾，后续训练需在训练前冻结一个跨组统一的线性尺度，不得逐图拉伸或裁剪，并需在辐射误差分析中单独检查亮点的影响。当前还没有冻结退化算子、目标构造或模型指标协议，也未开始真实域模型运行。

## 83. L5线性尺度与真实RTC探索screen冻结（2026-12-18）

L5训练前先冻结了[v1y训练尺度与target构造协议](../../protocols/phase_l/phase_l_l5_train_scale_target_construction_v1y.json)。在角色清单冻结后，校准器只读取8个探索训练地理组的64项RTC资产；VV、VH分别汇总各32项资产、每项65,536个有效像元（每极化2,097,152个值），以各自训练池化分布的p99.9作为固定线性尺度。实测VV尺度为42.8465253296（p50 0.2096344754），VH为8.0397956743（p50 0.04737263545）。4个开发组资产只检查元数据，开发像元读取数为0；不逐图归一化、不裁剪尾部，超出训练尺度的数值仍保留。数值与输入hash见[校准manifest](../../experiments/phase_l_robust_noisy_supervision_20261216/l5_global_scale_calibration_20261218_v1y/calibration_manifest.json)。

随后在任何L5模型训练前冻结[v1z真实RTC screen协议](../../protocols/phase_l/phase_l_l5_real_rtc_screen_v1z.json)并实现[runner](../../scripts/phase_l_l5_real_rtc_screen_v1z.py)。协议把10 m源RTC窗口的2×2线性强度面积均值定义为受控×2退化输入；这不是原生20 m采集产品。M1使用最近的其他日期作为训练伪目标，M3使用其余三日期等权均值，RRNS沿用已登记温度与epsilon，DN→SR两阶段均保持含噪监督。方法矩阵为Bicubic、Lee+Bicubic、EDSR-M1、EDSR-M3、EDSR-RRNS和DN→SR-M1；VV/VH分开训练，每stage 5,000步、batch64。所有最终checkpoint冻结后，才对4个开发组各做一次M3 noisy pseudo-target一致性评价，不以开发结果选模。12组此前都已读像元，因此这只是探索性group隔离；没有clean SAR reference，报告不能解释为干净恢复质量或噪声统计估计。

校准、目标构造、Lee baseline、patch平衡、CPU训练步和checkpoint不可覆盖等v1x/v1y/v1z定向测试共16项通过；三个脚本`py_compile`通过。由该协议导出的候选假设是：M3可能减小独立测量噪声引起的目标波动，但场景变化、残余配准和日期间相关噪声可能引入结构偏差；这一假设尚未由模型实验检验。

截至2026-12-18 13:39 CST，L2 clean控制20,000步完成；`m1_single_s20261219`耐久checkpoint为9,500/20,000、训练日志为9,500/20,000，其余6个noisy arm待串行运行。因L2仍占用GPU，v1z runner尚未启动。L2矩阵的test/evaluation/stress标记保持false。当前分区可用约21 GB；L2目录约9.4 MB。

## 84. L2 noisy M=1 臂完成并推进固定 M=2（2026-12-18）

按冻结的L2协议，`m1_single_s20261219`在RTX 3050 Laptop / CUDA上完成20,000/20,000 updates，batch64、seed20261219。run manifest记录elapsed 7,561.50秒、2.645 updates/s、peak allocated/reserved 488,560,128/878,706,688 bytes。best clean-development_l2 Selection为29.9586339891 dB（step4,500），step20,000 final Selection为29.0744060725 dB。相同cohort上的clean控制best为30.6747776344 dB（step7,500），故best-to-best描述性差值为−0.7161436453 dB。两者均是单seed、development_l2 checkpoint选择观察；不能作为多参考收益、独立泛化或阶段晋级结论。

完成后对该run独立复核：manifest/runtime均为complete且20,000 updates；best、last、resume checkpoint与manifest哈希一致；config、manifest与checkpoint-freeze哈希闭合；train log 201行（update 1及每100步至20,000），selection log 40行（每500步）；更新序列唯一递增、所有loss/gradient/learning-rate/elapsed及Selection PSNR有限。test_set_accessed/test_set_used均为false。未触碰evaluation、stress或test。

`matrix_status.json`将`m1_single_s20261219`加入completed_runs，并自动推进至`m2_fixed_s20261219`。截至2026-12-18 14:38 CST，M=2 fixed训练日志到step400/20,000，矩阵状态为running；其余5个noisy臂排队。L2总体比较与reference-draw梯度协方差诊断仍待八臂完成。


## 85. L2固定 M=2 臂完成并推进动态 M=2（2026-12-18）

按冻结配置，`m2_fixed_s20261219`在RTX 3050 Laptop / CUDA完成20,000/20,000 updates，EDSR-Joint、seed20261219、batch64。clean-development_l2 Selection最佳值为30.2675801367 dB（step7,500），step20,000 final为29.9045537785 dB；同一development cohort的clean控制best为30.6747776344 dB，故best-to-best差值为−0.4071974978 dB；相对noisy M=1 best 29.9586339891 dB高0.3089461476 dB。它们均为单seed、development checkpoint选择观察，不代表多参考普遍收益或阶段晋级。

run记录elapsed 6,690.62秒、吞吐2.989 updates/s、peak allocated/reserved 490,135,040/878,706,688 bytes。独立完整性审计通过：runtime/manifest为complete且20,000 updates；best/last/resume checkpoint、config、manifest和freeze哈希闭合；train log有201行、selection log有40行；步序唯一递增、数值有限；test flags为false。未访问evaluation、stress或test。

`matrix_status.json`现登记clean控制、M=1和M=2 fixed为完成臂，并自动运行`m2_dynamic_s20261219`。截至16:36:52，该臂manifest、train log与selection log到1,500/20,000 updates；M=4/M=8 fixed与dynamic四臂随后串行运行。L2八臂结束前不运行reference-draw梯度协方差诊断、L3或L5模型训练。


## 86. L2动态 M=2 臂完成并推进 M=4 fixed（2026-12-18）

`m2_dynamic_s20261219`按冻结配置完成20,000/20,000 updates（EDSR-Joint、seed20261219、batch64、RTX 3050 Laptop/CUDA）。clean-development_l2 Selection best为30.5667045340 dB（step7,500），final为30.5068345293 dB（step20,000）；相同development cohort的clean控制best为30.6747776344 dB，故best-to-best描述性差值为−0.1080731004 dB。相对M=1 best为+0.6080705449 dB、相对M=2 fixed best为+0.2991243973 dB。这些是单seed、开发集checkpoint选择观察，不代表多参考的普遍收益、独立泛化或阶段晋级。

run记录elapsed 6,694.47秒、throughput 2.9875 updates/s、peak allocated/reserved 491,709,952/880,803,840 bytes。独立完整性审计通过，见[审计JSON](../../experiments/phase_l_robust_noisy_supervision_20261216/l2_multireference_seed20261219_u20000_b64_v1/runs/m2_dynamic_s20261219/integrity_audit_20261218.json)：runtime/manifest为complete且20,000步；config、manifest、best/last/resume checkpoint及12项源码SHA256闭合；train log 201行、selection log 40行，序列唯一递增且指标有限；test/evaluation/stress flags均为false。

`matrix_status.json`登记clean控制、M=1、M=2 fixed/dynamic四臂完成，并自动启动`m4_fixed_s20261219`。截至18:22:18，该臂train log到400/20,000；selection log、完整manifest和runtime尚未产生。其后尚有M=4 dynamic与M=8 fixed/dynamic三臂。L2全部完成前不运行reference-draw梯度协方差诊断、L3或L5模型训练，evaluation、stress及test继续封存。


## 87. L2固定 M=4 臂完成并推进动态 M=4（2026-12-18）

`m4_fixed_s20261219`按冻结配置完成20,000/20,000 updates（EDSR-Joint、seed20261219、batch64、RTX 3050 Laptop/CUDA）。clean-development_l2 Selection最佳值为30.4935364425 dB（step7,500），final值为30.3330762610 dB（step20,000）；同一development cohort的clean控制best为30.6747776344 dB，best-to-best描述性差值为−0.1812411919 dB。该单seed、开发集checkpoint选择观察不代表普遍效应、独立泛化或阶段晋级。

run记录elapsed 6,722.83秒、throughput 2.97494 updates/s、peak allocated/reserved 493,284,864/882,900,992 bytes。独立完整性审计通过：runtime/manifest complete且20,000步；config、input fingerprint、manifest、freeze、best/last/resume checkpoint及源码哈希闭合；train log 201行、selection log 40行，序列唯一递增且数值有限；test/evaluation/stress flags为false。见[审计JSON](../../experiments/phase_l_robust_noisy_supervision_20261216/l2_multireference_seed20261219_u20000_b64_v1/runs/m4_fixed_s20261219/integrity_audit_20261218.json)。

`matrix_status.json`登记五臂完成并自动启动`m4_dynamic_s20261219`。截至20:17，该臂train log到800/20,000，manifest与selection log到500/20,000；随后尚有M=8 fixed与dynamic两臂。L2全部完成前不运行reference-draw梯度协方差诊断、L3或L5模型训练，evaluation、stress、test继续封存。


## 88. L2动态 M=4 臂完成并推进 M=8 fixed（2026-12-18）

`m4_dynamic_s20261219`按冻结配置完成20,000/20,000 updates（EDSR-Joint、seed20261219、batch64、RTX 3050 Laptop/CUDA）。clean-development_l2 Selection最佳值为30.5909923017 dB（step7,500），final值为30.4907661155 dB（step20,000）；相同cohort clean控制best为30.6747776344 dB，best-to-best描述性差值为−0.0837853327 dB。相较M=4 fixed best 30.4935364425 dB高0.0974558592 dB。上述差异是单seed开发集checkpoint选择观察，不代表可靠的动态参考增益、独立泛化或阶段晋级。

run记录elapsed 6,721.08秒、throughput 2.97571 updates/s、peak allocated/reserved 493,284,864/882,900,992 bytes。独立完整性审计通过：runtime/manifest complete且20,000步；config、input fingerprint、manifest、freeze、best/last/resume checkpoint及源码哈希闭合；train log 201行、selection log 40行，序列唯一递增且数值有限；test/evaluation/stress flags为false。见[审计JSON](../../experiments/phase_l_robust_noisy_supervision_20261216/l2_multireference_seed20261219_u20000_b64_v1/runs/m4_dynamic_s20261219/integrity_audit_20261218.json)。

`matrix_status.json`登记六臂完成并自动启动`m8_fixed_s20261219`。截至22:06，该臂train log到300/20,000，manifest与selection log尚未生成；其后尚有M=8 dynamic。L2全部完成前不运行reference-draw梯度协方差诊断、L3或L5模型训练，evaluation、stress、test继续封存。


## 89. L2 固定 M=8 臂完成并推进动态 M=8（2026-12-19）

`m8_fixed_s20261219`按冻结配置完成20,000/20,000 updates（EDSR-Joint、seed20261219、batch64、RTX 3050 Laptop/CUDA）。clean-development_l2 Selection最佳值为30.5655648261 dB（step7,500），final值为30.4743661135 dB（step20,000）；相同cohort的clean控制best为30.6747776344 dB，best-to-best描述性差值为−0.1092128083 dB。该结果是单seed开发集checkpoint选择观察，不支持普遍收益、独立泛化或阶段晋级。

run记录elapsed 6,871.84秒、throughput 2.91043 updates/s、peak allocated/reserved 493,284,864/882,900,992 bytes。独立完整性审计通过：runtime/manifest complete且20,000步；config、input fingerprint、manifest、freeze、best/last/resume checkpoint及12项源码哈希闭合；train log 201行、Selection log 40行，步序唯一递增且数值有限；test/evaluation/stress flags为false。证据见[审计JSON](../../experiments/phase_l_robust_noisy_supervision_20261216/l2_multireference_seed20261219_u20000_b64_v1/runs/m8_fixed_s20261219/integrity_audit_20261219.json)。

`matrix_status.json`登记七臂完成并自动启动`m8_dynamic_s20261219`；截至2026-12-19 00:03，该臂manifest、train log和Selection到500/20,000 updates，Selection PSNR为28.3366341 dB。L2全部八臂完成后才执行reference-draw梯度协方差诊断并审阅L3前置证据；evaluation、stress和test继续封存。


## 90. L2 动态 M=8 训练进度（2026-12-19 00:12）

`m8_dynamic_s20261219`仍在L2唯一串行矩阵中运行。最新训练日志到2,200/20,000 updates；manifest耐久进度与Selection日志到2,000/20,000。`clean_development_l2` Selection PSNR为29.7527956 dB（step2,000）。日志仍在持续追加；本进度不构成方法比较结论或阶段晋级。

矩阵仍为7/8臂完成。test、L4 evaluation、L6 evaluation和stress访问标记均为false；L2完成前不启动梯度协方差诊断、L3或L5模型训练。


## 91. L2 动态 M=8 达到 3,000 步（2026-12-19 00:16）

`m8_dynamic_s20261219`的train log、manifest与Selection均到3,000/20,000 updates；`clean_development_l2` Selection PSNR为29.8134776 dB。L2仍为7/8臂完成，run保持冻结配置与batch64。

此处只记录开发训练进度；test、L4/L6 evaluation与stress访问标记均为false。L2完成后才执行冻结的reference-draw梯度协方差诊断及后续门槛审阅。


## 92. L2 动态 M=8 达到 4,000 步（2026-12-19 00:22）

`m8_dynamic_s20261219`的train log、manifest与Selection均到4,000/20,000 updates；step4,000 `clean_development_l2` Selection PSNR为30.1344169 dB。L2矩阵仍为7/8臂完成。

该记录属于development训练与checkpoint选择；test、L4/L6 evaluation和stress仍未访问。run继续按冻结配置、batch64和原串行队列运行。


## 93. L2 动态 M=8 达到 5,000 步（2026-12-19 00:28）

`m8_dynamic_s20261219`的train log、manifest与Selection均到5,000/20,000 updates。step5,000 `clean_development_l2` Selection PSNR为30.0321650 dB；step4,500记录为30.3193156 dB。该检查点指标有波动，当前不作单调收敛或比较结论。

L2矩阵仍为7/8臂完成。test、L4/L6 evaluation与stress未访问；训练继续遵守冻结配置、batch64与串行GPU队列。


## 94. L2 动态 M=8 达到 6,000 步（2026-12-19 00:36）

`m8_dynamic_s20261219`的manifest与Selection到6,000/20,000 updates，step6,000 `clean_development_l2` Selection PSNR为30.4344565 dB；训练日志已追加到6,400/20,000。耐久状态与最新训练行分开记录。

L2矩阵仍为7/8臂完成。test、L4/L6 evaluation与stress未访问；后续训练与分析仍等待该矩阵完成及冻结梯度诊断。


## 95. L2 动态 M=8 达到 8,000 步（2026-12-19 00:45）

`m8_dynamic_s20261219`的train log、manifest与Selection均到8,000/20,000 updates。step8,000 `clean_development_l2` Selection PSNR为30.5005542 dB；当前记录中最高为step7,500的30.5628733 dB。L2矩阵仍为7/8臂完成。

以上为单seed development过程观测；test、L4/L6 evaluation和stress继续封存，其他依赖运行等待L2完成。


## 96. L2 动态 M=8 达到 10,000 步（2026-12-19 00:57）

`m8_dynamic_s20261219`的train log、manifest与Selection均到10,000/20,000 updates。step10,000 `clean_development_l2` Selection PSNR为30.4312110 dB；当前记录中最高值为step7,500的30.5628733 dB。L2矩阵仍为7/8臂完成。

该单seed development轨迹不构成阶段晋级；test、L4/L6 evaluation与stress继续封存。


## 97. L2 动态 M=8 达到 12,000 步（2026-12-19 01:08）

`m8_dynamic_s20261219`的train log、manifest与Selection均到12,000/20,000 updates。step12,000 `clean_development_l2` Selection PSNR为30.4932361 dB；当前最高为step11,000的30.5670677 dB。L2仍为7/8臂完成。

该单seed development轨迹不构成晋级结论。test、L4/L6 evaluation与stress仍未访问。


## 98. L2 动态 M=8 达到 14,000 步（2026-12-19 01:19）

`m8_dynamic_s20261219`的train log、manifest与Selection均到14,000/20,000 updates。step14,000 `clean_development_l2` Selection PSNR为30.5186961 dB；当前最高仍为step11,000的30.5670677 dB。L2矩阵保持7/8臂完成。

本记录只描述单seed development过程；test、L4/L6 evaluation和stress继续封存。


## 99. L2 动态 M=8 达到 15,000 步（2026-12-19 01:25）

`m8_dynamic_s20261219`的train log、manifest与Selection均到15,000/20,000 updates。step15,000 `clean_development_l2` Selection PSNR为30.4919547 dB；当前最高仍为step11,000的30.5670677 dB。L2矩阵仍为7/8臂完成。

该数值属于单seed development轨迹；test、L4/L6 evaluation与stress继续封存。


## 100. L2 动态 M=8 达到 16,000 步（2026-12-19 01:31）

`m8_dynamic_s20261219`的train log、manifest与Selection均到16,000/20,000 updates。step16,000 `clean_development_l2` Selection PSNR为30.5280857 dB；当前最高记录为step11,000的30.5670677 dB。L2矩阵仍为7/8臂完成。

以上为development过程记录，不构成阶段晋级；test、L4/L6 evaluation与stress仍未访问。


## 101. L2 动态 M=8 达到 18,000 步（2026-12-19 01:42）

`m8_dynamic_s20261219`的train log、manifest与Selection均到18,000/20,000 updates。step18,000 `clean_development_l2` Selection PSNR为30.4974046 dB；当前最高记录仍为step11,000的30.5670677 dB。L2矩阵仍为7/8臂完成。

该单seed development轨迹不构成阶段晋级；test、L4/L6 evaluation与stress仍未访问。

## 102. 完成 L2 八臂矩阵与 reference-draw 梯度诊断（2026-12-19 02:09）

`m8_dynamic_s20261219`完成20,000/20,000 updates。clean-development_l2 Selection best/final为30.5670677/30.5004034 dB（best step11,000），相同cohort clean控制best为30.6747776 dB，描述性best-to-best差值−0.1077100 dB。该run独立完整性审计全项通过：201行训练日志、40行Selection、配置/input/checkpoint/source哈希闭合；test/evaluation/stress flags均false。审计见[M8 dynamic审计JSON](../../experiments/phase_l_robust_noisy_supervision_20261216/l2_multireference_seed20261219_u20000_b64_v1/runs/m8_dynamic_s20261219/integrity_audit_20261219.json)。

冻结的reference-draw诊断使用同一32个train group、每臂64次抽样、CUDA FP32和各arm的best checkpoint。梯度协方差迹：clean固定目标1.518e-19（数值重复对照）；noisy M=1为7.095e-6；M=2 fixed/dynamic为3.043e-6/2.642e-6；M=4 fixed/dynamic为8.712e-7/8.912e-7；M=8 fixed/dynamic为1.845e-17/1.475e-17。M=8抽样包含完整8-reference bank，因此迹值接近数值零符合设计预期。它只隔离固定batch与固定模型下reference draw导致的梯度差异；不同arm checkpoint不同，不能把跨臂梯度迹差异单独解释为M的因果效应，也不代表完整训练梯度噪声。结果见[诊断JSON](../../experiments/phase_l_robust_noisy_supervision_20261216/l2_multireference_seed20261219_u20000_b64_v1/gradient_variance_20261219.json)，环境与代码哈希见[运行溯源](../../experiments/phase_l_robust_noisy_supervision_20261216/l2_multireference_seed20261219_u20000_b64_v1/gradient_variance_provenance_20261219.json)。

诊断首轮暴露出脚本未解包PhaseKOutput的问题；最小修复在`phase_l_gradient_variance.py`读取`.prediction`，`py_compile`通过，随后同配置重跑成功。失败记录保存在[诊断失败日志](../../experiments/phase_l_robust_noisy_supervision_20261216/l2_multireference_seed20261219_u20000_b64_v1/gradient_variance_failure_20261219.log)。L2各臂和诊断仍只构成单seed development证据，不触发自动晋级；当前按冻结协议进入L3目标偏差审计。


## 103. 完成 L3 RRNS target-bias audit（2026-12-19 02:17）

冻结协议`phase-l-l3-rrns-model-screen-v1`的target audit已在1,024个训练组完成，共6方法、6,144条逐组记录。独立完整性复核确认protocol/source/output哈希闭合；每种方法覆盖相同1,024组且指标有限；train input_lr与8-reference HR bank哈希和L2数据manifest一致；test、evaluation_l4、L6 evaluation与stress未访问。材料见[target audit manifest](../../experiments/phase_l_robust_noisy_supervision_20261216/l3_target_audit_20261219_v1/target_audit_manifest.json)、[汇总JSON](../../experiments/phase_l_robust_noisy_supervision_20261216/l3_target_audit_20261219_v1/target_summary.json)和[逐组CSV](../../experiments/phase_l_robust_noisy_supervision_20261216/l3_target_audit_20261219_v1/target_metrics_per_group.csv)。

与合成clean HR相比，单一含噪参考目标近乎无偏（bias −2.11e-5），pooled MSE/variance为0.021289。八参考等权均值bias −3.54e-6、MSE 0.002660；像素中位数bias −0.035013、MSE 0.004900；RRNS权重bias −0.033577、MSE 0.005080。RRNS+mask全像素target与RRNS相同；mask排除13.6614%像素、保留86.3386% loss像素，保留区MSE 0.004754，不能与全像素MSE作同域直接比较。Oracle bias −3.54e-6、MSE 0.002660，但`inference_available=false`。

目标审计没有改变冻结矩阵；其结果表明权重/稳健统计目标存在负bias和较高全像素MSE，正是L3模型screen需要检验的训练后果。按冻结协议继续六臂EDSR-Joint开发筛选；结果仅作探索，不自动晋级L4/L6。


## 104. 启动 L3 RRNS 六臂 GPU 模型筛选（2026-12-19 02:30）

L3 target-bias audit和L2八臂前置审阅完成后，按冻结协议启动唯一六臂screen：EDSR-Joint、seed20261220、每臂5,000 updates、batch64、固定`development_l3`选择角色。执行环境为Python 3.13.7、PyTorch 2.8.0+cu128、CUDA 12.8、单张RTX 3050 Laptop GPU（4,096 MiB）；启动前CUDA预检通过。运行目录为`experiments/phase_l_robust_noisy_supervision_20261216/l3_rrns_screen_seed20261220_u5000_b64_v1/`。

截至本记录，首臂`l3_a_single_s20261220`的训练日志到step850/5,000，已写入step500的clean-development Selection记录28.8814268 dB；该值仅为过程状态，不作方法比较。训练观察到GPU利用率100%、显存占用约1,389 MiB。矩阵仍在运行，checkpoint与最终评价尚未完成；test、evaluation_l4、L6 evaluation及stress均未访问。按冻结六臂顺序串行运行，不因中间Selection调整配置、方法或预算。


## 105. L3 首臂达到 2,000 步（2026-12-19 02:39）

`l3_a_single_s20261220`训练日志到2,250/5,000 updates，Selection日志到step2,000；step2,000 clean-development_l3 PSNR为29.8702809 dB。进程仍正常运行，最近读取时GPU利用率100%、显存1,644/4,096 MiB。该单臂中途值仅作进度记录；其余五臂及best/final完整评价尚未完成。保护角色未访问，保持冻结配置与串行队列。


## 106. L3 首臂达到 3,000 步（2026-12-19 02:43）

`l3_a_single_s20261220`训练日志到3,100/5,000 updates，step3,000 clean-development_l3 Selection PSNR为30.1429538 dB。GPU训练进程仍为唯一模型计算进程（桌面进程除外），其显存占用约926 MiB；训练保持单进程、串行队列。该中途值仅作进度记录，不作方法排序。其余五臂、best/final逐组评价与bootstrap尚未运行；保护角色未访问。


## 107. L3 首臂达到 4,000 步（2026-12-19 02:49）

`l3_a_single_s20261220`训练日志到4,050/5,000 updates，step4,000 clean-development_l3 Selection PSNR为30.1952646 dB。该进度仅供运行监控；run尚未完成，best/final checkpoint审计与六臂逐组统计未开始，保护角色未访问。


## 108. L3-A 完成审计并推进 L3-B（2026-12-19 02:58）

L3-A `l3_a_single_s20261220`完成冻结5,000 updates，best/final均在step5,000，clean-development_l3 Selection PSNR为30.1965352 dB；elapsed 1,692.19秒、吞吐2.9548 updates/s、峰值allocated/reserved 486,985,216/876,609,536 bytes。独立完整性审计通过，101行训练日志、10行Selection日志均唯一递增且数值有限；config、manifest/freeze、input、源码和best/last/resume checkpoint哈希闭合。审计见[完整性JSON](../../experiments/phase_l_robust_noisy_supervision_20261216/l3_rrns_screen_seed20261220_u5000_b64_v1/runs/l3_a_single_s20261220/integrity_audit.json)。

runner已按冻结顺序启动L3-B `l3_b_equal_s20261220`；截至本记录训练日志到650/5,000，step500 Selection为28.84523696 dB。该值仅为过程记录。矩阵1/6臂完成；test/evaluation/stress未访问。


## 109. 冻结 L3 best/final 逐组分析并记录 L3-B 进度（2026-12-19 03:05）

在读取任何L3 per-group评价结果前，冻结[分析补充协议](../../protocols/phase_l/phase_l_l3_analysis_addendum_v1.json)，绑定原L3协议SHA `e229469ddec2dc24de2ef8b6d0b12a0c542c97a4ca1e1d20fda85fef1cfbb9cf`。分析固定使用development_l3全部256组，对六臂best及final checkpoint分别调用统一`evaluate_frozen_model`，输出逐组全指标、有限/缺失计数，并按2000次group bootstrap报告候选相对L3-A/L3-B的mean与median PSNR差值95% percentile interval；不设晋级门槛。最终checkpoint通过manifest绑定的last.pt SHA及只读硬链接评价视图加载。脚本[`phase_l_l3_analysis.py`](../../scripts/phase_l_l3_analysis.py)已通过`py_compile`，当前SHA `d55ac962f545908d98aaf5f2a5c538f4d4b1afc0dc94e26822d8599b00bd0c79`。

截至本记录，L3-A已完成且完整性审计PASS；L3-B训练日志到2,000/5,000，step2,000 Selection为30.0009308 dB。矩阵1/6臂完成；test、evaluation_l4、L6 evaluation与stress仍未访问。


## 110. L3-B 达到 3,000 步（2026-12-19 03:11）

L3-B `l3_b_equal_s20261220`训练日志到3,000/5,000 updates；step3,000 clean-development_l3 Selection PSNR为30.1893565 dB。run保持冻结学习率日程与batch64；best/final逐组评价仍等待六臂全部完成。


## 111. L3-B 达到 4,000 步（2026-12-19 03:17）

L3-B `l3_b_equal_s20261220`训练日志到4,050/5,000 updates；step4,000 clean-development_l3 Selection PSNR为30.3313593 dB。该值仅为筛选中途观察；矩阵仍按共同预算运行，best/final逐组评价尚未开始。


## 112. L3-B 完成并推进 L3-C（2026-12-19 03:35 CST）

L3-B `l3_b_equal_s20261220`按冻结配置完成5,000 updates，final clean-development_l3 Selection PSNR为30.3326805 dB。L3-B独立完整性审计为PASS；L3-A同样完成5,000步并审计PASS。该Selection为单seed development筛选观察，不作晋级结论。

L3-C `l3_c_median_s20261220`训练日志当前到2,000/5,000步，损失和梯度记录有限。六臂矩阵仍按预定顺序串行运行；逐组best/final评价尚未开始。test、evaluation_l4、L6 evaluation与stress未访问。


## 113. L3-C 完成审计并推进 L3-D（2026-12-19 03:52 CST）

L3-C `l3_c_median_s20261220`按冻结配置完成5,000 updates，final clean-development_l3 Selection PSNR为26.1905395 dB；独立完整性审计PASS。L3-A/B/C目前均完成并通过各自完整性审计；A/B/C final Selection分别为30.1965352/30.3326805/26.1905395 dB。数值属于单seed development筛选轨迹；C与A/B之间的差异暂不作机制归因，待六臂best/final逐组配对分析。

runner已顺序启动L3-D `l3_d_rrns_s20261220`，训练日志到350/5,000步。test、evaluation_l4、L6 evaluation与stress未访问。


## 114. L3-D 达到 2,850 步（2026-12-19 04:07 CST）

L3-D `l3_d_rrns_s20261220`训练日志当前到2,850/5,000 updates；训练loss与梯度日志为有限值。L3-A/B/C已完成且完整性审计PASS；C final clean-development_l3 Selection 26.1905395 dB仍只作筛选过程记录。L3六臂矩阵继续串行，尚未启动冻结的逐组best/final配对分析；保护队列未访问。


## 115. L3-D 完成审计并推进 L3-E（2026-12-19 04:20 CST）

L3-D `l3_d_rrns_s20261220`按冻结配置完成5,000 updates，final clean-development_l3 Selection PSNR为26.3920542 dB；独立完整性审计PASS。L3-A/B/C/D目前均完成且审计PASS；各臂final Selection为30.1965352/30.3326805/26.1905395/26.3920542 dB。均为单seed development筛选记录；C、D值及其相对差异不作机制归因，待六臂best/final逐组配对分析。

runner已顺序启动L3-E `l3_e_rrns_mask_s20261220`，训练日志到300/5,000步。test、evaluation_l4、L6 evaluation与stress未访问。


## 116. L3-E 达到 2,500 步（2026-12-19 04:33 CST）

L3-E `l3_e_rrns_mask_s20261220`训练日志当前到2,500/5,000 updates，loss与梯度记录有限。L3-A/B/C/D已完成且独立完整性审计PASS；各臂final clean-development_l3 Selection为30.1965352/30.3326805/26.1905395/26.3920542 dB。全部数值仅为单seed development筛选观察；六臂best/final逐组评价尚未开始。保护队列仍未访问。


## 117. L3-E 完成审计并推进 L3-F（2026-12-19 04:47 CST）

L3-E `l3_e_rrns_mask_s20261220`按冻结配置完成5,000 updates，final clean-development_l3 Selection PSNR为26.5089328 dB；独立完整性审计PASS。L3-A/B/C/D/E均已完成且审计PASS；final Selection为30.1965352/30.3326805/26.1905395/26.3920542/26.5089328 dB。E使用可靠性加权与变化区域mask训练，loss有效覆盖与其他臂不同；该单seed筛选值不单独支持优劣归因，待预冻结逐组分析。

runner已按顺序启动L3-F `l3_f_oracle_s20261220`，训练日志到200/5,000步。oracle臂仅机制诊断，不代表推理可用。test、evaluation_l4、L6 evaluation与stress未访问。


## 118. L3六臂完成及分析入口修订（2026-12-19 05:17 CST）

L3-A–F均按冻结配置完成5,000 updates，六臂独立完整性审计全PASS；matrix_status为complete，test_set_accessed/test_set_used均false。final clean-development_l3 Selection依次为30.1965352/30.3326805/26.1905395/26.3920542/26.5089328/30.3071252 dB。它们是单seed development筛选观察；E采用masked-loss，F是不可推理oracle，不用这些数值作泛化结论。

首次执行逐组分析时，脚本把runner输出的list根节点`matrix_results.json`传给只接受object的读取函数，在构建development数组、加载模型权重或评价任何样本前失败；未生成分析目录或per-group输出。失败记录为[analysis attempt 01](../../experiments/phase_l_robust_noisy_supervision_20261216/l3_rrns_screen_seed20261220_u5000_b64_v1/analysis_attempt_01_failure.json)。现已冻结[分析补充v1a](../../protocols/phase_l/phase_l_l3_analysis_addendum_v1a.json)，仅修正list JSON读取，保持256个development_l3 group、六臂best/final、统一evaluator、2,000次按group bootstrap及封存角色不变；修复脚本py_compile通过。分析尚待以唯一新输出目录运行。


## 119. L3 v1a 逐组评价与配对分析结果（2026-12-19 05:17 CST）

v1a冻结分析完整完成：六臂best/final共12次模型评价，每次覆盖全部256个`development_l3` group；主`model_psnr_db`每次均256/256有限。结构/辐射指标按适用性保留有限/缺失计数（例如L3-A best的homogeneous residual std为173/256，edge position error为219/256），没有按方法静默删除样本。2,000次group bootstrap按v1a固定seed=20261220执行，输出20个配对项。分析manifest状态complete，test/evaluation_l4/L6 evaluation/stress访问与使用标记均false；首次脚本读取失败的记录仍保留。

| 方法 | final clean-development_l3 mean PSNR (dB) | 相对L3-A final mean差（95% group-bootstrap CI） |
|---|---:|---:|
| L3-A single reference | 30.1965 | 参照 |
| L3-B equal 8-reference mean | 30.3327 | +0.1361 [+0.1123, +0.1626] |
| L3-C pixel median | 26.1905 | −4.0060 [−4.4041, −3.6095] |
| L3-D RRNS | 26.3921 | −3.8045 [−4.2079, −3.4449] |
| L3-E RRNS + change mask | 26.5089 | −3.6876 [−4.0743, −3.3138] |
| L3-F oracle diagnostic | 30.3071 | +0.1106 [+0.0849, +0.1364] |

L3-B相对A的median paired PSNR差为+0.0821 dB，95%区间[+0.0653,+0.1016]；best checkpoint结果方向一致（mean差+0.1361 dB，区间[+0.1128,+0.1648]）。L3-F相对L3-B final mean差−0.0256 dB，95%区间[−0.0356,−0.0156]，且oracle推理不可用。C/D/E相对A的大幅下降与目标构造审计发现的negative bias方向相符，但该单seed screen不能隔离因果机制；E的mask改变了有效监督区域，跨臂PSNR差也需结合该目标语义解释。

以上bootstrap按group估计当前development cohort内的配对波动；由于同一`development_l3`已用于best checkpoint选择，区间不消除模型选择偏差，也不代表独立泛化或阶段晋级证据。L3 screen不自动晋级；保留其观察，按冻结计划进入L4退化与参考污染机制筛选。完整数据见[analysis manifest](../../experiments/phase_l_robust_noisy_supervision_20261216/l3_rrns_model_screen_analysis_seed20261220_v1a/analysis_manifest.json)、[metric summary](../../experiments/phase_l_robust_noisy_supervision_20261216/l3_rrns_model_screen_analysis_seed20261220_v1a/metric_summary.csv)、[paired bootstrap](../../experiments/phase_l_robust_noisy_supervision_20261216/l3_rrns_model_screen_analysis_seed20261220_v1a/paired_bootstrap.csv)。


## 120. 启动 L4 v3 单因素 GPU screen（2026-12-19 05:27 CST）

L3 v1a配对分析后按研究路线进入L4。v3协议SHA `c32105da17ebaab46ce80364ae3c488324e6e6c97a94216e8030487065066031`，v3a组合补充SHA `95bcf464ab221b279681d291127f66be8991e3657a141002f9acb2089c6e3041`。

唯一run根目录为`experiments/phase_l_robust_noisy_supervision_20261216/l4_v3_single_factor_seed20261220_u10000_b64_v1/`。矩阵冻结为EDSR-Joint、seed20261220、固定anchor加8因素×random/conditioned/RRNS共25臂、每臂10,000 updates、batch64、LR 3e-4、AMP、CUDA单卡串行。启动GPU预检识别RTX 3050 Laptop 4 GiB，CUDA可见；项目分区可用约22.2 GB。固定anchor训练日志当前200/10,000步。单因素运行仅使用train与development_l4；evaluation_l4、L6 evaluation、stress和test均保持封存。


## 121. L4 固定 anchor 达到 8,500 步（2026-12-19 06:15 CST）

L4 v3单因素screen仍在唯一冻结run目录运行。`fixed_anchor_s20261220`训练日志到8,500/10,000 updates；最新loss为0.0036883、gradient norm为0.0052821，均为有限值。CUDA核验为RTX 3050 Laptop、4 GiB、利用率100%、显存占用约1.6 GiB；项目分区最近核验约21 GB可用。GPU余量未成为当前运行瓶颈，因此不改冻结batch64、更新数或单卡串行顺序。

矩阵状态仍为running，completed arms为空；anchor结束后继续八因素×三模式共24臂。运行只使用train与development_l4，`evaluation_l4`、L6 evaluation、stress和test访问标记均为false。按日志累计耗时外推，单因素矩阵约24小时，后续四臂组合训练另约8小时；这是当前吞吐估计，不是时长门槛。组合checkpoint和配置全部冻结前不访问`evaluation_l4`。


## 122. L4 固定 anchor 完成并进入 looks 随机退化臂（2026-12-19 06:25 CST）

`fixed_anchor_s20261220`完成10,000/10,000 updates，运行时状态complete；best checkpoint来自step8,500，Selection PSNR为30.5052281 dB。独立核验确认train log 101行（step1及100步间隔至10,000）、selection log 20行（每500步）、数值有限，配置与manifest、checkpoint freeze、best/last/resume checkpoint、12项训练源码hash、训练/开发数据指纹均闭合，test/evaluation/stress flags为false。

首轮审计器错误地把`selection_target_role`类别字段按数值解析，因而生成FAIL状态；原失败审计`integrity_audit.json`及SHA已保留。检查selection日志表头后确认该字段为`clean_development_l4_nominal_hr`且PSNR数值有限，修订的v1a审计`integrity_audit_v1a.json`通过。该失败来自独立核验脚本的字段类型处理，不是模型训练、数据或checkpoint失败，也没有修改任何run结果。runner现已按冻结顺序开始`random_looks_s20261220`，日志200/10,000步；L4保护评价和test仍封存。


## 123. L4 random looks 臂达到 2,300 步（2026-12-19 06:37 CST）

`random_looks_s20261220`训练日志到2,300/10,000 updates；step2,000 clean-development_l4 nominal Selection PSNR为29.3238137 dB，该值是训练过程状态，不用于跨臂比较、选因子或gate。step2,300 loss为0.0053692、gradient norm为0.0238856，均有限；运行累计约789秒。fixed anchor已完成并通过独立完整性审计v1a。单因素矩阵仍按固定顺序运行，`evaluation_l4`、L6 evaluation、stress与test访问标记均为false。


## 124. L4 random looks 臂达到 5,000 步（2026-12-19 06:53 CST）

`random_looks_s20261220`训练日志到5,000/10,000 updates；step5,000 clean-development_l4 nominal Selection PSNR为30.0500486 dB。该值只描述当前臂训练轨迹，不作臂间比较或因素筛选。该步train loss为0.0046531、gradient norm为0.0066227，均有限；累计耗时约1,716秒。fixed anchor独立审计v1a通过，当前臂继续按冻结预算运行；evaluation_l4、L6 evaluation、stress与test仍未访问。


## 125. L4 random looks 完成并通过独立审计（2026-12-19 07:23 CST）

`random_looks_s20261220`完成10,000 updates，耗时3,433.83秒；runtime记录best step9,000、best clean-development_l4 nominal Selection PSNR 30.222504 dB，终点step10,000为30.179803 dB。这些值只描述该单臂在既定development上的训练/选择过程，不用于因素排序或独立泛化结论。

独立完整性审计`integrity_audit_v1.json`通过：101行训练日志、20行Selection日志、步序与数值检查、manifest/config/freeze及best/last/resume checkpoint哈希、训练源码哈希、input fingerprint闭合；test、evaluation_l4、L6 evaluation与stress flags均false。matrix_status登记anchor与random looks两臂完成。runner现已启动`conditioned_looks_s20261220`，截至07:23日志到300/10,000步，当前loss和gradient有限。


## 126. L4 conditioned looks 完成并通过独立审计（2026-12-19 08:20 CST）

`conditioned_looks_s20261220`完成10,000 updates，耗时3,447.51秒；best step9,000、clean-development_l4 nominal Selection PSNR为30.227531 dB，终点step10,000为30.184540 dB。这些数值只描述本臂在既定development上的训练与checkpoint选择过程，不用于臂间因素筛选或独立泛化判断。

独立完整性审计`integrity_audit_v1.json`通过：101行训练日志、20行Selection日志、步序/数值检查、manifest/config/freeze及best/last/resume checkpoint哈希、12项训练源码哈希和input fingerprint闭合；test、evaluation_l4、L6 evaluation与stress flags均false。matrix_status登记fixed anchor、random looks与conditioned looks三臂完成。runner已启动`rrns_looks_s20261220`，截至08:20训练日志到200/10,000步。


## 127. L4 RRNS looks 训练推进过半（2026-12-19 08:51 CST）

`rrns_looks_s20261220`在冻结预算10,000步、batch64下推进至5,700步；当前训练日志中的loss与gradient均为有限值，运行仍在继续，完整性审计尚待训练结束后执行。此中间进度不提供跨因素比较或筛选证据。矩阵状态仍为running，已完成臂仍只有fixed anchor、random looks与conditioned looks。`evaluation_l4`、L6 evaluation、stress和test仍封存，访问/使用flags均为false。


## 128. L4 RRNS looks 训练达到80%预算（2026-12-19 09:04 CST）

`rrns_looks_s20261220`在冻结预算10,000步、batch64下推进至8,000步；当前训练日志的loss与gradient保持有限，运行仍在继续，checkpoint冻结及独立完整性审计待结束后执行。此中间进度不构成因素比较或筛选证据。矩阵仍为running，Evaluation、stress及test数据角色继续封存。


## 129. L4 RRNS looks 完成并通过独立审计（2026-12-19 09:19 CST）

`rrns_looks_s20261220`完成10,000 updates，best step5,000，clean-development_l4 nominal Selection PSNR为26.3129955 dB，耗时3,347.51秒；该数值只属单臂development记录，不与其他臂排序。独立完整性审计v1a的13项检查全通过：101行train log、20行Selection log、步序与数值有限性、config/manifest/freeze和三个checkpoint哈希、12项源码哈希、input fingerprint闭合，以及test/evaluation/stress封存状态。首轮checker误引用不存在的train-log字段`training_target_role`，错误留存于`integrity_audit_error_v1.json`；修正后审计为`integrity_audit_v1a.json`，未改训练产物。runner继续`random_psf_sigma_s20261220`，截至09:19为300/10,000步；`evaluation_l4`、L6、stress和test未访问。


## 130. L4 random PSF sigma 训练达到80%预算（2026-12-19 10:03 CST）

`random_psf_sigma_s20261220`在冻结的10,000 updates、batch64下达到8,000步；训练日志保持有限值。该臂未完成，尚无checkpoint freeze或独立审计；本记录仅用于运行连续性。L4已完成的四臂为fixed anchor、random/conditioned/RRNS looks，均有各自完整性审计；evaluation_l4、L6、stress和test仍封存。


## 131. L4 random PSF sigma 完成并通过独立审计（2026-12-19 10:16 CST）

`random_psf_sigma_s20261220`完成10,000 updates，best step9,000，clean-development_l4 nominal Selection PSNR为30.4998054 dB，耗时3,434.60秒。该值仅为单臂development选择记录，不用于跨臂结论。独立完整性审计v1的13项检查全通过：101行训练日志、20行Selection日志、步序与有限值、配置/manifest/freeze及三个checkpoint哈希、12项训练源码哈希、输入指纹闭合及test/evaluation/stress保护flags。runner继续`conditioned_psf_sigma_s20261220`，截至10:16为300/10,000步；矩阵已完成5/25臂，`evaluation_l4`、L6、stress和test未访问。


## 132. L4 conditioned PSF sigma 训练达到30%预算（2026-12-19 10:32 CST）

`conditioned_psf_sigma_s20261220`在冻结的10,000 updates、batch64下达到3,000步；训练日志值有限，尚未结束、冻结checkpoint或通过独立审计。L4已完成5/25臂；该进度仅作运行连续性记录，不作因素比较。evaluation_l4、L6、stress和test继续封存。


## 133. L4 conditioned PSF sigma 训练达到80%预算（2026-12-19 11:00 CST）

`conditioned_psf_sigma_s20261220`在冻结的10,000 updates、batch64下达到8,000步；日志值有限，run尚未完成，也尚无审计结论。矩阵已完成5/25臂。此记录只为连续性，evaluation_l4、L6、stress和test继续封存。


## 134. L4 conditioned PSF sigma 完成并通过独立审计（2026-12-19 11:13 CST）

`conditioned_psf_sigma_s20261220`完成10,000 updates，best step9,000，clean-development_l4 nominal Selection PSNR为30.4846168 dB，耗时3,449.59秒。结果仅属单臂development选择记录，不作跨因素比较。独立完整性审计v1的13项检查全通过：日志序列/数值有限性、config/manifest/freeze与checkpoint/source hash、input fingerprint闭合及test/evaluation/stress标记。runner继续`rrns_psf_sigma_s20261220`，截至11:13为300/10,000步；L4已完成6/25臂，evaluation_l4、L6、stress和test未访问。


## 135. L4 RRNS PSF sigma 训练达到半程（2026-12-19 11:40 CST）

`rrns_psf_sigma_s20261220`达到冻结10,000 updates预算的一半（5,000步）；当前日志值有限，run尚未完成或独立审计。L4仍有6/25臂完成，本中间记录不用于因素分析。`evaluation_l4`、L6 evaluation、stress和test继续封存。


## 136. L4 RRNS PSF sigma 完成并通过独立审计（2026-12-19 12:11 CST）

`rrns_psf_sigma_s20261220`完成冻结的10,000 updates；best step7,000，clean-development_l4 nominal Selection PSNR为26.4518904 dB，训练耗时3,347.39秒。独立审计v1b的13项检查全部通过：运行状态与预算、角色/因素、保护标记、矩阵登记、配置与manifest冻结哈希、checkpoint/source哈希、输入指纹闭合、train/selection日志序列和数值、runtime best与Selection记录一致。首轮审计器列名错误及v1a对manifest嵌套字段的错误假设均保留在错误记录中，v1b更正读取方式后通过；模型训练产物未变更。L4现完成7/25臂，runner已启动`random_intensity_scale_s20261220`，当前400/10,000步。本结果仅为单臂development记录，不用于臂间排序或晋级；`evaluation_l4`、L6 evaluation、stress和test继续封存。审计证据见[run目录](../../experiments/phase_l_robust_noisy_supervision_20261216/l4_v3_single_factor_seed20261220_u10000_b64_v1/runs/rrns_psf_sigma_s20261220/)。


## 137. L4 random intensity scale 完成并通过独立审计（2026-12-19 13:15 CST）

`random_intensity_scale_s20261220`完成冻结的10,000 updates；best step4,000，clean-development_l4 nominal Selection PSNR为26.3659994 dB，耗时3,792.51秒。运行峰值分配/保留显存为518,227,456/891,289,600 bytes。独立完整性审计v1的13项检查全部通过，包含运行状态与预算、身份/因素/角色、封存标记、矩阵登记、配置与manifest哈希、checkpoint/source哈希、输入指纹闭合、训练与selection日志序列及数值、runtime best一致性。此单臂结果只作development记录，不进行跨臂解释。L4现完成8/25臂；`conditioned_intensity_scale_s20261220`已按冻结次序启动，截至13:15为100/10,000步。`evaluation_l4`、L6 evaluation、stress和test继续封存。审计见[run目录](../../experiments/phase_l_robust_noisy_supervision_20261216/l4_v3_single_factor_seed20261220_u10000_b64_v1/runs/random_intensity_scale_s20261220/)。


## 138. 记录 L4 运行期间的共享 GPU 竞争（2026-12-19 13:42 CST）

只读设备查询显示RTX 3050 Laptop GPU利用率100%、显存2,590/4,096 MiB；Phase L L4 runner占用964 MiB，另外两个`train_d2a_r10_power.py` D1/D2 CUDA进程各占460 MiB。该观测与本轮L4后续臂吞吐下降同时出现。由于这些进程不属于当前已核实的Phase L run所有权，未予终止或修改；L4保持冻结batch64、单卡串行配置继续。此为资源状态观察，不影响训练协议或阶段裁决。


## 139. 更新 L4 conditioned intensity scale 中期进度（2026-12-19 14:05 CST）

`conditioned_intensity_scale_s20261220`推进至2,500/10,000 updates，训练指标数值有限，尚未完成。该run继续使用冻结的batch64与单卡串行配置；13:42 CST观察到RTX 3050利用率100%、显存2,590/4,096 MiB，包含L4及D1/D2 CUDA训练进程，详见决策日志D-2026-12-19-138。此中间点不作方法比较或因素筛选依据，`evaluation_l4`、L6 evaluation、stress与test仍封存。


## 140. L4 conditioned intensity scale 达到半程（2026-12-19 14:58 CST）

`conditioned_intensity_scale_s20261220`达到冻结训练预算的一半（5,000/10,000 updates）；loss、gradient_norm与learning_rate均有限。14:57 CST设备快照显示RTX 3050利用率100%、显存2,594/4,096 MiB，L4 runner占964 MiB、D1和D2两项CUDA训练各占462 MiB。共享GPU状态见决策日志D-2026-12-19-140；保持冻结配置并继续，不终止其他作业。矩阵8/25臂已完成；此半程记录不作模型比较或阶段晋级，`evaluation_l4`、L6、stress及test继续封存。


## 141. L4 conditioned intensity scale 完成并通过独立审计（2026-12-19 16:45 CST）

`conditioned_intensity_scale_s20261220`完成冻结的10,000 updates，best step5,000，clean-development_l4 nominal Selection PSNR为29.8813569546 dB，耗时12,630.17秒；峰值分配/保留显存为521,383,936/893,386,752 bytes。独立完整性审计v1的13项检查全部通过，包含CUDA运行状态、预算/身份/因素/角色、test/evaluation/stress标记、矩阵登记、配置/manifest/freeze/checkpoint/source哈希、输入指纹闭合、训练与selection日志序列和有限值及best选择一致性。该值仅属单臂development过程，不作跨臂推断。矩阵已完成9/25臂，`rrns_intensity_scale_s20261220`于16:45 CST约100/10,000步。L4 evaluation、L6 evaluation、stress和test继续封存。证据见[run目录](../../experiments/phase_l_robust_noisy_supervision_20261216/l4_v3_single_factor_seed20261220_u10000_b64_v1/runs/conditioned_intensity_scale_s20261220/)。

## 142. L4 RRNS intensity scale 训练至1,100步（2026-12-19 17:07 CST）

`rrns_intensity_scale_s20261220`推进至1,100/10,000 updates，训练elapsed 1,365.56秒；该步loss、gradient_norm和learning_rate均为有限值。矩阵仍完成9/25臂。16:57 CST GPU快照为RTX 3050 Laptop、100%利用率、2,598/4,096 MiB显存；L4进程使用968 MiB，两项其他CUDA训练各462 MiB。按冻结batch64与单卡串行协议继续；此中间进度不用于模型比较或筛选。L4 evaluation、L6 evaluation、stress及test继续封存。详见决策记录[D-2026-12-19-142](DECISION_LOG.md#d-2026-12-19-142--更新-rrns-intensity-scale-训练进度)。

## 143. L4 RRNS intensity scale 达到2,000步（2026-12-19 17:25 CST）

`rrns_intensity_scale_s20261220`达到冻结预算20%（2,000/10,000 updates），训练elapsed 2,493.50秒；该步loss、gradient_norm和learning_rate均为有限值。矩阵仍完成9/25臂。继续冻结batch64与单卡队列；当前进度不作方法比较或因素筛选依据。L4 evaluation、L6 evaluation、stress及test继续封存。详见决策记录[D-2026-12-19-143](DECISION_LOG.md#d-2026-12-19-143--更新-rrns-intensity-scale-半程进度)。

## 144. L4 RRNS intensity scale 达到25%预算（2026-12-19 17:35 CST）

`rrns_intensity_scale_s20261220`推进至2,500/10,000 updates，累计elapsed 3,124.89秒；该步loss、gradient_norm和learning_rate均为有限值。矩阵仍完成9/25臂。保持冻结设置继续；本中间点不作因素筛选或晋级。evaluation_l4、L6 evaluation、stress及test继续封存。详见决策记录[D-2026-12-19-144](DECISION_LOG.md#d-2026-12-19-144--rrns-intensity-scale-达到25预算)。

## 145. L4 RRNS intensity scale 达到30%预算（2026-12-19 17:45 CST）

`rrns_intensity_scale_s20261220`推进至3,000/10,000 updates，训练elapsed 3,755.96秒；本步loss、gradient_norm和learning_rate均为有限值。L4矩阵仍完成9/25臂。保持冻结设置继续，本中间点不作因素筛选或晋级。evaluation_l4、L6 evaluation、stress及test继续封存。详见决策记录[D-2026-12-19-145](DECISION_LOG.md#d-2026-12-19-145--rrns-intensity-scale-达到30预算)。

## 146. L4 RRNS intensity scale 达到35%预算（2026-12-19 17:56 CST）

`rrns_intensity_scale_s20261220`推进至3,500/10,000 updates，训练elapsed 4,386.50秒；本步loss、gradient_norm和learning_rate均为有限值。L4矩阵仍完成9/25臂。保持冻结设置继续，本中间点不作因素筛选或晋级。evaluation_l4、L6 evaluation、stress及test继续封存。详见决策记录[D-2026-12-19-146](DECISION_LOG.md#d-2026-12-19-146--rrns-intensity-scale-达到35预算)。

## 147. L4 RRNS intensity scale 达到40%预算（2026-12-19 18:06 CST）

`rrns_intensity_scale_s20261220`推进至4,000/10,000 updates，训练elapsed 5,016.76秒；本步loss、gradient_norm和learning_rate均为有限值。L4矩阵仍完成9/25臂。保持冻结设置继续，本中间点不作因素筛选或晋级。evaluation_l4、L6 evaluation、stress及test继续封存。详见决策记录[D-2026-12-19-147](DECISION_LOG.md#d-2026-12-19-147--rrns-intensity-scale-达到40预算)。

## 148. L4 RRNS intensity scale 达到45%预算（2026-12-19 18:17 CST）

`rrns_intensity_scale_s20261220`推进至4,500/10,000 updates，训练elapsed 5,649.13秒；本步loss、gradient_norm和learning_rate均为有限值。L4矩阵仍完成9/25臂。保持冻结设置继续，本中间点不作因素筛选或晋级。evaluation_l4、L6 evaluation、stress及test继续封存。详见决策记录[D-2026-12-19-148](DECISION_LOG.md#d-2026-12-19-148--rrns-intensity-scale-达到45预算)。

## 149. L4 RRNS intensity scale 达到半程（2026-12-19 18:28 CST）

`rrns_intensity_scale_s20261220`完成冻结预算的一半（5,000/10,000 updates），elapsed 6,281.09秒；本步loss、gradient_norm和learning_rate均为有限值。L4矩阵仍完成9/25臂。按冻结配置继续训练；半程不作因素筛选、方法比较或晋级。evaluation_l4、L6 evaluation、stress及test继续封存。详见决策记录[D-2026-12-19-149](DECISION_LOG.md#d-2026-12-19-149--rrns-intensity-scale-达到半程)。

## 150. L4 RRNS intensity scale 达到55%预算（2026-12-19 18:38 CST）

`rrns_intensity_scale_s20261220`推进至5,500/10,000 updates，训练elapsed 6,912.39秒；本步loss、gradient_norm和learning_rate均为有限值。L4矩阵仍完成9/25臂。保持冻结设置继续，本中间点不作因素筛选或晋级。evaluation_l4、L6 evaluation、stress及test继续封存。详见决策记录[D-2026-12-19-150](DECISION_LOG.md#d-2026-12-19-150--rrns-intensity-scale-达到55预算)。

## 151. L4 RRNS intensity scale 达到60%预算（2026-12-19 18:48 CST）

`rrns_intensity_scale_s20261220`推进至6,000/10,000 updates，训练elapsed 7,540.73秒；本步loss、gradient_norm和learning_rate均为有限值。L4矩阵仍完成9/25臂。保持冻结设置继续；该中间点不作因素筛选或晋级。evaluation_l4、L6 evaluation、stress及test继续封存。详见决策记录[D-2026-12-19-151](DECISION_LOG.md#d-2026-12-19-151--rrns-intensity-scale-达到60预算)。

## 152. L4 RRNS intensity scale 达到65%预算（2026-12-19 19:00 CST）

`rrns_intensity_scale_s20261220`推进至6,500/10,000 updates，elapsed 8,172.78秒；本步loss 0.00755278、gradient_norm 0.0664013、learning_rate 0.0000819014均有限。L4矩阵仍完成9/25臂。继续冻结设置，不以中间点筛选因素或晋级。`evaluation_l4`、L6 evaluation、stress及test继续封存。详见决策记录[D-2026-12-19-152](DECISION_LOG.md#d-2026-12-19-152--rrns-intensity-scale-达到65预算)。

## 153. L4 RRNS intensity scale 达到70%预算（2026-12-19 19:10 CST）

`rrns_intensity_scale_s20261220`推进至7,000/10,000 updates，elapsed 8,804.56秒；本步loss 0.00591316、gradient_norm 0.02282282、learning_rate 0.0000618322均有限。L4矩阵仍完成9/25臂。继续冻结设置，不以中间点筛选因素或晋级。`evaluation_l4`、L6 evaluation、stress及test继续封存。详见决策记录[D-2026-12-19-153](DECISION_LOG.md#d-2026-12-19-153--rrns-intensity-scale-达到70预算)。

## 154. L4 RRNS intensity scale 达到75%预算（2026-12-19 19:20 CST）

`rrns_intensity_scale_s20261220`推进至7,500/10,000 updates，elapsed 9,435.86秒；本步loss 0.00623311、gradient_norm 0.04035190、learning_rate 0.0000439340均有限。L4矩阵仍完成9/25臂。继续冻结设置，不以中间点筛选因素或晋级。`evaluation_l4`、L6 evaluation、stress及test继续封存。详见决策记录[D-2026-12-19-154](DECISION_LOG.md#d-2026-12-19-154--rrns-intensity-scale-达到75预算)。

## 155. L4 RRNS intensity scale 达到80%预算（2026-12-19 19:30 CST）

`rrns_intensity_scale_s20261220`推进至8,000/10,000 updates，elapsed 10,061.64秒；本步loss 0.00562233、gradient_norm 0.03053820、learning_rate 0.0000286475均有限。L4矩阵仍完成9/25臂。继续冻结设置，不以中间点筛选因素或晋级。`evaluation_l4`、L6 evaluation、stress及test继续封存。详见决策记录[D-2026-12-19-155](DECISION_LOG.md#d-2026-12-19-155--rrns-intensity-scale-达到80预算)。

## 156. L4 RRNS intensity scale 达到90%预算（2026-12-19 19:52 CST）

`rrns_intensity_scale_s20261220`推进至9,000/10,000 updates，elapsed 11,324.46秒；本步loss 0.00730074、gradient_norm 0.03303381、learning_rate 0.0000073415均有限。L4矩阵仍完成9/25臂。继续冻结设置，不以中间点筛选因素或晋级。`evaluation_l4`、L6 evaluation、stress及test继续封存。详见决策记录[D-2026-12-19-156](DECISION_LOG.md#d-2026-12-19-156--rrns-intensity-scale-达到90预算)。

## 157. L4 RRNS intensity scale 完成并通过独立审计（2026-12-19 20:16 CST）

`rrns_intensity_scale_s20261220`完成10,000 updates。best step2,000，clean-development_l4 nominal Selection PSNR 25.6780303 dB，elapsed 12,584.60秒；peak allocated/reserved 525,578,240/897,581,056 bytes。独立完整性审计13/13项全部PASS，覆盖101行训练日志、20行Selection日志、配置/manifest/freeze、3个checkpoint、12个源码及input fingerprint哈希闭合。L4矩阵完成10/25臂。该单臂development结果不作因素间结论。evaluation_l4、L6 evaluation、stress及test继续封存。详见[审计JSON](../../experiments/phase_l_robust_noisy_supervision_20261216/l4_v3_single_factor_seed20261220_u10000_b64_v1/runs/rrns_intensity_scale_s20261220/integrity_audit_v1.json)及决策记录[D-2026-12-19-157](DECISION_LOG.md#d-2026-12-19-157--rrns-intensity-scale-完成并通过独立完整性审计)。

## 158. L4 input noise spatial correlation 达到5%预算（2026-12-19 20:25 CST）

`random_input_noise_spatial_sigma_s20261220`推进至500/10,000 updates，elapsed 632.41秒；本步loss 0.00500374、gradient_norm 0.01497673、learning_rate 0.0002981533均有限。L4矩阵完成10/25臂。继续冻结配置，本中间点不用于因素筛选或晋级。evaluation_l4、L6 evaluation、stress及test继续封存。详见决策记录[D-2026-12-19-158](DECISION_LOG.md#d-2026-12-19-158--l4-input-noise-spatial-correlation-达到5预算)。

## 159. L4 input noise spatial correlation 达到10%预算（2026-12-19 20:35 CST）

`random_input_noise_spatial_sigma_s20261220`推进至1,000/10,000 updates，elapsed 1,267.03秒；本步loss 0.00543141、gradient_norm 0.01870132、learning_rate 0.0002926585均有限。L4矩阵完成10/25臂。继续冻结设置；中间点不用于因素筛选或晋级。evaluation_l4、L6 evaluation、stress及test继续封存。详见决策记录[D-2026-12-19-159](DECISION_LOG.md#d-2026-12-19-159--l4-input-noise-spatial-correlation-达到10预算)。

## 160. L4 input noise spatial correlation 达到15%预算（2026-12-19 20:46 CST）

`random_input_noise_spatial_sigma_s20261220`推进至1,500/10,000 updates，elapsed 1,898.06秒；本步loss 0.00513252、gradient_norm 0.02278563、learning_rate 0.0002836510均有限。L4矩阵完成10/25臂。保持冻结设置；中间点不用于因素筛选或晋级。evaluation_l4、L6 evaluation、stress及test继续封存。详见决策记录[D-2026-12-19-160](DECISION_LOG.md#d-2026-12-19-160--l4-input-noise-spatial-correlation-达到15预算)。

## 161. L4 input noise spatial correlation 达到20%预算（2026-12-19 20:56 CST）

`random_input_noise_spatial_sigma_s20261220`推进至2,000/10,000 updates，elapsed 2,532.42秒；本步loss 0.00529425、gradient_norm 0.01608815、learning_rate 0.0002713525均有限。L4矩阵完成10/25臂。保持冻结设置；中间点不用于因素筛选或晋级。evaluation_l4、L6 evaluation、stress及test继续封存。详见决策记录[D-2026-12-19-161](DECISION_LOG.md#d-2026-12-19-161--l4-input-noise-spatial-correlation-达到20预算)。

## 162. L4 input noise spatial correlation 达到30%预算（2026-12-19 21:17 CST）

`random_input_noise_spatial_sigma_s20261220`推进至3,000/10,000 updates，elapsed 3,799.50秒；本步loss 0.00541127、gradient_norm 0.01859361、learning_rate 0.0002381678均有限。L4矩阵完成10/25臂。继续冻结设置；中间点不用于因素筛选或晋级。evaluation_l4、L6 evaluation、stress及test继续封存。详见决策记录[D-2026-12-19-162](DECISION_LOG.md#d-2026-12-19-162--l4-input-noise-spatial-correlation-达到30预算)。

## 163. L4 input noise spatial correlation 达到40%预算（2026-12-19 21:38 CST）

`random_input_noise_spatial_sigma_s20261220`推进至4,000/10,000 updates，elapsed 5,064.55秒；本步loss 0.00517467、gradient_norm 0.04423906、learning_rate 0.0001963525均有限。L4矩阵完成10/25臂。继续冻结设置；中间点不用于因素筛选或晋级。evaluation_l4、L6 evaluation、stress及test继续封存。详见决策记录[D-2026-12-19-163](DECISION_LOG.md#d-2026-12-19-163--l4-input-noise-spatial-correlation-达到40预算)。

## 164. L4 input noise spatial correlation 达到50%预算（2026-12-19 22:00 CST）

`random_input_noise_spatial_sigma_s20261220`推进至5,000/10,000 updates，elapsed 6,348.87秒；本步loss 0.00514752、gradient_norm 0.01900361、learning_rate 0.0001500000均有限。L4矩阵完成10/25臂。继续冻结设置；中间点不用于因素筛选或晋级。evaluation_l4、L6 evaluation、stress及test继续封存。详见决策记录[D-2026-12-19-164](DECISION_LOG.md#d-2026-12-19-164--l4-input-noise-spatial-correlation-达到50预算)。

## 165. L4 input noise spatial correlation 达到60%预算（2026-12-19 22:22 CST）

`random_input_noise_spatial_sigma_s20261220`推进至6,000/10,000 updates，elapsed 7,620.00秒；本步loss 0.00466760、gradient_norm 0.02019313、learning_rate 0.0001036475均有限。L4矩阵完成10/25臂。继续冻结设置；中间点不用于因素筛选或晋级。evaluation_l4、L6 evaluation、stress及test继续封存。详见决策记录[D-2026-12-19-165](DECISION_LOG.md#d-2026-12-19-165--l4-input-noise-spatial-correlation-达到60预算)。


## 166. L4单因素训练中断恢复（2026-12-19 23:02 CST）

`random_input_noise_spatial_sigma_s20261220`的授权训练会话退出码为143。恢复前检查确认最后有效`resume_state.pt`为6,500步，checkpoint与manifest哈希一致；原始训练日志中的6,600/6,700步行已备份，canonical日志回退到6,500后严格恢复。恢复重放的loss、gradient_norm、learning_rate、target策略与reference数目均与原日志一致，只有elapsed时间随恢复延长。当前继续至7,100/10,000步，训练值有限。单因素矩阵仍10/25臂，尚未产生因素筛选结论；所有sealed evaluation/test/stress角色保持未访问。



## 167. L4单因素训练达到75%预算（2026-12-19 23:10 CST）

`random_input_noise_spatial_sigma_s20261220`达到7,500/10,000 updates，elapsed 9,501.87秒；loss、gradient_norm和learning_rate均有限。7,500步checkpoint与manifest已写入，当前矩阵10/25臂完成。训练从6,500步恢复后，重复的6,600/6,700数值与备份完全一致；elapsed因恢复而变化。结果仍只是发展中训练记录，未用于因素筛选。评价、stress和test角色保持封存。



## 168. L4单因素训练达到80%预算（2026-12-19 23:21 CST）

`random_input_noise_spatial_sigma_s20261220`完成8,000/10,000 updates，elapsed 10,127.77秒；训练数值有限，自动checkpoint与manifest的SHA256一致。矩阵完整完成数仍10/25；当前arm未结束，尚未冻结或开展独立审计。继续原seed、batch64与配置。`evaluation_l4`、L6 evaluation、stress和test保持封存。



## 169. L4单因素训练达到85%预算（2026-12-19 23:32 CST）

`random_input_noise_spatial_sigma_s20261220`达到8,500/10,000 updates，elapsed 10,759.52秒，训练数值有限；最新`resume_state.pt`哈希与manifest一致。该arm尚未完成或冻结，矩阵10/25臂完整。保持seed、batch、学习率和AMP设置，评价/test/stress继续封存。



## 170. L4单因素训练达到90%预算（2026-12-19 23:42 CST）

`random_input_noise_spatial_sigma_s20261220`达到9,000/10,000 updates，elapsed 11,386.57秒；本步loss、gradient_norm和learning_rate均有限，`resume_state.pt`哈希与manifest相同。该run仍处于training状态，runtime与freeze尚未生成，矩阵10/25臂完整。继续冻结配置，不读取evaluation、stress或test。



## 171. L4单因素训练达到95%预算（2026-12-19 23:52 CST）

`random_input_noise_spatial_sigma_s20261220`达到9,500/10,000 updates，elapsed 12,018.82秒；loss、gradient_norm和learning_rate均有限。最新`resume_state.pt`哈希与manifest一致，matrix完整臂数仍10/25。继续最后500步，训练结束后再做run完整性审计并进入余下L4矩阵。



## 172. L4 input-noise spatial-sigma arm 恢复完成（2026-12-20 00:15 CST）

`random_input_noise_spatial_sigma_s20261220`完成冻结的10,000 updates；best step为6,500，clean-development nominal Selection PSNR为29.5583001524 dB，elapsed为12,653.04秒，峰值分配/保留显存分别为486,985,216/876,609,536 bytes。训练恢复过程保存了中断前6,600/6,700步日志尾行；恢复重放的loss、gradient_norm、learning_rate及target字段与归档值相同，elapsed因恢复时间变化。恢复后独立完整性审计13/13项通过，覆盖101行训练日志、20行Selection日志、config/manifest/freeze/checkpoint/源码/input fingerprint哈希闭合。审计结果和恢复终态哈希见L4 run目录。

L4矩阵现登记11/25臂。恢复编排器已启动，在重建并核对冻结的development nominal bank；本段记录时尚未出现下一训练臂的进度日志。该单臂Selection来自development checkpoint选择流程，不用于单因素排名或晋级。test、`evaluation_l4`、L6 evaluation及stress未访问。


## 173. L4软件定向验证（2026-12-20）

单因素screen、factor analysis和combination的CPU定向测试共12项通过。组合训练/评价门控用临时小型合成fixture验证；不读取真实evaluation_l4数据。首次pytest收集因父仓库`pytest.ini`把nested `phase_l` worktree解析到父`/scripts`而失败，退出码2且0项测试执行；通过显式worktree `PYTHONPATH`与`--rootdir`并禁用父配置后，三个测试文件均通过。命令、环境及启动失败摘要见`software_validation_20261220.json`。


## 174. Conditioned input-noise arm 达到25%（2026-12-20 01:06 CST）

`conditioned_input_noise_spatial_sigma_s20261220`达到2,500/10,000 updates；loss 0.00569654、gradient_norm 0.02287384、learning_rate 0.000256066均有限。`resume_state.pt`与manifest均记录2,500步，checkpoint SHA256闭合。此为训练过程记录，不参与单因素比较或方法晋级；L4完整臂数仍为11/25，独立评价、stress和test继续封存。


## 175. Conditioned input-noise arm 达到30%（2026-12-20 01:16 CST）

`conditioned_input_noise_spatial_sigma_s20261220`达到3,000/10,000 updates；loss 0.00543193、gradient_norm 0.01695162、learning_rate 0.000238168均有限。manifest与`resume_state.pt`同为3,000步，SHA256闭合。中间值仅作运行诊断，不用于因素筛选或晋级；L4完整臂仍11/25，独立评价、stress和test封存。


## 176. Conditioned input-noise arm 达到35%（2026-12-20 01:27 CST）

`conditioned_input_noise_spatial_sigma_s20261220`达到3,500/10,000 updates；loss 0.00508811、gradient_norm 0.01964389、learning_rate 0.000218099均有限。manifest与`resume_state.pt`同为3,500步，checkpoint SHA256为`8d21bb5c246259bf80f9807e2c040511c855b84093c41b0c37db84f2ba7fcf0b`。该中间值只作运行诊断；L4完整臂11/25，独立评价、stress和test继续封存。


## 177. Conditioned input-noise arm 达到40%（2026-12-20 01:38 CST）

`conditioned_input_noise_spatial_sigma_s20261220`达到4,000/10,000 updates；loss 0.00518912、gradient_norm 0.04281845、learning_rate 0.000196353均有限。manifest与`resume_state.pt`同为4,000步，checkpoint SHA256为`e667b8d4396d5a1637965f174751f517fd8372672a4ce25abdeef843474025b3`。该中间值仅作运行诊断；L4完整臂11/25，独立评价、stress和test继续封存。


## 178. Conditioned input-noise arm 达到45%（2026-12-20 01:49 CST）

`conditioned_input_noise_spatial_sigma_s20261220`达到4,500/10,000 updates；loss 0.00604331、gradient_norm 0.04439194、learning_rate 0.000173465均有限。manifest与`resume_state.pt`同为4,500步，checkpoint SHA256为`65db454b25bbdc19e3c66767812fcb1154eaf8d484a9ef6513e6cbc20b0b5c8d`。该中间值仅作运行诊断；完整L4臂仍为11/25，独立评价、stress和test保持封存。



## 179. Conditioned input-noise arm 达到52%

- **观察：** `conditioned_input_noise_spatial_sigma_s20261220`训练日志到5,200/10,000 updates；最近loss 0.00480181、gradient_norm 0.03947462、learning_rate 0.000140581、elapsed 6,695.26秒，均有限。
- **持久化：** manifest记录5,000步；`resume_state.pt` SHA256 `f6d2c4c1243885d47f0303073f389cfda74e24239fd28f2e31a39680de9e17e4`与manifest相符。run仍在训练，未完成态审计。
- **决定与边界：** 按冻结的batch64、seed20261220、CUDA单卡串行设置继续；该中间值不用于因素筛选。矩阵完成11/25臂，`evaluation_l4`、L6 evaluation、stress和test未访问。



## 180. Conditioned input-noise arm 达到55%

- **观察：** `conditioned_input_noise_spatial_sigma_s20261220`达到5,500/10,000 updates；loss 0.00485114、gradient_norm 0.02390911、learning_rate 0.000126535、elapsed 7,080.33秒，均有限。
- **持久化：** manifest与`resume_state.pt`同为5,500步；checkpoint SHA256 `91dc2b7c5d2b95342a6a98f5f3b9f82abc9add3a9addc3ac2d476fe997906aaa`匹配。
- **决定与边界：** 按冻结batch64、seed20261220、CUDA单卡串行设置继续；中间值不用于因素筛选。矩阵完成11/25臂，`evaluation_l4`、L6 evaluation、stress和test未访问。



## 181. Conditioned input-noise arm 达到60%

- **观察：** `conditioned_input_noise_spatial_sigma_s20261220`达到6,000/10,000 updates；loss 0.00466702、gradient_norm 0.02039409、learning_rate 0.000103647、elapsed 7,722.35秒，均有限。
- **持久化：** manifest与`resume_state.pt`同为6,000步；checkpoint SHA256 `93875fc97c01b0e120fe0621c0dcb87299a5e892ce2bd72095f5ca8116a4895a`匹配。
- **决定与边界：** 按冻结batch64、seed20261220、CUDA单卡串行设置继续；中间值不用于因素筛选。矩阵完成11/25臂，`evaluation_l4`、L6 evaluation、stress和test未访问。



## 182. Conditioned input-noise arm 达到65%

- **观察：** `conditioned_input_noise_spatial_sigma_s20261220`达到6,500/10,000 updates；loss 0.00544627、gradient_norm 0.04484232、learning_rate 0.0000819014、elapsed 8,366.62秒，均有限。
- **持久化：** manifest与`resume_state.pt`同为6,500步；checkpoint SHA256 `a86cbcab5de5cd1a85524bf31b062628d0c19ea4314c28283b03a0372ba83708`匹配。
- **决定与边界：** 按冻结batch64、seed20261220、CUDA单卡串行设置继续；中间值不用于因素筛选。矩阵完成11/25臂，`evaluation_l4`、L6 evaluation、stress和test未访问。



## 183. Conditioned input-noise arm 达到70%

- **观察：** `conditioned_input_noise_spatial_sigma_s20261220`达到7,000/10,000 updates；loss 0.00421118、gradient_norm 0.01143389、learning_rate 0.0000618322、elapsed 9,009.83秒，均有限。
- **持久化：** manifest与`resume_state.pt`同为7,000步；checkpoint SHA256 `2592f4b6720096438894c528dde7ec112dd68fe0662a6bfe36ab32fafac7847a`匹配。
- **决定与边界：** 按冻结batch64、seed20261220、CUDA单卡串行设置继续；中间值不用于因素筛选。矩阵完成11/25臂，`evaluation_l4`、L6 evaluation、stress和test未访问。



## 184. Conditioned input-noise arm 达到75%

- **观察：** `conditioned_input_noise_spatial_sigma_s20261220`达到7,500/10,000 updates；loss 0.00464246、gradient_norm 0.00936255、learning_rate 0.0000439340、elapsed 9,654.02秒，均有限。
- **持久化：** manifest与`resume_state.pt`同为7,500步；checkpoint SHA256 `c2cd5cb595c83f0ad0c8208d32ef356f7f4a9e7df29a8fef95094cd96ed0613a`匹配。
- **决定与边界：** 按冻结batch64、seed20261220、CUDA单卡串行设置继续；中间值不用于因素筛选。矩阵完成11/25臂，`evaluation_l4`、L6 evaluation、stress和test未访问。



## 185. Conditioned input-noise arm 达到80%

- **观察：** `conditioned_input_noise_spatial_sigma_s20261220`达到8,000/10,000 updates；loss 0.00467139、gradient_norm 0.01147115、learning_rate 0.0000286475、elapsed 10,293.56秒，均有限。
- **持久化：** manifest与`resume_state.pt`同为8,000步；checkpoint SHA256 `738a8eeb0fde4f13a0a19823b06351f70b17bf1c4400954d16a97ff5270e16ad`匹配。
- **决定与边界：** 按冻结batch64、seed20261220、CUDA单卡串行设置继续；中间值不用于因素筛选。矩阵完成11/25臂，`evaluation_l4`、L6 evaluation、stress和test未访问。



## 186. Conditioned input-noise arm 达到85%

- **观察：** `conditioned_input_noise_spatial_sigma_s20261220`达到8,500/10,000 updates；loss 0.00441648、gradient_norm 0.01069108、learning_rate 0.0000163490、elapsed 10,937.09秒，均有限。
- **持久化：** manifest与`resume_state.pt`同为8,500步；checkpoint SHA256 `ac5b35d0c56d79cdacdd09794404359d8ab5f8e65bfd349e25e71637f7ee94df`匹配。
- **决定与边界：** 按冻结batch64、seed20261220、CUDA单卡串行设置继续；中间值不用于因素筛选。矩阵完成11/25臂，`evaluation_l4`、L6 evaluation、stress和test未访问。



## 187. Conditioned input-noise arm 达到90%

- **观察：** `conditioned_input_noise_spatial_sigma_s20261220`达到9,000/10,000 updates；loss 0.00531593、gradient_norm 0.01158812、learning_rate 0.0000073415、elapsed 11,580.78秒，均有限。
- **持久化：** manifest与`resume_state.pt`同为9,000步；checkpoint SHA256 `dbd646ad6af1971e06089c868fd50b3f49925c2590ac37e38327971b19629dfb`匹配。
- **决定与边界：** 按冻结batch64、seed20261220、CUDA单卡串行设置继续；中间值不用于因素筛选。矩阵完成11/25臂，`evaluation_l4`、L6 evaluation、stress和test未访问。



## 188. Conditioned input-noise arm 达到95%

- **观察：** `conditioned_input_noise_spatial_sigma_s20261220`达到9,500/10,000 updates；loss 0.00498003、gradient_norm 0.00623931、learning_rate 0.00000184675、elapsed 12,224.54秒，均有限。
- **持久化：** manifest与`resume_state.pt`同为9,500步；checkpoint SHA256 `daf650f86b2f44a58f7faeb38b6a771035a49c52d45cea6f42e5e3a76ad9a601`匹配。
- **决定与边界：** 按冻结batch64、seed20261220、CUDA单卡串行设置完成最后500步；中间值不用于因素筛选。矩阵完成臂数仍11/25，`evaluation_l4`、L6 evaluation、stress和test未访问。



## 189. Conditioned input-noise arm 完成

- **事实：** `conditioned_input_noise_spatial_sigma_s20261220`完成冻结的10,000 updates；best step9,000，clean-development nominal Selection PSNR 29.6037017852 dB，elapsed 12,866.41秒，峰值分配/保留显存504,040,448/893,386,752 bytes，吞吐0.7772 updates/s。
- **完整性：** 13/13项审计通过；101行训练日志和20行Selection日志完整且有限；三项checkpoint、config、manifest、freeze、12项源码与input fingerprint闭合。首轮审计器误把`target_strategy`识别为数值列、并误认目标角色字符串，产生的FAIL审计保留在`integrity_audit_v1.json`；修订审计`integrity_audit_v1a.json`通过。
- **决定与边界：** 矩阵从11/25推进为12/25，自动进入`rrns_input_noise_spatial_sigma_s20261220`，训练日志已达200步。此臂单独的development Selection不用于因素间排名。`evaluation_l4`、L6 evaluation、stress和test未访问。



## 190. RRNS input-noise arm 达到5%

- **观察：** `rrns_input_noise_spatial_sigma_s20261220`达到500/10,000 updates；loss 0.00495708、gradient_norm 0.01052799、learning_rate 0.000298153、elapsed 621.22秒，均有限。
- **持久化：** manifest与`resume_state.pt`同为500步；checkpoint SHA256 `62458d41fdcdb721422557bc1bbdd0613aad9c34758733eeedb3a907c6990e73`匹配，test flags为false。
- **决定与边界：** 按冻结seed20261220、batch64、CUDA单卡串行设置继续。矩阵完成臂数12/25；`evaluation_l4`、L6 evaluation、stress和test未访问。



## 191. RRNS input-noise arm 达到10%

- **观察：** `rrns_input_noise_spatial_sigma_s20261220`达到1,000/10,000 updates；loss0.00523994、gradient_norm0.01450716、learning_rate0.000292658、elapsed1,246.34秒，均有限。
- **持久化：** manifest与`resume_state.pt`同为1,000步；checkpoint SHA256 `5f7ca6e5f00a0e5520d5c13dd4769583a10e2bbe968472c8a76ff3eb559baa51`匹配，test flags为false。
- **决定与边界：** 按冻结batch64、seed20261220、CUDA单卡串行设置继续。L4矩阵完成12/25臂，`evaluation_l4`、L6 evaluation、stress和test未访问。


## 192. RRNS input-noise arm 达到15%预算（2026-12-20 04:18 CST）

`rrns_input_noise_spatial_sigma_s20261220`推进至1,500/10,000 updates。最新训练记录loss为0.0051051797、gradient norm为0.02039640、learning rate为0.000283651、elapsed为1,870.49秒，均为有限值。train log共16行，manifest记录1,500步；best、last与resume_state checkpoint SHA256分别为`d24cd4bfa698f39e659d4a5b6bdb8eac37f3ece084f9ec8ed6849200e9f2916e`、`c7abf9ae2816783378b9edfd4164b9938ec9e36138e6f6936c6a5a003a0c7409`、`981e0fbb3bf029f3523e479ad3b1d565cd241a12c9a99a7c5a9e4edb62ebb4b0`，均与manifest登记一致。该臂尚未完成，也未完成态审计；矩阵仍为12/25臂。保持冻结batch64、seed20261220、CUDA单卡串行设置继续。test/evaluation_l4/L6 evaluation/stress flags均为false。


## 193. RRNS input-noise arm 达到20%预算（2026-12-20 04:29 CST）

`rrns_input_noise_spatial_sigma_s20261220`推进至2,000/10,000 updates。train log共21行，manifest和Selection log均到2,000步；本步loss 0.0052456334、gradient norm 0.00764206、learning rate 0.0002713525、elapsed 2,493.03秒，均有限。clean-development_l4 nominal Selection PSNR为25.8779572 dB。best、last与resume_state checkpoint SHA256分别为`d24cd4bfa698f39e659d4a5b6bdb8eac37f3ece084f9ec8ed6849200e9f2916e`、`a9ebcffb5856b1244a6118f27e174b948b4d80ebe7acc57876027859c30d1e3a`、`4ae5340b03707bd7b75e449b46030341c85434afae906923eaeb2af21336d0c5`，均与manifest登记一致。该臂尚未完成，也未完成态审计；矩阵仍为12/25臂。Selection仅作该臂开发记录，不作因素排名。test/evaluation_l4/L6 evaluation/stress flags均为false。


## 194. RRNS input-noise arm 达到25%预算（2026-12-20 04:39 CST）

`rrns_input_noise_spatial_sigma_s20261220`推进至2,500/10,000 updates。train log共26行，manifest和Selection log均到2,500步；本步loss 0.0056299614、gradient norm 0.01766306、learning rate 0.0002560660、elapsed 3,121.56秒，均有限。clean-development_l4 nominal Selection PSNR为25.9738953 dB。best、last与resume_state checkpoint SHA256分别为`d24cd4bfa698f39e659d4a5b6bdb8eac37f3ece084f9ec8ed6849200e9f2916e`、`64015d1669b8cf83b37012380ffa091211ae3f83d22a725f0b1bed565d012d78`、`bc76df9dbd814d601505dc3e0fe1576f165f74ad311d3cee36552bf0f49a9ff3`，均与manifest登记一致。该臂尚未完成，也未完成态审计；矩阵仍为12/25臂。Selection仅作该臂开发记录，不作因素排名。test/evaluation_l4/L6 evaluation/stress flags均为false。


## 195. RRNS input-noise arm 达到30%预算（2026-12-20 04:50 CST）

`rrns_input_noise_spatial_sigma_s20261220`推进至3,000/10,000 updates。train log共31行，manifest和Selection log均到3,000步；本步loss 0.0056726402、gradient norm 0.01801621、learning rate 0.0002381678、elapsed 3,750.90秒，均有限。clean-development_l4 nominal Selection PSNR为25.6007589 dB。best、last与resume_state checkpoint SHA256分别为`d24cd4bfa698f39e659d4a5b6bdb8eac37f3ece084f9ec8ed6849200e9f2916e`、`43fc3768bd431089a39bacdaa103bacc6fc8d81f71bbbb9ae78e04c89fc1f4e9`、`9d0da52789cef0e0d87dbbb2fa73f97052eecad544dcde4fc19e0a4ec156308b`，均与manifest登记一致。该臂尚未完成，也未完成态审计；矩阵仍为12/25臂。Selection仅作该臂开发记录，不作因素排名。test/evaluation_l4/L6 evaluation/stress flags均为false。


## 196. RRNS input-noise arm 达到35%预算（2026-12-20 05:01 CST）

`rrns_input_noise_spatial_sigma_s20261220`推进至3,500/10,000 updates。train log共36行，manifest和Selection log均到3,500步；本步loss 0.0050327806、gradient norm 0.01368959、learning rate 0.0002180986、elapsed 4,380.00秒，均有限。clean-development_l4 nominal Selection PSNR为25.7520136 dB。best、last与resume_state checkpoint SHA256分别为`d24cd4bfa698f39e659d4a5b6bdb8eac37f3ece084f9ec8ed6849200e9f2916e`、`219d1e506ccc2b5d96aea82d1adf3ba9018adf5936b1760aa0c0a66021a97883`、`f5069b9f06d34d53497d4e0a8db9664cbc0c6e587b24b5ca2e7e73331cb88e46`，均与manifest登记一致。该臂尚未完成，也未完成态审计；矩阵仍为12/25臂。Selection仅作该臂开发记录，不作因素排名。test/evaluation_l4/L6 evaluation/stress flags均为false。


## 197. RRNS input-noise arm 达到40%预算（2026-12-20 05:10 CST）

`rrns_input_noise_spatial_sigma_s20261220`推进至4,000/10,000 updates。train log共41行，manifest和Selection log均到4,000步；本步loss 0.0053388886、gradient norm 0.03479104、learning rate 0.0001963525、elapsed 5,003.39秒，均有限。clean-development_l4 nominal Selection PSNR为25.6731738 dB。best、last与resume_state checkpoint SHA256分别为`d24cd4bfa698f39e659d4a5b6bdb8eac37f3ece084f9ec8ed6849200e9f2916e`、`1e38d9e0e5e6b0cb50bc71471074fafc390a7442548d14fb509c1c7dc7ecfc74`、`2d4b88d9c22bc5cf99fa7733b0b571c7c8910c61f8fec476184a4d6c0e5686e0`，均与manifest登记一致。该臂尚未完成，也未完成态审计；矩阵仍为12/25臂。Selection仅作该臂开发记录，不作因素排名。test/evaluation_l4/L6 evaluation/stress flags均为false。


## 198. RRNS input-noise arm 达到45%预算（2026-12-20 05:20 CST）

`rrns_input_noise_spatial_sigma_s20261220`推进至4,500/10,000 updates。train log共46行，manifest和Selection log均到4,500步；本步loss 0.0064871665、gradient norm 0.04611408、learning rate 0.0001734652、elapsed 5,632.93秒，均有限。clean-development_l4 nominal Selection PSNR为25.9992958 dB。best、last与resume_state checkpoint SHA256分别为`d24cd4bfa698f39e659d4a5b6bdb8eac37f3ece084f9ec8ed6849200e9f2916e`、`04024af4a8a3075bce4339101673746588656a1251fb5eff49c2a49f8b4f1c51`、`594db5f04a6d4f0ef1ade35d99cbf1b5401f2d7d3d22d7aa42b1c7cd877a145d`，均与manifest登记一致。该臂尚未完成，也未完成态审计；矩阵仍为12/25臂。Selection仅作该臂开发记录，不作因素排名。test/evaluation_l4/L6 evaluation/stress flags均为false。


## 199. RRNS input-noise arm 达到50%预算（2026-12-20 05:31 CST）

`rrns_input_noise_spatial_sigma_s20261220`推进至5,000/10,000 updates。train log共51行，manifest和Selection log均到5,000步；本步loss 0.0055050896、gradient norm 0.01660440、learning rate 0.0001500000、elapsed 6,262.16秒，均有限。clean-development_l4 nominal Selection PSNR为26.1595260 dB。best、last与resume_state checkpoint SHA256分别为`df3a0339f33ecd04b2f40d9aa87919327c294a7ebae612d6adfd5bc821bd4364`、`c58f056f4a7d2380cdce3a3df97a897d2e48b0b52f68c30bb1c47a0fbc238d10`、`33cbba61fcbf9006c044721cb563c7d25e2df985ff6135e058b9b3579750db85`，均与manifest登记一致。该臂尚未完成，也未完成态审计；矩阵仍为12/25臂。Selection仅作该臂开发记录，不作因素排名。test/evaluation_l4/L6 evaluation/stress flags均为false。


## 200. RRNS input-noise arm 达到55%预算（2026-12-20 05:41 CST）

`rrns_input_noise_spatial_sigma_s20261220`推进至5,500/10,000 updates。train log共56行，manifest和Selection log均到5,500步；本步loss 0.0049128216、gradient norm 0.01097448、learning rate 0.0001265348、elapsed 6,891.83秒，均有限。clean-development_l4 nominal Selection PSNR为26.1186564 dB。best、last与resume_state checkpoint SHA256分别为`df3a0339f33ecd04b2f40d9aa87919327c294a7ebae612d6adfd5bc821bd4364`、`618ce00effa6cdbbaae5c646c970407096467c7c94da51dea45ea1d4bea17a24`、`4ac4dda37fc222815f76c036f6687265a2f13d7b0b10f36d37b1a83fbec74911`，均与manifest登记一致。该臂尚未完成，也未完成态审计；矩阵仍为12/25臂。Selection仅作该臂开发记录，不作因素排名。test/evaluation_l4/L6 evaluation/stress flags均为false。


## 201. RRNS input-noise arm 达到60%预算（2026-12-20 05:50 CST）

`rrns_input_noise_spatial_sigma_s20261220`推进至6,000/10,000 updates。train log共61行，manifest和Selection log均到6,000步；本步loss 0.0049141254、gradient norm 0.01315225、learning rate 0.0001036475、elapsed 7,414.75秒，均有限。clean-development_l4 nominal Selection PSNR为26.4210195 dB。best、last与resume_state checkpoint SHA256分别为`9754ea6df91c6e05a3d9c14bab0bce7b3099519c81b35e47cdeaf49f6fd845a0`、`9dfc0844d6f707fd3813b495dcd16fd35e038d86988cf48effe1d1bf131951d7`、`b099cd2b05282b610305593fa1ad640c1a394c99238b5d50cb6421e96a148f79`，均与manifest登记一致。该臂尚未完成，也未完成态审计；矩阵仍为12/25臂。Selection仅作该臂开发记录，不作因素排名。test/evaluation_l4/L6 evaluation/stress flags均为false。


## 202. RRNS input-noise arm 达到65%预算（2026-12-20 05:56 CST）

`rrns_input_noise_spatial_sigma_s20261220`推进至6,500/10,000 updates。train log共66行，manifest和Selection log均到6,500步；本步loss 0.0059441859、gradient norm 0.02795307、learning rate 0.0000819014、elapsed 7,729.95秒，均有限。clean-development_l4 nominal Selection PSNR为26.0835401 dB。best、last与resume_state checkpoint SHA256分别为`9754ea6df91c6e05a3d9c14bab0bce7b3099519c81b35e47cdeaf49f6fd845a0`、`82b8d0043b7d96bd3d08564a1d565f0007dd0566d7b6ab84b863abca986db4ac`、`7cced52f6185443848ec3bd6804a657c4e786ed74dcc92f587960868dc9466ed`，均与manifest登记一致。该臂尚未完成，也未完成态审计；矩阵仍为12/25臂。Selection仅作该臂开发记录，不作因素排名。test/evaluation_l4/L6 evaluation/stress flags均为false。


## 203. RRNS input-noise arm 达到70%预算（2026-12-20 06:03 CST）

`rrns_input_noise_spatial_sigma_s20261220`推进至7,000/10,000 updates。train log共71行，manifest和Selection log均到7,000步；本步loss 0.0044185929、gradient norm 0.00649900、learning rate 0.0000618322、elapsed 8,105.95秒，均有限。clean-development_l4 nominal Selection PSNR为25.6876997 dB。best、last与resume_state checkpoint SHA256分别为`9754ea6df91c6e05a3d9c14bab0bce7b3099519c81b35e47cdeaf49f6fd845a0`、`cc7d6a2009a3b48dc69c964ea91e914a3b4e33269914a1d0e359b81278ed10ec`、`3e4b28e11af2cb6af8271efe3b13ab424d65b5377c23d9e70357696c0dc2473f`，均与manifest登记一致。该臂尚未完成，也未完成态审计；矩阵仍为12/25臂。Selection仅作该臂开发记录，不作因素排名。test/evaluation_l4/L6 evaluation/stress flags均为false。


## 204. RRNS input-noise arm 达到75%预算（2026-12-20 06:09 CST）

`rrns_input_noise_spatial_sigma_s20261220`推进至7,500/10,000 updates。train log共76行，manifest和Selection log均到7,500步；本步loss 0.0048539867、gradient norm 0.01069962、learning rate 0.0000439340、elapsed 8,465.27秒，均有限。clean-development_l4 nominal Selection PSNR为26.1960075 dB。best、last与resume_state checkpoint SHA256分别为`9754ea6df91c6e05a3d9c14bab0bce7b3099519c81b35e47cdeaf49f6fd845a0`、`9b3698797cd6c249d647a2a853c4c124ffcbbe72be2d334740ca6f855f9f1edf`、`14fbf782ee3812bf0867d54e1f7e09396366ed106454dca550c841f5aa2010a1`，均与manifest登记一致。该臂尚未完成，也未完成态审计；矩阵仍为12/25臂。Selection仅作该臂开发记录，不作因素排名。test/evaluation_l4/L6 evaluation/stress flags均为false。


## 205. RRNS input-noise arm 达到80%预算（2026-12-20 06:15 CST）

`rrns_input_noise_spatial_sigma_s20261220`推进至8,000/10,000 updates。train log共81行，manifest和Selection log均到8,000步；本步loss 0.0048218458、gradient norm 0.00604523、learning rate 0.0000286475、elapsed 8,832.77秒，均有限。clean-development_l4 nominal Selection PSNR为26.0769108 dB。best、last与resume_state checkpoint SHA256分别为`9754ea6df91c6e05a3d9c14bab0bce7b3099519c81b35e47cdeaf49f6fd845a0`、`0770f2d1c7f59360efcfdd7111395e3b8054f71ca2e8c310ea71cfe8d57a954a`、`198d9ff090c4ac8d2f84a1c7f4eb4e411492f030ca52561bff5b2a46cf4d413f`，均与manifest登记一致。该臂尚未完成，也未完成态审计；矩阵仍为12/25臂。Selection仅作该臂开发记录，不作因素排名。test/evaluation_l4/L6 evaluation/stress flags均为false。


## 206. RRNS input-noise arm 达到85%预算（2026-12-20 06:21 CST）

`rrns_input_noise_spatial_sigma_s20261220`推进至8,500/10,000 updates。train log共86行，manifest和Selection log均到8,500步；本步loss 0.0045417999、gradient norm 0.00932738、learning rate 0.0000163490、elapsed 9,203.58秒，均有限。clean-development_l4 nominal Selection PSNR为25.9848969 dB。best、last与resume_state checkpoint SHA256分别为`9754ea6df91c6e05a3d9c14bab0bce7b3099519c81b35e47cdeaf49f6fd845a0`、`5d5bc5da5954d700728446a366e77e2f92b300d24e43079ca4de66d016bd045b`、`244f6eb15f9327d7beb10f9d685af3cddef17d951c69493a5950194e8065af98`，均与manifest登记一致。该臂尚未完成，也未完成态审计；矩阵仍为12/25臂。Selection仅作该臂开发记录，不作因素排名。test/evaluation_l4/L6 evaluation/stress flags均为false。


## 207. RRNS input-noise arm 达到90%预算（2026-12-20 06:28 CST）

`rrns_input_noise_spatial_sigma_s20261220`推进至9,000/10,000 updates。train log共91行，manifest和Selection log均到9,000步；本步loss 0.0055398145、gradient norm 0.00981762、learning rate 0.0000073415、elapsed 9,597.94秒，均有限。clean-development_l4 nominal Selection PSNR为26.0490535 dB。best、last与resume_state checkpoint SHA256分别为`9754ea6df91c6e05a3d9c14bab0bce7b3099519c81b35e47cdeaf49f6fd845a0`、`92c4dd2be15335c39adce8b31b9890be12cb6c3071db2044b5fc57adba78542d`、`5ff14b4f6ebc74c6db7ac05964bf008f28fb6db470488d01db2b574d9cc154cc`，均与manifest登记一致。该臂尚未完成，也未完成态审计；矩阵仍为12/25臂。Selection仅作该臂开发记录，不作因素排名。test/evaluation_l4/L6 evaluation/stress flags均为false。


## 208. RRNS input-noise arm 达到95%预算（2026-12-20 06:34 CST）

`rrns_input_noise_spatial_sigma_s20261220`推进至9,500/10,000 updates。train log共96行，manifest和Selection log均到9,500步；本步loss 0.0051990841、gradient norm 0.00516163、learning rate 0.0000018467、elapsed 9,977.36秒，均有限。clean-development_l4 nominal Selection PSNR为26.0445838 dB。best、last与resume_state checkpoint SHA256分别为`9754ea6df91c6e05a3d9c14bab0bce7b3099519c81b35e47cdeaf49f6fd845a0`、`bb23ef41555124737257bc4bd3ce831e578bbfb87e6b67047cbd6ad70ceb8463`、`f0df2a98319c830f043e6a322f23ce39a963a5c06e9a52efaf8bf4be2e0893e2`，均与manifest登记一致。该臂尚未完成，也未完成态审计；矩阵仍为12/25臂。Selection仅作该臂开发记录，不作因素排名。test/evaluation_l4/L6 evaluation/stress flags均为false。


## 209. RRNS input-noise arm 完成并通过独立完整性审计（2026-12-20 06:42 CST）

`rrns_input_noise_spatial_sigma_s20261220`完成冻结的10,000 updates。clean-development_l4 nominal Selection best/final为26.4210194647/26.0049399883 dB；best step6,000。训练elapsed10,348.11秒，吞吐0.96636 updates/s，峰值分配/保留显存508,234,752/897,581,056 bytes。train/Selection日志101/20行，序列和数值有限；独立完整性审计v1a 13/13项通过，config、manifest、freeze、三项checkpoint、12项源码及input fingerprint哈希闭合。`evaluation_l4`、L6 evaluation、stress和test未访问。该单臂development Selection不用于因素间排名或晋级。矩阵完成13/25臂，编排器自动进入`random_input_reference_noise_correlation_s20261220`；其日志到100/10,000步，manifest/checkpoint尚未生成。


## 210. Random input-reference-noise-correlation arm 达到5%预算（2026-12-20 06:45 CST）

`random_input_reference_noise_correlation_s20261220`处于训练中。manifest已记录500/10,000 updates；训练日志随后到600步，本步loss 0.0101778731、gradient norm 0.01824793、learning rate 0.0002973431、elapsed 275.17秒，均有限。step500 Selection PSNR为25.4193174 dB。best、last与resume_state checkpoint SHA256分别为`9097e636826b66fcee08846e9330e9374db7cf9dc16b873a97f74fc6e12e992e`、`3e3391fd907641b817d9f2b35228ac2f090fa97cdc3109ebf22fb2a5a00507a9`、`6ca38d08f9c4f4b42c4e279f064b4dcb0efb69dc0f4fc76d69bbbf7fa37d0af9`，均与manifest登记一致。test flags为false；本臂尚未完成，也未进行完整性审计。矩阵仍完成13/25臂，evaluation_l4、L6 evaluation、stress和test均未访问。

## 211. Random input-reference-noise-correlation arm 达到15%预算（2026-12-20 06:51 CST）

`random_input_reference_noise_correlation_s20261220`处于训练中。训练日志已到1,600/10,000 updates；step1,600 loss 0.009966542944、gradient norm 0.010176894095、learning rate 0.000281446002、elapsed 614.34秒，均有限。manifest及持久checkpoint记录到1,500步，step1,500 Selection PSNR为25.6161553115 dB。best、last与resume_state checkpoint SHA256分别为`c711001805dfe05552c5d5395b1906644df156522aa37808bf70a91a2964fcf9`、`8c4fba61a9471a21cc94778dd6f7396af395809f9ea88ac92b486538b38f845a`、`43ec21e640b68114443ba68cb91d9d92b6d615d056dda3ac85f151ecc74cf499`，均与manifest登记一致。test flags为false；本臂尚未完成，也未进行完成态审计。矩阵仍完成13/25臂，evaluation_l4、L6 evaluation、stress和test均未访问。

## 212. Random input-reference-noise-correlation arm 达到25%预算（2026-12-20 06:56 CST）

`random_input_reference_noise_correlation_s20261220`达到2,500/10,000 updates；step2,500 loss 0.008816222660、gradient norm 0.005275074208、learning rate 0.000256066017、elapsed 919.48秒，均有限。manifest与持久checkpoint记录到2,500步，Selection step2,500 PSNR为25.8519978523 dB。best、last与resume_state SHA256分别为`b641562ab23d056a03af05f048f8c553b12553ce51c802dbad93e4e3a7456928`、`09284997de81ceedc36884e6aa4379c67ac6588ecd06e05655f002e53a2bf894`、`eeae71b00c8cdd282f94697a70be05ef136ff06473d0da4d1a9b1a70f8d94cc9`，均与manifest登记一致。test flags为false；本臂尚未完成，也未进行完成态审计。矩阵仍完成13/25臂，evaluation_l4、L6 evaluation、stress和test均未访问。

## 213. Random input-reference-noise-correlation arm 达到30%预算（2026-12-20 07:00 CST）

`random_input_reference_noise_correlation_s20261220`训练日志已到3,100/10,000 updates；step3,100 loss 0.009601018392、gradient norm 0.007049512595、learning rate 0.000234312507、elapsed 1,123.28秒，均有限。manifest与持久checkpoint记录到3,000步，step3,000 Selection PSNR为26.1342820823 dB，elapsed 1,089.51秒。best、last与resume_state checkpoint SHA256分别为`b641562ab23d056a03af05f048f8c553b12553ce51c802dbad93e4e3a7456928`、`c389b2b439c34d884571ffc54734fe75d74c4ddb947e6a22ef49be84fe66c774`、`55f03729ad474ba61aec532886526e133941e7fa6f75726d97e9d2cc31cfa507`，均与manifest登记一致。test flags为false；本臂尚未完成，也未进行完成态审计。矩阵仍完成13/25臂，evaluation_l4、L6 evaluation、stress和test均未访问。

## 214. Random input-reference-noise-correlation arm 达到35%预算（2026-12-20 07:03 CST）

`random_input_reference_noise_correlation_s20261220`训练日志已到3,700/10,000 updates；step3,700 loss 0.009753821418、gradient norm 0.009369715159、learning rate 0.000209572184、elapsed 1,326.94秒，均有限。manifest与持久checkpoint记录到3,500步，step3,500 Selection PSNR为26.0129219294 dB，elapsed 1,259.22秒。best、last与resume_state checkpoint SHA256分别为`b641562ab23d056a03af05f048f8c553b12553ce51c802dbad93e4e3a7456928`、`48639aa5246c811e0dcc703c4c9cd6c8ced1600a74159bcb170ce6dd4fba6e2f`、`471bce6745b6cdc7b15109a2f0950aa982a813e4d54aebe58f79194191427cb0`，均与manifest登记一致。test flags为false；本臂尚未完成，也未进行完成态审计。矩阵仍完成13/25臂，evaluation_l4、L6 evaluation、stress和test均未访问。

## 215. Random input-reference-noise-correlation arm 达到45%预算（2026-12-20 07:08 CST）

`random_input_reference_noise_correlation_s20261220`训练日志已到4,600/10,000 updates；step4,600 loss 0.009015638381、gradient norm 0.009523236229、learning rate 0.000168799985、elapsed 1,632.10秒，均有限。manifest与持久checkpoint记录到4,500步，step4,500 Selection PSNR为26.3878742233 dB，elapsed 1,598.32秒。best、last与resume_state checkpoint SHA256分别为`60fb6ceb13d63967b7903eba8ceb0d20f63f02597f4d0f5b363be476941df5bc`、`4005eb710ff24b08055e459f51b732d070d9d7d8247962f403cbbed416c3f3d6`、`4883b89fba00e491df221c6e8f3af33044da847f3f002eb14dbf59bdae6027fe`，均与manifest登记一致。test flags为false；本臂尚未完成，也未进行完成态审计。矩阵仍完成13/25臂，evaluation_l4、L6 evaluation、stress和test均未访问。

## 216. Random input-reference-noise-correlation arm 达到50%预算（2026-12-20 07:11 CST）

`random_input_reference_noise_correlation_s20261220`训练日志已到5,100/10,000 updates；step5,100 loss 0.009324176237、gradient norm 0.009639688213、learning rate 0.000145288386、elapsed 1,801.75秒，均有限。manifest与持久checkpoint记录到5,000步，step5,000 Selection PSNR为26.3529720604 dB，elapsed 1,767.93秒。best、last与resume_state checkpoint SHA256分别为`60fb6ceb13d63967b7903eba8ceb0d20f63f02597f4d0f5b363be476941df5bc`、`32de008665d14a44de576f39f944cfccd9e0082df7fd28d77c5dc9293ef9ba9c`、`81ec197c6db366b2f443621571c1132898332056c024a71c6ae9855204ba0ec0`，均与manifest登记一致。test flags为false；本臂尚未完成，也未进行完成态审计。矩阵仍完成13/25臂，evaluation_l4、L6 evaluation、stress和test均未访问。

## 217. Random input-reference-noise-correlation arm 达到55%预算（2026-12-20 07:14 CST）

`random_input_reference_noise_correlation_s20261220`训练日志已到5,600/10,000 updates；step5,600 loss 0.008842727169、gradient norm 0.007312986839、learning rate 0.000121892803、elapsed 1,971.05秒，均有限。manifest与持久checkpoint记录到5,500步，step5,500 Selection PSNR为26.4767612889 dB，elapsed 1,937.34秒。best、last与resume_state checkpoint SHA256分别为`5ebb2c78a7e4a877e5626029c46d1b9b2eeac9c8523f3b9b406293da641d4be8`、`15334cb996960b9c63ad0c0ba9b39be11724772a5dd3f47c711c9011b58ec7ff`、`5beb5fe278b2498ec8c5edc32fa41468fcee03fd4544154fa3313b44f824e363`，均与manifest登记一致。test flags为false；本臂尚未完成，也未进行完成态审计。矩阵仍完成13/25臂，evaluation_l4、L6 evaluation、stress和test均未访问。

## 218. Random input-reference-noise-correlation arm 达到60%预算（2026-12-20 07:16 CST）

`random_input_reference_noise_correlation_s20261220`完成6,000/10,000 updates；step6,000 loss 0.008371003903、gradient norm 0.006381744743、learning rate 0.000103647451、elapsed 2,106.19秒，均有限。manifest与持久checkpoint记录到6,000步，Selection PSNR为26.2725970224 dB，elapsed 2,106.75秒。best、last与resume_state checkpoint SHA256分别为`5ebb2c78a7e4a877e5626029c46d1b9b2eeac9c8523f3b9b406293da641d4be8`、`daa8a27dd3fe4dfeb49384bb39a627a39e33536135ad45bbcfdf2c8fd26d2045`、`8d29434f0bc969853cc21d2157f0ec32ab3419bb1941b3f090a713d7a16d52e3`，均与manifest登记一致。test flags为false；本臂尚未完成，也未进行完成态审计。矩阵仍完成13/25臂，evaluation_l4、L6 evaluation、stress和test均未访问。

## 219. Random input-reference-noise-correlation arm 达到65%预算（2026-12-20 07:19 CST）

`random_input_reference_noise_correlation_s20261220`完成6,500/10,000 updates；step6,500 loss 0.010940392502、gradient norm 0.003269784339、learning rate 0.000081901425、elapsed 2,275.55秒，均有限。manifest与持久checkpoint同步到6,500步，Selection PSNR为26.6677283496 dB，elapsed 2,276.12秒。best、last与resume_state checkpoint SHA256分别为`087f631e968d7b811d62cae3f6f11c1f60655e6c9cd2b4a2c3702f45a51cbe85`、`2e9fe06fedd622f7fdce8e691ff55cae87fb9d9da2445940f0b2c9592e2bf401`、`3e03e82520664ce02dd968614c457f7989a87ade7c62afd9dfecf8bff2a81f2d`，均与manifest登记一致。test flags为false；本臂尚未完成，也未进行完成态审计。矩阵仍完成13/25臂，evaluation_l4、L6 evaluation、stress和test均未访问。

## 220. Random input-reference-noise-correlation arm 达到70%预算（2026-12-20 07:22 CST）

`random_input_reference_noise_correlation_s20261220`训练日志已到7,100/10,000 updates；step7,100 loss 0.007439055480、gradient norm 0.008101327461、learning rate 0.000058063942、elapsed 2,479.70秒，均有限。manifest与持久checkpoint同步到7,000步，step7,000 Selection PSNR为26.5120365918 dB，elapsed 2,445.84秒。best、last与resume_state checkpoint SHA256分别为`087f631e968d7b811d62cae3f6f11c1f60655e6c9cd2b4a2c3702f45a51cbe85`、`9e9058dcadbfc68bb7cc71d0b8b621c993f915fefba4161b945a3ee903a2fa28`、`d173a56f9d2c2cf253d4d60f135e52fc37455a33319d787482a87fc0696bffac`，均与manifest登记一致。test flags为false；本臂尚未完成，也未进行完成态审计。矩阵仍完成13/25臂，evaluation_l4、L6 evaluation、stress和test均未访问。

## 221. Random input-reference-noise-correlation arm 达到75%预算（2026-12-20 07:25 CST）

`random_input_reference_noise_correlation_s20261220`训练日志已到7,600/10,000 updates；step7,600 loss 0.008628402837、gradient norm 0.006815036353、learning rate 0.000040654706、elapsed 2,649.02秒，均有限。manifest与持久checkpoint同步到7,500步，step7,500 Selection PSNR为26.4876289293 dB，elapsed 2,615.23秒。best、last与resume_state checkpoint SHA256分别为`087f631e968d7b811d62cae3f6f11c1f60655e6c9cd2b4a2c3702f45a51cbe85`、`999ae86c45d24127777753a73abddcca175b8a1d01eee3bd219d76bdd249d95a`、`eea1d641c5f5448dd50e5fb5ac4bf756a752c4b02b828584d38f43a6723ca7ff`，均与manifest登记一致。test flags为false；本臂尚未完成，也未进行完成态审计。矩阵仍完成13/25臂，evaluation_l4、L6 evaluation、stress和test均未访问。

## 222. Random input-reference-noise-correlation arm 达到85%预算（2026-12-20 07:31 CST）

`random_input_reference_noise_correlation_s20261220`训练日志已到8,600/10,000 updates；step8,600 loss 0.009793071076、gradient norm 0.003587632509、learning rate 0.000014275942、elapsed 2,987.45秒，均有限。manifest与持久checkpoint同步到8,500步，step8,500 Selection PSNR为26.4385202453 dB，elapsed 2,953.70秒。best、last与resume_state checkpoint SHA256分别为`087f631e968d7b811d62cae3f6f11c1f60655e6c9cd2b4a2c3702f45a51cbe85`、`aa45bde691a617431e70a6bc1f4d53d4efc343f426e166c968e55d073180dab2`、`91c52b6fda00f4964b51b84c13e356e24bc86e271193e4fabf352220320524ce`，均与manifest登记一致。test flags为false；本臂尚未完成，也未进行完成态审计。矩阵仍完成13/25臂，evaluation_l4、L6 evaluation、stress和test均未访问。

## 223. Random input-reference-noise-correlation arm 达到90%预算（2026-12-20 07:34 CST）

`random_input_reference_noise_correlation_s20261220`训练日志已到9,100/10,000 updates；step9,100 loss 0.008774459362、gradient norm 0.004782311764、learning rate 0.000005955947、elapsed 3,157.14秒，均有限。manifest与持久checkpoint同步到9,000步，step9,000 Selection PSNR为26.4111677632 dB，elapsed 3,123.28秒。best、last与resume_state checkpoint SHA256分别为`087f631e968d7b811d62cae3f6f11c1f60655e6c9cd2b4a2c3702f45a51cbe85`、`a4168b88d926cafee2f83e5c470e656da70614b9dba266767adf39717e2d0134`、`197e05c2fc19a2d77bebeb5f29f68c8d6e3bfdcfb1b32842cca42081562d4ca1`，均与manifest登记一致。test flags为false；本臂尚未完成，也未进行完成态审计。矩阵仍完成13/25臂，evaluation_l4、L6 evaluation、stress和test均未访问。

## 224. Random input-reference-noise-correlation arm 达到95%预算（2026-12-20 07:37 CST）

`random_input_reference_noise_correlation_s20261220`训练日志已到9,600/10,000 updates；step9,600 loss 0.008002635092、gradient norm 0.004104257955、learning rate 0.000001182795、elapsed 3,326.66秒，均有限。manifest与持久checkpoint同步到9,500步，step9,500 Selection PSNR为26.3851860687 dB，elapsed 3,292.82秒。best、last与resume_state checkpoint SHA256分别为`087f631e968d7b811d62cae3f6f11c1f60655e6c9cd2b4a2c3702f45a51cbe85`、`5d83a5191c18503a87151776c1d4274f4668287e8568410992d37db17833429f`、`7ac8310fe7da9ae236553bf321e95ee9aeef9da7c7c7b465594ed669d6c8b179`，均与manifest登记一致。test flags为false；本臂尚未完成，也未进行完成态审计。矩阵仍完成13/25臂，evaluation_l4、L6 evaluation、stress和test均未访问。

## 225. Random input-reference-noise-correlation arm 完成并审计通过（2026-12-20 07:42 CST）

`random_input_reference_noise_correlation_s20261220`完成10,000/10,000 updates。clean-development_l4 nominal Selection best/final分别为26.6677283496 dB（step6,500）和26.3892778531 dB；elapsed 3,462.21秒，吞吐2.88833 updates/s，peak allocated/reserved 510,335,488/899,678,208 bytes。独立完整性审计v1a 13/13通过：训练日志101行、Selection日志20行，更新序列与数值有效；config、manifest、freeze、3项checkpoint、12项源码及canonical input fingerprint哈希闭合；test/evaluation_l4/L6/stress flags均false。审计文件：[integrity_audit_v1a.json](../../experiments/phase_l_robust_noisy_supervision_20261216/l4_v3_single_factor_seed20261220_u10000_b64_v1/runs/random_input_reference_noise_correlation_s20261220/integrity_audit_v1a.json)。该单臂Selection不作因素间排名。矩阵推进至14/25臂，编排器自动进入`conditioned_input_reference_noise_correlation_s20261220`。

## 226. Conditioned input-reference-noise-correlation arm 达到5%预算（2026-12-20 07:42 CST）

`conditioned_input_reference_noise_correlation_s20261220`训练日志到600/10,000 updates；step600 loss 0.010176136158、gradient norm 0.017092433020、learning rate 0.000297343088、elapsed 204.24秒，均有限。manifest与持久checkpoint记录到500步，Selection step500为25.4276808128 dB；best/last/resume_state SHA256分别为`ea4ceaadb7d2b8dde0c83382a1c9dc5bd516bef9dae8cff44398f7fa5d9200b8`、`639223421cc9cfb5e93bfa8a7c487d522bf76879406d7905aec33df5432060b6`、`0070e5397c9c5a12a8854efca70a96f3cfdf960c61e2b6f247b7a432c06294e1`，与manifest一致。test flags为false；本臂未完成且未进行完整性审计。L4矩阵完成14/25臂，evaluation_l4、L6 evaluation、stress、test均未访问。


## 227. Conditioned input-reference-noise-correlation arm 完成并进入 RRNS 同因素臂（2026-12-20 08:39 CST）

`conditioned_input_reference_noise_correlation_s20261220`完成10,000/10,000 updates。clean-development_l4 nominal Selection best/final分别为26.6889889911 dB（step6,500）和26.3850920796 dB；elapsed 3,403.82秒，吞吐2.93788 updates/s，peak allocated/reserved 513,501,696/901,775,360 bytes。独立完整性审计v1a 13/13通过：训练日志101行、Selection日志20行，步序与数值有限；config、manifest、freeze、3项checkpoint、12项源码及canonical input fingerprint哈希闭合；保护标记为false。审计文件位于`{mat}/runs/conditioned_input_reference_noise_correlation_s20261220/integrity_audit_v1a.json`。

编排器已进入`rrns_input_reference_noise_correlation_s20261220`。截至本快照训练日志到700/10,000步，step700 loss0.0090934746、gradient_norm0.0154805144、learning_rate0.0002963875均有限；manifest/checkpoint/Selection到500步，Selection 24.8528452963 dB。该臂尚未完成。矩阵推进至15/25臂；test、evaluation_l4、L6 evaluation和stress均未访问。单臂Selection仅作开发记录，不用于因子排名。


## 228. RRNS input-reference-noise-correlation arm 达到25%预算（2026-12-20 08:49 CST）

`rrns_input_reference_noise_correlation_s20261220`到2,500/10,000 updates。step2,500 loss0.0084832944、gradient_norm0.0055381067、learning_rate0.0002560660均有限，Selection为25.3973451853 dB；manifest、持久checkpoint和Selection日志同步到2,500步。best/last/resume_state SHA256为`620d69abdbd7deaf9a61179ac5448295048672e2b89d304f3e83ec8bab2adeb5`、`7aa04ba2f430b76a4a668c82e626fa1213957b7ba365d8490d4926b9625a46e4`、`e66b7f9f93a472ca28799cc2da98504844643d5452288de8c93fd0cd7fa3602e`，与manifest记录一致。该臂尚未完成；L4矩阵仍15/25臂，test、evaluation_l4、L6 evaluation和stress均未访问。


## 229. RRNS input-reference-noise-correlation arm 达到50%预算（2026-12-20 09:03 CST）

`rrns_input_reference_noise_correlation_s20261220`达到5,000/10,000 updates。step5,000 loss0.0105014853、gradient_norm0.0079075653、learning_rate0.00015均有限，Selection为25.5821675658 dB；elapsed1,652.74秒。manifest、checkpoint与Selection log同步至5,000步；best/last/resume_state SHA256为`da0eb70e0555a7800968ea8e363dcd8465fa24d5942f6aef7652f0eb32b2c601`、`c4cc0a1154e31b50e946add8c1cba8bae82b1b682639d5457a57889bcfb8e234`、`e8dbdacc7948c9327e242bf595285349c54a427645f87f7bac00a4549d09917c`，与manifest一致。该臂尚未完成；L4矩阵15/25臂，test、evaluation_l4、L6 evaluation与stress未访问。


## 230. RRNS input-reference-noise-correlation arm 达到75%预算（2026-12-20 09:17 CST）

`rrns_input_reference_noise_correlation_s20261220`达到7,500/10,000 updates。step7,500 loss0.0083665736、gradient_norm0.0028636754、learning_rate0.0000439340均有限，Selection为25.7138098851 dB；elapsed2,479.40秒。manifest、checkpoint与Selection log同步到7,500步；best/last/resume_state SHA256为`e65d83bd85338462abd3e1edf8747810e3eeb584ff346d48c3b3c4ceef8d0c96`、`63340634564e290f62d248651abfc6599566384dfa40d1b4091220825583a874`、`be59da8371d1db5617140370abd7996597819d14bb470c858bf867721f489427`，与manifest一致。该臂尚未完成；L4矩阵15/25臂，test、evaluation_l4、L6 evaluation与stress未访问。


## 231. RRNS input-reference-noise-correlation arm 完成并审计通过（2026-12-20 09:33 CST）

`rrns_input_reference_noise_correlation_s20261220`完成10,000/10,000 updates。clean-development_l4 nominal Selection best/final为25.88836138695/25.68160200119 dB（best step6,500）；elapsed3,307.19秒、吞吐3.02372 updates/s、峰值allocated/reserved 513,501,696/903,872,512 bytes。独立完整性审计v1a 13/13项通过：训练日志101行、Selection日志20行，更新步序与数值有限；config、manifest、freeze、3项checkpoint、12项源码和canonical input fingerprint哈希闭合；保护标记均false。审计文件：[integrity_audit_v1a.json](../../experiments/phase_l_robust_noisy_supervision_20261216/l4_v3_single_factor_seed20261220_u10000_b64_v1/runs/rrns_input_reference_noise_correlation_s20261220/integrity_audit_v1a.json)。

矩阵从15/25推进到16/25，编排器已进入`random_reference_noise_correlation_s20261220`。单臂Selection不用于因素排名；test、evaluation_l4、L6 evaluation与stress未访问。


## 232. Random reference-noise-correlation arm 达到25%预算（2026-12-20 09:47 CST）

`random_reference_noise_correlation_s20261220`到2,500/10,000 updates；step2,500 loss0.0084792217、gradient_norm0.0098225727、learning_rate0.0002560660均有限，Selection为29.3738097548 dB，elapsed881.89秒。manifest与checkpoint同步到2,500步；best/last/resume_state SHA256为`49a97fcef13375c30cbdd6fcfc2d85abd375eaf78a35fc33d24d00b5a21a773a`、`49575e6deb81236857f39b5b4292f95d19713cf16c8c333e90ddfb94a7e058b0`、`7c22366ba006fab5bc8209600345f0ff7eb335eb47fff511ba1b4643721a6610`，与manifest记录一致。训练日志到2,600步，loss0.0081415353、gradient_norm0.0105594920均有限。该臂尚未完成，L4矩阵16/25臂；evaluation_l4、L6 evaluation、stress和test未访问。


## 233. Random reference-noise-correlation arm 达到50%预算（2026-12-20 10:01 CST）

`random_reference_noise_correlation_s20261220`达到5,000/10,000 updates；step5,000 loss0.0087357853、gradient_norm0.0059162015、learning_rate0.00015均有限，Selection为30.3337191194 dB，elapsed1,695.09秒。manifest、checkpoint和Selection log同步至5,000步；best/last/resume_state SHA256为`9251a40d7dcdba77ebc0d8ae17c88e830551d631f1c2b70579a4385ca1c899c7`、`22c16520afa7d5b72ef0fb7cffcbc926aaf83ad9abe8b6cc999b8cc2f2d8cefb`、`fb407caf75d10214f964e0ea5490ac6ec3e63eacf779251ca1dec3624fc6796d`，与manifest一致。该臂尚未完成；L4矩阵16/25臂，evaluation_l4、L6 evaluation、stress和test未访问。


## 234. Random reference-noise-correlation arm 完成并审计通过（2026-12-20 10:33 CST）

`random_reference_noise_correlation_s20261220`完成10,000/10,000 updates。clean-development_l4 nominal Selection best/final为30.4093986899/30.3939639330 dB（best step8,500）；elapsed3,390.32秒、吞吐2.94958 updates/s、峰值allocated/reserved 515,066,880/903,872,512 bytes。独立完整性审计v1a 13/13通过：训练日志101行、Selection日志20行，步序与数值有效；config、manifest、freeze、3项checkpoint、12项源码及canonical input fingerprint哈希闭合；test/evaluation_l4/L6/stress标记为false。审计文件：[integrity_audit_v1a.json](../../experiments/phase_l_robust_noisy_supervision_20261216/l4_v3_single_factor_seed20261220_u10000_b64_v1/runs/random_reference_noise_correlation_s20261220/integrity_audit_v1a.json)。

矩阵从16/25推进到17/25，进入`conditioned_reference_noise_correlation_s20261220`；当前日志到700步、manifest/checkpoint/Selection到500步（Selection28.6702141091 dB），训练数值有限。test、evaluation_l4、L6 evaluation与stress未访问。


## 235. Conditioned reference-noise-correlation arm 达到50%预算（2026-12-20 10:57 CST）

`conditioned_reference_noise_correlation_s20261220`达到5,000/10,000 updates。step5,000 loss0.0087371012、gradient_norm0.0060334825、learning_rate0.00015均有限，Selection为30.2574589029 dB；elapsed1,702.64秒。manifest、checkpoint与Selection log同步到5,000步；best/last/resume_state SHA256为`d02625cd8e9512c280c257b631592f1945ef05890c4c6c2bd1e5b97081bb2ca6`、`5bd8ee0abffc612a11cea53605df9e2a73973d9282af413b6d07d7fb4e5a56db`、`ac64e7081497d2e6230329d3b9356ff60b19c376129076fae690da4c91b08b79`，与manifest一致。该臂尚未完成；L4矩阵17/25臂，test、evaluation_l4、L6 evaluation和stress未访问。


## 236. Conditioned reference-noise-correlation arm 达到75%预算（2026-12-20 11:12 CST）

`conditioned_reference_noise_correlation_s20261220`到7,500/10,000 updates；step7,600 loss0.0087016188、gradient_norm0.0108773764、learning_rate0.0000406547均有限，Selection step7,500为30.3581729457 dB，elapsed2,588.23秒。manifest/checkpoint/Selection同步到7,500步；best/last/resume_state SHA256为`ea2bcff6f4c5440e765da5664cb1559fd6194b55b070c9ab14ae4638bf7d1569`、`4f2d8ab5fd6bb6983aa1ed0940986f69c32e08d0396dab85f1cfe095f402cc23`、`e41260bc1d0ba4dfd2ada029d185f6265fa6e251b0f2f296f541874a1db9332f`，与manifest一致。该臂尚未完成；L4矩阵17/25臂，test、evaluation_l4、L6 evaluation和stress未访问。


## 237. Conditioned reference-noise-correlation arm 完成并审计通过（2026-12-20 11:27 CST）

`conditioned_reference_noise_correlation_s20261220`完成10,000/10,000 updates。clean-development_l4 nominal Selection best/final为30.3987105042/30.3775713816 dB（best step9,000）；elapsed3,406.33秒、吞吐2.93571 updates/s、峰值allocated/reserved 518,233,088/905,969,664 bytes。独立完整性审计v1a 13/13项通过：训练日志101行、Selection日志20行，步序与数值有限；config、manifest、freeze、checkpoint、source/input fingerprint哈希闭合，保护标记false。审计文件：[integrity_audit_v1a.json](../../experiments/phase_l_robust_noisy_supervision_20261216/l4_v3_single_factor_seed20261220_u10000_b64_v1/runs/conditioned_reference_noise_correlation_s20261220/integrity_audit_v1a.json)。

矩阵从17/25推进到18/25，进入`rrns_reference_noise_correlation_s20261220`。当前日志到100步，step100 loss0.0092245657、gradient_norm0.0072757857、learning_rate0.0002999260均有限；manifest和Selection尚未落盘。test、evaluation_l4、L6 evaluation和stress未访问。


## 238. RRNS reference-noise-correlation arm 达到25%预算（2026-12-20 11:40 CST）

`rrns_reference_noise_correlation_s20261220`到2,500/10,000 updates；step2,500 loss0.0082672844、gradient_norm0.0176433353、learning_rate0.0002560660均有限，Selection27.2287802100 dB，elapsed825.64秒。manifest、checkpoint与Selection log同步到2,500步；best/last/resume_state SHA256为`3426ef58c4088fd56ef6d3d6c9767af2fa61ac898aa1f2a04454fd4327aafa1d`、`9bfd49e8abd53dc9b6348ad9de2273ec40f106e3b4ab3199550d4cea4e55dc30`、`63c08ae14b578953788f8bc01b53df0cecb336119633f32f0ba19e990a2d9e6d`，与manifest一致。该臂尚未完成；L4矩阵18/25臂，evaluation_l4、L6 evaluation、stress和test未访问。


## 239. RRNS reference-noise-correlation arm 达到50%预算（2026-12-20 11:54 CST）

`rrns_reference_noise_correlation_s20261220`达到5,000/10,000 updates。step5,000 loss0.0087690670、gradient_norm0.0198456846、learning_rate0.00015均有限，Selection27.4748639762 dB；manifest/checkpoint/Selection同步到5,000步。随后日志到5,100步，loss0.0087289419、gradient_norm0.0086911524、learning_rate0.0001452884均有限，elapsed1,685.61秒。best/last/resume_state SHA256为`62aa9c28b09f9e3d38cdad6a9ec7c197d5b0d923af7254b52be23638b1b1bb42`、`7f4dbe919d1033d3b5abe7d11d4668232f2cc6399e9e7c4237c44c81cead533b`、`cca10354d190e94bd1c9a16d1176ef83ac75bae6d36c17a23b676cfcee034e76`，与manifest一致。该臂尚未完成；L4矩阵18/25臂，test、evaluation_l4、L6 evaluation和stress未访问。


## 240. RRNS reference-noise-correlation arm 完成并审计通过（2026-12-20 12:23 CST）

`rrns_reference_noise_correlation_s20261220`完成10,000/10,000 updates。clean-development_l4 nominal Selection best/final为27.7224250361/27.2418027595 dB（best step6,000）；elapsed3,307.01秒、吞吐3.02388 updates/s、峰值allocated/reserved 522,427,392/910,163,968 bytes。独立完整性审计v1a 13/13通过，训练日志101行和Selection日志20行步序正确、数值有限；config、manifest、freeze、checkpoint、source/input-fingerprint哈希闭合，保护标记false。审计文件：[integrity_audit_v1a.json](../../experiments/phase_l_robust_noisy_supervision_20261216/l4_v3_single_factor_seed20261220_u10000_b64_v1/runs/rrns_reference_noise_correlation_s20261220/integrity_audit_v1a.json)。

矩阵由18/25推进至19/25，进入`random_shift_px_s20261220`；当前日志到100步，step100 loss0.0052191457、gradient_norm0.0087276339、learning_rate0.0002999260均有限；manifest/Selection尚未落盘。test、evaluation_l4、L6 evaluation及stress未访问。


## 241. Random shift arm 达到25%预算（2026-12-20 12:38 CST）

`random_shift_px_s20261220`达到2,500/10,000 updates。step2,500 loss0.0041603558、gradient_norm0.0153649046、learning_rate0.0002560660均有限，clean-development_l4 nominal Selection为29.3851531073 dB；当前best为29.7519674674 dB（step2,000），elapsed847.55秒。best/last/resume_state checkpoint实际SHA256与run manifest一致。L4矩阵完成并审计19/25臂；该单臂仍在训练，尚未完成态审计。单臂Selection不用于跨因素排名；evaluation_l4、L6 evaluation、stress和test均未访问。


## 242. Random shift arm 达到50%预算（2026-12-20 12:51 CST）

`random_shift_px_s20261220`达到5,000/10,000 updates。step5,000 loss0.0041975859、gradient_norm0.0060408365、learning_rate0.0001500000均有限，clean-development_l4 nominal Selection为30.2511320859 dB；当前best为30.2648073137 dB（step4,000），elapsed1,695.48秒。best/last/resume_state checkpoint实际SHA256均与run manifest一致。L4矩阵完成并审计19/25臂；该单臂仍在训练，尚未完成态审计。单臂Selection不用于跨因素排名；evaluation_l4、L6 evaluation、stress和test均未访问。


## 243. Random shift arm 达到75%预算（2026-12-20 13:05 CST）

`random_shift_px_s20261220`达到7,500/10,000 updates。step7,500 loss0.0038273411、gradient_norm0.0073714562、learning_rate0.00004393398均有限，clean-development_l4 nominal Selection为30.4382487610 dB且为目前best；elapsed2,546.71秒。best/last/resume_state checkpoint实际SHA256均与run manifest一致。训练日志继续到7,600步，最新Selection和耐久检查点同步到7,500步。L4矩阵完成并审计19/25臂；该单臂尚未完成态审计。单臂Selection不用于跨因素排名；evaluation_l4、L6 evaluation、stress和test均未访问。


## 244. Random shift arm 完成并审计通过（2026-12-20 13:21 CST）

`random_shift_px_s20261220`完成10,000 updates。clean-development_l4 nominal Selection best/final为30.4908193424/30.4802809879 dB（best step9,500）；elapsed3,394.57秒、吞吐2.94588 updates/s、峰值allocated/reserved 524,528,128/914,358,272 bytes。独立完整性审计v1a 13/13项通过：训练日志101行、Selection日志20行，步序和数值有效；config、manifest、freeze、checkpoint、12项源码哈希与input fingerprint闭合，保护标记false。审计文件：[integrity_audit_v1a.json](../../experiments/phase_l_robust_noisy_supervision_20261216/l4_v3_single_factor_seed20261220_u10000_b64_v1/runs/random_shift_px_s20261220/integrity_audit_v1a.json)。

矩阵由19/25推进到20/25，当前进入`conditioned_shift_px_s20261220`，训练日志到400步且数值有限；manifest与Selection尚未落盘。单臂Selection不用于跨因素排名；evaluation_l4、L6 evaluation、stress和test未访问。


## 245. Conditioned shift arm 达到25%预算（2026-12-20 13:34 CST）

`conditioned_shift_px_s20261220`达到2,500/10,000 updates。step2,500 loss0.0041567418、gradient_norm0.0160611966、learning_rate0.0002560660均有限，clean-development_l4 nominal Selection为29.4459772706 dB；当前best为29.7592902109 dB（step2,000），elapsed850.81秒。best/last/resume_state检查点实际SHA256均与run manifest一致。L4矩阵完成并审计20/25臂；该单臂仍在训练，尚未完成态审计。单臂Selection不用于跨因素排名；evaluation_l4、L6 evaluation、stress和test均未访问。


## 246. Conditioned shift arm 达到50%预算（2026-12-20 13:48 CST）

`conditioned_shift_px_s20261220`达到5,000/10,000 updates。step5,000 loss0.0041995230、gradient_norm0.0038898079、learning_rate0.0001500000均有限，clean-development_l4 nominal Selection为30.2337499931 dB且为本臂目前best；elapsed1,702.91秒。best/last/resume_state检查点实际SHA256均与run manifest一致。训练日志已继续到5,100步，最新Selection与耐久检查点同步到5,000步。L4矩阵完成并审计20/25臂；该单臂仍在训练，尚未完成态审计。单臂Selection不用于跨因素排名；evaluation_l4、L6 evaluation、stress和test均未访问。


## 247. L4 v3单因素矩阵完成（2026-12-21 10:13 CST）

冻结矩阵`l4_v3_single_factor_seed20261220_u10000_b64_v1`的anchor与8因素×3模式共25臂全部完成10,000 updates。独立审计目录扫描确认25/25臂均至少有一份`PASS`完整性审计。矩阵状态为`development_screen_complete_combination_unselected`；single-factor per-group metrics SHA256为`cc32a7c6c3e160f7e3fda01155997cd61a5eccb574474311f8d9875e0fe69dd5`，reference target diagnostics SHA256为`0deb87319fd3b7c0295d1bbe4de291dc77b6a6111aa7463410afc19b2af8f6aa`。无test/evaluation/stress访问。

## 248. L4 v3因子分析与冻结组合选择完成（2026-12-21 10:13 CST）

分析覆盖256个`development_l4`组，manifest为complete。按v3a规则，入选`looks=1`（paired PSNR下降11.295367 dB、SSIM下降0.618038；两阈值满足）与`intensity_scale=0.6`（PSNR下降11.198563 dB，五项预登记阈值均满足）。其他因素即使符合筛选资格也未进入最多两因素组合。该选择用于后续development screen，不构成独立验证或晋级。决策JSON SHA256为`92a82001bb1cad2fdbdf115a9ec58ff32b62cef58c8cafb2dd873d183c2edcb7`，开发逐组指标哈希与矩阵输出一致。`l4_input_degradation_response.png`和`l4_reference_target_contamination.png`及各自PDF已人工视觉检查；图件清晰、标签完整，未见裁切/重叠。分析路径为`experiments/phase_l_robust_noisy_supervision_20261216/l4_v3_factor_analysis_20261221_v1/`。

## 249. L4 v3a组合screen已启动（2026-12-21 10:13 CST）

组合配置固定seed20261220、四臂、每臂20,000 updates、batch64、LR 3e-4、features32/blocks8、CUDA；命令/config已写入`l4_v3_combination_seed20261221_u20000_b64_v1/`。截至本记录，run process仍在生成fixed train、factor-randomized train和development banks；`training_status.json`尚未出现，故实际optimizer updates尚未开始。GPU查询为约5%利用率、约1.4 GiB显存占用，CPU构造进程约100%单核；这只描述预处理期，不是训练性能。项目分区余量约20 GB，未执行清理。evaluation_l4、L6 evaluation、stress、test仍false。


## 250. L4 v3a fixed arm 进入训练（2026-12-21 10:19 CST）

此前数据银行构造已结束，`training_status.json`为running。首臂`fixed_s20261220`日志到700/20,000 updates：step700 loss 0.0050230506、gradient_norm 0.0276872201、LR 0.0002990941，均有限；elapsed 247.91秒。clean-development_l4 nominal Selection在step500为28.4624205455 dB。matrix `completed_arms`仍为空；evaluation_l4、L6 evaluation、stress和test flags为false。GPU查询为99%利用率、显存2097 MiB used（查询时快照），只代表当前观测，不作为峰值资源报告。


## 251. L2/L3汇总图与PDF检查（2026-12-21 10:37 CST）

新增`phase_l_summary_figures.py`，从L2八个完整run的matrix/results及Selection CSV、L3六方法的256组`metric_summary.csv`与最终paired bootstrap CSV生成4张白底图：L2 best/final开发Selection PSNR、L2训练耗时/峰值保留显存、L3 best/final开发均值PSNR、L3 final方法相对单参考的逐组配对95% bootstrap区间。manifest SHA256为`16dde7077951a8617efb5ce1393cbefc8fa0f2ca3c30cdc6fa0b1a7cab0c1e61`，写入生成器源码、数据文件和WenQuanYi Zen Hei字体哈希；所有evaluation_l4/L6/stress/test flags均false。

生成器`py_compile`通过。PNG已目视检查，PDF由`pdftoppm`实际渲染并复查；`pdffonts`确认四份PDF均嵌入WenQuanYi Zen Hei，中文可提取。v1因缺少CJK字形、v2因仓库外字体路径未进入manifest而失败，v3/v4经目视后被更清晰的类别点图替代；相关首版图与failure/revision记录均保留，最终引用v5。图件路径：`experiments/phase_l_robust_noisy_supervision_20261216/phase_l_results_and_cost_figures_20261221_v5/`。所有曲线都是单seed、已重复使用的development数据，不能作为独立泛化或正式门槛。
# 252. L4 v3a组合训练继续与L5 v1z软件验证（2026-12-21 10:45 CST）

L4 v3a组合训练的`fixed_s20261220`臂已推进到5,100/20,000 updates。step5,100的loss为0.0042260317、gradient norm为0.0153147245、learning rate为0.0002543869，均为有限值；step5,000 clean-development Selection PSNR为30.3488653600 dB。训练和评价数据哈希已冻结，四臂仍在串行队列中；training_status显示尚无完成arm。evaluation_l4、L6 evaluation、stress与project test尚未访问。

L5 v1z真实RTC screen脚本通过Python 3.13 `py_compile`；隐藏CUDA设备执行其8项定向测试全部通过（2.63秒），覆盖RTC目标构造、Lee滤波、noisy-target指标、CPU训练更新/非有限loss失败和checkpoint不可覆盖。该结果只验证软件合同；10个GPU stage尚未开始。下一步按冻结队列先完成L4四臂及独立审计，再执行一次性evaluation_l4，之后启动L5训练。

# 253. L4 screen、analysis与组合runner定向测试（2026-12-21 10:49 CST）

`phase_l_l4_screen_v3.py`、`phase_l_l4_analysis_v3.py`与`phase_l_l4_combination_v3.py`通过`py_compile`；对应三个pytest文件共12项通过（17.18秒，CUDA设备隐藏）。因仓库根部pytest配置将主工作区同名`scripts`包置于导入路径前端，直接收集时出现模块找不到；后续通过`tests/conftest.py`固定当前phase_l worktree导入路径并复测，路径问题修复见第254节。

# 254. 修复Phase L worktree pytest导入优先级（2026-12-21 11:02 CST）

新增`tests/conftest.py`，在pytest收集阶段把当前Phase L worktree根目录置于`sys.path`首位，避免父仓库的同名`scripts`包遮蔽本分支源码。`conftest.py`和L5 runner通过`py_compile`；L4 screen、L4分析、L4组合与L5 RTC screen四个测试文件共20项通过（16.56秒，CUDA隐藏）。该改动只修正隔离worktree中的测试导入，不改模型、协议或历史结果。

# 255. L6正式三配对seed协议冻结（2026-12-21 11:08 CST）

在读取L6任何development/evaluation/stress像元之前，冻结`phase_l_l6_formal_v1.json`，SHA256为`aecdb3f734cc5c719b6365b87a2a518f7be653fe2946137ffbbb34c685962c04`。协议覆盖7种方法、3个配对seed、共同20,000更新预算、64 batch、256个独立checkpoint-selection group、512个sealed evaluation group和4,096个sealed stress group；压力条件由18个预登记stratum组成。关键裁决为EDSR M1 noisy/clean的−0.15 dB非劣门、随机退化M8候选相对development选定最强noisy baseline的+0.05 dB及paired置信界门，并沿用L4 v3结构/辐射护栏；另设同架构M8-fixed机制控制。RRNS未列入正式候选，因为L3 development分析显示其相对等权M8约低3.94 dB；conditioned仅作需要元数据的辅助诊断。协议结构检查验证JSON、18个唯一strata、3 seeds与相关协方差约束均通过。development、evaluation、stress与project test仍未访问。

# 256. L6正式runner与分层paired分析实现（2026-12-21 11:35 CST）

新增`phase_l_l6_formal_v1.py`训练/评价编排和`phase_l_l6_analysis_v1.py`统计入口。L6训练实现依协议使用7方法×3配对seed、固定共同train groups、四条件development selection；完成全部checkpoint/source/config核验后才冻结evaluation与stress访问。三个允许参与same-supervision stress baseline选择的方法，其各seed best development PSNR会先写入单独选择文件并由freeze manifest绑定，再读取sealed cohorts。评价脚本覆盖逐组PSNR/SSIM/RMSE/MAE、均匀区、边缘、亮峰/积分、虚假亮结构以及时间/显存/参数/MAC估算；常规bicubic与Lee+bicubic基线按cohort计算一次，避免对每个模型/seed重复运行。

统计入口按method/seed/group严格对齐，计算单侧95% group-only、seed-only与hierarchical seed×group bootstrap（各10,000次），并据冻结规则评价L1 EDSR noisy-vs-clean非劣、L4随机M8对development所选noisy baseline的stress增益/护栏，以及capacity-matched固定M8控制。L6 runner和分析器在隐藏CUDA的测试环境下共8项测试通过；四文件`py_compile`通过。当前L4组合run的fixed臂已到13,600/20,000步，训练日志值有限；本节L6内容目前是软件实现与CPU合同证据，不是GPU实验结果。sealed L6 development/evaluation/stress及project test均未访问。评估中断恢复合同尚未完全实现并经故障注入，故在其完成前不能开始L6 sealed evaluation。

# 257. L6 stress条件审计与v1a修订（2026-12-21 11:42 CST）

复核`make_phase_l_group`噪声构造后发现，L6 v1里的input-reference和reference-reference相关项仅改变参考噪声；模型推理输入不含参考，评价target为clean HR，故这些stress strata不会产生可解释的输入压力。v1a作为明确父子修订保留v1原件与SHA，替换18个stress strata为实际作用于输入的looks、PSF、intensity scale、spatial input-noise条件及组合；方法、seed、数据角色、统计与gate保持不变。修订发生在任何L6 development/evaluation/stress像元读取之前。

修复了单参考stress观测中reference-pair correlation为不适用值时的转换错误。评价器现在将sealed cohorts逐角色持久化并哈希；按method×seed×cohort保存逐组指标、runtime和预选qualitative预测；恢复只接受匹配协议、freeze manifest、cohort arrays及checkpoint哈希的同一run。该恢复合同的部分输入与run结果组件由CPU故障合同测试覆盖。v1a hash为`fe4d31475d7bdaf5da0d17b24f5856f5a7cf3e66f19020eb31f3eea9583f6f18`；L6定向测试11项通过，py_compile通过。L6像元仍未访问。

# 258. L6中断恢复集成测试及L4推进（2026-12-21 11:53 CST）

对L6 evaluator执行CPU fake-run故障注入：在sealed evaluation/stress输入已分别写入并哈希后，让首个模型评价调用失败；恢复运行从固定NPZ和manifest继续，builder未再次调用，完成7方法×两角色逐组结果并更新访问标志。13项L6定向pytest全部通过，CUDA隐藏；runner/analyzer与测试文件`py_compile`通过。此测试核验同一evaluation的一次访问恢复合同，不是正式L6像元/模型实验结果。

L4 v3a fixed arm日志推进到16,900/20,000步；step16,900 loss 0.0043622665、gradient norm 0.0041100157、LR 0.0000174352、elapsed5,907.39秒均有限；best development Selection 30.5228957 dB（step16,000），evaluation_l4仍封存。

# 259–260. L6结果完整性检查与终态恢复修复（2026-12-21 15:18 CST）

L6分析器原先把正式方法逐组行数多乘2；按runner的一条method×seed×cohort×group记录修正，正式矩阵预期总数为96,768条。随后补充正常完成evaluation的重复恢复核验：验证摘要、training manifest和sealed access flags一致后返回已完成结果，并保留evaluation状态已完成、training manifest尚未写访问标记时的恢复路径。相关CPU假运行测试扩展至14项，通过`py_compile`和`git diff --check`。修复均发生在L6像元读取前；不代表L6正式数据或模型结果。


## 252. L4 v3a evaluation完成与L5真实RTC训练启动（2026-12-21 18:08 CST）

### L4 v3a组合训练与完整性

四臂fixed、random、conditioned、RRNS均按seed20261220、20,000 updates、batch64完成。每臂201行train log，更新序列递增至20,000，训练诊断数值有限；config、best checkpoint、manifest、freeze及冻结协议/source hash闭合。独立检查结果见[integrity_audit_v1.json](../../experiments/phase_l_robust_noisy_supervision_20261216/l4_v3_combination_seed20261221_u20000_b64_v1/integrity_audit_v1.json)。

### 一次性`evaluation_l4`结果

冻结evaluation cohort包含512组；四种方法均在名义输入和selected combined input（looks=1、intensity scale=0.6）下评价，形成4,096条唯一、有限的逐组指标。下表为组均值PSNR；配对区间由512组bootstrap计算。

| 方法 | 名义 PSNR (dB) | selected combined input PSNR (dB) |
|---|---:|---:|
| fixed | 30.6373 | 17.2208 |
| random | 26.1440 | 21.9214 |
| conditioned | 29.7465 | 26.3685 |
| RRNS | 25.4334 | 21.0574 |

conditioned−fixed的名义配对Δ为−0.8908 dB（95% CI [−1.0233, −0.7701]）；selected combined input下为+9.1477 dB（[+8.8021, +9.4889]）。结果支持“条件训练适应已选组合输入”的单seed观察，同时显示名义质量代价；不能将其解释为全面优越。random和RRNS在组合输入下也高于fixed，但低于conditioned。该评价只读L4 evaluation cohort；project test、L6 evaluation和L6 stress仍未访问。summary、逐组CSV和哈希见[结果目录](../../experiments/phase_l_robust_noisy_supervision_20261216/l4_v3_combination_seed20261221_u20000_b64_v1/evaluation_l4_once/)。由于退化输入由程序生成normalized intensity，这不是真实SAR辐射质量结论。

### L5 v1z真实RTC探索训练

L5 v1z使用已审计RTC资产、冻结VV/VH训练尺度及M1/M3/RRNS、DN→SR目标，按batch64和每stage5,000 updates串行训练。当前run目录见[实验记录](../../experiments/phase_l_robust_noisy_supervision_20261216/l5_real_rtc_screen_20261218_v1z/)。截至18:06 CST，VV EDSR-M1到1,100/5,000；run manifest将project test、evaluation、stress与development读取标记保持false。全部checkpoint冻结后才读取4个已访问探索开发组作M3 noisy pseudo-target一致性报告；不以该结果选择模型，且不称为clean SAR recovery。

DN→SR stage1 target fingerprint现修正为绑定`clean_lr`，与`clean_development_lr` selection一致。`py_compile`通过，相关CPU测试1/1通过；既有run未回写。L6正式工作仍按冻结v1a执行，最终阶段裁决待L6结果完成。


## 253. L5 v1z前两阶段完成（2026-12-21 18:58 CST）

VV EDSR-M1与VV EDSR-M3-equal各完成冻结的5,000 updates，stage elapsed分别为1,602.6秒与1,601.5秒，使用batch64和CUDA；train MSE/gradient均为有限数值。当前VV EDSR-RRNS刚启动。训练checkpoint每500步生成，前两stage step_000500至step_005000文件均存在；项目test、L4 evaluation、L6 evaluation、stress及开发像元访问标记仍为false。该记录只报告训练进度，不作pseudo-target质量或方法间结论。


## 254. VV RRNS完成、DN→SR开始（2026-12-21 19:25 CST）

VV EDSR-RRNS完成冻结的5,000 updates，elapsed 1,601.7秒，最终记录MSE 0.0003270605、gradient norm 0.0018745，均有限；500步至5,000步checkpoint已生成。训练队列自动进入VV DN→SR stage1，截至记录时200/5,000步、elapsed 52.9秒。运行仍为CUDA串行、batch64、seed20261221；test、L4 evaluation、L6 evaluation/stress和development像元读取标记保持false。没有在checkpoint冻结前进行L5评价或模型比较。


## 255. VV DN→SR stage1完成并进入stage2（2026-12-21 19:47 CST）

VV DN→SR stage1完成5,000 updates，elapsed 1,312.2秒，末次MSE 0.0003043879、gradient norm 0.005344，均有限。runner已写入最终checkpoint并开始VV DN→SR stage2。L5十stage队列完成4/10；CUDA batch64、seed20261221保持冻结。尚未读取开发像元、执行模型评价或打开L6 evaluation/stress/project test。


## 256. VV DN→SR完成、VH队列启动（2026-12-21 20:19 CST）

VV DN→SR stage2完成5,000 updates，elapsed 1,976.2秒，末次MSE 0.0004248206、gradient norm 0.0012997，均有限。至此VV的EDSR-M1、M3-equal、RRNS和DN→SR两阶段共5个冻结stage全部完成；runner已转入VH EDSR-M1。L5队列完成5/10，训练配置保持batch64、seed20261221和CUDA串行。evaluation及封存角色仍未访问。


## 257. VH EDSR-M1完成（2026-12-21 20:46 CST）

VH EDSR-M1完成5,000 updates，elapsed 1,601.6秒，末次MSE 0.0004372795、gradient norm 0.0017113均有限；runner已启动VH EDSR-M3-equal。L5总队列完成6/10 stage，batch64和seed20261221不变。开发组评价尚未开始，项目test与L6封存队列未访问。


## 258. VH EDSR-M3-equal完成（2026-12-21 21:12 CST）

VH EDSR-M3-equal完成5,000 updates，elapsed 1,601.8秒，末次MSE 0.0003388004、gradient norm 0.0023027均有限；runner已开始VH RRNS。L5训练队列完成7/10 stage。仍未读取开发像元或启动评价，test和L6封存队列保持关闭。


## 259. VH RRNS完成、DN→SR队列推进（2026-12-21 21:39 CST）

VH RRNS完成5,000 updates，elapsed 1,601.7秒，末次MSE 0.0003687462、gradient norm 0.0020339均有限；runner已转入VH DN→SR stage1。L5十stage队列完成8/10。开发组和项目test/L6 evaluation/stress仍未读取。


## 260. VH DN→SR stage1完成并进入最后stage（2026-12-21 22:01 CST）

VH DN→SR stage1完成5,000 updates，elapsed 1,320.0秒，末次MSE 0.0002842647、gradient norm 0.0020807均有限；runner已开始VH DN→SR stage2。L5 v1z十stage训练队列完成9/10。尚未访问development像元作评价；project test与L6 evaluation/stress仍封存。


## 261. L5 v1z训练、真实RTC探索评价完成并启动L6（2026-12-21 22:55 CST）

### 训练与独立完整性核验

L5 v1z按冻结顺序完成VV和VH的EDSR-M1、EDSR-M3-equal、EDSR-RRNS、DN→SR stage1和stage2，共10个stage；每stage 5,000 updates、batch64、seed20261221，模型checkpoint每500步保存。GPU训练时间合计16,353.5秒。新增的独立核验器`phase_l_l5_integrity_audit_v1.py`检查协议、配置、source/input/L2状态哈希、10个训练日志、100个checkpoint、评价CSV和原始图件哈希，核验结果为PASS，记录在[完整性审计](../../experiments/phase_l_robust_noisy_supervision_20261216/l5_real_rtc_screen_20261218_v1z/integrity_audit_v1.json)。

### 一次性探索评价

冻结协议规定对4个已访问探索地理组、每组VV/VH和4个日期共32个anchor评价；各方法都与不含anchor日期的三参考均值M3 noisy pseudo-target比较。形成192条per-anchor、48条group summary和12条method summary。下表给出四组等权normalized-domain RMSE均值和四组RMSE中位数：

| 极化 | 方法 | 组等权平均RMSE | 四组RMSE中位数 |
|---|---|---:|---:|
| VV | Bicubic | 0.015582 | 0.002213 |
| VV | Lee + Bicubic | 0.015345 | 0.001964 |
| VV | EDSR M1 | 0.015513 | 0.002236 |
| VV | EDSR M3-equal | 0.014087 | 0.002118 |
| VV | EDSR RRNS | 0.014231 | 0.002152 |
| VV | DN→SR M1 | 0.015281 | 0.002078 |
| VH | Bicubic | 0.011138 | 0.002915 |
| VH | Lee + Bicubic | 0.011148 | 0.002559 |
| VH | EDSR M1 | 0.014631 | 0.002819 |
| VH | EDSR M3-equal | 0.010208 | 0.002793 |
| VH | EDSR RRNS | 0.012812 | 0.002821 |
| VH | DN→SR M1 | 0.012565 | 0.002607 |

EDSR M3-equal的组等权平均RMSE在VV/VH均为训练方法中最低；`URB-04`组的RMSE点明显高于其余三组，导致均值高于四组中位数，显示结果存在地理组异质性。[逐组散点图](../../experiments/phase_l_robust_noisy_supervision_20261216/l5_real_rtc_screen_20261218_v1z/evaluation/attempt_01/figures_performance_v1/l5_group_rmse_comparison.png)与[PDF](../../experiments/phase_l_robust_noisy_supervision_20261216/l5_real_rtc_screen_20261218_v1z/evaluation/attempt_01/figures_performance_v1/l5_group_rmse_comparison.pdf)按预登记方法呈现全部组值及四组均值，不绘置信区间。该数据集无clean SAR reference，且开发组已用于先前来源/资格工作，故这里只报告与含噪pseudo-target的一致性，不计算显著性区间、不作模型选择，也不宣称真实clean-SAR恢复精度。完整逐anchor与逐group数值见[CSV目录](../../experiments/phase_l_robust_noisy_supervision_20261216/l5_real_rtc_screen_20261218_v1z/evaluation/attempt_01/)。

### 图件显示说明与L6进展

原始八幅L5 qualitative panels保留冻结的`asinh(scaled intensity/0.1)`共同映射；低强度值在该映射下视觉上接近黑色。另生成了[CJK标题补充图](../../experiments/phase_l_robust_noisy_supervision_20261216/l5_real_rtc_screen_20261218_v1z/evaluation/attempt_01/figures_cjk_caption_supplement_v1/)，标题字体已修复，panel像素和色阶保持与原图一致；补充图不重新推理、不改变指标，也不通过亮度调整重写历史显示。

L6 v1a在L5训练/评价和哈希审计完成后，于22:50 CST启动7方法×3配对seed、20,000 updates、batch64 CUDA矩阵。当前首个`edsr_clean_m1_s20261222` run处于训练中。development selection已按冻结协议访问；L6 evaluation512、stress4096与project test尚未访问。训练开始前分区可用空间约20 GB；后续继续监控实际资源、日志与checkpoint完成度。

## 262. L6训练进度与后处理图件验证（2026-12-21 23:43 CST）

L6 v1a冻结训练矩阵保持7方法×3配对seed、每run 20,000 updates、batch64。首个`l1_c_s20261222`（EDSR clean-M1）run达到8,000步，末次loss 0.00124931、gradient norm 0.01159525均有限；尚无完整run，21-run矩阵manifest仍在training。development selection已按协议访问，evaluation、stress与project test flags均为false。

新增[Phase L6图件生成器](../../scripts/phase_l_l6_figures_v1.py)与[定向测试](../../tests/test_phase_l_l6_figures_v1.py)。测试以合成临时fixture验证图件生成和test-access fail-closed；2/2通过，Python编译通过。图件规划覆盖收敛曲线、evaluation/stress指标、18个退化strata、推理质量/成本、预登记8类样本固定裁剪、绝对误差图及目标确定的亮点/边缘剖面。生成器只读取正式评价CSV、分析JSON与冻结定性NPZ，不加载checkpoint、不重跑推理；它没有读取任何L6 sealed pixel。

随后一次独立GPU状态查询返回`nvidia-smi`无法与驱动通信；训练CSV之后仍推进至8,000步。该查询故障不改变冻结配置或评价边界，也没有触发重启。训练开始时GPU状态快照与约20 GB分区余量保留在前述资源记录。

## 263. L6首个正式run达到半程（2026-12-21 23:54 CST）

首个`l1_c_s20261222` run达到10,100/20,000 updates；末次loss 0.00112970、gradient norm 0.00583055均有限。training manifest仍为`training`且`completed_runs`为空；evaluation、stress及project test flags均为false。保持原有配置，不对当前单个run的loss作跨方法推断。独立GPU状态查询仍不可用的观察见第262节；训练日志继续推进。

## 264. L6跨日训练继续（2026-12-22 00:00 CST）

首个`l1_c_s20261222` run推进至11,100/20,000 updates，末次loss 0.00163364、gradient norm 0.00486357均有限。manifest仍为0/21 run complete，evaluation/stress/test flags均false。自动后处理监视器继续等待冻结门。没有进行GPU重启、配置变更或sealed cohort访问。

## 265. L6首个run达到60%预算（2026-12-22 00:05 CST）

首个`l1_c_s20261222` run达到12,000/20,000 updates，末次loss 0.00168161、gradient norm 0.00422798均有限。training manifest仍为`training`、0/21 run complete，evaluation/stress/test flags均false。仅记录单个run的数值状态，不将其解释为方法比较。

## 266. L6首个run达到约三分之二预算（2026-12-22 00:11 CST）

首个`l1_c_s20261222` run达到13,100/20,000 updates，末次loss 0.00116607、gradient norm 0.00242287均有限。training manifest仍为`training`、0/21 complete；evaluation、stress与project test flags均false。训练配置和已冻结gate未改变。

## 267. L6首个run达到75%预算（2026-12-22 00:21 CST）

首个`l1_c_s20261222` run达到15,000/20,000 updates，末次loss 0.00133823、gradient norm 0.00767399均有限。training manifest仍为`training`、0/21 complete；evaluation、stress与project test flags均false。记录仅用于run进度和数值有效性监控。

## 268. L6首个run达到90%预算（2026-12-22 00:37 CST）

首个`l1_c_s20261222` run达到18,000/20,000 updates，末次loss 0.00142127、gradient norm 0.00302967均有限。training manifest仍为`training`、0/21 complete；evaluation、stress与project test flags均false。后续仍需完成全部21个训练run与冻结审计。

## 269. L6首个正式run完成（2026-12-22 00:49 CST）

`l1_c_s20261222`（EDSR clean-M1）完成20,000/20,000 updates，最终loss 0.00128969、gradient norm 0.00150936有限；runner记录为completed。第二个`l1_d_s20261222`（EDSR noisy-M1）已开始并推进至100/20,000。当前matrix manifest记录1/21 complete，整体checkpoint freeze尚未发生；evaluation/stress/project test仍为false。

## 270. L6第二个run达到25%预算（2026-12-22 01:15 CST）

第二个`l1_d_s20261222` run达到5,000/20,000 updates，末次loss 0.01887359、gradient norm 0.00740037均有限。首个run保持complete，matrix manifest为1/21；evaluation、stress和project test仍未访问。第二个run的数值仅作训练监控。

## 271. L6第二个run达到半程（2026-12-22 01:42 CST）

第二个`l1_d_s20261222` run达到10,000/20,000 updates，末次loss 0.02405276、gradient norm 0.00804213均有限。manifest仍为1/21 complete，evaluation、stress与project test flags均false。

## 272. L6第二个run达到15,300步（2026-12-22 02:11 CST）

第二个`l1_d_s20261222` run达到15,300/20,000 updates，末次loss 0.02178787、gradient norm 0.00593312均有限。矩阵manifest仍记录1/21 complete；evaluation、stress与project test flags均false。该训练进度不构成方法性能结论。

## 273. L6前两个正式run完成（2026-12-22 02:37 CST）

`l1_c_s20261222`（EDSR clean-M1）和`l1_d_s20261222`（EDSR noisy-M1）均完成20,000 updates并登记在矩阵manifest中，最终loss/gradient norm分别为0.00128969/0.00150936和0.02327409/0.00355552，均有限。第三个`l1_e_s20261222`（DN→SR clean）stage1 denoiser已开始并到200步，记录值有限。矩阵为2/21 complete，evaluation、stress与project test均未访问。

## 274. DN→SR clean stage1达到1,500步（2026-12-22 02:43 CST）

第三个`l1_e_s20261222` run的stage1 denoiser达到1,500/20,000 updates，末次loss 0.00130911、gradient norm 0.03361144均有限。前两个EDSR-M1 run保持完成；manifest为2/21 complete。evaluation、stress与project test仍未访问。

## 275. DN→SR clean stage1达到3,000步（2026-12-22 02:49 CST）

第三个`l1_e_s20261222` run的stage1 denoiser达到3,000/20,000 updates，末次loss 0.00120783、gradient norm 0.02310695均有限。前两个EDSR-M1 run保持完成；manifest为2/21 complete。evaluation、stress与project test仍未访问。

## 276. DN→SR clean stage1达到5,100步（2026-12-22 02:59 CST）

第三个`l1_e_s20261222` run的stage1 denoiser达到5,100/20,000 updates，末次loss 0.00105667、gradient norm 0.01589459均有限。前两个EDSR-M1 run保持完成；manifest为2/21 complete。evaluation、stress与project test仍未访问。

## 277. DN→SR clean stage1达到7,000步（2026-12-22 03:07 CST）

第三个`l1_e_s20261222` run的stage1 denoiser达到7,000/20,000 updates，末次loss 0.00104109、gradient norm 0.01051722均有限。前两个EDSR-M1 run保持完成；manifest为2/21 complete。evaluation、stress与project test仍未访问。

## 278. DN→SR clean stage1达到8,100步（2026-12-22 03:12 CST）

第三个`l1_e_s20261222` run的stage1 denoiser达到8,100/20,000 updates，末次loss 0.00094272、gradient norm 0.00419730均有限。前两个EDSR-M1 run保持完成；manifest为2/21 complete。evaluation、stress与project test仍未访问。

## 279. DN→SR clean stage1达到10,000步（2026-12-22 03:21 CST）

第三个`l1_e_s20261222` run的stage1 denoiser达到10,000/20,000 updates，末次loss 0.00095397、gradient norm 0.00430577均有限。前两个EDSR-M1 run保持完成；manifest为2/21 complete。evaluation、stress与project test仍未访问。

## 280. DN→SR clean进入stage2训练（2026-12-22 03:26 CST）

`l1_e_s20261222`的stage1 denoiser完成10,000 updates；stage2 super-resolution使用seed 20261223、冻结预算10,000 updates，截至03:26达到1,000/10,000步，末次loss 0.00159956、gradient norm 0.00769717有限，clean-development selection PSNR为21.68889 dB。run整体尚未完成，矩阵manifest为2/21；evaluation、stress与project test仍未访问。

## 281. DN→SR clean stage2达到5,000步（2026-12-22 03:47 CST）

`l1_e_s20261222`的stage2 super-resolution使用seed 20261223，达到7,000/10,000 updates；末次loss 0.00174751、gradient norm 0.00380162有限，step7,000 clean-development selection PSNR为21.99251 dB。stage1已完成10,000步，run整体仍未完成；矩阵manifest为2/21，evaluation、stress与project test仍未访问。selection轨迹仅作训练过程观察。

## 282. DN→SR clean stage2达到7,000步（2026-12-22 03:59 CST）

`l1_e_s20261222`的stage2 super-resolution（seed 20261223）达到7,000/10,000 updates；末次loss 0.00174751、gradient norm 0.00380162均有限，step7,000 clean-development selection PSNR为21.99251 dB。stage1已完成10,000步，run整体未完成；矩阵manifest为2/21，evaluation、stress与project test仍未访问。selection仅作训练观察。

## 283. L6源码闭合恢复工具验证（2026-12-22 04:28 CST）

截至04:28 CST，`l1_e_s20261222`的DN→SR clean run已完成并登记，矩阵为3/21；第4个`l1_f_s20261222` DN→SR noisy stage1达到3,000/10,000步，loss 0.02111591、gradient norm 0.01855069有限。

源码审计发现，原runner的final audit把stage源码路径清单必须是外层矩阵清单子集作为条件。stage manifest多记录4个依赖文件，保存的各项SHA均与当前训练源码匹配；外层矩阵本身的源码哈希也未变化。原检查的集合约束会导致全矩阵完成后的freeze audit失败。新增独立恢复工具，逐份核验外层与stage完整清单对当前源码，并核验共同路径；同时要求21个run、各stage配置与seed/update、末行训练步数、runtime有限性、冻结manifest/config/checkpoint SHA与外层记录全部匹配。它不访问evaluation、stress或test cohort，也不改变训练协议、源码哈希、checkpoint或历史日志。

恢复工具通过6项定向测试，包括21-run/27-stage合成fixture冻结、模拟manifest原子替换中断后续写、兼容评价入口、缺日志和NaN拒绝；所有预定训练日志update行及loss/梯度/学习率/耗时均逐行核验有限。相关Python文件`py_compile`与`git diff --check`通过。该合成验收不是真实checkpoint审计。训练进程仍运行，恢复器尚未对完整真实矩阵执行；实际freeze只会在21/21且原训练进程结束后进行。原training manifest将另存逐字节备份，审计失败则不会写入`checkpoints_frozen`。watcher已切换为兼容审计入口，避免正式evaluation再次经过原集合比较缺陷。evaluation、stress和project test仍未访问。

截至04:52，对真实矩阵已有的前三个完整run和4个stage执行独立只读部分预审：总步数、全部预定日志update行、loss/gradient/LR/耗时有限性、runtime状态、config、checkpoint freeze和checkpoint/config/manifest SHA均通过；这些证据不覆盖剩余18个run，也不构成完整冻结验收。第4个DN→SR noisy stage1已达8,600/10,000步，loss与gradient norm有限。训练队列继续运行，sealed flags不变。

## 284. DN→SR noisy stage1审计通过并进入stage2（2026-12-22 05:04 CST）

第4个run `l1_f_s20261222` 的DN→SR noisy stage1完成10,000/10,000 updates。独立只读预审核验101个预定日志行及loss/gradient/learning-rate/elapsed有限性，config与seed，best checkpoint freeze，checkpoint/config/manifest SHA和stage源码闭合，全部通过。stage2使用seed 20261223，预算10,000步，截至05:04达到1,000步，loss 0.02179740、gradient norm 0.01078472有限。

这仍是一个未完成run中的stage训练记录。矩阵登记仍3/21；full matrix freeze、evaluation、stress和project test均未执行/访问。stage内clean-development selection只用于该stage训练过程中的checkpoint选择，不据此作方法比较或阶段晋级结论。

## 285. DN→SR noisy stage2达到中点（2026-12-22 05:26 CST）

`l1_f_s20261222`的stage2 super-resolution（seed 20261223）达到5,000/10,000 updates；末次loss为0.02522258、gradient norm为0.01086055，均有限。stage1完成10,000步并通过独立只读stage审计；整个run仍未登记完成，training manifest为3/21。evaluation、stress及project test保持未访问。

## 286. L6第四个run审计登记与第五个run启动（2026-12-22 05:57 CST）

`l1_f_s20261222`（DN→SR noisy）的stage2已完成10,000 updates，run已写入training manifest，矩阵推进到4/21。当前4个完整run的6个训练stage通过独立只读预审，核验覆盖预定日志行与数值有限性、update数、配置/seed、checkpoint freeze及checkpoint/config/manifest SHA。第5个`l1_c_s20261223`（EDSR-Joint clean-M1）已启动并达到800/20,000 updates；末次loss 0.00202587、gradient norm 0.05418231和learning rate 0.00029882均有限。该训练仍是冻结协议中的development selection/训练阶段；不作方法比较结论。evaluation、stress与project test仍封存。

## 287. L6 EDSR clean-M1达到5,100步（2026-12-22 06:20 CST）

第5个run `l1_c_s20261223`（EDSR-Joint clean-M1）训练日志达到5,100/20,000 updates；末次loss 0.00159132、gradient norm 0.00777150、learning rate 0.00025439均有限。step5,000 clean-development selection为21.72419 dB。该值来自训练过程内development selection，只记录checkpoint选择过程，不作为正式评价、方法比较或晋级证据。manifest仍为4/21完整run；当前run尚未完成，evaluation512、stress4096与project test均未访问。

## 288. L6 EDSR clean-M1达到10,000步（2026-12-22 06:47 CST）

第5个run `l1_c_s20261223`（EDSR-Joint clean-M1）达到10,000/20,000 updates。step10,000的clean-development selection为21.52748 dB，末次loss 0.00143894、gradient norm 0.00460109、learning rate 0.00015000均有限。selection仅来自训练过程内development checkpoint选择，不构成独立评价、方法比较或晋级证据。矩阵manifest仍为4/21；第5个run尚未完成，evaluation512、stress4096与project test均未访问。

## 289. L6 EDSR clean-M1达到15,100步（2026-12-22 07:14 CST）

第5个run `l1_c_s20261223`训练日志达到15,100/20,000 updates。step15,000 clean-development selection为21.46934 dB，末次loss 0.00129299、gradient norm 0.00240802、learning rate 0.00004228均有限。该selection属于训练过程内development checkpoint选择，不能作为独立评价或模型比较证据。矩阵仍4/21完整run；当前run未完成，evaluation512、stress4096与project test仍未访问。

## 290. L6第五个run完成并审计（2026-12-22 07:43 CST）

`l1_c_s20261223`（EDSR-Joint clean-M1）完成20,000 updates。其训练日志为201行、update顺序完整，诊断数值有限；配置、stage manifest、best checkpoint及source closure由独立恢复器只读核验通过。best clean-development selection为21.91972 dB（step2,000），训练耗时6,494.9秒，约3.079 updates/s。该PSNR只用于训练内checkpoint选择，不是evaluation性能或阶段晋级证据。审计证据JSON SHA256为`e3eec3f83d03974c2fc6138eb0efc5707ec7d9091d6134ae4818f5f5c3874a12`。第6个`l1_d_s20261223`已启动至200/20,000步，training manifest为5/21。evaluation512、stress4096及project test仍未访问。

## 291. L6第六个run达到5,100步（2026-12-22 08:09 CST）

第6个run `l1_d_s20261223`（EDSR-Joint noisy-M1）训练日志达到5,100/20,000 updates。step5,000 clean-development selection为21.52417 dB，末次loss 0.02368968、gradient norm 0.00731296和learning rate 0.00025439均有限。该selection只描述训练内checkpoint选择。当前run未完成，矩阵manifest为5/21；evaluation512、stress4096与project test未访问。

## 292. L6第六个run达到10,000步（2026-12-22 08:35 CST）

第6个run `l1_d_s20261223`（EDSR-Joint noisy-M1）达到10,000/20,000 updates。step10,000 clean-development selection为21.02438 dB；末次loss 0.02229168、gradient norm 0.00910970、learning rate 0.00015000均有限。该selection仅是训练过程内checkpoint选择记录，不作方法比较。当前run未完成，矩阵manifest为5/21；evaluation512、stress4096及project test未访问。


## 293. L6第六个run恢复后继续训练（2026-12-28 14:57:06 CST）

`l1_d_s20261223`（EDSR-Joint noisy-M1）从durable checkpoint update 15,500恢复，训练日志截至记录时到15,500/20,000 updates。末次loss 0.01698884、gradient norm 0.00409977、learning rate 0.00003594均有限；最近step15,500 clean-development selection为20.87761 dB，仅用于训练内checkpoint选择。恢复前日志中的未checkpoint step15100已保存原始副本，活动日志对齐至checkpoint后由runner恢复追加；恢复记录保存在run目录。现有证据未确定之前会话停止原因。矩阵仍为5/21，全矩阵freeze尚未执行；evaluation512、stress4096与project test未访问。


## 294. L6第六run恢复完成并进入第九run（2026-12-28 19:47:10 CST）

`l1_d_s20261223`从durable checkpoint update 15,000恢复后完成20,000 updates。活动日志原先包含未checkpoint的step15100，原CSV已保留副本；对齐后的训练日志随checkpoint恢复继续追加。独立单run审计核验checkpoint、配置、源码闭合和201行有限训练日志通过，审计SHA256为`1c3d30a29de7f1acfdf266aa36b3647a73bbb4134cbdcf4950727b78eda6adc4`；训练内best selection不作方法比较。矩阵manifest登记8/21个run，第9个`l1_c_s20261224`（EDSR-Joint clean-M1）达到5,200/20,000步，step5,000 clean-development selection为21.85638 dB，仅供训练内checkpoint选择。全矩阵freeze尚未执行；evaluation512、stress4096和project test未访问。


## 295. L6第九run的SIGTERM恢复（2026-12-28 20:04:32 CST）

第九run `l1_c_s20261224`（EDSR-Joint clean-M1）在update5500的durable checkpoint后遭遇SIGTERM，活动日志曾写到5800。完整原日志保留于`train_log_before_resume_checkpoint_5500_20261228.csv`，活动日志回齐到5500后按冻结配置恢复；恢复前核对CUDA环境、外层/stage源码闭合及`resume_state.pt` SHA均匹配。当前训练日志至5,900/20,000，末次loss 0.00155464、gradient norm 0.01443096、learning rate 0.00024006均有限。停止原因未确认。矩阵8/21，全矩阵审计/freeze尚未执行；evaluation512、stress4096和project test未访问。


## 296. L6第九run恢复后审计通过（2026-12-29 10:07:47 CST）

第九run `l1_c_s20261224`恢复后完成20,000 updates；独立闭合审计核验201行有限日志、checkpoint/config/source hash通过，审计SHA256为`07a868f4b15c0538aacaea1e4abfed1fda32314ee5726a7377d7fd089af325b2`。它是训练run完整性事实，不是正式evaluation结果。矩阵manifest登记15/21；第16个`edsr_noisy_m8_randomized_s20261222`到1,900/20,000步，最近step1,500 selection 22.78147 dB只用于训练内checkpoint选择。全矩阵audit/freeze尚未执行；evaluation512、stress4096和project test均未访问。


## 297. L6第十六run达到5,000步（2026-12-29 10:46:49 CST）

第16个run `edsr_noisy_m8_randomized_s20261222`（EDSR noisy-M8 randomized）训练日志和durable checkpoint均达到5,000/20,000 updates。末次loss 0.00625086、gradient norm 0.02906688和learning rate 0.00025607均有限；step5,000 clean-development selection 23.86404 dB仅用于训练内checkpoint选择。矩阵15/21；全矩阵freeze未执行，evaluation512、stress4096和project test未访问。


## 298. L6第十六run审计通过并推进至第十八run（2026-12-29 15:11:12 CST）

第16个run `edsr_noisy_m8_randomized_s20261222`完成20,000 updates，独立单run审计核验201行日志、有限诊断、checkpoint/config/source closure通过，审计SHA256为`1a14c3fd5af5fd31fdb5ef02f5b2336eaa58a5b34a7ad75dc03c28bc22c0b299`。矩阵manifest登记17/21个run；第18个`edsr_noisy_m8_randomized_s20261223`（EDSR noisy-M8 randomized，seed20261223）训练日志到4,600/20,000，durable checkpoint为4,500；step4,500 selection 24.07425 dB仅用于训练内checkpoint选择。全矩阵audit/freeze未执行；evaluation512、stress4096和project test未访问。


## 299. L6第十八run第二次恢复（2026-12-29 20:54:19 CST）

第18个run `edsr_noisy_m8_randomized_s20261223`会话以code143结束；durable checkpoint为update9000，训练日志曾到9100。完整原日志副本已保存，活动日志回齐至9000。恢复前核验CUDA环境、源码闭合及resume checkpoint SHA均匹配；训练按原冻结配置重启，新watcher使用独立日志。停止来源未知。当前恢复后日志到9,000/20,000。矩阵17/21，全矩阵freeze未执行；evaluation512、stress4096和project test未访问。


## 300. L6第十八run恢复后达到10,000步（2026-12-29 21:13:57 CST）

第18个run `edsr_noisy_m8_randomized_s20261223`从durable checkpoint9000恢复，活动训练日志和checkpoint均达到10,000/20,000。末次loss 0.00613678、gradient norm 0.03426126、learning rate 0.00015000均有限；step10,000 selection 23.76169 dB只作训练内checkpoint选择。未checkpoint step9100原日志副本已保留。矩阵17/21，全矩阵audit/freeze尚未执行；evaluation512、stress4096和project test未访问。


## 301. L6第十八run恢复后达到10,500步（2026-12-29 21:23:17 CST）

第18个run `edsr_noisy_m8_randomized_s20261223`训练日志与durable checkpoint均达到10,500/20,000。末次loss 0.00655937、gradient norm 0.01998913、learning rate 0.00013823均有限；step10,000 selection 23.76169 dB仍只用于训练内checkpoint选择。best、last与resume_state文件SHA256均与run manifest相符。矩阵17/21，全矩阵audit/freeze尚未执行；evaluation512、stress4096和project test未访问。


## 302. L6第十八run恢复后达到11,000步（2026-12-29 21:30:14 CST）

第18个run `edsr_noisy_m8_randomized_s20261223`训练日志与durable checkpoint均达到11,000/20,000。末次loss 0.00544832、gradient norm 0.01508469、learning rate 0.00012653均有限；step10,000 selection 23.76169 dB仍只用于训练内checkpoint选择。best、last与resume_state文件SHA256均与run manifest相符。矩阵17/21，全矩阵audit/freeze尚未执行；evaluation512、stress4096和project test未访问。


## 303. L6第十八run第二次中断并再次恢复（2026-12-29 21:48:59 CST）

第18个run `edsr_noisy_m8_randomized_s20261223`第二个runner会话以code143退出；manifest与耐久checkpoint为11,000，活动日志曾到11,400。step11,100–11,400已原样备份，活动训练日志回齐到11,000。恢复前核验CUDA环境、配置SHA、外层与stage源码闭合、best/last/resume_state SHA及resume_state完成步数；随后按原冻结命令以detached runner从11,000重启。21:48:43进程仍存活，尚无新训练日志。code143来源未确认。矩阵17/21；evaluation512、stress4096和project test仍未访问。


## 304. L6第十八run detached恢复达到11,500步（2026-12-29 22:06:02 CST）

detached runner从checkpoint11,000恢复后，训练日志与耐久checkpoint均达到11,500/20,000。末次loss 0.00563562、gradient norm 0.01429010有限；best、last与resume_state的SHA256与manifest相符。第二次code143退出前的11,100–11,400日志副本保留，退出原因未确认。训练恢复阶段同机有D2A计算进程使用GPU；L6 data-bank准备约11分钟后开始新增训练日志。矩阵17/21；evaluation512、stress4096和project test未访问。


## 305. L6第十八run detached恢复达到12,500步（2026-12-29 22:14:51 CST）

detached runner活动日志到12,700，耐久checkpoint到12,500/20,000；末次loss 0.00593936、gradient norm 0.01684990有限，checkpoint SHA与manifest匹配。第18个run仍在训练，L6矩阵17/21；evaluation512、stress4096和project test保持封存。


## 306. L6第十八run detached恢复达到13,000步（2026-12-29 22:17:45 CST）

detached runner活动日志到13,100，耐久checkpoint到13,000/20,000。末次loss 0.00557663、gradient norm 0.02249966有限；checkpoint SHA与manifest匹配。第18个run继续训练，矩阵17/21；evaluation512、stress4096和project test未访问。


## 307. L6第十八run detached恢复达到13,500步（2026-12-29 22:21:08 CST）

detached runner活动日志到13,600，耐久checkpoint到13,500/20,000。末次loss 0.00542703、gradient norm 0.01639866有限；checkpoint SHA与manifest匹配。第18个run继续训练，矩阵17/21；evaluation512、stress4096和project test未访问。


## 308. L6第十八run detached恢复达到14,000步（2026-12-29 22:24:18 CST）

detached runner活动日志到14,100，耐久checkpoint到14,000/20,000。末次loss 0.00567936、gradient norm 0.01367507有限；checkpoint SHA与manifest匹配。第18个run继续训练，矩阵17/21；evaluation512、stress4096和project test未访问。


## 309. L6第十八run detached恢复达到14,500步（2026-12-29 22:27:52 CST）

detached runner活动日志到14,600，耐久checkpoint到14,500/20,000。末次loss 0.00584170、gradient norm 0.03084268有限；checkpoint SHA与manifest匹配。第18个run继续训练，矩阵17/21；evaluation512、stress4096和project test未访问。


## 310. L6第十八run detached恢复达到15,000步（2026-12-29 22:31:01 CST）

detached runner活动日志到15,100，耐久checkpoint到15,000/20,000。末次loss 0.00526790、gradient norm 0.02089226有限；checkpoint SHA与manifest匹配。第18个run继续训练，矩阵17/21；evaluation512、stress4096和project test未访问。


## 311. L6第十八run detached恢复达到15,500步（2026-12-29 22:33:18 CST）

detached runner活动日志与耐久checkpoint均达到15,500/20,000。末次loss 0.00484742、gradient norm 0.04388584有限；checkpoint SHA与manifest匹配。第18个run继续训练，矩阵17/21；evaluation512、stress4096和project test未访问。


## 312. L6第十八run detached恢复达到16,000步（2026-12-29 22:36:30 CST）

detached runner活动日志与耐久checkpoint均达到16,000/20,000。末次loss 0.00549243、gradient norm 0.02496610有限；checkpoint SHA与manifest匹配。第18个run继续训练，矩阵17/21；evaluation512、stress4096和project test未访问。


## 313. L6第十八run detached恢复达到16,500步（2026-12-29 22:40:00 CST）

detached runner活动日志到16,600，耐久checkpoint到16,500/20,000。末次loss 0.00518811、gradient norm 0.02449952有限；checkpoint SHA与manifest匹配。第18个run继续训练，矩阵17/21；evaluation512、stress4096和project test未访问。

## 314. L6第十八run detached恢复达到17,000步（2026-12-29 22:43:03 CST）

detached runner活动日志到17,100，耐久checkpoint到17,000/20,000。末次loss 0.00493579、gradient norm 0.01347919有限；checkpoint SHA与manifest匹配。第18个run继续训练，矩阵17/21；evaluation512、stress4096和project test未访问。

## 315. L6第十八run detached恢复达到18,500步（2026-12-29 22:52:02 CST）

detached runner活动日志到18,600，耐久checkpoint到18,500/20,000。末次loss 0.00528846、gradient norm 0.02671830有限；checkpoint SHA与manifest匹配。第18个run继续训练，矩阵17/21；evaluation512、stress4096和project test未访问。

## 316. L6第十八run detached恢复达到19,000步（2026-12-29 22:55:15 CST）

detached runner活动日志与耐久checkpoint均到19,000/20,000。末次loss 0.00514209、gradient norm 0.00956140有限；checkpoint SHA与manifest匹配。run18尚差1,000步，矩阵17/21；evaluation512、stress4096和project test未访问。

## 317. L6第十八run detached恢复达到19,500步（2026-12-29 22:59:11 CST）

detached runner活动日志与耐久checkpoint均到19,500/20,000。末次loss 0.00522339、gradient norm 0.00922665有限；checkpoint SHA与manifest匹配。run18剩余500步，矩阵17/21；evaluation512、stress4096和project test未访问。


## 318. L6第十八run完成并进入第十九run（2026-12-29 23:11:48 CST）

run18 `edsr_noisy_m8_randomized_s20261223`完成20,000 updates，单run独立checkpoint闭合审计PASS（审计SHA256 `2db297774a1188bca69a577795869695e755ce97a00db6913585f3b71ca5894a`；checkpoint SHA256 `68dbdf67dbc8fad683c489a36d7cf333bf5eff29f78bee67baec5e46d419a633`）。L6冻结矩阵共21个run，目前18个完整。run19 `edsr_noisy_m8_conditioned_s20261223`正在训练，活动日志到700步、manifest到500步；末行loss 0.00555864和gradient norm 0.01630787有限。两次早先code143停止来源未确认，相关日志副本保留。全矩阵审计和checkpoint freeze尚未执行；evaluation、stress及project test继续封存。


## 319. L6第十九run活动进度（2026-12-29 23:22:55 CST）

run18 `edsr_noisy_m8_randomized_s20261223`完成20,000 updates并通过单run独立checkpoint审计。矩阵现18/21。run19 `edsr_noisy_m8_conditioned_s20261223`活动日志到1500步、manifest到1500步，末行loss 0.00614285和gradient norm 0.02091520有限，训练进程仍活动。全矩阵freeze和后续evaluation/stress尚未解锁；project test继续封存。


## 322. L6第二十run继续训练（2026-12-30 02:12:00 CST）

矩阵19/21。run19 `edsr_noisy_m8_conditioned_s20261223`完成20,000 updates并通过单run独立checkpoint审计。run20 `edsr_noisy_m8_randomized_s20261224`活动日志到4000步、durable checkpoint到4000步，41行步序严格递增且数值有限，checkpoint SHA与manifest匹配。普通沙箱对runner可见性曾误报；提权主机视图确认训练仍活动，未回齐日志或重启。全矩阵freeze与evaluation/stress尚未解锁；project test继续封存。


## 323. L6正式评价完成与Phase L最终裁决（2026-12-30 07:56 CST）

冻结矩阵和唯一评价全部结束：21/21训练run、27个checkpoint stage通过独立闭合审计并冻结；evaluation/stress为42/42 bundle、512/4,096组。训练时保存的未检查点日志快照及两次run18恢复日志副本均保留；run20完整201行训练日志SHA256 `777750de2113b35152e504d777ba0db3010f9fec0556c3aab72743daf5a6827f`。全矩阵审计SHA256 `e69150f16b8ef6af625f83eccbfd012f24679cbe28ecfdf9644e0bfa75cc5033`。

主结果如下：

- EDSR noisy-M1相对clean-M1的nominal PSNR差为−1.093000 dB，层级bootstrap p05/p95为−1.884782/−0.353451 dB，未达到−0.15 dB非劣界。DN→SR noisy-M1次要差为−0.911177 dB，p05/p95为−1.725676/−0.185334 dB。
- Randomized M8对development选定fixed-M8压力基线的PSNR差为−0.374301 dB，p05/p95为−0.526873/−0.221090 dB。容量匹配fixed-M8比较点差同为−0.374301 dB，p05/p95为−0.527969/−0.221350 dB。候选+0.05 dB/下界>0以及容量控制点差≥0/下界>−0.05 dB均不满足。
- 对selected stress baseline，SSIM增量+0.046600（p05 +0.040322）；绝对辐射偏差增量+0.007222（p95 +0.008959）；亮区积分相对误差增量+0.018326（p95 +0.034058）；边缘幅值MAE增量+0.009388（p95 +0.010270，3,490个适用配对）。预登记结构/辐射护栏通过，但这不改变主质量门失败。
- 所有观察仅适用于程序化normalized intensity、固定合成scene groups及协议压力分布。L5 v1z仅是四个已访问RTC组上的noisy-pseudo-target一致性探索；两阶段都没有clean SAR或跨地理泛化证据。项目test未访问、未使用并继续封存。

**最终裁决：REFINE。** 保留科学问题，停止当前含噪M1和randomized-M8晋级主张。在新的预登记开发组上先区分监督目标偏差、优化收敛和模型容量效应；评价角色不得复用已打开的L6 evaluation/stress。新长训练前须解决分区仅约4.4 GiB余量问题。独立审查请求见[CHATGPT_REVIEW_REQUEST_PHASE_L.md](CHATGPT_REVIEW_REQUEST_PHASE_L.md)。

最终证据索引：L6协议SHA `fe4d31475d7bdaf5da0d17b24f5856f5a7cf3e66f19020eb31f3eea9583f6f18`；analysis SHA `27743bf0f4b7acb38b0752606a6193eee3a4855efcbbcdf132daa2e650f75225`；evaluation summary SHA `171c328fbaaafd13581c69e15b7c02adfe64c5d73cb425be6f105b1b78c2fa56`；formal per-group CSV SHA `723742707ab0579a490730206195536f5f3f328e7b3b771e88f8932f57e790e9`；baseline CSV SHA `154155aba0bda697f23998e472b715ab6282fc062d020096ccfc7e8f15f50f5f`；runtime/cost SHA `284a90d9a67e2bd591467b68216280be35f72dcd8b58af50d0549cf14a93b0a8`；figure manifest generator SHA `54c32646d002fe833a9de0a1f67ab29214158de3192bf0ff61d11a3883f6b9b7`。


## 324. L6 post-gate条件敏感性补充（2026-12-30 22:11 CST）

Phase L最终`REFINE`裁决后，另在新程序化development cohort上对冻结checkpoint进行v1e描述性诊断：256组、8类场景、7方法×3 paired seed×4输入条件，完成84 bundles和21,504模型逐组行。21个训练run/27个checkpoint stage的preflight、全部源码/输出hash、行唯一性、有限PSNR/SSIM/RMSE/MAE均通过独立复核；协议计算的16组配对bootstrap也由第二实现复算一致。未训练、未选择模型、未读原L6 evaluation/stress；project test未访问/未使用。该新development cohort已访问。

差值在不同输入条件间明显变化：EDSR noisy-M1−clean-M1从nominal −1.0619 dB变为`looks=1` +0.3994、`scale=0.6` +0.0238、combined +0.2174。Randomized-M8−fixed-M8从−4.6591转为+4.4174至+5.0658；conditioned-M8−fixed-M8从−0.9031转为+6.9153至+9.7912。p05/p95为5,000次按group bootstrap百分位，只作探索性描述，没有多重比较控制，也不代表正式置信界。这提示固定生成分布下存在强烈条件交互，不能写成普遍鲁棒性或推翻正式L6失败门。

详见[post-gate完整诊断报告](../../experiments/phase_l_robust_noisy_supervision_20261216/l6_postgate_diagnostic_20261230_v1e/report.md)。原Phase L正式裁决、test封存状态及真实SAR主张边界均保持不变。
