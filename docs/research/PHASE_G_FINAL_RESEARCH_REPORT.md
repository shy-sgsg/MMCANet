# Phase G 联合去斑与超分辨率研究报告

**日期：** 2026-12-01  
**阶段状态：** 已完成本阶段可执行范围；Task A 完成三种子探索复核，Task B 未解锁，Task C 保持开放。  
**正式总纲：** v1.9《面向高保真 SAR 图像的联合去斑与超分辨率重建方法研究》。

## 摘要与项目决定

Phase G 将研究重心从预设 Optical/生成式技术转为任务、参考资格和恢复质量驱动。Phase F 的 AllClear 表示域效用复核保持原判断：Matched−SAR-only 为 +0.03069 dB，95% CI [+0.02506,+0.03560]，低于冻结的 +0.05 dB；这不否定高分辨率 Optical 的潜力，也不改变 C2 v2=`UNJUDGED`、C3-B=`CLOSED`。

本阶段在唯一可用的新实验任务 Task A 上完成固定退化、经典和学习基线、两种学习级联、区域/尺度诊断及确定性多尺度候选。单 seed 屏幕中 M3 多尺度方法相对 EDSR 提升 +0.105 dB，95% CI [+0.053,+0.160]，相对容量匹配 M2 提升 +0.182 dB，95% CI [+0.137,+0.226]。随后在新的 128 个合成 confirmation 组上，以三个 seed 配置复核：M3−EDSR 为 +0.112 dB，双向 seed/group cluster bootstrap 95% CI [+0.045,+0.182]；M3−M2 为 +0.212 dB，95% CI [+0.150,+0.280]。其中 seed `20261201` 与初筛训练 seed 相同且训练轨迹复现，只有 `20261202`、`20261203` 是新训练随机轨迹。L=4 的 PSNR 主比较、容量对照和其他已测护栏为正；亮点 pixel-MAE 护栏因指标定义不一致而未验证，完整候选 gate 尚未判定。L=1 的 SSIM 与已测亮点绝对平均偏差护栏未通过，因此不支持强噪声稳健性。

**项目级决定：** 继续 SAR-only 确定性恢复路线；将 M3 作为有限探索候选，但不视为已通过完整候选 gate。Phase H 先冻结新版亮点绝对平均偏差与像素 MAE 的公式、阈值和用途，再在原 Task A 生成器上用新场景组及 3 个全新训练 seed 进行独立复核；该新协议结果不追溯判定 Phase G 旧 gate。只有新协议复核达到预登记条件，才以另一个独立 cohort 开展跨生成器及机制/成本对照。该结果只属于归一化合成强度代理，不能支持真实 SAR 去斑、物理一致性或论文主张。Task B 没有新独立来源组，Task C 缺可信低散斑参考，均不伪装成已完成实验。

## 第一章：研究总纲重构与历史收尾

### 1.1 总纲与研究问题

v1.9 将目标确立为高保真联合去斑与超分辨率，不预设 Optical、Flow/Diffusion、Transformer/Mamba、知识蒸馏或物理约束。研究任务、目标参考、退化模型、恢复精度、结构/辐射偏差、稳定性和效率先于网络名称。v1.8 原文完整归档，变更记录保留版本关系，历史 C1–C6、B1 系列和其他 gate 不追溯改判。

### 1.2 Phase F 收尾

对 Phase F 的只读 checkout、运行清单、代码、manifest 与逐来源组统计完成交叉核验，见[Phase F evidence crosswalk](PHASE_F_EVIDENCE_CROSSWALK_20261201.md)。报告更正了 AllClear 输入为归一化 float32 NPY 的表述、固定 AvgPool2 任务的 noisy pseudo-target 边界、Optical 融合前被降采样至 LR 网格、错位方向和幅度，以及近端点饱和与精确端点饱和的区别。原始运行和复核 run 的 manifest/SHA 及其差异已登记。F1 的数值失稳机制保留，但不把单位高斯初始化本身认定为错误，也不声称唯一解释历史失败。

Phase F 的 Optical 结果不达预冻结效用阈值；当前 Flow/DDIM 配置停止。两项决定只约束各自已测配置和数据条件，不扩大为“Optical 无效”或“所有生成方法无效”。

## 第二章：任务构建与参考资格

### 2.1 Task A：已知参考合成强度

HR 参考为程序生成 64×64 归一化强度代理，取值在约 `[0.02,0.98]`。固定算子为 5×5 Gaussian PSF（`σ=0.65` HR 像素、reflect 边界）、2×2 面积均值下采样至 32×32、之后乘 `Gamma(L,rate=L)` 噪声；主条件 L=4，压力条件 L=1，噪声不裁切。输入和参考由同一确定性 manifest 固定。

原任务组为 train/selection/diagnostic/screen=512/64/64/128。候选 screen 只开一次；三种子复核另设 selection IDs 768–831、confirmation IDs 832–959，原 screen IDs 640–767 未复用。所有三个方法、所有 seed 使用同一训练组。新组来自同一生成器，是独立场景实例，但不构成新生成器或真实来源泛化。

### 2.2 Task B 与 Task C

Task B 的新 run 没有解锁：AllClear 的相关训练、选择和 F5 screen 组已使用，SARptical development 也用于历史选择。Task C 暂无经核验的可信低散斑 SAR reference；多时相均值、平滑图和 noisy pseudo-target 均不能自动叫 clean reference。详见[任务与参考定义](PHASE_G_TASK_AND_REFERENCE_DEFINITION.md)。

### 2.3 可支持的结论

Task A 检验指定合成噪声和固定空间低通条件下的恢复能力及相对排序。它不代表复数 SLC、定标幅度/功率、真实传感器 ENL 或真实乘性 SAR 斑点，更不支持对真实 SAR 的物理一致性、去斑质量或跨来源泛化结论。

## 第三章：基线与级联比较

对照包括 Bicubic、oracle `L` 的 Lee+Bicubic、EDSR-Joint、SwinIR-Joint、学习 DN→SR、学习 SR→DN。EDSR/SwinIR 使用现存 vendored 架构的小型单通道任务适配，从头训练；不是原论文 recipe 的精确复现。级联按两个阶段完整训练与推理成本统计。所有模型的选模 PSNR 与报告指标都先对预测统一 clamp 到 `[0,1]`，并记录越界比例。SAR-BM3D、DSRKD 等没有可公平运行的本地代码/权重，未用论文分数代替本地测量。

原始 128 组 screen 上，L=4 的最高公开基线均值为 EDSR 23.674 dB；SR→DN 为 23.647 dB，其与 EDSR 的配对 CI 跨零。L=1 最高已测基线为 SwinIR 19.618 dB。M3 首轮 L=4 screen 达 23.779 dB，但它是本项目候选，不是公开基线。

级联顺序对本实现有影响：L=4 EDSR−DN→SR 为 +0.256 dB，95% CI [+0.200,+0.315]；EDSR−SR→DN 为 +0.027 dB，CI [−0.010,+0.063]。DN→SR 的 SR 阶段以合成无噪 LR 为输入训练、推理时则接收前一阶段的估计 LR；SR→DN 第二阶段用冻结首阶段预测训练。两种级联都存在与端到端联合法不完全相同的 train/inference 分布，且 SR→DN 首阶段也可能学到抑噪，因此排序不能解释为纯算子顺序的因果效应。L=1 下 SwinIR 胜出。当前证据不支持“Joint 必然优于 Cascade”。详见[基线结果](PHASE_G_BASELINE_BENCHMARK.md)与[级联比较](PHASE_G_CASCADE_COMPARISON.md)。

## 第四章：恢复瓶颈分析

诊断结果显示 bicubic 误差较高，学习模型将整体误差显著降低；但结构区域、亮点及背景误差并不完全同步。EDSR diagnostic 的边缘强度比约 0.50，提示其在该代理任务中存在边缘幅值减弱；复杂纹理组 Gaussian 高频 MAE 接近参考的高频绝对能量。高频能量不等同真实结构，故不把该结果解释成真实散斑/细节分离机制。

M3 首轮 screen 改善 flat MAE，但边缘绝对幅值偏差略增、background MAE 小幅变差。新多 seed L=4 复核中边缘相关提高、边缘强度偏差区间包含零，显示首轮的偏差尚未形成稳定恶化证据。当前仍无法辨别主要误差究竟来自噪声抑制不足、SR 目标不确定、训练目标适配或模型能力。

五类样本的重建/残差图和固定选样规则见[瓶颈分析](PHASE_G_JOINT_RESTORATION_BOTTLENECKS.md)。这些图只来自 diagnostic 组，不参与 gate。

## 第五章：候选方法和实测

### 5.1 设计

M3 使用共享 encoder 处理 LR 观测与 bicubic HR 基图，通过一次特征融合进行 HR 残差恢复。M2 为参数量近乎相等的单路径控制。两者无 Optical、reference mask、额外结构损失或噪声似然项。Task A 算子已知，M4 表示域观测一致性项在原理上适用，但本阶段未冻结、实现或运行该单因素候选；M3 的完整 L=4 gate 尚未判定，故没有证据支持当前投入 M4。

### 5.2 单 seed screen

L=4 M3−EDSR 均值 +0.1051 dB、CI [+0.0532,+0.1601]，M3−M2 均值 +0.1820 dB、CI [+0.1371,+0.2264]；PSNR 与容量控制条件达到筛选阈值，已测的非亮点护栏通过。亮点 pixel-MAE 与代码字段/实际公式不一致，故不能回报完整护栏通过；该结果仅作为新组复核的正向 PSNR 信号。

### 5.3 三种子复核

新 128 组 confirmation 上，三个 seed 配置等权 L=4 PSNR 均值为 EDSR 23.717、M2 23.617、M3 23.829 dB。M3−EDSR +0.1117 dB，双向 seed/group cluster bootstrap 95% CI [+0.0453,+0.1815]；M3−M2 +0.2119 dB，95% CI [+0.1498,+0.2804]。三个配置 seed 的 M3−EDSR 均值差依次 +0.0547、+0.1423、+0.1381 dB；`20261201` 与初筛训练 seed 重复，只有两个新增训练轨迹。L=4 的 PSNR、M2 控制和其他已测护栏通过，pixel-MAE 护栏未验证，因此完整 gate 尚未判定。

L=1 下 M3−EDSR 的平均 PSNR 差为 +0.0864 dB，CI [−0.1933,+0.2685]；其中一个 seed 为 −0.2079 dB。SSIM 下界（−0.0205）和亮点绝对平均偏差差值上界（+0.0198）未过各自护栏，故不宣称强噪声稳健；该亮点统计不是像素 MAE。

### 5.4 计算成本

三种子平均训练时间：EDSR 146.7 秒、M2 1,162.3 秒、M3 1,377.4 秒/模型。M3 参数量约为 EDSR 的 2.75 倍。CPU batch=1 单诊断组中位时延为 EDSR 1.544 ms、M2 4.364 ms、M3 6.919 ms；M3 相较 EDSR 约 4.48 倍，且显著慢于等参数 M2。以上仅为 CPU 诊断计时；没有 CUDA 可用性、GPU latency 或峰值显存数据。

基线、候选、selection/train 日志、逐组指标、bootstrap 决策和运行 hash 见[候选结果报告](PHASE_G_CANDIDATE_METHOD_RESULTS.md)及[轻量 evidence package](../../experiments/phase_g_sar_jdsr_20261201/evidence/task_a_multiseed_replication/)。模型权重不纳入 Git。

## 第六章：先进路线决策

- **Optical：DEFER。** Phase F 未过 +0.05 dB gate；F5 Optical 还降采样至 LR 网格，因此不能据此否定 HR Optical 特征。等 Task B/C 数据资格与 SAR-only 基线满足条件后，再冻结 HR 输入、matched/permuted/missing 与同容量控制。
- **Flow/Diffusion：STOP 已测配置；DEFER 新配置。** 保留 Phase E/F 的所有负结果；当前 M3 正向合成增益不足以证明生成建模有额外必要性。
- **Knowledge distillation：DEFER。** 当前没有足够 teacher 增益或已证实的推理瓶颈；若未来开展，需同架构 student 的蒸馏/非蒸馏控制。
- **Transformer/Mamba：DEFER 作为机制主线。** SwinIR 作为架构对照保留；当前证据没有把性能差距归因于全局建模能力，直接改名换骨干无充分依据。
- **表示域观测一致性 M4：DEFER。** Task A 合成算子已知，但本阶段没有运行 M4；先完成新指标合同下的同生成器复核。若后续误差分析支持观测约束假设，再用新组单因素测试，不称作真实物理一致性。
- **继续方向：** Phase H 先在原 Task A 生成器下，以新指标合同、全新场景组和 3 个全新训练 seed 复核 EDSR/M2/M3。只有达到新协议门槛，才另设独立 cohort 开展跨生成器验证与最小机制消融；同时只读推进具备来源、许可、配准和目标资格的真实 SAR Task B/C 数据路线。M4 目前延期，不作为首要投入方向。

完整路线状态与重新开启条件见[Phase G 先进方法路线选择](PHASE_G_ADVANCED_METHOD_SELECTION.md)。

## 第七章：GQ1–GQ8 回答

| 问题 | 当前回答 | 证据范围 |
|---|---|---|
| GQ1 数据和参考能否支持联合恢复？ | Task A 可支持已知参考下的受控合成强度恢复；本阶段没有新真实 SAR clean-reference 证据。 | 固定合成算子；Task B 未解锁；Task C 未获资格 |
| GQ2 哪些基线最好？ | L=4 EDSR 是最高均值公开基线；L=1 SwinIR 最佳，Lee 使用真 L 的 oracle 信息。 | 各一 seed、同 Task A screen |
| GQ3 Joint 相对 Cascade 有何优势/局限？ | L=4 M3 高于两种级联；EDSR 与 SR→DN 接近且区间跨零。L=1 SwinIR 领先。无普遍 Joint 优势。 | 合成同分布、已运行小型实现 |
| GQ4 当前主要瓶颈是什么？ | 可观察到区域/噪声条件差异与边缘强度偏弱，但不能唯一归因于模型容量、目标不匹配或细节/噪声机制。 | 合成诊断与频带代理 |
| GQ5 确定性候选是否有额外价值？ | M3 在 L=4 新组三 seed 配置中超过 EDSR 与等参数 M2；其中一个 seed 与初筛复用。非亮点已测护栏通过，亮点 pixel-MAE 未验证，完整 gate 未判定；L=1 的 SSIM、绝对平均偏差护栏失败。仅保留为探索候选。 | 同生成器新组、2 个新增训练轨迹 |
| GQ6 Optical 是否下一重点？ | 否，暂缓；不等于否定 HR Optical。先解决数据资格、配对与有效效用证据。 | Phase F gate 未通过且输入网格受限 |
| GQ7 生成式方法是否继续？ | 暂不继续当前 Flow/DDIM 配置；尚无证据说明生成先验优于正在验证的确定性候选。 | Phase E/F 各自冻结配置的结论 |
| GQ8 下一步最优先什么？ | Phase H 先在原生成器上以新指标合同、全新组和 3 个全新 seed 复核 M3/EDSR/M2；达到新协议门槛后，再用独立 cohort 做跨生成器验证及机制消融。其次审计新的 SAR 参考资格。 | 单 seed screen + 新组三 seed 配置复核；其中一个 seed 复用初筛，仅两个新增训练轨迹 |

## 研究准备度与仍未完成事项

本报告和 Task A 代码/结果完成 Phase G 的可执行范围；这不是投稿准备或真实 SAR 恢复结论。需另行解决的具体缺口包括：亮点 pixel-MAE 的无歧义新组复核；3 个全新独立训练 seed 的多 seed 验证；Task A 跨生成器与机制消融；Task B 新来源组和许可/配准/目标审计；Task C 可信低散斑 reference；GPU 可用环境中的成本测量；支持真实 SAR claim 的同任务独立基线与验证。

机器决策见[phase_g_decision.json](../../protocols/mmcanet_phase_g/phase_g_decision.json)；历史研究状态和下一步见[当前状态](CURRENT_STATE.md)与[下一步行动](NEXT_ACTIONS.md)。
