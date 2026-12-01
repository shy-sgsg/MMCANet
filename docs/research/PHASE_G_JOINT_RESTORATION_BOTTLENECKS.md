# Phase G 联合恢复瓶颈分析

**日期：** 2026-12-01  
**证据范围：** Task A 合成强度任务；固定 diagnostic 64 组及原始 screen 128 组  
**结论级别：** 对该合成分布的观察和候选假设，不是 SAR 物理机制结论。

## 1. 先说明任务边界

参考 `x` 是程序生成的 64×64 HR 归一化强度代理。观测由 5×5 Gaussian PSF（`σ=0.65` HR 像素）、2×2 面积均值下采样和 `Gamma(L, rate=L)` 乘性噪声产生；主条件 `L=4`，压力条件 `L=1`。模型输入为 32×32 含噪 LR，输出为 HR 代理参考。这里的噪声和表示不来自 SAR 传感器，无法识别真实斑点与场景纹理之间的机理。

## 2. 全局与分区域观察

在 64 个 diagnostic 组的 `L=4` 汇总中，EDSR-Joint 的 PSNR 为 23.886 dB、SSIM 为 0.619，边缘强度比为 0.500、亮点绝对偏差为 0.1466；SR→DN PSNR 为 23.863 dB，DN→SR 为 23.613 dB。`L=1` 时 SwinIR-Joint 以 19.667 dB 领先，EDSR 为 18.807 dB。最佳方法随模拟噪声强度改变。

原始 128 组 screen 上，EDSR 在 `L=4` 的 flat MAE 为 0.03795、亮点绝对平均偏差为 0.13989、边缘强度比为 0.498。亮点数值是亮点 ROI 内 `abs(mean(prediction - reference))`，不是像素级 MAE。

另在 64 个 diagnostic 组上做 Gaussian 高频分解：复杂纹理类型的高频 MAE 约 0.0310–0.0314，参考高频平均绝对值约 0.0312；piecewise 类型的高频误差约 0.0365，参考高频绝对值约 0.0458。该分解来自 diagnostic frequency CSV，不是 screen 结果；它指出一个可测的尺度误差，但不区分“噪声残留”“真实边缘衰减”“训练损失偏置”或“模型容量不足”。

## 3. 图像证据

下列图按照冻结规则从五类 diagnostic 场景各取一个最低 ID 样本（576–580），显示范围固定；图像没有参与指标和候选 gate：

- `L=4` [重建图](../../experiments/phase_g_sar_jdsr_20261201/evidence/task_a_qualitative/task_a_diagnostic_reconstruction_L4.png) 与[有符号残差图](../../experiments/phase_g_sar_jdsr_20261201/evidence/task_a_qualitative/task_a_diagnostic_signed_residual_L4.png)
- `L=1` [重建图](../../experiments/phase_g_sar_jdsr_20261201/evidence/task_a_qualitative/task_a_diagnostic_reconstruction_L1.png) 与[有符号残差图](../../experiments/phase_g_sar_jdsr_20261201/evidence/task_a_qualitative/task_a_diagnostic_signed_residual_L1.png)

可视化显示 bicubic 留下较大的结构残差，学习模型的重建更接近合成目标；在稀疏亮点场景中，亮点普遍减弱。样本是按固定场景规则选取的描述例子，不能代表组级分布或真实 SAR 效果。

## 4. 多尺度候选验证了什么

M3 把同一共享 encoder 分别应用于 LR 含噪观测和 bicubic HR 基图，再做一次尺度特征融合；M2 是容量相近的 HR 单路径控制。两者参数差约 0.03%，同为 5,000 次更新、同 seed、同训练组和 L1 损失。

在原始单 seed `L=4` screen，M3 的 flat MAE 相对 EDSR 降低 0.000375；背景 MAE 增加 0.000356。边缘强度绝对比值偏差增加 0.0102（阈值为 0.05），即整体 PSNR 增益没有消除边缘幅值权衡。亮点绝对平均偏差差值区间跨零，SSIM 几乎不变；该指标不是像素 MAE。

新的三种子复核使用新 128 组确认数据。M3−EDSR 的 `L=4` 边缘相关差为 +0.0098（双向 seed/group cluster bootstrap 95% CI [+0.0006,+0.0185]）；边缘强度绝对比值偏差差为 −0.0007（95% CI [−0.0284,+0.0176]）；SSIM 差为 +0.0020（95% CI [+0.0001,+0.0039]）。这些复核不支持稳定边缘强度退化，但也不支持宣称 M3 专门解决了边缘或散斑分离问题。

## 5. 诊断结论和待验证假设

**可核验观察：** 在所测合成任务下，模型对不同噪声强度的相对表现会变化；PSNR 与区域结构指标不会完全同步；M3 在 `L=4` 的 PSNR 与 M2 配对比较达到门槛，但亮点 pixel-MAE 护栏未测清，完整 gate 尚未判定；M3 没有在 `L=1` 上稳定保持结构和已测亮点偏差护栏。

**暂定假设：** 在 L=4 的同生成器场景中，LR 上下文与 HR 基图特征的一次显式交互可能提供超出单路径容量的效用。

**未解决问题：** 目前无法从这些数据判定该收益来自跨尺度融合、初始化/优化轨迹、特定场景模板或训练目标适配；也无法判定更主要的问题是真实细节不可辨识、噪声抑制不足或恢复目标不匹配。

**反证/限制：** L=1 的三种子 M3−EDSR PSNR 均值为 +0.086 dB，但双向 CI 为 [−0.193,+0.269] dB；三个 seed 的差值为 +0.248、−0.208、+0.219 dB。该差异加上 L=1 SSIM 和亮点护栏失败，阻止把 M3 描述为对强噪声稳定。

## 6. 下一步的最小决定实验

不要在同一 screen 上调参或增加模块。Phase H 先发布亮点绝对平均偏差与像素 MAE 的新指标合同，在原 Task A 生成器下以全新场景组、3 个全新训练 seed 检验候选；新协议结果不追溯判定旧 gate。只有该次新协议复核达到预登记条件，才以另一个独立 cohort 和不同合成场景生成机制检验 EDSR/M2/M3 的跨生成器效用，并保留容量和训练预算控制。之后再用符合任务资格的新 SAR 来源组设计 Task B。Task C 仍需要可信低散斑参考。

逐组 evidence 和协议见[首轮基线](PHASE_G_BASELINE_BENCHMARK.md)、[候选结果](PHASE_G_CANDIDATE_METHOD_RESULTS.md)及[机器可读协议](../../protocols/mmcanet_phase_g/task_a_multiseed_replication_v1.json)。
