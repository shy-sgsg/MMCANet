# Phase I I0：联合恢复误差机制诊断

- **日期：** 2026-12-02
- **状态：** `COMPLETE_DESCRIPTIVE_DIAGNOSTIC`；仅支持本合成协议下的机制观察，不是候选晋级或泛化结论。
- **主协议：** [I0 v2](../../protocols/mmcanet_phase_i/phase_i_i0_protocol_v2.json)，SHA-256 `80fa06f9b6f8f1efb94d4a915a7112d21d0a3c43cfb02c84903b00227b02afe6`。
- **边缘定位复核：** [I0 edge-position reanalysis v1](../../protocols/mmcanet_phase_i/phase_i_i0_edge_position_reanalysis_v1.json)，SHA-256 `0d979d2df305a7a9e56d075bea547f1bc96d2c7a9c380878b6be075553b7a3d7`。

## 研究问题与执行范围

I0 在全新合成 namespace 上分解下采样、固定模糊、Gamma 散斑与联合退化的恢复误差。每种场景类型有 64 个独立基础场景，共 384 组；评价 L∈{1,2,4,8}，每组每个 L 生成 16 组独立 HR/LR Gamma 噪声实现。基础场景组是统计单位，重复噪声嵌套在组内。六种条件为：仅面积下采样+双三次、模糊+面积下采样+双三次、HR 仅散斑、LR 联合退化+双三次、LR 联合退化+EDSR、无噪声 LR 输入+EDSR。

HR `reference` 是生成器已知的合成潜在强度场，不是真实 SAR clean ground truth。LR 观测按固定 5×5 Gaussian PSF（σ=0.65，reflect 边界）、面积下采样 ×2、再乘 `Gamma(L, rate=L)` 构造。显示范围为全局固定表示域 `[0,1]`，无逐图 min-max。没有读取 Phase G/H 已消费评价图像、历史 confirmation/test 载荷或指标；机器标志均为 false。

冻结 EDSR 权重不可用，因此按协议训练一个明确限定用途的轻量 EDSR：512 个 Train 场景、256 个 L4 Selection 场景、16 feature/4 residual blocks、30,465 个参数、L1 像素损失、Adam、batch=8、5,000 updates、在线 Gamma 重采样。训练最优 checkpoint 在第 4,500 步选出，Selection PSNR 为 28.5767 dB；最后 1,000 步 Selection PSNR 变化约 +0.0026 dB。该局部平台只说明这条 5,000 步轨迹在该 selection 上趋平，不证明充分收敛。

## AMP 失败及协议修订

I0 v1 首次训练在第 18 次更新因 `FloatingPointError: non-finite gradient at update 18` 失败；原目录、日志和配置保留于 [`i0_baseline_16f4_seed20261203_5000`](../../experiments/phase_i_structure_speckle_20261202_run01/runs/i0_baseline_16f4_seed20261203_5000/)。失败配置采用框架默认 AMP 初始缩放 65,536 和 500 步 warmup。CUDA 回归测试按完整 5,000-update/500-warmup 日程可复现该失败；降低初始缩放到 32,768 后，同一回归窗口的 18 次更新通过。v2 只修正数值缩放并显式记录 warmup，场景、模型、损失、噪声、数据量和判读规则均不变。

新基线与诊断已完整运行：训练 124.76 秒、40.08 updates/s、PyTorch 峰值分配显存 27.8 MiB；checkpoint SHA-256 为 `0f9d9e44facdfe2d283b9863b962f6634399f6a011a6af1c64cbd1798b0f0364`。完整诊断用时 411.24 秒；产出 9,216 行组级指标和 73,728 行单次噪声 draw 的 PSNR/RMSE/MAE。0 个组指标数值为 NaN/Inf。运行 manifest、训练曲线、selection 曲线和精确源码快照见 [`i0_error_diagnosis_v2`](../../experiments/phase_i_structure_speckle_20261202_run01/runs/i0_error_diagnosis_v2/) 与 [`i0_baseline_16f4_seed20261203_5000_amp32768`](../../experiments/phase_i_structure_speckle_20261202_run01/runs/i0_baseline_16f4_seed20261203_5000_amp32768/)。

## 主要组级观察

表中 PSNR、SSIM、MAE 和结构指标在 384 个场景组上汇总；亮点局部积分只在含生成器亮结构的 192 个适用组上计算。`16 draw 像素均值`是对同一潜在场景的 16 次 EDSR 输出先逐像素求均值再计算指标；`单次 draw PSNR 均值`则是先逐次计算 PSNR，再在组内及组间取均值。前者是利用多个噪声实现的点估计诊断，不是单次输入推理，也不代表样本分布真实性。

| L | EDSR 16 draw 像素均值 PSNR | EDSR 单次 draw PSNR 均值 | EDSR 输出像素方差 | EDSR MAE | 高强度 ROI pixel MAE | 生成亮点局部积分相对偏差 | 修正后边缘定位误差 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32.895 dB | 26.455 dB | 0.001914 | 0.01921 | 0.07422 | −18.32% | 8.75 px |
| 2 | 34.034 dB | 29.117 dB | 0.000759 | 0.01753 | 0.07970 | −19.22% | 9.41 px |
| 4 | 34.336 dB | 31.101 dB | 0.000312 | 0.01738 | 0.08326 | −19.47% | 10.70 px |
| 8 | 34.417 dB | 32.390 dB | 0.000140 | 0.01749 | 0.08537 | −19.73% | 12.20 px |

同噪声实现下，EDSR 相对双三次的 16 draw 像素均值 PSNR 优势从 L1 的 +12.32 dB 降到 L8 的 +5.01 dB。EDSR 的输出 draw 方差从 L1 到 L8 下降约 13.7 倍；单次输出均值仍比像素均值低约 6.44 dB（L1）和 2.03 dB（L8）。这说明重复噪声实现的聚合显著改变点估计质量，不能把像素均值结果写成单次生成质量，也不能把该输出方差叫作经校准的不确定性。

亮结构误差集中在衰减和展宽。L1–L8 的生成器亮点峰值绝对误差为 0.172–0.182，峰值位置误差约 2.04–2.15 px；亮点局部积分平均偏低 18%–20%。高强度 ROI 的 pixel MAE 从 L1 的 0.0742 增至 L8 的 0.0854；按固定参考 top-1% ROI 统计的虚假亮结构率在该 EDSR 像素均值输出上为 0。该 ROI 指标和生成器定义亮点指标覆盖的样本及定义不同，不相互替代。

纹理和边缘表现为明显平滑。对 384 组等场景类型加权的修正边缘位置误差，EDSR 从 L1 的 8.75 px 增至 L8 的 12.20 px；边缘幅值 MAE 为 0.064–0.066，边缘宽度绝对误差为 1.96–2.40 px，高频结构相关仅 0.031–0.039。作为参考，无遮挡噪声的 `blur+downsample+双三次` 边缘位置误差为 0.36 px、边缘幅值 MAE 为 0.0154、高频结构相关较高；`仅下采样+双三次` PSNR 为 57.04 dB，`模糊+下采样+双三次` 为 54.96 dB，差 2.08 dB。该差值描述固定模糊与面积降采样共同作用下的合成表示域损失，不是普适传感器分辨率界。

`clean_lr_baseline` 是用 L4 噪声训练的 EDSR 接收无噪声 LR 的输入分布偏移诊断，不是 clean-input oracle 或理论上界。它的 PSNR 为 34.38 dB，修正边缘位置误差 13.49 px；不应据此认定无噪声观测不可恢复。当前实验能支持“固定模糊/降采样造成可测误差，EDSR 输出压低高频并损失亮点幅值”的观察；不能证明任一场景结构在无噪声时信息论上不可恢复。

## 边缘定位指标修正

第一版 `group_metrics.csv` 将 reference 的绝对梯度阈值同时用于 prediction，导致弱化但位置正确的预测边缘可能被漏检，边缘幅值损失被错误放大成位置误差。原输出和源快照保留，不能再用其中的 `edge_position_error_px` 作结论。独立冻结的[边缘复核协议](../../protocols/mmcanet_phase_i/phase_i_i0_edge_position_reanalysis_v1.json)改为分别按参考/预测正梯度各自 90 分位取边缘，使用双向对称 Chamfer 位置误差；幅值、宽度、方向分开报告。已知答案测试验证同位置弱边缘位置误差约为 0、平移 3 px 的阶跃边缘对应 2.5 px Scharr 支持距离；复核使用原 384 组、原 checkpoint、原 16 噪声 seed，不用于选择或晋级。结果在[`i0_edge_position_reanalysis_v1`](../../experiments/phase_i_structure_speckle_20261202_run01/runs/i0_edge_position_reanalysis_v1/)。

## 对 I0 五个问题的回答

1. **亮点损失：** 以峰值衰减、局部积分负偏和约 2 px 的生成亮点定位误差为主，同时存在展宽；不能把单一均值误差称为唯一机制。
2. **边缘误差：** 修正后的位置指标显示场景依赖的位置偏差；亮边幅值、高频相关与宽度共同支持平滑/幅值衰减是主要可见问题，不能仅靠原始 edge-position 数字归因。
3. **噪声水平变化：** 从 L1 到 L8，单次 PSNR 与像素均值 PSNR上升、输出 draw 方差下降；与此同时亮结构 ROI MAE增加、高频相关下降、边缘位置偏差增大。它是跨合成 L 的描述趋势，不是单独噪声训练造成的因果效应。
4. **无额外散斑仍难恢复的结构：** 固定 blur/downsample 的双三次对照保留较高整体 PSNR，但具体高频结构仍受降采样影响。I0 没有足够证据判断哪些结构在所有方法下都不可恢复；clean-LR 的 EDSR 输入分布偏移不能充当上界。
5. **可通过训练目标改善的误差：** I0 未执行损失干预，不能判定改善因果。亮点和边缘误差足以支持进入 I2 做单因素、固定骨干、固定 seed/噪声序列的损失实验；损失是否有效仍是待验证假设。

## 复现和边界

新基线训练/全量诊断入口为 `experiments/phase_i_structure_speckle_20261202_code/phase_i_i0.py`；边缘定位敏感性复核入口为 `experiments/phase_i_structure_speckle_20261202_code/phase_i_i0_edge_reanalysis.py`。实际运行在 AISAR 环境的 CUDA RTX 3050 Laptop GPU 4 GiB 上完成。Phase I 定向测试 15 项通过，涉及 Python 文件已执行 `py_compile`。

图表经视觉检查，使用 CJK 字体版本位于[`i0_error_diagnosis_v2_figures_cjkfix2`](../../experiments/phase_i_structure_speckle_20261202_run01/runs/i0_error_diagnosis_v2_figures_cjkfix2/)。原始缺字图和第一次错误字体尝试保留用于审计，不在报告中引用。I0 不含真实 SAR 数据、SLC、定标信息或真实多时相参考；所有结论限定于本报告的合成强度域、生成器、模型、seed、训练预算与新诊断组。Phase G/H 原 gate 和数据访问状态均未改写。
