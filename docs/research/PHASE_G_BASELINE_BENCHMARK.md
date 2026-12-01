# Phase G Task A 经典基线与级联结果

**日期：** 2026-12-01  
**状态：** 基线、级联训练和诊断已完成；候选 screen 随后按冻结协议单次开启，三种子复核另用新组完成  
**协议：** [Task A 基线与筛选协议](PHASE_G_BASELINE_PROTOCOL.md)  
**证据目录：** [`experiments/phase_g_sar_jdsr_20261201/evidence/task_a_baselines/`](../../experiments/phase_g_sar_jdsr_20261201/evidence/task_a_baselines/)

## 研究资格与执行范围

本实验只使用程序生成、具有已知 HR 参考的受控合成强度图像。任务退化为固定模糊、×2 面积下采样及乘性 Gamma 强度噪声；主条件 `L=4`，压力条件 `L=1`。训练/selection/diagnostic/screen 按 512/64/64/128 个独立合成组划分。实验不代表真实 SAR 成像物理、复数 SLC、定标幅度/功率或真实视数，也不能单独支持真实 SAR 去斑主张。

训练、checkpoint selection 和 diagnostic 已完成。最佳基线按 64 个 selection 组的等权 PSNR 选出为 EDSR-Joint，`23.937814 dB`，best step 为 5,000。以下 diagnostic 结果来自另一组 64 个预留合成组，只作失效分析；它们没有用于选择 checkpoint 或候选晋级。

## 实现和训练预算

| 系统 | 可训练参数 | 更新次数 | 训练秒数 | 说明 |
|---|---:|---:|---:|---|
| EDSR-Joint | 30,465 | 5,000 | 119.57 | 单通道、轻量任务适配 |
| SwinIR-Joint | 21,276 | 5,000 | 292.79 | 单通道、轻量任务适配 |
| DN→SR | 51,650（两阶段总计） | 2,500+2,500 | 110.77 | 两个阶段分别训练、串联推理 |
| SR→DN | 51,650（两阶段总计） | 2,500+2,500 | 247.87 | SR 阶段输出作为 HR 去斑阶段训练输入 |

总训练 run 墙钟时间为 777.81 秒，CPU 六线程。EDSR/SwinIR 使用仓库 vendored BasicSR 的架构源，均为小型单通道任务适配，不能称为原论文完整配方复现。`SAR-BM3D`、DSRKD 等没有可直接复现且任务匹配的本地实现/权重，未用论文表格分数代替本地结果。验证选模和正式诊断指标都对每种方法的预测统一 clamp 到 `[0,1]` 后计算，并记录越界像素比例 `prediction_clipped_fraction`；因此表内指标是共同裁剪规则下的结果，不是未裁剪输出指标。推理时延与峰值显存尚未从这次 run 得到；后续在独立 diagnostic-only 计时中报告 CPU 时延。当前容器没有可用 CUDA，GPU smoke、GPU 训练和 GPU 峰值显存均未完成。

## Diagnostic 结果

下表为每个方法在 64 个 diagnostic 组上的组等权均值。边缘强度比以参考边缘幅值均值为分母；小于 1 表示边缘响应偏弱，大于 1 表示响应偏强。所有方法共用相同参考、输入及指标代码。

| `L` | 方法 | PSNR (dB) | SSIM | 边缘相关 | 边缘强度比 | 平坦区 MAE | 亮点绝对平均偏差 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4 | Bicubic | 16.698 | 0.267 | 0.255 | 1.731 | 0.1187 | 0.1477 |
| 4 | Lee + Bicubic | 22.357 | 0.525 | 0.380 | 0.606 | 0.0443 | 0.1646 |
| 4 | EDSR-Joint | **23.886** | **0.619** | **0.485** | 0.500 | 0.0368 | **0.1466** |
| 4 | SwinIR-Joint | 23.351 | 0.598 | 0.481 | 0.437 | 0.0382 | 0.1698 |
| 4 | DN→SR | 23.613 | 0.605 | 0.474 | 0.478 | 0.0378 | 0.1603 |
| 4 | SR→DN | 23.863 | 0.617 | 0.483 | 0.471 | **0.0367** | 0.1539 |
| 1 | Bicubic | 12.524 | 0.125 | 0.162 | 2.540 | 0.1969 | 0.2373 |
| 1 | Lee + Bicubic | 19.362 | 0.414 | 0.223 | 0.674 | **0.0676** | 0.1878 |
| 1 | EDSR-Joint | 18.807 | 0.407 | 0.314 | 0.765 | 0.0816 | **0.1669** |
| 1 | SwinIR-Joint | **19.667** | **0.440** | **0.325** | 0.612 | 0.0714 | 0.1771 |
| 1 | DN→SR | 19.051 | 0.408 | 0.305 | 0.749 | 0.0786 | 0.1709 |
| 1 | SR→DN | 19.291 | 0.435 | 0.320 | 0.681 | 0.0745 | 0.1684 |

`Lee + Bicubic` 获知合成器使用的真实 `L`，因此是具有 oracle 噪声参数的传统参考。它在 L=4 diagnostic 上低于 EDSR 与 SR→DN；在 L=1 上接近 SwinIR，但不能视为盲噪声条件下的公平部署比较。

亮点列按 `abs(mean(prediction - reference))` 计算，是亮点 ROI 的绝对平均偏差，不是像素级 `mean(abs(prediction - reference))`。候选协议把对应字段命名为 MAE；该定义冲突导致候选亮点 MAE 护栏未验证，详见[指标语义勘误](PHASE_G_METRIC_SEMANTIC_ERRATUM.md)。

## 初步解释边界

- L=4 diagnostic 中，EDSR-Joint 与 SR→DN 的整体 PSNR 接近（差约 0.023 dB）；这组结果不支持“联合网络必然优于级联”。两个系统都高于 DN→SR，但 DN→SR 的 SR 阶段训练时接收 clean LR、推理时接收估计 LR，故差异也可能来自阶段间输入分布不匹配，不能单独归因为先去斑导致细节损失。
- SR→DN 与 EDSR-Joint 的 aggregate 差很小，没有多随机种子或独立真实来源验证，不能解释为有统计把握的优劣差异。
- L=1 时全部学习系统的 PSNR 低于 L=4；SwinIR 是当前 diagnostic 中表现最高的基线。它的 L=1 edge strength ratio 仍约 0.61，显示结构/噪声抑制存在权衡。
- 已冻结的参考域频率分解显示部分纹理类型中 EDSR 高频误差接近对应参考高频幅值。该诊断只提示高频恢复是可检验瓶颈，不能把高频能量等同真实结构，也不说明合成统计迁移到 SAR。
- 基线 run 没有开启 128 组 screen。候选结果必须以候选全部冻结后的单次 screen 为准；diagnostic 数值不得写成候选晋级证据。

## 运行与复核

原始 CPU run 位于 `/tmp/JDSR_phase_g_runs/task_a_baselines_20261201_v1/`。提交的轻量证据包括冻结协议副本、输入 manifest、group manifest、运行 manifest、selection/diagnostic 逐组 CSV、诊断频率表、命令和环境记录。模型 checkpoint 没有纳入 Git；其 SHA-256、路径及阶段信息保存在 run manifest。**该基线 run 自身**的 manifest 标记 `test_set_accessed=false`、`test_set_used=false`、confirmation flags 为 false，screen prediction/metric flags 仍为 false。之后 M2/M3 候选 run 打开了独立的 128 组合成 screen；结果见[候选实测](PHASE_G_CANDIDATE_METHOD_RESULTS.md)。多种子复核另用 ID 768–831 selection 与 ID 832–959 confirmation，未复用原 screen。Task B 没有可用新 source groups，Task C 仍缺合格低散斑参考，二者没有在本轮启动新 run。
