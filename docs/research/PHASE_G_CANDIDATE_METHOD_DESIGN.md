# Phase G Task A 候选方法设计与结论

**状态：** 候选已冻结；原 screen 与新组复核完成，完整 L=4 gate 因亮点 pixel-MAE 未验证而未判定  
**协议：** [首轮候选协议](../../protocols/mmcanet_phase_g/task_a_candidates_v1.json)、[多种子复核协议](../../protocols/mmcanet_phase_g/task_a_multiseed_replication_v1.json)  
**完整实测结果：** [候选方法结果报告](PHASE_G_CANDIDATE_METHOD_RESULTS.md)

## 设计依据

Task A 的 64 个 diagnostic 合成组显示，EDSR 与学习级联在 L=4 纹理结构中的 Gaussian 高频 MAE 接近参考高频绝对幅值；不同区域误差也不一致。它提示细尺度恢复可能有改进空间，但不足以判断高频内容属于真实结构还是随机噪声，更不是 SAR 物理解释。

**候选假设：** 共享编码器分别处理 LR 含噪观测与 bicubic HR 基图，并在 HR 残差重建前进行一次有限跨尺度交互，可能比参数量近似的 HR 单路径模型有额外效用。此假设通过 M2/M3 配对控制检验；若两者接近，则多尺度交互未获支持。

## 冻结结构与训练

| 模型 | 结构 | 参数量 | 目的 |
|---|---|---:|---|
| EDSR-Joint | vendored BasicSR EDSR 任务适配，单通道、×2 | 30,465 | 公开架构基线 |
| M2 单路径 | bicubic HR 残差 CNN，24 特征、8 个残差单元 | 83,785 | 控制模型容量与训练预算 |
| M3 多尺度 | 共享 encoder 处理 LR 和 bicubic HR；LR 特征双线性上采样后与 HR 特征融合；24 特征、7 个残差单元 | 83,761 | 检验一次尺度特征交互 |

M2/M3 参数差小于 0.03%。两者和 EDSR 在复核中使用三个 seed 值从头训练；统一使用同一批固定 Task A train groups、L1 loss、Adam、`3e-4` 学习率、batch 16、每 seed 5,000 次更新。`20261201` 与原 screen seed 相同，且 5,000 步训练轨迹逐步相同；只有 `20261202`、`20261203` 是新增训练随机轨迹。新 selection 64 组仅用于选 checkpoint；confirmation 128 组不参与训练/选模，并在九个 checkpoint 冻结后一次性打开。

Task A 的合成观测算子已知，因此表示域观测一致性项在原理上适用；但本阶段没有冻结、实现或运行 M4。M3 的亮点 pixel-MAE 护栏尚未验证、完整 L=4 gate 未判定，当前证据不足以把似然项加入候选并声称必要或有效。若后续重开，须另立单因素协议和新评价组，不沿用已揭示 screen/confirmation。

## 结果回填

- 原 128 组 screen：M3−EDSR +0.1051 dB，来源组 bootstrap 95% CI [+0.0532,+0.1601]；M3−M2 +0.1820 dB，CI [+0.1371,+0.2264]。PSNR 和 M2 条件达标；亮点 pixel-MAE 未验证，完整 gate 未判定。
- 新组、三种子配置复核：M3−EDSR +0.1117 dB，seed/group 双向 bootstrap 95% CI [+0.0453,+0.1815]；M3−M2 +0.2119 dB，95% CI [+0.1498,+0.2804]。该统计使用三个 seed 值，其中一个复用初筛 seed，故只有两个新增训练轨迹；亮点 pixel-MAE 仍未验证。
- L=1：M3−EDSR PSNR 区间跨零；SSIM 与亮点绝对平均偏差护栏未通过。M3 不具备本实验支持的强噪声稳健性主张。

相同生成器下的正向 PSNR 和 M2 对照复核支持将 M3 保留为有限探索候选，但亮点 pixel-MAE 护栏尚未验证，完整 gate 未通过或未失败，状态为未判定。该复核不能证明单独的多尺度机制因果贡献，或迁移至真实 SAR。跨生成器确认和最小机制消融仍未完成。

## 成本和停止规则

M3 参数量约为 EDSR 的 2.75 倍，单场景 CPU batch=1 中位推理时延为 6.919 ms，对比 EDSR 1.544 ms；三 seed 平均训练耗时约 1,377 秒/模型。没有 CUDA 可用，因此没有 GPU latency 或显存测量。保留 M3 的条件是下一阶段新生成器数据中质量增益仍可复现，且质量—成本权衡有研究价值；不在已揭示 screen 上追加调参或改阈值。
