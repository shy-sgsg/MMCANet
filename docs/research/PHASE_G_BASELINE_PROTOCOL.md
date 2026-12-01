# Phase G Task A 基线与筛选协议

**版本：** v1.0  
**冻结日期：** 2026-12-01  
**关联任务：** [任务和参考定义](PHASE_G_TASK_AND_REFERENCE_DEFINITION.md)  
**状态：** 首轮探索筛选；CUDA 不可用，先在 CPU 计时后固定训练预算。

## 对照矩阵

| ID | 方法 | 训练/已知信息 | 用途 |
|---|---|---|---|
| B0 | Bicubic ×2 | 无参数；固定 LR 输入 | 插值底线 |
| B1 | Lee filter + bicubic | 仅 Task A；已知 Gamma `L`；固定窗口 7×7 | 经典强度域 SAR baseline |
| B2 | EDSR-Joint | 输入 noisy LR `y`，目标 HR `x` | CNN 任务适配 baseline |
| B3 | SwinIR-Joint | 同一 `y/x` | Transformer 任务适配 baseline |
| B4 | 学习 DN→SR | stage 1 `y→z`；stage 2 `z→x`；两个模型分别训练、串联推理 | 先去斑后放大 |
| B5 | 学习 SR→DN | stage 1 是 ×2 `y→x` 重建器；冻结其权重后，以该网络在 train 组的输出作为输入、`x` 为目标训练 HR 去斑 stage；推理按 SR→denoise 顺序串联 | 先做 noisy-input HR 重建，再修正 HR 残差；stage 1 本身可能已联合抑噪，故不解释为纯 SR 模块 |

所有学习方法从头训练；公开架构只称任务适配，不称原作者配方复现。学习型方法的总更新数、参数数、训练时长和推理时延都需报告。级联按完整两阶段成本计算，不用单阶段时长作比较。

## 初始预算与选模

1. 先只用 train/selection 对两个轻量骨干做 CPU 计时，不读取 diagnostic/screen。
2. 本轮 Task A 所有学习系统的总 CPU 墙钟预算为 4 小时，包含 EDSR、SwinIR、两种两阶段级联、M2/M3 候选训练与验证。按校准时间冻结每个模型的 updates、batch、patch 和优化器；如无法在预算内完成全部系统，停止新增训练并列出缺项，不能把 smoke 当作结果。
3. AdamW/Adam、损失、seed、初始化、训练增强、每阶段 update 数和权重保存规则须写入 `task_a_v1.json` 与 run manifest 后才训练。Selection 只按 64 个独立组上的等权 PSNR 选 checkpoint；并列取最早保存点。
4. 所有学习型模型使用同一生成输入 manifest、相同训练组和固定组顺序；不使用随机 crop/augmentation。不同任务分解可采用任务匹配 target；其生成方式和额外训练量须披露。B5 stage 2 的训练输入只由冻结 stage 1 对 train 组生成；selection/diagnostic/screen target 不参与其训练。

## 评价与通过条件

- 按固定 64 diagnostic 组定位瓶颈；该集合不可参与任何候选晋级统计。
- M3 的一次 128 组 screen 主比较为相对最佳已运行基线（Lee、EDSR、SwinIR、DN→SR、SR→DN）的 PSNR 组配对差；需要均值至少 +0.05 dB、95% bootstrap CI 下界大于 0、SSIM/边缘/平坦区域/亮点护栏通过，且相对参数量/更新预算匹配的 M2 配对 CI 下界大于 0。
- 若 M2 超过公开基线而 M3 不超过 M2，则只保留更简单 M2 作为探索候选，不声称多尺度协同有效。若没有基线训练完成，不得填入论文式“最佳”或强弱结论。
- L=1 作为固定压力条件单独报告。若其结构/亮点护栏失败，L=4 通过也不触发稳健性主张。
- screen 只开一次；未通过则停止该候选，不追加 seed、不改阈值、不换组。通过也只提出新来源/多 seed 复核，不构成正式泛化结论。

## 实现及资源约束

- 当前环境没有可用 CUDA driver：`nvidia-smi` 不可连接，AISAR 中 `torch.cuda.is_available()` 为 false。无 CUDA smoke、GPU 训练或完整 GPU 指标可声称。
- CPU run 前后记录仓库分区和 `/tmp` 空间；训练/评价 run 使用唯一目录，已有目录时失败退出。
- 模型输入统一 `[B,1,32,32]`、输出 `[B,1,64,64]`；级联 stage 的中间尺寸和数值域显式检查。GT masks 仅由参考离线派生，不进入模型。
- 任何不适用的 classic method、失败训练或超时均单独列为 `NOT_APPLICABLE`、`FAILED` 或 `NOT_RUN`，不得用未训练模型代替。
