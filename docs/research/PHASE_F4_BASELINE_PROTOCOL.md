# F4 确定性基线协议

**冻结日期：** 2026-11-30  
**协议状态：** 模型与选择规则已冻结；M0/M1/M2 均完成 30 epoch 训练及 checkpoint 选择，无 CUDA OOM
**目标：** 建立可复现 SAR-only joint baseline，并提供容量近似匹配的 optical 对照

## 对照矩阵

| 方法 | SAR输入 | Optical输入 | 用途 |
|---|---|---|---|
| Bicubic | 固定 128×128 LR，双三次 ×2 | 无 | 无参数参考 |
| M0 SwinIR-SAR | 同一固定 LR | 无 | 经典公开架构的 SAR 任务适配参照；从头训练，不称预训练模型 |
| M1 EDSR-SAR | 同一固定 LR | 无 | 主要 SAR-only 确定性联合重建 baseline |
| M2 EDSR-SAR+Optical | 同一固定 LR | 固定 RGB 与有效性通道 | 与 M1 共享 EDSR 主体，检验 Optical 增量价值 |

M0 使用仓库 vendored BasicSR SwinIR；M1/M2 使用仓库 vendored BasicSR EDSR。两者均为适配本任务、随机初始化、仅使用本协议训练集训练的公开架构任务适配，不宣称作者权重复现。

## 架构与输入输出

- 输入 LR SAR 为 `[B,2,128,128]`；目标输出 `[B,2,256,256]`。
- M1 EDSR：`num_in_ch=2, num_out_ch=2, num_feat=64, num_block=16, upscale=2, res_scale=1`，输出 Sigmoid 限定在 `[0,1]`。
- M2 EDSR：同样的 EDSR trunk 与超参数，第一层输入 6 通道：SAR LR 2 通道、Optical RGB 3 通道、Optical 有效覆盖率 1 通道。RGB 与有效率从 HR 通过固定 2×区域均值映射到 LR 网格。无效 cloud/shadow 区的 RGB 先置零。
- M1/M2 总参数量差异只来自第一层增加 4 个输入通道，预期低于 1%；训练 run 必须记录确切参数量。两模型使用同 seed 初始化共享层；M2 SAR 通道权重从 M1 对应初始权重拷贝，新增 optical 通道初始为零。因此训练开始时 M2 与 M1 对相同 SAR 输入输出相同，之后 Optical 仅通过训练梯度产生增量。
- M0 SwinIR 采用仓库已有的轻量任务适配配置：`in_chans=2, embed_dim=60, depths=(6,), num_heads=(6,), window_size=8, mlp_ratio=2, upscale=2, upsampler=pixelshuffledirect`，输出同样为 2 通道 `[0,1]`。执行前核对输入尺寸整除 window/patch 要求。

## 固定训练规则

- 数据：F3 固定清单 train 1,000 对、250 source groups；只使用训练数据拟合预处理外参数。源 COG 处理、SAR 归一化、HR 目标、固定 LR、Optical RGB 与 mask 均以 F3 manifest 哈希确定。
- 随机种子：`20261130`；记录 Python、NumPy、Torch CPU/CUDA RNG、worker seed、cuDNN 和 deterministic 配置。
- CUDA可复现环境：在初始化PyTorch CUDA运算前，`CUBLAS_WORKSPACE_CONFIG` 必须是 `:4096:8` 或 `:16:8`；runner若未配置有效值则设为 `:4096:8`，并写入环境记录。2026-11-30的首次M0 CUDA小批次核验发现cuBLAS未配置时deterministic attention矩阵乘法会报错；修正后M0/M1/M2正反向均通过。该执行增补不改变模型、数据、随机种子或选择门槛。
- 轮数上限：30 epochs。批大小 4；LR crop 64×64、配对 HR crop 128×128；水平翻转、垂直翻转和转置概率各 0.5。M1/M2/M0 使用同一预生成 sample order 与 crop/augmentation 参数序列。
- 优化：Adam，`lr=1e-4`，`weight_decay=0`，固定 L1 loss，按 F3 Optical-valid spatial mask 对所有方法统一计算。训练过程中记录未加权 loss、梯度非有限值、NaN/Inf、耗时和显存。若 OOM，只能在新唯一 run 中降低 batch size 并按相同比例补足 updates；不得改变数据、架构、学习率、loss 或 checkpoint 规则。
- Checkpoint：保存 last 和每轮 selection 指标；只在 40 个 checkpoint-selection development source groups 上选择 PSNR 最高的 epoch。并列时取更早 epoch。保存 optimizer、scheduler（若启用）、AMP scaler（若启用）、epoch、seed 与 RNG 状态。正式配置不使用 AMP，除非首次运行证明 FP32 无法适配并记录新的计算决策。
- 屏幕训练只跑一个预登记 seed；它仅支撑探索性 screen。若 F5 通过，多 seed 确认属于下一独立实施方案。

## M0 资源策略

SwinIR 使用相同训练 pairs、数据增强、updates、mask loss 和 40-group checkpoint selection。若 SwinIR 在有限 GPU 内存/时间预算内无法实际训练，需记录具体异常、实际消耗和停止位置；M1/M2 主效用对照仍可继续，但报告不得宣称完成了 M0 比较。先尝试冻结批次，运行中观测 OOM；用户明确要求不采用 3 GiB 空闲显存拦截。

## 输出和公平性

为每个方法保存配置、命令、代码/权重/input/split 哈希、环境、seed、checkpoint、逐 epoch 日志、selected checkpoint、逐图预测与指标、source-group 指标、GPU/CPU/磁盘资源和失败信息。方法之间必须严格共用样本顺序、固定 LR、目标、评价 mask 与指标实现。预测不 resize、不做逐图归一化或额外后处理；Sigmoid 范围与 F3 归一化域一致。

正式 screen 开始前，完成固定输入清单、代码和配置哈希，核对 M1/M2 参数量与初始输出一致，并运行一次实际 CUDA 小批次正反向以记录峰值显存和每步耗时。该前向冒烟不替代完整训练。
