# Phase H1 SwinIR 描述性补充

**日期：** 2026-12-02<br>
**协议：** `phase_h_h1_swinir_descriptive_addendum_v1_cuda`<br>
**协议 SHA-256：** `eb58ab9996bb6514e674436c0c571d223316b02cc8c6796c811dfb5303a65acd`<br>
**用途：** 补做 H1 原计划中资源允许时的轻量 SwinIR-Joint 描述比较；不重新判定、不改变父 H1 gate。

## 设计与审计

父 H1 的 200640–200767 评价组已经开启，故本补充为一次性正式评价冻结全新 group IDs 200768–200895（128 组）。三种原 H1 方法不再训练，直接使用父 run 中已冻结的 EDSR/M2/M3 checkpoint；SwinIR-Joint 使用 Phase G vendored 轻量单通道结构（80,556 参数），在冻结的 512 个训练组上训练、在 64 个 L4 选择组上选择 checkpoint，三个新 seed（20261211/12/13）各运行 5,000 updates。四种方法的正式模型评价只使用新组 200768–200895。L4 为训练条件，L4 与 L1 分别报告，选择与比较定义在新评价组生成前冻结。

**运行后访问披露：** 独立审查发现，后续兼容性单测曾读取父 H1 `evaluation_input_manifest.csv` 的 `200640/L4` 行，并在内存中重建 reference、speckle、observation 和 generator point mask；另一项 manifest-writer 单测也曾重建该组。父 H1 audit v3 另读取旧 input/mask manifests 和 2,304 条逐组指标并重算统计及 gate，但没有重生成旧数组或重跑模型。执行次数与影响范围见[追加访问披露](../../experiments/phase_h_sar_jdsr_20261202/evidence/h1_swinir_descriptive_addendum_20261202_cuda_v1/postrun_access_amendment_v2.json)。没有旧组模型推理、SwinIR 选模或 gate 调整；正式补充结果仍只来自 200768–200895。父 H1 旧组永久停止用于后续模型选择。随后终稿核对曾以递归 `rg` 搜索覆盖整个 Phase H 实验目录；因无法从持久化记录恢复各文件的 ignore 命中范围，不能排除旧 H1 manifests/逐组指标文本曾被搜索。该命令只执行文本模式搜索，没有生成样本、推理、重算统计或进行选择；精确范围限制见 v2 访问 amendment。

三个 SwinIR seed 的 best update 分别为 4,750、4,750、5,000；实际训练耗时分别为 581.7、500.8、500.1 秒，三 seed 训练合计约 1,583 秒。包含评价的总 GPU 墙钟为 1,605.1 秒（26.8 分钟），低于协议 5,400 秒上限。权重、环境、命令、源码指纹、RNG/配置和逐组结果保存在本地持久 worktree；checkpoint 不进入 Git。

评价生成前冻结了 12 个 checkpoint（9 个父 H1 + 3 个 SwinIR），并以一次性 lock 打开新组。最终逐组评价为 4 方法 × 3 seed × 128 组 × 2 噪声条件 = 3,072 行。独立参考审计 v3 `h1_swinir_independent_audit_v3.json` 为 `PASS_WITH_ACCESS_DISCLOSURE`（artifact integrity 为 `PASS`）：核验 16 个源码文件 SHA、12 个 checkpoint、256 条新输入/掩膜记录，并用独立于 runner 的标量循环参考实现复算 72 项配对 bootstrap。访问披露见追加 amendment。父 H1 gate 仍为 `FAIL`；本补充没有 gate 或 promotion。

## 描述性结果

以下均为 SwinIR 减对照方法。正向的 PSNR/SSIM 差值通常有利于 SwinIR；`edge_strength_absolute_ratio_deviation`、亮点绝对平均偏差与亮点 pixel MAE 为误差指标，正值表示 SwinIR 更差。区间为 seed/group 双向 bootstrap 95% CI；这些统计只描述该补充协议的固定模型与新组。

| 测试 L | 对照 | PSNR Δ dB（95% CI） | SSIM Δ（95% CI） | 边缘强度绝对偏差 Δ（95% CI） | 亮点绝对平均偏差 Δ（95% CI） | 亮点 pixel MAE Δ（95% CI） |
|---:|---|---:|---:|---:|---:|---:|
| 4 | EDSR | −0.3281 [−0.4563, −0.2195] | −0.0106 [−0.0136, −0.0076] | +0.0320 [+0.0194, +0.0452] | +0.0199 [+0.0104, +0.0309] | +0.0163 [+0.0075, +0.0264] |
| 4 | M2 | −0.2641 [−0.3773, −0.1604] | −0.0077 [−0.0112, −0.0046] | +0.0343 [+0.0187, +0.0530] | +0.0214 [+0.0077, +0.0396] | +0.0171 [+0.0049, +0.0340] |
| 4 | M3 | −0.4545 [−0.5802, −0.3377] | −0.0140 [−0.0164, −0.0115] | +0.0454 [+0.0331, +0.0582] | +0.0256 [+0.0161, +0.0349] | +0.0208 [+0.0122, +0.0294] |
| 1 | EDSR | +0.2066 [−0.0124, +0.3884] | +0.0124 [+0.0077, +0.0174] | +0.0742 [+0.0520, +0.0957] | +0.0193 [+0.0094, +0.0302] | +0.0091 [+0.0017, +0.0173] |
| 1 | M2 | +0.7265 [+0.5371, +0.9601] | +0.0420 [+0.0347, +0.0493] | +0.1204 [+0.0954, +0.1518] | +0.0113 [−0.0056, +0.0276] | +0.0005 [−0.0121, +0.0135] |
| 1 | M3 | +0.5880 [+0.4225, +0.7924] | +0.0386 [+0.0298, +0.0467] | +0.1316 [+0.1061, +0.1546] | +0.0108 [+0.0009, +0.0211] | +0.0018 [−0.0059, +0.0095] |

L4 下，SwinIR 的 PSNR 和 SSIM 均低于三个对照，差值区间均低于零；边缘强度与两项亮点误差均更高。L1 下，SwinIR 相对 M2/M3 的 PSNR、SSIM 区间为正，相对 EDSR 的 PSNR 区间跨零；但所有三个对照的边缘强度绝对偏差均更大。对 EDSR 的 L1 两项亮点误差均更大；对 M2/M3 的亮点区间部分跨零。该模式说明 L1 PSNR/SSIM 提升伴随明显边缘保持代价，不能称为稳健或高保真恢复。

## 结论边界

这是一项同训练组、同 seed、独立新评价组上的轻量 SwinIR 描述性比较。它显示本配置 SwinIR 在 L4 没有胜过核心方法；L1 下相对 M2/M3 的像素/结构分数改善伴随 edge-strength 指标退化。它不是新 gate、不是对全部 SwinIR 实现或训练预算的否定，也不证明 M3 的泛化或多尺度机制。父 H1 的 L4 `FAIL`、L1 `FAIL`、H2/H3 `NOT_ADJUDICATED` 均保持不变；结果只适用于受控 normalized synthetic intensity，不支持真实 SAR 或辐射物理主张。

## 证据

- [冻结补充协议](../../protocols/mmcanet_phase_h/phase_h_swinir_descriptive_addendum_v1_cuda.json)
- [运行清单](../../experiments/phase_h_sar_jdsr_20261202/evidence/h1_swinir_descriptive_addendum_20261202_cuda_v1/run_manifest.json)、[训练阶段摘要](../../experiments/phase_h_sar_jdsr_20261202/evidence/h1_swinir_descriptive_addendum_20261202_cuda_v1/training_stage_summary.csv)、[逐组评价](../../experiments/phase_h_sar_jdsr_20261202/evidence/h1_swinir_descriptive_addendum_20261202_cuda_v1/evaluation_per_group_metrics.csv)
- [配对摘要 JSON](../../experiments/phase_h_sar_jdsr_20261202/evidence/h1_swinir_descriptive_addendum_20261202_cuda_v1/pairwise_descriptive_summary.json)、[独立审计](../../experiments/phase_h_sar_jdsr_20261202/evidence/h1_swinir_descriptive_addendum_20261202_cuda_v1/h1_swinir_independent_audit_v3.json)、[CUDA 控制台日志](../../experiments/phase_h_sar_jdsr_20261202/evidence/h1_swinir_descriptive_addendum_20261202_cuda_v1.console.log)
- post-run 访问披露：[追加 amendment](../../experiments/phase_h_sar_jdsr_20261202/evidence/h1_swinir_descriptive_addendum_20261202_cuda_v1/postrun_access_amendment_v2.json)。
- 父 H1 gate 独立重审：[H1 audit v3](../../experiments/phase_h_sar_jdsr_20261202/evidence/h1_fresh_seed_replication_20261202_cuda_v1/h1_independent_audit_v3.json)。L4、L1 均仍为 `FAIL`。
