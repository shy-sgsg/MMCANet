# Phase H1：新场景与新训练轨迹复核

**日期：** 2026-12-02<br>
**协议：** `phase_h_task_a_fresh_seed_replication_v2_cuda`<br>
**协议 SHA-256：** `0cb488292400b5bdea1cead29e7eb53a0c56fdab06b9274b44e7b1c99a784841`<br>
**指标合同 SHA-256：** `a4392679c531fb937d9c2b2ae6306a6a20c5014f19f45d3006a466f33536c14c`<br>
**结果：** L4 主 gate `FAIL`；L1 压力护栏 `FAIL`。

## 目的与协议

本轮在 Phase G 原受控合成归一化强度任务、相同 5×5 Gaussian PSF（σ=0.65）、reflect 边界、面积下采样与 `Gamma(L, rate=L)` 退化下复核 EDSR-Joint、M2-Single Path 和 M3-Multiscale。数据尺寸仍为 HR 64×64、LR 32×32、×2；L=4 为主要条件，L=1 为独立压力条件。使用全新 group namespace（200000–200767）以及全新训练种子 `20261211`、`20261212`、`20261213`。每 seed/method 训练 5,000 steps；各方法共享固定训练、选择、诊断与评价组。全部九个 checkpoint 冻结后才一次性评价；评价集 128 组，测试与历史受保护 confirmation 均未访问。

GPU 提权环境实际运行：RTX 3050 Laptop 4 GB，Python 3.13.7，PyTorch 2.8.0+cu128，CUDA 12.8。训练和评价使用确定性算法、关闭 TF32。运行约 152.8 分钟。早先 CPU v1 预检中断记录保留；其未产生评价结果，也没有替代 GPU v2。

## 冻结 gate 与结果

主要差值均为 M3 减对照。L4 使用三 seed × 128 个新组的双向 seed/group percentile bootstrap（10,000 次）。

| 对比/指标 | 均值或区间端点 | 冻结要求 | 状态 |
|---|---:|---:|---|
| M3−EDSR PSNR | 均值 +0.11588 dB；95% CI [−0.00099, +0.24690] dB | 均值 ≥ +0.05 dB 且 CI 下界 > 0 | **失败**：CI 下界未大于 0 |
| M3−M2 PSNR | 均值 +0.18447 dB；95% CI [+0.11438, +0.27097] dB | CI 下界 > 0 | 通过 |
| SSIM | CI 下界 +0.00139 | ≥ −0.005 | 通过 |
| 边缘相关 | CI 下界 +0.00275 | ≥ −0.02 | 通过 |
| 边缘强度绝对比值偏差 | CI 上界 −0.00103 | ≤ +0.05 | 通过 |
| 平坦区域 MAE | CI 上界 −0.00005 | ≤ +0.005 | 通过 |
| 背景 MAE | CI 上界 −0.00070 | ≤ +0.005 | 通过 |
| 高强度像素 ROI 绝对平均偏差 | CI 上界 −0.00100 | ≤ +0.01 | 通过 |
| 高强度像素 ROI pixel MAE | CI 上界 −0.00066 | ≤ +0.01 | 通过 |

L4 的 M3−EDSR 每 seed 均值依次为 +0.25167、−0.00429、+0.10025 dB；方向并非三 seed 一致。M3−M2 三个 seed 均为正。L4 总 gate 仍失败，因为所有冻结条件必须同时满足。不能用正的组级 CI、M3−M2 对比或平均增益覆盖 seed/group CI 的失败。

L1 不与 L4 平均。M3−EDSR 的 SSIM 差值 95% CI 下界为 −0.03324（门槛 −0.005）；高强度 ROI 绝对平均偏差差值 CI 上界为 +0.01686（门槛 +0.01）；高强度 ROI pixel MAE 差值 CI 上界为 +0.01338（门槛 +0.01）。三项均失败。其它已冻结 L1 护栏通过。故本候选没有取得强噪声稳健性资格。

## 独立复核与数据治理

[独立审计 v2](../../experiments/phase_h_sar_jdsr_20261202/evidence/h1_fresh_seed_replication_20261202_cuda_v1/h1_independent_audit_v2.json)状态为 `PASS`：核对 2,304 行、键唯一、3 seeds × 128 groups × 2 looks，九个 checkpoint SHA，评价锁计数为 1；逐项检查 input/mask manifest 的唯一 `(group_id, looks)` 集合，并与 run manifest、evaluation lock 比对 manifest、metrics CSV、checkpoint-freeze 的 SHA。审计还独立复算双向 bootstrap 与 gate。原 v1 审计保留不覆盖；v2 通过协议 ID 与完整 canonical SHA 校验。此处 `PASS` 指证据包/计算独立复核有效，不表示科学 gate 通过。

审查修复时，将 `run_h1_replication.py` 和 `phase_h_governance.py` 的原始字节按运行记录 SHA 保存到 `source_snapshot/`，并由 `source_snapshot_manifest.json` 标记为运行后补存。v2 审计验证它们与 H1 运行时源码 hash 一致；这不改变运行数据、指标或门槛。

机器决策见 [H1 决策 JSON](../../experiments/phase_h_sar_jdsr_20261202/evidence/h1_fresh_seed_replication_20261202_cuda_v1/h1_machine_decision.json)。`test_set_accessed=false`，历史 screen/confirmation payload 访问和使用 flags 均为 false；本轮仅使用新生成的合成组。

## 研究解释

- **观察：** M3 对 M2 有稳定正的 L4 PSNR 差值；对 EDSR 的平均差值超过 +0.05 dB，但联合 seed/group 区间下界略小于零，未达到预登记的完整晋级 gate。
- **观察：** L1 下结构与亮点偏差护栏失败。L4 结果不能抵消 L1 失败。
- **不能回答：** 原 H1 主矩阵没有 SwinIR 基线，因此其自身结果不能回答 M3 与强基线的关系。后续单独协议的轻量 SwinIR 新组描述性比较见[补充报告](PHASE_H_SWINIR_DESCRIPTIVE_ADDENDUM.md)；它不改本 gate，也不足以证明普遍或跨生成器的强基线优势。没有 H2 新生成器评价，不能判断跨生成器稳定性。当前数据为受控表示域合成，不支持真实 SAR 恢复或物理散斑主张。
- **决策：** M3 不晋级 H2/H3；不增 seed、不调门槛、不重开评价组。M3 保留为受限研究候选和已完成观察，不作为已验证优越方法。

证据目录：[`h1_fresh_seed_replication_20261202_cuda_v1`](../../experiments/phase_h_sar_jdsr_20261202/evidence/h1_fresh_seed_replication_20261202_cuda_v1/)。CPU v1 的中断证据单独保留于 [`h1_fresh_seed_replication_20261202_v1`](../../experiments/phase_h_sar_jdsr_20261202/evidence/h1_fresh_seed_replication_20261202_v1/)。

## 运行后补充：轻量 SwinIR 描述性比较

最初 GPU 预检曾按过时的 CPU 资源预算排除 H1 原计划中的可选 SwinIR。复核实际 CUDA 用时与剩余资源后，另冻结新协议和新 evaluation IDs，正式 SwinIR 比较限定在新 IDs 200768–200895；之后兼容性测试重建 200640/L4、父 H1 audit v3 读取旧记录，以及终稿递归搜索可能触及旧 H1 文本记录的范围见追加访问披露。新三 seed SwinIR 比较及[post-run 访问披露](../../experiments/phase_h_sar_jdsr_20261202/evidence/h1_swinir_descriptive_addendum_20261202_cuda_v1/postrun_access_amendment_v2.json)、输入/掩膜哈希复核及 72 项统计复算均记录于[补充报告](PHASE_H_SWINIR_DESCRIPTIVE_ADDENDUM.md)和[独立审计](../../experiments/phase_h_sar_jdsr_20261202/evidence/h1_swinir_descriptive_addendum_20261202_cuda_v1/h1_swinir_independent_audit_v3.json)。它仅提供本配置的描述性对照；本报告的 H1 gate 及 H2/H3 状态均未改变。
