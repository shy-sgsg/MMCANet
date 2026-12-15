# Phase K 最终研究报告

日期：2026-12-15
研究裁决：**CONTINUE_NOISY_SUPERVISION**
阶段交付状态：合成实验、分析、图件和报告已完成；CSD 晋级为 NOT_EVALUABLE/不晋级；独立外部代码审查待完成。

## 1. 执行摘要

Phase K 在受控合成强度域完成两条互相独立的研究路线。路线 A 检验粗尺度强度与子像元结构分解（CSD-JDSR），路线 B 检验独立含噪目标监督。Screen-A/B/C 共访问一次，26 个冻结 run × 3 cohorts × 512 groups 形成 39,936 条唯一逐组结果。

最终按预登记规则选择 **CONTINUE_NOISY_SUPERVISION**。K-B3 noisy-MSE 相对 K-B1 clean-MSE 在 Screen-A/B 通过 −0.15 dB 非劣界和 13 项护栏。Screen-C 的 95% 区间下界为 −0.1617 dB，未达到该非劣界，但点差 −0.0604 dB 通过路线 B 专用的 −0.5 dB 压力底线；因此 Route B 总 gate 按冻结公式通过。该结果只支持继续研究合成域 noisy-MSE，不表示其已可替代真实数据训练。

K-A3-C2 的主要 edge_amplitude_mae 配对 bootstrap 因部分定义域无效值而 fail-closed，Route A 主检验为 NOT_EVALUABLE。它在 Screen-A 的亮峰误差护栏也失败，且 Screen-A/B PSNR 点差均未达到 +0.05 dB 预登记点估计。CSD 不晋级。不能把剩余可计算 edge 样本解释为通过，也没有填补缺失值或改 gate。

全部结果限于 normalized synthetic intensity、受控 Gaussian PSF 与 Gamma 型乘性噪声以及 noisy pseudo-target；没有真实 SAR 训练、clean-reference 结论、辐射定标或跨传感器证据。

## 2. 冻结协议与运行环境

- 基线提交：d9b62e32679b795f10e2e0cbbd816c569abd9429；工作分支：codex/phase-k-decomposed-joint-restoration。
- Phase K v5 协议 SHA256：453ed78dbadc7a28c97006115e1deccf9911c04defd4ee68fcf48d2af5886da4。
- checkpoint freeze SHA256：0057e7952a2236697abfdf7f4fb4cf425a604cfc429f3a3c3c7334882d7b9bf2。
- Screen 访问计数：1；test_set_accessed=false、test_set_used=false；历史 confirmation 与 JR6 Screen 未访问。
- 环境：NVIDIA GeForce RTX 3050 Laptop GPU，4 GB 级设备；Python 3.13.7、PyTorch 2.8.0+cu128、CUDA 12.8。正式训练共同 batch size 为 64。SwinIR 的 batch 128 预检 OOM，因此没有给其他方法单独更改 batch。
- 角色：Train 8,192 groups，Selection 512 groups，Screen-A/B/C 各 512 groups；八类场景依固定规则均衡。A/B/C 是程序生成的合成 cohort；Screen-B 不等于真实传感器泛化。
- 所有模型输入 64×64 单通道 LR，输出 128×128 单通道 HR；评价使用共同 clean synthetic reference。B1/B3 三个配对 seed 为 2026121101、2026121102、2026121103。

## 3. 研究问题与执行状态

| 子任务 | 状态 | 结论 |
|---|---|---|
| K0 环境、隔离分支与模型入口核查 | COMPLETE | 固定基线、CUDA 环境和 Phase K 实现入口已记录；A0 为 vendored BasicSR 标准 EDSR 任务适配，区别于 Phase I 自研 SSDCNet。 |
| K1 C/P 分解与已知答案验证 | COMPLETE | 2×2 面积平均强度和子像元比例恒等式、零/近零规则、PixelShuffle 顺序、守恒、梯度与混合精度路径均有定向检查。 |
| K2 候选网络和容量/成本 | COMPLETE | K-A1 为 158,692 参数，K-A2/CSD 为 164,901 参数，差异 3.77%；模型成本有 CUDA 实测。 |
| K3 CSD 图像效果与晋级 | PARTIAL | 唯一 Screen 已运行；主结构统计 NOT_EVALUABLE，Screen-A 亮峰护栏失败，CSD 不晋级。 |
| K4 合成组与冻结协议 | COMPLETE | Train/Selection/Screen 使用隔离 group 命名空间和 manifest；协议 v5 在 Screen 前冻结。 |
| K5 Route A 训练矩阵 | COMPLETE | A0、A1、A3-C2、A4、A5 各 3 个 seed、20,000 updates；Selection-best CSD 为 A3-C2。 |
| K6 含噪监督主矩阵 | COMPLETE_WITH_FAIL | B1/B3 各 3 seed、20,000 updates；B2/B5 各 1 seed、10,000 updates；B4 按协议 FAIL。 |
| K7 noisy-target 屏幕评价 | COMPLETE | Route B A/B 非劣与护栏通过；Screen-C 非劣未通过但灾难性点差底线通过。 |
| 训练目标扰动鲁棒子集 | PARTIAL | rho=0.3、局部变化和 0.5 px 错位各单 seed、10,000 updates，仅作机制诊断。 |
| K8 真实 SAR 路线 | PARTIAL / REAL TRAINING NOT_RUN | 来源和许可桌面核验完成；没有新且角色/许可可核验的训练 cohort。 |
| K9 资源、报告和 Git 包 | COMPLETE | 专项测试、Python 编译、结果/图件、隔离分支提交推送完成；checkpoint 和大张量不进 Git。 |
| 独立外部代码审查 | PARTIAL / PENDING | 主代理完成第二遍源码和协议审查；ChatGPT 独立审查请求已准备，待外部审阅。 |

## 4. Route A：CSD-JDSR

### 4.1 主比较与每个 seed 的 PSNR

K-A3-C2 与容量匹配直接 HR 网络 K-A1 的逐 seed cohort 平均 PSNR 如下。每个数值是该 seed 在 512 个固定 group 上的算术均值；逐组指标和全部指标见 seed 汇总 CSV 与逐组 CSV。

| Cohort | Seed | K-A1 | K-A3-C2 | 配对点差 |
|---|---:|---:|---:|---:|
| Screen-A | 2026121101 | 29.8774 | 29.9364 | +0.0590 |
| Screen-A | 2026121102 | 29.8114 | 29.9444 | +0.1330 |
| Screen-A | 2026121103 | 29.9803 | 29.9028 | −0.0774 |
| Screen-B | 2026121101 | 27.2967 | 27.3598 | +0.0631 |
| Screen-B | 2026121102 | 27.2507 | 27.3442 | +0.0936 |
| Screen-B | 2026121103 | 27.3241 | 27.3159 | −0.0082 |

三 seed 的方向不完全一致。总体 Screen-A 点差为 +0.0382 dB，Screen-B 为 +0.0495 dB，均低于冻结的 +0.05 dB PSNR 成功路径点估计。Screen-C K-A3-C2 对 K-A1 点差为 −0.0492 dB，高于 −0.5 dB 压力底线。

### 4.2 缺失主要结构指标与护栏

冻结 edge_amplitude_mae 合同在参考或预测缺少足够有效内部梯度像素、或预测边缘幅值近零时返回未定义。Route A 对 K-A1/K-A3-C2 的 Screen-A 有 24/1,536 个两者均未定义的 paired seed-group 行；Screen-B 有 6/1,536 行。冻结 bootstrap 对这些非有限配对值 fail-closed，原 analyze-screen 因此在 Route A 主检验停止。状态为 **NOT_EVALUABLE**，不做删组、插补或重算 gate。

Route A Screen-A 的亮峰相对误差增加点估计为 0.0332，校正上界为 0.0771，超过预登记 0.05 上限；该 cohort 护栏失败。Screen-B 的 13 项护栏通过。Route A 不具备晋级依据。

### 4.3 横向方法描述

Screen 各方法全体 seed/group 的 PSNR 平均值：

| 方法 | Seeds | Screen-A | Screen-B | Screen-C |
|---|---:|---:|---:|---:|
| K-A0 EDSR-Joint | 3 | 30.6790 | 27.7735 | 29.4070 |
| K-A1 Direct-HR | 3 | 29.8897 | 27.2905 | 29.2871 |
| K-A3-C2 CSD+辅助监督 | 3 | 29.9279 | 27.3400 | 29.2379 |
| K-A4 SwinIR-Joint | 3 | 28.9457 | 27.0045 | 28.6555 |
| K-A5 DN→SR cascade | 3 | 31.0259 | 27.9824 | 29.2620 |

K-A5 在 A/B 的描述性平均 PSNR最高，Screen-C 低于 K-A0；该对照不构成预登记的 cascade 晋级 gate，也不能据此宣称普遍优于联合模型。K-A0/K-A5/A4 等完整 SSIM、亮结构、噪声、边缘和分场景结果见 screen_analysis.json 与完整 CSV。

## 5. Route B：独立含噪目标监督

冻结主比较为 K-B3 noisy-MSE 对 K-B1 clean-MSE。每个 seed 每个 cohort 含 512 groups。

| Cohort | K-B1 三 seed PSNR | K-B3 三 seed PSNR | 点差 | 95% 两层 paired bootstrap CI | −0.15 dB 非劣 |
|---|---|---|---:|---:|---|
| Screen-A | 29.7545 / 29.8018 / 29.8413 | 29.7290 / 29.7526 / 29.8647 | −0.0171 dB | [−0.0465, +0.0126] | PASS |
| Screen-B | 27.4217 / 27.4348 / 27.4576 | 27.4241 / 27.4287 / 27.4615 | +0.0001 dB | [−0.0077, +0.0075] | PASS |
| Screen-C | 28.6327 / 28.6734 / 28.5539 | 28.4260 / 28.6389 / 28.6138 | −0.0604 dB | [−0.1617, +0.0386] | FAIL |

A/B 两个 cohort 的 13 项护栏均通过，因此 Route B 的冻结总体 gate 为 **PASS**。Screen-C 的区间确实未达到 −0.15 dB 非劣界；协议在该 cohort 使用 −0.5 dB catastrophic point floor，点差 −0.0604 dB 高于该底线，所以不改变 Route B 总 gate。Screen-C 的不确定性仍然是下一阶段应保留的问题。

次要训练结果不能与主比较等同：K-B2 noisy-L1 和 K-B5 四份 noisy target 均值 noisy-MSE 都是一个 seed、10,000 updates；B2 Screen-A/B/C PSNR 为 27.1557/25.7242/26.9881 dB，B5 为 29.2873/27.1483/28.6277 dB。它们用于机制比较，不替代三 seed 同损失 B1/B3 主检验。

K-B4 Gamma NLL 在固定 GradScaler 4,096 的 step 1,768 发生非有限梯度；从 step 1,500 完整恢复状态按原随机状态重放，在同一步复现。按冻结协议记录为 **FAIL**，不更换 epsilon、损失或 scaler。失败不是成功训练结果，也没有 B4 Screen checkpoint。

## 6. CSD 分解、noisy-target 机制与训练目标鲁棒性

C/P 分解针对 HR 的 2×2 面积平均，不是含 Gaussian PSF 的完整观测逆解，也没有强制预测粗强度等于 noisy LR 输入。强度比例总量不可靠时不监督 P。已知答案测试覆盖均匀/亮点/边缘/零值/动态范围/PixelShuffle/梯度与混合精度；参数匹配结果支持容量控制成立，但 Screen 未证明 CSD 有稳定增量价值。

标量 Monte Carlo 验证了在独立单位均值参考噪声假设下 noisy-target MSE 梯度期望与 clean-target MSE 一致，参考数增加会降低梯度方差；noisy-L1 的条件中位数目标与 clean 强度的条件均值不同。该结论不保证有限数据、模型容量和优化过程等价，不能推出真实 SAR 多日期独立性。

网络级扰动子集使用 K-B3 架构和单 seed、10,000 updates，结果为描述性 Screen 均值：

| 目标扰动训练条件 | Screen-A | Screen-B | Screen-C |
|---|---:|---:|---:|
| rho=0.3 输入/参考相关 | 26.0224 | 25.2618 | 26.5172 |
| 局部 10% 区域强度变化 | 29.2365 | 27.1233 | 28.6141 |
| HR 参考水平错位 0.5 px | 29.1618 | 27.0936 | 28.5649 |

rho=0.3 条件在三个 cohort 都明显下降；但这些都是单 seed、较短训练，且并非预登记多 seed gate，不能把数值解读为稳定的因果鲁棒性估计。详细训练选择和每组结果见鲁棒性专题报告与 seed 汇总 CSV。

## 7. 模型参数和推理成本

CUDA profiling 使用 RTX 3050 Laptop、单张 64×64 输入、AMP、10 次 warmup 和 40 次重复；表中为单图中位延迟。

| 模型 | 总/可训练参数 | Conv MACs/forward | 延迟中位数 |
|---|---:|---:|---:|
| K-A0 EDSR-Joint | 194,817 | 798,621,696 | 3.758 ms |
| K-A1 Direct-HR | 158,692 | 647,626,752 | 3.079 ms |
| K-A2 CSD | 164,901 | 672,858,112 | 3.934 ms |
| K-A3-C2 CSD+aux | 164,901 | 约等于 K-A3-C1 | 3.944 ms |
| K-A4 SwinIR-Joint | 80,556 | 当前 Conv2d hook 不覆盖 Linear/attention，未报告 | 7.191 ms |
| K-A5 DN→SR | 352,642 | 1,442,709,504 | 7.129 ms |

这些是当前模型和单输入尺寸的测量，不是全面 FLOPs 或部署速度排名。正式训练使用 batch64；大于 A5 的模型成本与 cascade 结果须结合质量、训练更新数和任务域一起看。

## 8. Screen 故障、恢复与逐组结果来源

唯一一次 Screen 推理已完成，但原 CSV writer 在 batch 循环中重复写累计行，造成 658,944 条原始数据行；冻结 validator 发现重复身份键并拒绝。恢复过程只合并完整字段逐项一致的同键行，确认 39,936 个唯一身份键与 group manifest 完整匹配。原始失败 CSV 压缩归档已逐字节解压校验。推理和 cohort 均未重跑。

官方 analyze-screen 后续在主要 edge 指标的非有限 paired difference 上 fail-closed。以补充脚本在验证 capture chain、CSV、freeze 和 evaluator 源哈希后，使用冻结的配对统计函数完成独立 Route B 检验和 Route A 描述/护栏；结果明确保留 Route A NOT_EVALUABLE。没有修改 frozen evaluator、数据、指标或 gate。

可追溯产物：

- 完整逐组结果： [screen_per_group_metrics.csv.gz](../../experiments/phase_k_synthetic_20261211_v5/screen_per_group_metrics.csv.gz)，35,057,800 字节原 CSV 的确定性 gzip 副本为 12,451,595 字节；压缩文件 SHA256 为 f1b80516ec492088e8f28be109b3b70eba120291d86ee21bd7ca97832f80babd；解压后 SHA256 为 c0ddf80d082e99099ff8786d3be1c1057cb6a9d570f74cb4d38d9f1c35258d95。
- Seed 级 78 行汇总：[screen_seed_summary.csv](../../experiments/phase_k_synthetic_20261211_v5/screen_seed_summary.csv)，SHA256 8cf3986ede3d92fc636b2e1e79bfe4fd6ac8a2e56a53837e203ad19f00fba6ae；每个指标均附有限值计数，不填补未定义值。输入/输出哈希见[汇总清单](../../experiments/phase_k_synthetic_20261211_v5/screen_seed_summary_manifest.json)。
- 机器分析与完成标记：[screen_analysis.json](../../experiments/phase_k_synthetic_20261211_v5/screen_analysis.json)、[screen_analysis_completed.json](../../experiments/phase_k_synthetic_20261211_v5/screen_analysis_completed.json)。
- Screen 访问与恢复链：[Screen 完成标记](../../experiments/phase_k_synthetic_20261211_v5/screen_access_completed.json)、[恢复清单](../../experiments/phase_k_synthetic_20261211_v5/diagnostics/phase_k_screen_csv_recovery_20261215.json)、[writer 失败记录](../../experiments/phase_k_synthetic_20261211_v5/diagnostics/phase_k_screen_writer_duplicate_failure_20261215.json)、[edge 主分析失败记录](../../experiments/phase_k_synthetic_20261211_v5/diagnostics/phase_k_screen_analysis_primary_edge_nonfinite_failure_20261215.json)。
- 定性捕获和全部 15 张图：[capture manifest](../../experiments/phase_k_synthetic_20261211_v5/screen_qualitative_capture/capture_manifest.json)、[Phase K 图件目录](../../experiments/phase_k_synthetic_20261211_v5/figures_phase_k_v2/)。
- 训练配置、run manifest 与 checkpoint 哈希留在 `experiments/phase_k_synthetic_20261211_v5/runs/`；82 份原始训练/Selection CSV 日志汇入[可复核 ZIP](../../experiments/phase_k_synthetic_20261211_v5/diagnostics/phase_k_run_csv_logs.zip)（378,343 字节，SHA256 `d139d203592fe9e54ebbdf3622380b677e9815011308c9cf8b8b8cbec789b1ae`），逐文件字节数和 SHA256 见[日志归档清单](../../experiments/phase_k_synthetic_20261211_v5/diagnostics/phase_k_run_csv_logs.manifest.json)。checkpoint 和定性预测大张量未进入 Git。
- 空间归档：未压缩日志和展开的逐组 CSV 已在核对逐文件/解压 SHA 后从本地删除；需要恢复时可在仓库根目录运行 `unzip -n experiments/phase_k_synthetic_20261211_v5/diagnostics/phase_k_run_csv_logs.zip -d .` 及 `gzip -dc experiments/phase_k_synthetic_20261211_v5/screen_per_group_metrics.csv.gz > experiments/phase_k_synthetic_20261211_v5/screen_per_group_metrics.csv`。被 v2 替代的旧图已清理，最终 capture NPZ 和原始失败证据仍保留在本机。

## 9. 验证、审查与限制

- Phase K 专项测试：82 项通过；Phase K 脚本和测试已执行 py_compile。
- Freeze 中的 26 个 checkpoint、run/config/environment/Selection 输入指纹和 v5 协议覆盖已核验；Screen 的 evaluator/source hash、唯一访问标记、组覆盖和 capture chain 已核验。
- 第二遍源码审查检查了精确重复过滤、冲突重复拒绝、数值有限性、组键/元数据覆盖、capture/hash 验证、Route B 的冻结 paired bootstrap 和 guardrail 调用。恢复 helper 的测试覆盖精确重复保留与冲突拒绝；partial analyzer 明确记录 Route A 主检验不可评分且不插补。独立外部审查尚未发生，状态为 PARTIAL；请按配套 ChatGPT review request 审核后再据此冻结下一阶段。
- 本阶段未访问 history confirmation、test 或 JR6 Screen；没有重新打开 Phase I Final 或 C3-B。
- K8 没有真实 SAR 训练数据，因此不启动真实训练。所有模型数字均为受控合成表示域观察；不能称为物理一致性、真实 ENL、辐射精度或真实场景泛化。
- 阶段结果不是投稿准备声明；Route A 没有晋级，Route B 的 Screen-C 非劣界也未达到。

## 10. 下一研究动作

在独立审查完成后，优先预登记一个受限研究问题：是否对 noisy-MSE 主路线做针对 Screen-C 的重复验证，并保留原 −0.15 dB 非劣界与单独报告 A/B/C 的规则。任何新增训练或 Screen 都使用新版本协议、全新 run 和新 Screen 名称；不改写 Phase K 结果。真实数据只有在产品来源、许可、数值域、配准和 group manifest 可审计时再作为辅助验证。
