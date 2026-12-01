# Phase F 证据交叉核验与更正

**核验日期：** 2026-12-01  
**范围：** Phase F1–F7、最终研究审查、F5/F6 固定输入 manifest、已保存的来源组级 development 结果。  
**来源：** 只读 checkout `/tmp/JDSR_phaseE_20261128`（HEAD `d1b3033e58a225515536a1cdcc82ba2d80929787`）及外置 run 根目录 `/run/media/shy/C61C9A341C9A200B/Codex_JDSR_runs/phase_f_20261130_allclear_optical_utility_v1/`。本次没有读取图像、预测 NPY、checkpoint 内容、confirmation/test 影像或其测量值。

## 逐项核验

| 项目 | 核验到的事实或观察 | 来源和独立核验 | 结论边界/更正 |
|---|---|---|---|
| F1 残差尺度与高噪声步 | 当前公式复核的 11 项已知答案检查通过；目标残差标准差约 0.04394–0.06646，单位方差起始噪声与目标尺度不匹配；t=999 时 `alpha_bar≈4.04e-5`，epsilon 误差经 `1/sqrt(alpha_bar)` 放大，当前公式诊断的 `x0` 残差 RMSE 约 40.95。 | `PHASE_F1_DIFFUSION_FAILURE_ROOT_CAUSE_REPORT.md`；F1 run05 文档指向的诊断记录。 | 这是当前公式/checkpoint 的强数值机制证据。单位高斯初始化本身不等于实现错误；不能把尺度敏感性单独命名为公式 bug。归档历史脚本 SHA 与当前公式代码不同，未唯一确定历史 run 的根因。停止的是已测配置，不是所有生成方法。 |
| F2 来源组和角色 | 1,000 train 对/250 组；200 development 对/200 组，其中 40 组用于 checkpoint 选择、160 组用于一次 screen。 | Phase F2/F3 协议、F3 固定输入 CSV 及其 manifest SHA `8865df0333ae91f89ec8556f340275699b589297bad6efbf745e579112742831`。 | train、selection、screen 组互斥；AllClear 与历史 C1 footprint 的 crosswalk 仍未知。 |
| F3 数值表示 | 固定输入是归一化 `float32` NPY 张量，不是 PNG；SAR target 是带噪 pseudo-target。 | `PHASE_F3_DATASET_AND_DEGRADATION_PROTOCOL.md`、F3 固定输入 manifest、F4 loader 的 dtype/范围断言。 | 用“归一化表示域”表述。该对象不提供 clean SAR ground truth 或辐射定标依据。 |
| F3 ×2 任务 | 使用官方 AllClear S1 VV/VH GRD 作为 noisy HR pseudo-target，通过固定 `AvgPool2d(2,2)` 构造 LR；Optical RGB/有效率由 HR 按区域均值映射到 LR。 | F3、F4 协议与 `experiments/phase_f4_train_allclear_model.py`。 | 这是 ×2 表示域受控 SR/Optical utility screen；不是 clean-reference 去斑或真实传感器分辨率 SR。Optical 输入在 LR 网格，不是 HR Optical 证据。 |
| F5/F6 输入与 checkpoint 绑定 | run03 与 run04 使用相同输入 manifest SHA `23d82320a8f4b58d37fb1768fc7e0152580d1932ab0324644fcbde9ea2252d0c` 和同一组 M0/M1/M2 `best.pt` SHA；run04 补记评估代码提交 `71dcaadd2418ff683142bbc9fd29e30ab5cae061`、dirty=true、评估脚本 SHA `c8a93613a4c4f27350ed508f352e1fd8ec19853ec4ced72de0f80858a748a497`。 | F5 run03/run04 manifests；run04 一致性摘要；F6 run05 summary。 | run03 原 manifest 没有完整评估代码指纹；run04 是带代码指纹的审查复跑。run04 与 run03 的 1,280 条件-样本对、11 个数值指标逐项相同；逐图指标最大绝对差为 0。checkpoint 内容未在本轮读取，仅核 manifest 记录的 SHA。 |
| F5 主要效用 gate | Matched−M1 组等权 ΔPSNR 均值 +0.030691708 dB，中位数 +0.035598128 dB，160 组中 90.0% 为正；95% percentile bootstrap CI `[+0.025063324,+0.035600967]`。 | 外置 run04 `来源组配对差值.csv`（SHA `4300ffe2b19f296bccc0e6c9096ffd6b8725a2f29cc053ac9541a55eba96412e`）；按 manifest seed `20261201`、10,000 次、`numpy.default_rng` 独立复算。 | 未达到冻结的 +0.05 dB 均值门槛，状态仍为 `OPTICAL_UTILITY_NOT_SUPPORTED`。CI 下界大于零不替代均值 gate。 |
| F5 配对/压力对照 | Matched−Permuted 均值 +0.053525243 dB、CI `[+0.037991596,+0.071280197]`、中位数 +0.000660390 dB、59.375% 组为正；Matched−Missing 均值 +3.474674503 dB；Matched−水平/垂直错位均值分别 +0.052896861/+0.060074938 dB。 | 同上，按逐来源组 `psnr_db` 差复算。 | Permuted 均值受分布尾部影响且中位数接近零，不能绕过主 gate。Missing 是训练过 M2 的压力条件，不等于 Optical 相对 SAR-only 的稳健增益。 |
| F5 错位方向/大小 | `dx=+2` 将 LR 内容向右移 2 个采样点，`dy=+2` 向下移 2 个采样点；zero-fill。其在 2× HR 网格上等价于右/下各 4 个样本。 | `shift_zero_lr`、F5 条件构造代码和协议。 | 在 10 m 名义网格下对应 40 m；此数是网格位移换算，不表示注册误差估计或传感器真实几何偏差。 |
| F5 饱和率语义 | 指标实现计算 `(prediction <= 1e-5) | (prediction >= 1-1e-5)` 的比例。 | `experiments/phase_f4_train_allclear_model.py::metrics_for_prediction`，F5 调用该函数。 | 冻结协议旧文“精确落在 Sigmoid 两端”不准确。run03/run04 实际记录**近端点饱和率**；严格等于 0/1 的比例未另行计算或保存。已在 [F5 协议](PHASE_F5_OPTICAL_UTILITY_PROTOCOL.md)附 2026-12-01 勘误，数值/gate不改写。 |
| F6 信息性分析 | 160 组、11 个预登记变量；`M2 MSE降低率` 与 `ΔPSNR` 严格单调对应，Spearman `rho=1` 是代数排序重述。Optical 边缘相关等仍属探索性相关。 | F6 run05 summary SHA `40c8a33439b2254c9c2894d6f0eb1ad1df81322acdc6a3c9a91d24813b6abe2f`；组变量 CSV SHA `1b20b634dd9a0a89146a1a3c1fe03a147b4352604ab7f0b4dad8393372d60e5c`。 | 不作因果、可预测性或可迁移机制解释；`rho=1` 不是独立解释证据。 |
| F7/最终决策 | 停止已测 Flow/DDIM 配置，不追加训练。 | `PHASE_F7_GENERATIVE_METHOD_DECISION.md` 与 `PHASE_F_FINAL_RESEARCH_DECISION_REVIEW.md`。 | F1 诊断未测试修复，不据此宣布生成方法普遍无效；C2 v2 保持 `UNJUDGED`，C3-B 保持关闭。 |

## run03 与 run04 指纹

| 文件/对象 | 原始 run03 | 审查复跑 run04 |
|---|---|---|
| F5 manifest SHA-256 | `9657bce89ddd9e7d8a2f08f2abe4ff661fb9354fd4fa581e100eae522f06ea76` | `c3ca7f9bb8810d8cb6612cc81d5626834567d5e675d11c433547700c2fa0f1ea` |
| 固定输入 manifest SHA-256 | `23d82320a8f4b58d37fb1768fc7e0152580d1932ab0324644fcbde9ea2252d0c` | 同左 |
| M1 checkpoint SHA-256 | `216acd1bafa4f19b5094c8572bc854a8d72f0171f8631956b1e96fb277cfa9f9` | 同左 |
| M2 checkpoint SHA-256 | `0fc3896178f82d7c0f2bba9778a9d0ee909ff8bc5d550f3d8c68a782bf0c8767` | 同左 |
| M0 checkpoint SHA-256 | `92f0cc355d248a949bc0b5585a79daf9543e9062fb1181a909014e0013d61fcd` | 同左 |
| 评估代码 | 原 manifest 未记录代码 SHA | 提交 `71dcaadd2418ff683142bbc9fd29e30ab5cae061`，dirty=true；脚本 SHA-256 `c8a93613a4c4f27350ed508f352e1fd8ec19853ec4ced72de0f80858a748a497` |
| 逐图结果 SHA-256 | `88bc476f96e52edbb030faa5fae5b246077a63172bddc579da8a92e2c82a11e0` | `b2e29ca1e11d135513d08c354049db46ed8585007c97964283f628e83e9c15d2` |
| 来源组配对差值 SHA-256 | `4300ffe2b19f296bccc0e6c9096ffd6b8725a2f29cc053ac9541a55eba96412e` | 同左 |
| 数据权限 flags | test/confirmation=false | test/confirmation=false |

run03 与 run04 的逐图文件哈希不同，不等于数值差异；run04 一致性摘要报告 11 项数值指标逐项一致且最大绝对差为零。该摘要与相同来源组差值文件共同支持“结果数值一致”，文件层面仍分别保留各自 hash。

## 轻量证据包

有限材料已复制到 [`experiments/phase_g_sar_jdsr_20261201/phase_f_light_evidence/`](../../experiments/phase_g_sar_jdsr_20261201/phase_f_light_evidence/)：F5 来源组配对差值 CSV、F6 来源组解释变量 CSV、重算摘要 JSON 和来源 hash manifest。没有复制固定影像、预测数组、checkpoint、F5 逐图图像或受保护集合。复制文件的 SHA-256 与外置源一致；配对与统计解释仍受上表限定。

## 决策

Phase F 历史结论、门槛和资格均不修改。本次只补齐来源链和语义精度：AllClear 是 normalized float32 NPY/noisy pseudo-target 的 ×2 表示域任务；F5 Optical 在 LR 网格；实际平移为右/下 2 LR 样本（4 HR 样本）；饱和率是近端点定义；run04 比 run03 多出代码指纹和复核一致性证据。该交叉核验没有打开 confirmation/test 载荷，也没有产生新的模型 run。
