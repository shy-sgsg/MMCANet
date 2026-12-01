# Phase G 实施计划

**日期：** 2026-12-01  
**分支：** `codex/phase-g-reconstruction-20261201`  
**代码基线：** `d1b3033e58a225515536a1cdcc82ba2d80929787`  
**工作树：** `/tmp/JDSR-phase-g-20261201-phasef`（隔离；用户原工作区与只读 Phase F source tree 未修改）

## 实际执行回填

- Task A 基线训练、选择和 64 组 diagnostic 已完成；随后冻结候选 M2/M3 并在原 128 组 screen 上只评价一次。Screen 结果触发预登记的多种子复核，没有用于修改方法或阈值。
- 三 seed 配置复核使用原 512 个训练组、新 64 个 selection 组和新 128 个 confirmation 组；EDSR、M2、M3 各三个 seed 值、每个 5,000 更新。`20261201` 与初筛训练 seed 相同且训练轨迹逐步相同，只有 `20261202`、`20261203` 是新增训练随机轨迹，因此不能称为三次全新独立初始化。全部九个 checkpoint 冻结后只打开一次复核组。L=4 M3−EDSR +0.1117 dB（seed/group 双向 95% CI [+0.0453,+0.1815]），M3−M2 +0.2119 dB（[+0.1498,+0.2804]）；亮点像素 MAE 因指标语义不一致未验证，完整 L=4 gate 未判定；L=1 的 SSIM 与已测亮点绝对平均偏差护栏未通过。
- 首轮和复核的 Task A CPU 墙钟合计 11,363.07 秒，低于 14,400 秒 cap。当前环境 CUDA 不可用，没有 GPU smoke、GPU 训练或峰值显存测量。全部权重/完整 run 保留在外置 `/tmp/JDSR_phase_g_runs/`；仓库只收录审查所需轻量证据。
- Phase G 结论仅支持在同一程序生成器下将 M3 保留为 Phase H 跨生成器候选；Task B 未解锁、Task C 参考仍不合格。细节见[候选结果](PHASE_G_CANDIDATE_METHOD_RESULTS.md)、[最终报告](PHASE_G_FINAL_RESEARCH_REPORT.md)和[实验登记](EXPERIMENT_REGISTRY.md)。
- M4 表示域观测一致性项未冻结、未实现、未运行。合成算子已知使其在原理上可研究，但 M3 的完整 L=4 gate 未判定；Phase G 不把 M4 标成 `NOT_APPLICABLE`，也不声称其具有实测效益。

## 顺序和停止规则

1. v1.9 总纲、版本归档、路线接口、Phase F 证据交叉核验和文献边界完成后，再冻结 Task A/B/C 资格与实验协议。
2. 实现可复现合成数据、共同退化和指标；用定向测试、合成 known case 与 CPU 时间预检核实。
3. 固定 CPU 更新预算，运行完整可行的传统/学习基线，先看 diagnostic 组并解释瓶颈。Task B 不解锁，Task C 保持开放。
4. 只从 diagnostic 证据设计一对 M2/M3，冻结模型、权重和决策阈值后，打开 128 组 screen 一次。
5. 整理基线/cascade/candidate 报告、先进方法决策、研究状态与风险，提交独立审查提示，再进行新上下文审查。
6. 最终验证、核对 staged scope，只将本目标的代码、协议和轻量结果纳入一个 commit；推送至独立研究分支并验证远端 SHA。

## 实验执行资源

- 设备目标记录：RTX 3050 Laptop GPU（4 GiB），但当前执行容器无法连接 NVIDIA driver。`nvidia-smi` 不可用，AISAR/PyTorch CUDA availability 为 false。当前仅允许 CPU 有界运行；不得声称 GPU smoke/训练已做。
- 首轮 CPU 上限：4 小时；计时后冻结所有学习方法更新预算。若预检显示无法在 4 小时内完成，则保留失败/未运行证据，先完成不依赖该运行的协议、代码、审查和决策，不通过扩大时长或改阈值伪造完整矩阵。
- Task A only：确定性按需生成数据，group role 固定 train/selection/diagnostic/screen=512/64/64/128；确认固定输入 hashes 后训练。可恢复的 checkpoint 和完整日志写入唯一外置 run 目录；Git 仅纳入合成任务 manifest、group-level CSV 和摘要，不纳入权重或大数组。

## 历史与数据界线

- Phase F source checkout `/tmp/JDSR_phaseE_20261128` 只读；Phase F 外置 run 可用于检索已登记的 manifests、代码/输入/checkpoint hashes 与 160 组 development CSV。
- 不读取图像、预测 arrays、weights、AllClear confirmation/test 或 C1 v2 confirmation/test；F5/F6 汇总仅复核 run03/run04 和组级 CSV。
- AllClear 250 train、40 selection、160 F5 screen 组已使用；SARptical Phase D development 8 组已用于历史选择。无新独立 Task B 组时，不开新 Task B 模型实验。
- Task C 无经核验的可信低散斑 HR reference，保持开放。
- C2 v2 `UNJUDGED`、C3-B `CLOSED`、C1–C6/B1 系列历史状态和门槛不因 Phase G 变更。

## 定性图像取样规则

Task A 图像示例只从 64 个 diagnostic 组生成。按冻结协议的 `scene_types` 顺序，对每种场景类型取 diagnostic 范围内最小 `group_id`：piecewise_regions=580、continuous_geometry=576、multiscale_texture=577、sparse_bright_points=578、mixed_structures=579。对 L=4 主条件及 L=1 压力条件使用同一组 ID；同时报告全图和误差图，统一使用固定显示范围。该图集仅作描述性观察，不参与 checkpoint 选择、候选 gate 或泛化主张；不按候选方法输出选样。

为补齐效率证据，在 candidate run 和唯一 screen 完成后，只用 continuous_geometry 的首个 diagnostic 组（ID 576，L=4）测 batch=1 CPU 推理时延；固定 6 个 PyTorch 线程、10 次 warm-up、50 次计时，按方法报告均值、中位数、P95、参数数和 FP32 参数张量字节数。计时不计算质量指标，不读取 screen，不重开 screen。当前环境没有 CUDA，因此 GPU 时延与峰值显存保持未测，不把参数张量字节数称为运行峰值内存。

唯一 screen 除冻结 M3−EDSR 与 M3−M2 gate 外，还报告全部方法的组等权均值及预登记的配对差：EDSR 对两种学习级联、M3 对两种学习级联、M3 对 SwinIR 和 M2；L=4 与 L=1 均使用 10,000 次 group bootstrap（seed 20261201）。这些次要比较回答 Joint/Cascade 与容量控制问题，但不新增晋级门槛、不据此选模型，也不重开 screen。

## 复现命令

以下命令以仓内轻量基线与候选 screen evidence 绑定的 manifest 为输入，可在 AISAR 环境中从固定协议重新训练并生成新的多 seed 复核 run。输出目录必须是此前不存在的新路径；示例输出只作为路径示例，不要覆盖已有 run。

```bash
conda run -n AISAR python -m experiments.phase_g_sar_jdsr_20261201.run_baselines --output /tmp/JDSR_phase_g_repro_baselines_20261201
conda run -n AISAR python -m experiments.phase_g_sar_jdsr_20261201.run_multiseed_replication --baseline-run experiments/phase_g_sar_jdsr_20261201/evidence/task_a_baselines --candidate-run experiments/phase_g_sar_jdsr_20261201/evidence/task_a_candidate_screen --protocol protocols/mmcanet_phase_g/task_a_multiseed_replication_v1.json --output /tmp/JDSR_phase_g_repro_multiseed_20261201
```

第一条命令重跑经典基线；第二条按冻结协议重训 EDSR/M2/M3 并评价合成新组。原始运行仍以各 evidence manifest、日志、CSV 和仓外完整 run 为历史证据；这两条命令不会重判原屏幕，也不会消除 seed `20261201` 被复用的历史事实。

## 交付文件

实现与短期运行位于 `experiments/phase_g_sar_jdsr_20261201/`；协议见 `protocols/mmcanet_phase_g/`。研究报告包括 Phase F 交叉核验、基线矩阵、级联比较、瓶颈诊断、候选方法、先进技术路线和最终 research decision review。`CURRENT_STATE.md` 是最终状态唯一入口。
