# Phase K 实施计划

日期：2026-12-11
目标父提交：`d9b62e32679b795f10e2e0cbbd816c569abd9429`
工作分支：`codex/phase-k-decomposed-joint-restoration`
隔离工作区：`/home/shy/.codex/worktrees/9664/JDSR`
状态：实现、CUDA 预检、v5 冻结和52项定向测试已完成。v4 K-A0 在4081步因 FP16 动态缩放梯度溢出失败并保留；v5 固定 scale4096 后七候选 CUDA 梯度预检全通过。v5 新目录 A0 初筛已启动；正式多 seed 比较、B路线训练、Screen 与阶段结论仍待完成。

## 目标与不变量

实现并独立检验 CSD-JDSR 粗强度/子像元结构解耦（路线 A）与独立含噪目标监督（路线 B）。研究只从可控合成真值建立算法证据；不把结果外推为真实 SAR 物理恢复。维持总纲 v1.9、C2/C3-B、Phase I/J/J-R 以及 JR6 TE1 的既有状态，不读取历史 test、confirmation、Screen payload，不续训 Flow/DDIM/TE1。主工作区有用户未提交改动，禁止复制、覆盖或清理。

## K0 已完成检查

- 新建隔离 worktree 与分支，固定父 SHA `d9b62e32679b795f10e2e0cbbd816c569abd9429`；当前分支没有 Phase K 产物。
- 主工作区保持原状；JDSR 根目录已有 `phase_k` 入口指向该 worktree，并在本地 exclude 忽略该入口。
- 查明普通 EDSR 是 `experiments/phase_g_sar_jdsr_20261201/task_a_models_baseline.py` 中 vendored BasicSR 构造；Phase I `SSDCNet` 是内部多尺度/双分支网络，不能误称标准 EDSR。
- CUDA 环境核验为 RTX 3050 Laptop 4 GiB、CUDA 12.8、PyTorch 2.8.0+cu128；训练前再次确认 GPU 可见，根盘余量约 59 GiB。
- 相关旧有回归基线：49 项通过（数据指标、I4 模型/损失/训练、I 评价、JR6 Screen/恢复等）；这是父提交基线，不是 Phase K 代码验证。

## K1 设计与协议

1. 写入 `PHASE_K_MODEL_DESIGN.md` 与本计划；经 builder-check 审查后修订冻结。
2. 将方法矩阵、数据角色、场景生成、输入退化、训练/选择规则、Screen 单次访问、指标、统计与失败策略写为机器可读 JSON protocol；v1–v4 均作为不可变版本保留。当前 v5 冻结于 `phase_k_protocol_v5.json`，SHA256 `453ed78dbadc7a28c97006115e1deccf9911c04defd4ee68fcf48d2af5886da4`，记录 GradScaler 固定 scale=4096、growth interval=1,000,000 和独立新输出根目录。正式 seed、完整 checkpoint 覆盖、Screen 配对及 A/B 的13项 Bonferroni 护栏与 v4 相同。
3. 扩展计划、CURRENT_STATE、NEXT_ACTIONS、EXPERIMENT_REGISTRY 的 Phase K 前瞻状态，明确旧 gate 未变。

## K2 可复用的独立实现与测试

Phase K 运行器、模型、数据、损失、评价、统计、训练恢复和鲁棒性模块已实现；当前 Phase K 定向测试 52 项通过，`run_phase_k` CLI 可由模块方式启动。

保持实现位于 `scripts/phase_k_*.py`；不改 Phase I/J/JR 脚本。

1. `phase_k_data.py`：新 ID/seed 命名空间、八类平衡场景、标准/压力退化、确定性队列与角色隔离 manifest；按需生成，不复制大数组。
2. `phase_k_theory.py`：C/P 分解、有效块掩膜、Monte Carlo 监督机制和相关噪声/场景变化统计模拟。
3. `phase_k_models.py`：经源码确认的 EDSR 适配器、参数量匹配直接输出模型、CSD 分支模型、同协议的 SAR-only baseline；张量/域/尺寸合同 fail-closed。
4. `phase_k_losses.py`：L1/MSE/Gamma NLL、C/P 辅助监督，逐项记录损失和梯度贡献，FP32 安全处理 Gamma 对数与除法。
5. `phase_k_metrics.py`：结构、平坦噪声、亮点、强度、C/P 分解指标，固定 ROI/阈值与 known-answer 行为。
6. `phase_k_training.py`：确定性数据取样、AMP preflight、训练循环、完整状态续训、唯一 run 目录和 manifest。
7. `run_phase_k.py`：只暴露 protocol 指定的 train/selection/screen/report 角色；Screen 在 checkpoint freeze 后 fail-closed。
8. `tests/test_phase_k_*.py`：先写边界与 known-answer 测试，观察失败后实现；包括分解/PixelShuffle 顺序/零块/大动态范围/AMP、数据隔离/确定性、损失偏差、模型形状/参数、指标、训练恢复等。

## K3 机制和资源预检

- CPU 完成面积平均分解、独立/相关噪声统计、损失最优目标、参考平均降方差及小模型轨迹恢复测试。
- v4 的动态 GradScaler 在 A0 第4081步失败；同一恢复状态在固定 scale4096的 A0 replay 梯度有限。v5 按正式学习率 `3e-4`、batch64、FP16 固定缩放对七个候选进行新 CUDA 预检，前向/反向与梯度有限性全部通过；SwinIR峰值分配约1.57 GiB。SwinIR batch128 旧预检 OOM，因此仍采用全方法共同 batch64；在线 cohort 以紧凑 manifest 保存，不写重复像素数组。
- 训练时间按实测吞吐估计约 54–62 GPU 小时，另有验证/写盘开销；这是耗时估计，不设 GPU 小时硬上限。磁盘需在每个正式长训前复核，并保留至少 5 GiB。

## K4 Route A 筛选和 Screen

- 初筛 A0/A1/A2/A3-C1/C2/A4/A5，单 seed 各 10k updates，每 1k Selection；仅当预登记收敛条件满足时，全部七个候选统一延长到 20k。
- Selection 选择 A3 C1/C2 权重及最多一个主要 CSD 方案。冻结协议、模型、checkpoint、输入清单和统计代码后，才一次性打开 Screen-A/B/C。
- 正式训练 A0、A1、Selection-best CSD、A4、A5，三个配对 seed `2026121101–2026121103`、每个20k updates；它们与初筛 seed `2026121001` 完全分离，不得因候选的 Screen 结果改变训练或 gate。

## K5 Route B 含噪监督

- 先完成机制 Monte Carlo 和固定模型推理压力矩阵。
- 使用共同 SAR-only 网络比较 B0–B5。B0 可仅在完整训练合同一致时复用容量匹配 direct-HR 的 K-A1；B1/B3 使用与 Route A 正式比较相同的三个新 seed，B2/B4/B5 与鲁棒性条件按 v5 协议初筛，Selection 规则明确 clean oracle 与 noisy-validation deployment 结果的差别。
- 对有限预登记的输入/参考相关、辐射偏差、局部场景变化、错配与空间相关设置开展训练鲁棒性子集；与只推理压力实验分别报告。
- 在同一 Screen 评价所有完成方法；clean/noisy 对照使用一致的 seed、输入和更新数。

## K6 真实数据路线、研究记录和图表

- 用官方数据/代码来源核实 SAR2SAR、MERLIN、Speckle2Void、SDS-SAR 与近期相关工作的数据角色、许可和可访问性；不重复大规模 DE Africa ENL 搜索，不访问旧 test/confirmation/Screen。
- 生成文档要求的训练曲线、分场景/噪声结果、成本权衡、局部成功/失败、剖面与消融图；若某实验未运行，图表明确标 `NOT_RUN`，绝不补造分数。
- 更新 `MASTER_RESEARCH_PLAN.md`、`CURRENT_STATE.md`、`NEXT_ACTIONS.md`、`EXPERIMENT_REGISTRY.md`、`DECISION_LOG.md`、`RESEARCH_RISKS.md`。报告中每项实验标 COMPLETE/FAIL/PARTIAL/NOT_RUN/BLOCKED。

## K7 最终审查与交付

- 运行 Phase K 相关 tests、`py_compile`、小型 smoke/resume、配置/数据/协议哈希及 checkpoint 严格加载核验；GPU 正式训练和 Screen 证据单列。
- 由独立 reviewer 审查方法实现、分组隔离、统计和结果追溯；修复有证据的缺陷。
- 形成 11 项中文报告：实施计划、理论、模型设计、数据协议、训练报告、分解分析、含噪监督、鲁棒性、真实数据路线、最终报告、ChatGPT review request。
- Git 只纳入当前 Phase K 授权产生且轻量可审查的代码、协议、报告和紧凑结果；不纳入原始/派生数据、缓存、checkpoint、大型逐像素数组或密钥。检查 staged diff 和历史之后创建 commit，推送到 `origin/codex/phase-k-decomposed-joint-restoration`，读取远端 ref 验证 SHA；不合并主分支。

## 当前风险与未完成项

核心代码与52项定向测试已经完成；Phase K v5 规定训练矩阵、固定 AMP scaler、完整 freeze 和护栏，v5训练、Screen、结果图和最终研究裁决尚未产生。v4失败 run 与数值诊断保留。真实 SAR 身份、许可和独立含噪日期可用性未确认，不阻塞合成工作。详细方案和预设 gate 见[模型设计](PHASE_K_MODEL_DESIGN.md)。

理论模拟的推导与数值边界见[恢复理论](PHASE_K_RESTORATION_THEORY.md)，固定角色/生成器/退化见[数据协议](PHASE_K_DATASET_PROTOCOL.md)，真实数据候选与访问缺口见[真实数据路线](PHASE_K_REAL_DATA_ROUTE.md)。

## 设计审查裁决补记

独立 builder-check 提出的六项关键歧义均已在模型设计第 9 节冻结：`L_R=4` 的独立 Gamma noisy target 和相关噪声构造、A/B 两套场景绘制方式、`tau_P=1e-4` 与 `L_C/L_P` 归一化、主结构指标及分层 paired bootstrap/Holm 规则、路线 B 三个配对 seed，以及 CSD 一次 coarse-to-structure 特征交互。后续协议和实现必须与这些定义一致，若发现计算错误先停止 Screen 并修正冻结前协议，不可看 Screen 后调门槛。


## 2026-12-15 执行后状态

v5 训练、26项 checkpoint freeze、一次 Screen、无损行恢复、路线分析、15张图和最终报告已完成。Route A 主要指标未评分，CSD 不晋级；Route B noisy-MSE 的 A/B 非劣及护栏通过，Screen-C 未达非劣界但通过冻结点差底线，裁决 CONTINUE_NOISY_SUPERVISION。原官方 analyzer 的 edge 缺失失败记录保留。最终验证与外部审查边界见[最终报告](PHASE_K_FINAL_RESEARCH_REPORT.md)及[审查请求](CHATGPT_REVIEW_REQUEST_PHASE_K.md)。
