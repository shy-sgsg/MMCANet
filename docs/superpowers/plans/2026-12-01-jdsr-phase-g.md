# Phase G 研究重构与有界实施计划

## 目标

将 JDSR 正式研究总纲调整到 v1.9，并在现有证据和可用资源范围内完成 Phase G 第一轮任务 A 基线、瓶颈分析及确定性候选实验。保留 C1–C6 和所有历史 gate；不访问受保护载荷，不将 Phase D noisy pseudo-target 或受控合成结果表述为真实 clean-reference / 物理恢复结论。完成交付物、适用验证和独立审阅后，按授权提交并推送隔离研究分支。

## 研究架构

- 研究状态与路线由 `docs/research/RESEARCH_CHARTER.md`、`CURRENT_STATE.md` 和机器可读 Phase G 决策共同表达。v1.8 原文另存完整档案；Phase F 本地缺失的事实只以目标文件提供的摘要登记，不能写成独立核验。
- Task A 在 `experiments/phase_g_sar_jdsr_20261201/` 使用确定性合成生成器、统一观测 manifest 和隔离的场景组划分；统一评价代码服务经典基线与候选模型。
- 先跑传统与学习基线并做分区误差，再冻结一个 M3 候选。64 组诊断集只支持候选设计；候选晋级只使用未参与结构选择的 128 组筛选集。M2 是容量匹配控制。L=4 为主条件，L=1 为压力条件。
- Task B 只引用已核验 Phase D pilot；Task C 做参考资格与数据路径审计，不为填表下载或读取无资格数据。
- CUDA 目前不可用。先在 train/selection 数据上做 CPU 计时预检；全体学习型方法共享冻结预算，最多 4 小时 CPU 墙钟。不得以 CPU smoke 冒充 CUDA，也不得以链路 smoke 冒充方法比较。

## 技术栈

Python、PyTorch（AISAR CPU）、NumPy、SciPy、pytest；仓库已有 BasicSR EDSR/SwinIR 源码优先复用。报告、配置、协议和终端摘要使用简体中文；不得新增依赖，除非现有环境不足且任务核心无法实现，并需同时记录环境原因。

## 设计规格

`docs/superpowers/specs/2026-12-01-jdsr-v19-phase-g-design.md`

## 全局约束

- 工作目录 `/tmp/JDSR-phase-g-20261201-phasef`，分支 `codex/phase-g-reconstruction-20261201`，基线 `d1b3033e58a225515536a1cdcc82ba2d80929787`。原 `main` 与 `/tmp/JDSR_phaseE_20261128` 中的用户改动/Phase E 未提交材料均保持不动。Phase F 文件通过该只读 source checkout 核验。
- 当前主克隆虽不含 Phase F refs，但 `/tmp/JDSR_phaseE_20261128` 的 HEAD 为 `d1b3033`，包含目标列出的 F1–F7 和最终审查文档，且 Git 对象 `013b9b6`、`d1b3033` 可验证。外置卷含 F3–F6 轻量运行记录。只从这些来源读取文档、代码、manifest 和已授权 development 统计；不修改 source checkout，不打开图像、权重或 protected test payload。
- 禁止访问 C1 v2 confirmation、AllClear test、任何 protected test 的图像或测量结果。所有新 run 写明 `test_set_accessed=false` 与 `test_set_used=false`。只可做 split-membership 元数据审计。
- Task A 结果限定于已声明的合成 Gamma 强度模型；Task B noisy pseudo-target 仅支持 target consistency；没有合格可信参考时 Task C 不解锁。
- 不继续历史 Optical Flow、像素 Flow/DDIM、残差 Diffusion；C2 v2 仍 `UNJUDGED`、C3-B 仍关闭。
- 不把数据、权重、checkpoint、预测阵列或用户既有未提交产物纳入 Git。保留小型协议、代码、CSV/JSON/Markdown 和运行日志。失败结果与旧实验均保留。
- Python 代码修改执行定向 pytest 与 `python -m py_compile`；改动相关后执行完整 `python -m pytest -q tests`。TDD 每项先写失败测试并看到失败，再实现。
- Phase D 祖先的基线为 `conda run -n AISAR python -m pytest -q tests` → 210 passed, 1 existing torch.meshgrid warning；Phase G 完成后在当前分支重跑同一全套命令，结果为 338 passed、1 条 `torch.meshgrid` 弃用提示。

## 审查重点

- 任务、目标、噪声和评价域是否一致；固定噪声和场景组能否复现；Lee 是否只用于定义适用的强度域。
- EDSR/SwinIR 是否准确标为任务适配，不冒称原文复现；两种学习级联是否真实包含先去斑/先超分两阶段且总训练/推理成本完整报告。
- 是否将筛选集泄漏到候选设计；M2 与 M3 是否容量匹配；+0.05 dB、配对区间、护栏和成本门槛是否在揭盲前冻结。
- 训练是否超预算、无效或仅 smoke；CPU/GPU 差异、失败和缺失比较是否明说。
- 报告是否区分用户提供 Phase F 汇总、仓库已核验证据、实验观察、假设、未知和无支持主张。

## 工作任务

### 任务 1：总纲 v1.9、版本留档与 Phase G 治理接口

**Files**：`docs/research/RESEARCH_CHARTER.md`、新 v1.8 原文归档、`RESEARCH_CHARTER_CHANGELOG.md`、`AGENTS.md`、`README.md`、`MASTER_RESEARCH_PLAN.md`、`protocols/mmcanet_phase_g/phase_route.json`、`experiments/phase_g_sar_jdsr_20261201/governance.py`、`tests/test_phase_g_governance.py`。

1. RED：先写治理接口行为测试：合法 Phase G 路线可被加载；若 route 打开 C3-B 或把 C2 v2 从 `UNJUDGED` 改判，必须 fail closed。运行定向 pytest，确认因接口缺失而失败。文档正文不做文本 grep 测试。
2. GREEN：完整归档当前 v1.8 文本；起草 v1.9 的背景、目标、五类研究内容、证据等级、新研究路线、历史阶段与保护边界；只改 AGENTS/README 的过期总纲和入口指向；写路线 JSON 和 changelog。
3. 验证：定向 pytest；检查归档与原始 `git show af85229:docs/research/RESEARCH_CHARTER.md` 字节一致；人工逐节检查新旧研究路线；确认用户原树不变。
4. 更新本计划引用的正式 `docs/research/PHASE_G_IMPLEMENTATION_PLAN.md`，记录预登记屏幕、CPU 预算、停止规则与输出物。

### 任务 2：Phase F 证据收尾、文献复核与创新边界

**Files**：`docs/research/PHASE_F_EVIDENCE_CROSSWALK_20261201.md`、`docs/research/JDSR_V19_LITERATURE_AND_RESEARCH_GAPS.md`、`related_work_matrix.csv`、需要的少数 literature/research-gap 记录。

1. 逐项登记目标文件提供的 Phase F 汇总值及 7.2 所列更正；每项标来源、可核验性、缺失证据和下一步。只有当前确实可读的轻量文件才抽取摘要，不访问 protected payload。
2. 复核 checkout 中的 Phase F1–F7 与最终审查材料，结合外置卷 F3–F6 run manifest/逐组 CSV 逐项审计数据表示、任务措辞、offset、饱和定义、SHA 和门槛复算；将能复核的小型 manifest 摘要与 source-group 配对 CSV 收入证据包。
3. 用出版方/作者一手来源复核 DSRKD、ISSMSAR、HSFMamba、2026 IW/SM、RSDM/LSIR、SAR2SAR、MERLIN、Speckle2Void、EDSR、SwinIR、DiffIR、CDFormer、MambaIRv2、OGSFlow/OGSRL 与 Sim2Real。文献矩阵先查重再增补，并将方法、数据/参考、退化、对照、局限、代码状态逐项限定。
4. RED/GREEN：先写一个轻量验证脚本/测试，检查必需先例有直接来源、Phase F summary 对应来源清单、不能出现“首次联合去斑与 SR”无边界 claim；看到缺项失败后补齐报告与矩阵。
5. 验证 Markdown 本地链接、CSV 列数/编码、全部新引用直接指向正式来源；不把摘要级信息写成全文核验事实。

### 任务 3：A/B/C 任务、参考资格和冻结实验协议

**Files**：`PHASE_G_TASK_AND_REFERENCE_DEFINITION.md`、`PHASE_G_BASELINE_PROTOCOL.md`、`protocols/mmcanet_phase_g/task_a_v1.json`、输入/分组 manifest schema、`PHASE_G_IMPLEMENTATION_PLAN.md`。

1. 定义 Task A 简化合成强度任务：×2，固定归一化 `H`、边界、面积下采样、`y=D(H(x))*n`，`n~Gamma(L,rate=L)`，L=4/1；记录范围与噪声作用于强度的限定。固定四个不相交场景组：train 512、selection 64、diagnostic 64、screen 128；manifest 先生成。
2. 对 AllClear F3 的 250 train/40 checkpoint-selection/160 F5 screen 组及项目已有 SARptical 组做 split/role 元数据资格审计；F5 160 不重新作为选模集。只有找到可核验且从未用于选择的独立 development 组时才开新 Task B，否则用 Phase D/Phase F 的已报告结果作限定证据。定义 Task C 参考审查清单，不访问 confirmation/test，不为找数据而扩大任务。
3. 冻结主/辅指标、ROI 由 reference 生成的规则、固定边界裁切、训练更新预算、种子、L=1 护栏、场景组 bootstrap 和屏幕成功/停止标准；公开屏幕在查看任何 screen 结果之前完成。
4. 记录候选比较含 Lee+bicubic、EDSR、SwinIR、DN→SR、SR→DN；M3 相对最佳公开基线 +0.05 dB、组配对 95% CI 下界 >0、护栏通过，并需相对 M2 显示增益，否则只考虑更简单 M2。所有无法在本轮精确执行的标准在揭盲前保守收紧/注明，不可事后调整。

### 任务 4：合成数据、退化与指标实现（TDD）

**Files**：`experiments/phase_g_sar_jdsr_20261201/` 下的数据生成、退化、指标、manifest 与命令行；`tests/test_phase_g_task_a_data.py`、`tests/test_phase_g_task_a_metrics.py`。

1. RED：测试固定种子相同输出、场景组互斥、噪声均值/方差接近声明值、H/D 尺寸/边界、ROI 不泄漏给推理、known-case 指标、非有限值失败和 manifest 复现；先运行并观察失败。
2. GREEN：实现均匀、台阶、连续几何、尺度纹理、稀疏强点、复杂背景场景；固定 Gamma 强度扰动、统一退化和基于参考的均匀/边缘/纹理/亮点/背景 mask；逐图/逐组指标与场景组配对 bootstrap。
3. 验证：定向 pytest、`py_compile`、确定性重复生成；对已知输入检查 PSNR/SSIM/RMSE/MAE 与噪声统计。新输出写唯一 run 目录，manifest 含 test flags false、代码/协议版本、组 seed、输入哈希。

### 任务 5：经典基线、学习级联和统一运行器（TDD）

**Files**：Task A experiment package 中模型/训练/推理/评价入口；新增 `tests/test_phase_g_models.py`、`tests/test_phase_g_runner.py`。

1. RED：先测试张量域/尺寸、EDSR/SwinIR ×2、单通道输入输出、Denoiser 两阶段契约、Lee 参数资格、无效配置 fail-closed、训练恢复和模型参数/耗时记录；看见缺实现失败。
2. GREEN：复用仓库 EDSR/SwinIR 代码并明确 SAR 任务适配；实现 Lee（只对强度合成域且已知 L），DN→SR 与 SR→DN 两种显式训练/推理流水线；确保同一 y/x、样本顺序和评价器。
3. 在 train/selection 上做 CPU 计时预检后冻结统一更新数/patch/batch/学习率，使学习基线、级联、M2/M3 预留任务不超过 4 小时；不得读取 diagnostic/screen 标签或分数以挑预算。
4. 验证：定向 pytest、`py_compile`、CPU forward/backward/save-resume smoke；真实 CUDA smoke 明确记为不可运行，不得用 CPU 结果替代。

### 任务 6：运行基线并完成 G4 瓶颈分析

**Files**：唯一 `experiments/phase_g_sar_jdsr_20261201/run_<id>/` 下 config/command/environment/git/manifest/weights 小型 checkpoint/逐组 CSV/summary；`PHASE_G_BASELINE_BENCHMARK.md`、`PHASE_G_CASCADE_COMPARISON.md`、`PHASE_G_JOINT_RESTORATION_BOTTLENECKS.md`。

1. 固定训练协议，运行 Task A 的 bicubic、Lee+bicubic、EDSR、SwinIR、DN→SR、SR→DN；若 Task B 有独立合格 development，则在 Task B 上运行其可解释的任务匹配基线，否则将新增 Task B 正式筛选记为未解锁；同步记录运行失败，禁止用未训练模型填表。
2. 以相同固定输入评估公开基线在 diagnostic 64 组及 L=4/1；生成全局、分区、空间尺度误差、亮点/背景偏差、参数/训练/推理成本。诊断数据不得用于 M3 的晋级区间。
3. 根据诊断结果书面提出/否定多尺度结构—细节瓶颈解释，并冻结一个 M3 及结构、容量、预算对齐的 M2；不得先看 screen 成绩。
4. 报告每种方法的确切任务、训练配方、更新次数和限制；指标文件/相同 N、同序检查通过后才能写结果。

### 任务 7：M2/M3/M4 确定性候选实现与一次屏幕

**Files**：候选模型/损失、相应测试、`PHASE_G_CANDIDATE_METHOD_DESIGN.md`、`PHASE_G_CANDIDATE_METHOD_RESULTS.md`。

1. RED：为 M2/M3 参数量匹配、输入输出尺寸、跨尺度交互、损失有限性、梯度非零、观测算子统计似然仅在符合资格的 Task A 生效等写测试，运行见失败。
2. GREEN：实现小型共享编码器 + 低/细尺度特征交互候选；M2 单路径容量匹配；基础损失只用冻结的一种 L1/Charbonnier。M4 仅当独立测试表明 gamma/算子/数值域正确时作为单一追加项；否则 `NOT_APPLICABLE`。
3. 先运行 CPU smoke 和必要 CUDA 预检（不可用则记录具体证据），按 Task 5 冻结预算在 train/selection 训练一次；冻结权重、配置和候选后一次性打开 128 组 screen。
4. 按预登记规则报告 L=4/1 组配对差、bootstrap CI、SSIM/结构/区域护栏、M3–M2 归因、计算成本。失败时停止该候选，不追加有利 seed、不改阈值；正向 screen 只能触发后续多 seed/新来源复核提案，不能写正式泛化结论。

### 任务 8：先进技术决策、全研究报告、状态同步及独立审查包

**Files**：`PHASE_G_ADVANCED_METHOD_SELECTION.md`、`PHASE_G_FINAL_RESEARCH_REPORT.md`、`CHATGPT_REVIEW_REQUEST_PHASE_G.md`、`phase_route.json`、`CURRENT_STATE.md`、`MASTER_RESEARCH_PLAN.md`、`EXPERIMENT_REGISTRY.md`、`DECISION_LOG.md`、`NEXT_ACTIONS.md`、`RESEARCH_RISKS.md`、相关文献/假设文件。

1. 明确 Optical、Flow/Diffusion、蒸馏、Mamba/Transformer 各自 `CONTINUE/PIVOT/DEFER/STOP`，依据当前直接证据给出最多两个优先方向。保持历史 C2/C3/F 门槛与用户提供 Phase F 值边界。
2. 综合回答 GQ1–GQ8：任务资格、最佳经典基线、联合/级联比较、瓶颈、候选、创新支持/假设、未完成项与下一步。
3. 编制独立审查提示，逐项覆盖任务/参考、数据保护、基线公平、级联成本、候选归因、领先路线、创新边界及精确 commit。
4. 对所有 Python 修改 `py_compile`；运行所有定向测试和完整 `conda run -n AISAR python -m pytest -q tests`；检查唯一输出目录、统计、diff、staged files，确认用户原树无变化。

### 任务 9：最终审核、提交与推送

1. 生成 review package 并由一个新审阅上下文检查全分支；只修复重要/严重项且每项 TDD。次要项记录并向用户披露。
2. 最终差异仅含本目标产生的文档、代码、测试、小型结果；排除权重/大数组/数据/秘密。创建一个正式 commit。
3. 检查远端与目标分支，使用隔离分支推送并验证远端 SHA 与本地 SHA 一致。网络若阻断，保存具体错误，不能伪称已推送；继续其他可执行任务并报告阻塞。
4. 交付提交、分支、远端、固定链接、实际实验与限制。只有所有可执行目标真实完成时才标记 goal complete。

## 接口

- Task 1 的 Phase G route、历史保护约束 → Task 3/8 的机器可读决策和阶段状态。
- Task 2 的文献矩阵与 Phase F crosswalk → 总纲主张边界、Task 3 C 类资格和 Task 8 路线决策。
- Task 3 的协议 JSON/场景组 manifest schema → Task 4 数据与 Task 5–7 同一输入/评价。
- Task 4 的 `y/x/masks/manifest` 接口 → Task 5 基线和 Task 7 候选。
- Task 5 的训练/检查点/指标接口 → Task 6 的基线报告和 Task 7 的候选预算。
- Task 6 diagnostic 的失效分类 → Task 7 候选结构；Task 6 不可消费 Task 7 screen 结果。
- Task 6/7 的结果和已标注来源 → Task 8 综合决策。

## 执行方式

按用户目标文件明确要求自主连续执行，采用 Native / inline `superpowers:executing-plans`，不在任务之间要求额外审批。最终推送已由用户和仓库规范明确授权。
