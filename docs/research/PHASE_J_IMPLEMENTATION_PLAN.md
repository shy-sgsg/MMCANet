# Phase J 第一轮实施计划

**目标：** 在不重判 Phase I6-R 的前提下，验证变化资格统计、获取新的公开 RTC 地理时序组、构建双独立低散斑参考，并在新评价组过门时完成 CPU pilot。

**架构：** 新建 Phase J 专用脚本、协议、冻结清单、模拟/真实数据报告及机器决策。先完成不依赖网络的统计模拟和获取器 mock 测试，再做 STAC 元数据筛选、角色冻结、受限窗口读取和数据分析；每个阶段都保留独立输入、环境、资源和哈希证据。

**技术栈：** 仓库已有 Python、NumPy、PyTorch、Rasterio/GDAL 与 Matplotlib（实施前核验实际可用项）；不新增依赖；不使用 GPU。

**设计依据：** [Phase J 设计](../superpowers/specs/2026-12-03-phase-j-design.md)；目标规范为本阶段冻结协议和本文件。

## 全局约束

- 保持研究总纲 v1.9、正式 A/B Final 未开启、Phase I6-R=`NOT_QUALIFIED_FOR_CPU_PILOT`。
- 禁止读取历史受保护载荷、已消费评价栅格或用旧结果调阈值；仅使用新 DE Africa `s1_rtc` 数据。
- I6-R 只读取已冻结序列 manifest 中的 12 个日期字段供模拟使用；不读取旧栅格、旧指标或用旧结果调阈值。
- 匿名请求只访问 DE Africa STAC 与公开 S3/HTTPS；不得调用账号认证、Earthdata 或 CDSE 路径。
- 资源预算：GPU 0h；CPU+网络≤5h；网络响应体≤3 GiB；新增持久化≤4 GiB；磁盘余量≥5 GiB。预算在首个数据请求前按实测重新冻结，且只能收紧。
- 目标 8 个新地理组（3 开发、5 独立评价）；每组 32 期优先、24 期最低；Q/A/B/I 角色互斥且评价组栅格读取前冻结。
- 新门槛按独立场景组评估；M0 及其 0.1 门槛仅作为历史对照。校准种子和留出种子分离；主要零/备择条件留出目标各 200 组，未达目标则明确标记统计不确定。
- 文档、日志和脚本摘要简体中文；代码/API 标识保留原文。

## 审查焦点

1. 响应体超长、错误 Range/206、无 ETag、短读、超时、任务 deadline、取消与预算耗尽均须失败关闭且保留记录（获取器测试）。
2. 中断 `.part`、完整但哈希不符、完整且对象名/ETag/长度/SHA-256 匹配的复用分别可识别；续传使用 `If-Match` 并精确核对 `Content-Range`（获取器测试）。
3. 相关 Gamma 生成后边际均值/方差、相关长度和日期相关均可检验；像素不作为独立推断单位（仿真测试）。
4. 多 ROI/尺度/候选断点的整体错误率在场景级校准；周期场景单列压力测试（统计测试）。
5. RTC 无效/阴影掩膜、异轨/时间序列错配、边缘插值与低覆盖 ROI 会导致拒绝或缩小评价域，不能静默修复（数据分析测试）。

## 分步交付

### 任务 1：冻结统计与资源协议

**文件：** 新建 `protocols/mmcanet_phase_j/` 下的 J0/J1/J2/J3/J4 版本化 JSON；新建 `experiments/phase_j_real_sar_reference_pilot_20261203/` 的空 run 骨架、环境与预算记录。

- [ ] 依据设计文件冻结 M0 精确复现式、M1 区域均值+Newey–West lag=2、M2 固定 Gamma 共同均值 vs 单断点均值（每侧≥3期、以 max-LR 场景仿真校准）、M3 2×2 单元中位序列+Theil–Sen+2×2 邻接单元空间/长度3时间残差 bootstrap；冻结主要检验族、200 场景留出设计、阈值规则及参考资格门。
- [ ] 在任何独立评价像素读取或下载前计算协议 SHA-256，并把开发/评价角色规则列入 manifest。
- [ ] 实测磁盘和匿名 API 连接耗时，写入预算；剩余时间/字节只缩不扩。

### 任务 2：J0 合成统计实现（TDD）

**文件：** 新建 `scripts/phase_j_statistics.py`、`tests/test_phase_j_statistics.py`、模拟协议与结果。

- [ ] 先写已知答案测试：shape=rate=L 的均值/方差、12 期日期绑定、恒定序列趋势为零、受控线性/阶跃变化方向正确、交叉参考误差已知真值偏差、场景聚类重采样单位。
- [ ] 运行测试确认按预期失败；再实现生成器、M0–M3、Gamma 场景级 bootstrap、ROI 统计、误拒绝/检测/误接受率和置信区间。
- [ ] 冻结校准/留出种子后运行 256×256 场景；分层覆盖七档 L、独立/空间/时间相关、异质/低强度、周期、趋势/阶跃、0/10/20/50% 变化及 0.25/0.5/1 像元偏移。
- [ ] 输出每条件 N、M0 趋势量中位数/P95/最大值/旧 0.1 门槛通过率、M1–M3 场景级误拒绝率/检出率/误接受率、区间、稳定覆盖率、噪声与配准敏感度曲线；不足 200 留出场景或未达目标时标 `UNCERTAIN`。

### 任务 3：J1.1 受限公开 COG 获取器（TDD）

**文件：** 新建 `scripts/phase_j_public_data.py`、`tests/test_phase_j_public_data.py`。

- [ ] 先写本地 HTTP mock 测试，覆盖请求/累计字节上限、Range、connect/read timeout、deadline/cancel、ETag/对象名/长度/SHA、原子落盘、`.part` 检查、可验证复用和失败断点记录。
- [ ] 运行测试观察正确失败后，实现仅允许 STAC host 与 DE Africa S3/HTTPS allowlist 的获取器；响应流每块计数，超过冻结上限即停止。
- [ ] 验证所有文件范围可由 `python -m py_compile` 和定向 pytest 复现；测试不访问网络。

### 任务 4：J1 新组发现、冻结与读取

**文件：** 新建 STAC 查询工具、`source_manifest.json`、`candidate_manifest.csv`、`sequence_manifest.json`、ROI 清单及原始访问日志。

- [ ] 仅检索 STAC 元数据，按新地理位置、同平台/相对轨道/方向/IW、日期跨度和场景类别选择候选；核验 8 个来源组彼此空间独立。
- [ ] 先冻结 3/5 组角色，再为每组选择 32 期（至少 24 期）的 Q/A/B/I 不重叠日期；写协议/序列/候选 SHA 和可信来源链接。RTC mask 仅 `mask==1` 纳入 valid，shadow/near-shadow `mask==2` 不进有效 ROI。
- [ ] 评价组的任何栅格窗口下载前，冻结评价组成员、valid mask、注册方法、ROI 初选依据与资格阈值。
- [ ] 只下载所需 VV/MASK 及必要的元数据窗口，先从开发组和单个独立评价组小窗口预估字节/时间，再按预算扩展；任何失败留 `.part`/日志并停止超限请求。

### 任务 5：J2 真实 RTC 统计与退化比较

**文件：** 新建分析脚本、逐 ROI/逐日期 CSV、比较表和图。

- [ ] 仅在 Q 成员和预先独立建立的同质 ROI 上计算 ENL、空间 lag、时间残差相关、Gamma 拟合、强度条件方差和 log 域分布。
- [ ] 对照 Phase I Gamma（作为已冻结的模拟参数，不访问其历史载荷）、空间相关 Gamma、新 RTC 与其固定面积平均下采样结果。
- [ ] 将混合地物全窗 ENL 与独立同质 ROI ENL 分开，不称 RTC 为原始单视 speckle；记录产品数据域与有效 mask 语义。

### 任务 6：J3 参考方法、成员数与资格

**文件：** R0/R1/R2 参考图、A/B 差异与不确定性图、逐组资格 JSON、机器决策。

- [ ] 在开发组上比较 R0 算术平均、R1 基于 Q 的稳定区域平均、R2 Q 决定的变化权重；权重不得查看 A/B 残差或恢复输出。
- [ ] 按组比较 4/8/11 期和可用扩展期数，报告 ENL 比值与区间、辐射偏差、边缘、亮结构峰值/积分、残差相关及成员收益曲线。
- [ ] 在独立同质 ROI 上按组级聚类区间计算参考一致性、结构、覆盖、配准和 ENL≥1.5 门；一套冻结门槛用于所有 5 个评价组。
- [ ] 用已知真值模拟校验 cross-reference error 的条件偏差与方差；真实应用只作探索性估计且保留负值。

### 任务 7：J4 条件式 CPU pilot

**文件：** 每个合格组的固定输入、预测、逐图结果、CPU/RSS 记录及统一视觉对比。

- [ ] 只有 ≥1 个独立评价组通过完整资格门才执行。固定 HR 256×256、面积平均 LR 128×128、原产品采样网格 ×2；不叠加人造 Gamma。
- [ ] 运行 B0 bicubic 与 B1 Lee+bicubic；B2 refined Lee、B3 SAR2SAR、B4 冻结 EDSR 仅在实现/权重/表示契约可核验兼容时运行，否则记录明确排除证据。
- [ ] 用 A、B 分别和合并参考报告全套图像/结构/辐射/亮结构/误差/时间/RSS 指标；统一显示范围由固定输入/参考确定。
- [ ] 每组合格组导出 11 项目标图：原始 SAR、LR 输入、参考 A、参考 B、A/B 双参考差异、稳定区域 mask、各恢复输出、误差图、典型结构局部放大、边缘切片、亮结构局部强度分布。

### 任务 8：J5、报告、状态与独立审查

**文件：** `docs/research/PHASE_J_REFERENCE_METRIC_VALIDATION.md`、`PHASE_J_REAL_SAR_DATASET_REPORT.md`、`PHASE_J_SPECKLE_STATISTICS_REPORT.md`、`PHASE_J_REFERENCE_CONSTRUCTION_REPORT.md`、`PHASE_J_RESTORATION_PILOT_REPORT.md`、`PHASE_J_NEXT_MODEL_DESIGN.md`、`PHASE_J_FINAL_REPORT.md`、`CHATGPT_REVIEW_REQUEST_PHASE_J.md`、当前状态、决策、实验登记、风险、图表和 `phase_j_decision.json`。

- [ ] 提出 uncertainty-aware JDSR 的结构、loss、训练数据/独立参考构造和消融；不启动 GPU 训练、不预称贡献。
- [ ] 逐一回答目标十二个问题；说明未完成项、资源使用、官方数据来源、所有 gate 的输入证据与解释边界。
- [ ] 运行 py_compile、定向及必要全套测试、协议/输入 SHA、manifest/JSON、Markdown 链接、`git diff --check`；记录未运行的适用项与原因。
- [ ] 邀请独立代码审查，修复审查发现；只 stage 本分支授权新增/修改文件，排除主/历史 worktree 的用户文件。
- [ ] 目标分支远端核验后 commit 并 push，检查远端 SHA 与本地 HEAD 一致。
