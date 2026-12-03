# Phase I6-R 实施计划

**目标：** 通过免凭证公开渠道实际获取 Sentinel-1 RTC 时序栅格，资格审查独立多时相低散斑参考，并仅在两道资格门均通过时运行 CPU 恢复 pilot。

**架构：** 先以 Digital Earth Africa STAC 与匿名 S3 定位 `s1_rtc`；先解码一个小型 COG 窗口，再按冻结的产品、网格、质量与资源门扩展到 12 次观测。复用 `phase_i_real_sar.py` 的通用栅格检查能力，新增最小公开数据读取/参考计算代码及离线单元测试。原始 raster 留在唯一数据目录，不进入 Git。

**技术栈：** Python、现有 `requests`、`rasterio`/GDAL、NumPy、pytest；STAC REST API 与匿名 HTTPS Range 请求；GPU 使用量为 0。

**规格：** `/home/shy/.codex/attachments/2aa68cdf-ec87-4be8-8fad-cd1e72d90db2/goal-objective.md`；研究边界以项目当前生效的 `docs/research/RESEARCH_CHARTER.md` 与本分支 `CURRENT_STATE.md` 为准。

## 全局约束

- 本轮新数据获取网络传输 ≤1 GiB；新增持久化数据与产物 ≤2 GiB；任何写入前保留 ≥5 GiB 可用磁盘。
- 首轮 CPU 与网络操作从协议冻结时起 ≤90 分钟；GPU 预算为 0。
- 不检查或请求 Earthdata/CDSE 凭证，不绕过认证或限流。
- 禁止访问历史 confirmation/test 图像、测量结果和已消费评价组载荷；不得改变研究总纲、历史 gate 或 Phase I GPU 超预算事实。
- 真实栅格与可重建大文件不纳入提交；新路径唯一，禁止覆盖现有产物。
- 产品元数据只能确定候选，不能代替解码栅格、产品单位、实际有效覆盖、像元配准、参考质量或 pilot 资格。

## 审查重点

1. STAC 分页、字段缺失或不同版本属性名不能静默拼出跨平台/跨轨道时序；由筛选单测固定拒绝行为。
2. COG Range 响应、空对象、HTML 错误页或部分文件不能被记录成 raster；由本地 GeoTIFF 读取与完整性测试覆盖。
3. 不同日期的 CRS/仿射网格不一致时不得隐式 resize/warp；由配准与共同网格测试覆盖。
4. DE Africa `MASK` 的 0/1/2 含义必须来自官方规范；未知编码和无效值须保持未解释并触发资格失败。
5. 输入日期与参考 A/B 成员必须完全不重叠；由固定分组测试检查每日期唯一且恰为 2/5/5。

### 任务 0：状态核对与预算冻结

**文件：** 本计划、`protocols/mmcanet_phase_i6r/deafrica_reference_v1_20261203.json`、`experiments/phase_i6r_deafrica_20261203/resource_ledger.json`。

**验收：** 记录工作区、提交、磁盘/内存/CPU、UTC 起止时刻和预算；在读取任何选定 pilot raster 像元前冻结日期分配、ROI、排除规则、参考与 pilot 数值门槛。

### 任务 1：官方来源审查与候选发现

**文件：** `docs/research/PHASE_I6R_DATA_SOURCE_REVIEW.md`、来源 JSON/CSV、`scripts/phase_i6r_public_data.py`、`tests/test_phase_i6r_public_data.py`。

**接口：** 脚本仅查询公开 STAC、读取安全字段、按平台/模式/极化/相对轨道/升降轨分组，并返回可审查的候选；不含任何账户或签名凭证。

**验收：** 来源与许可、处理链、产品/collection/asset 名称以官方文档和实时返回值为证；至少一个候选具备 12 个不同日期，否则记录实际阻塞并按条件评估备选路线。

### 任务 2：受限 COG 栅格获取

**文件：** `scripts/phase_i6r_public_data.py`、对应单测、`docs/research/PHASE_I6R_ACQUISITION_REPORT.md`、访问日志、实际数据 manifest。

**验收：** 先解码一个 VV GeoTIFF 小窗口并核对真实数值，再读取 12 景的共同局部窗口及必要掩膜；每个成员记录 URL/对象键、ETag、源 GRD ID、日期、轨道、字节、窗口、CRS、仿射变换与 SHA-256。目录 URL 与下载内容哈希分列。

### 任务 3：产品、配准与参考资格

**文件：** `scripts/phase_i6r_reference_qualification.py`、`tests/test_phase_i6r_reference_qualification.py`、`docs/research/PHASE_I6R_REFERENCE_QUALIFICATION.md`、参考 manifest。

**验收：** 复用现有 GeoTIFF 检查逻辑；基于冻结 2 个输入、5 个参考 A、5 个参考 B 成员，以线性强度构建均值；报告共同有效比例、单时相/参考 ENL、分半差异、时序稳定性、边缘与亮结构偏差及残差相关。任何基础或参考门失败都不得进入 pilot。

### 任务 4：有资格门控的 CPU pilot

**文件：** `docs/research/PHASE_I6R_PILOT_REPORT.md`、pilot manifest/逐图指标/输出哈希。

**验收：** 仅当任务 3 的资格门全通过时运行 Bicubic、Lee+Bicubic；只有 Phase I EDSR checkpoint 与真实产品表示已证明兼容时才加 CPU EDSR。固定 ×2 数字下采样与所有指标/预处理，不训练、不调参、不访问 test/confirmation。

### 任务 5：结论、同步、审查与交付

**文件：** `docs/research/PHASE_I6R_FINAL_REPORT.md`、`docs/research/PHASE_I6R_REVIEW_REQUEST.md`、`experiments/phase_i6r_deafrica_20261203/phase_i6r_decision.json`，以及 `CURRENT_STATE.md`、`DECISION_LOG.md`、`EXPERIMENT_REGISTRY.md`、`RESEARCH_RISKS.md`。

**验收：** 按阻塞/失败/单时序合格/pilot 完成分别作出机器判定；通过目标测试、编译、JSON、链接、协议哈希及 `git diff --check`；独立审查后仅提交本计划 allowlist，推送隔离分支并核验远端 SHA；不合并主分支。
