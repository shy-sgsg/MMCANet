# F3 数据集与固定退化协议

**冻结日期：** 2026-11-30  
**协议状态：** v1.1 执行补充已冻结（2026-11-30，训练前）；1,200 对载荷与固定输入合同均通过
**总纲：** 研究总纲 v1.8；不改变 C1–C3 历史门槛  
**主数据：** AllClear 官方 train 与 validation 角色；validation 在本研究映射为 development

## 研究用途与表述边界

本实验回答：在一组低云、时间接近、共用地理网格的 Sentinel-1/2 配对影像上，S2 是否能提升固定 ×2 表示域超分任务。HR 目标为 AllClear Sentinel-1 GRD VV/VH 影像；它是有噪观测伪目标，不是 clean SAR。LR 由固定确定性算子产生。结论只适用于该数据、归一化表示域及受控退化，不声称真实传感器分辨率恢复、去斑或辐射定标物理一致性。

AllClear 论文说明其 S1 为 VV/VH 两极化 GRD，S2 为 13 波段 L1C TOA；影像重采样至 10 m，原 ROI 栅格为 256×256。论文列明 S1、S2 截幅和归一化规则；官方数据集实现可核实到对应预处理代码与 cloud/shadow 默认通道。[AllClear 论文](https://papers.nips.cc/paper_files/paper/2024/file/60095e1d7ebb292dbba93c4d8f7b2463-Paper-Datasets_and_Benchmarks_Track.pdf)；[官方数据集实现](https://github.com/Zhou-Hangyu/allclear/blob/main/allclear/dataset.py)

## 冻结划分和样本

- 仅从 F2 `冻结样本清单.csv` 读取 1,000 个 train 配对（250 个 ROI，每组 4 对）及 200 个 development 配对（200 个 ROI，每组 1 对）。文件名和路径均固定；样本表 SHA-256 记录在 F2 筛查摘要。
- 官方 train 与 validation ROI 角色互斥；按 ROI/source group 整体划分，禁止随机拆分同 ROI acquisition。
- 200 个 development 组由 F2 按固定 seed 分成 40 个 `checkpoint_selection` 与 160 个 `screen_evaluation`。前者可用于每轮 checkpoint 选择；后者只在模型、checkpoint 与评价配置锁定后用于一次效用 screen。
- train/development 样本均满足 S1–S2 时间差 ≤48 小时、元数据 cloud+shadow ≤10%、声明分辨率 10 m、同 CRS 且无 NaN。F3 另对实际栅格尺寸、CRS、仿射变换、NoData、通道、值域及文件哈希逐样本核验；任何遗漏/额外文件或未通过样本使正式 screen 失败。
- 保留用户 confirmation、AllClear test、历史 test 与 optical test；不下载、不读取、不生成其派生物。F2 仅有 train/development 行。
- AllClear train/development 与历史 C1 地理范围的全局 crosswalk 尚不可核验；报告只称“新数据集角色分离的 development screen”，不称跨项目地理独立泛化证据。

## 实际载荷合同

F3 的 train 探针样本 `4287c3c9d6a7808e07d0`（`roi850`）和 development 探针样本 `f9c0c8f9836aa44e018d`（`roi471951`）已从官方 ROI 包提取并通过栅格合同。两者各自的 SAR、S2 与 5 波段 cloud/shadow mask 均为 256×256、Float64 COG、10 m，组内 CRS 和仿射变换相同，所有波段无 NaN/NoData。train CRS 为 EPSG:32719；development CRS 为 EPSG:32632。不同 ROI 可处于不同 UTM zone，不要求跨 ROI CRS 相同。两对实际采集时间差分别约 38.53 和 40.66 小时。具体数值分布、文件大小和 SHA-256 见 `experiments/phase_f_20261130_v1/f3_probe_run01/`。

全量 1,200 对载荷按 F2 清单获取。下载仅使用官方 per-ROI tar.gz；新批次临时包写入本次外置 run 的 `package_tmp/`，只提取冻结清单中的 S1、S2 和 cloud/shadow 文件。已观察到官方大包连接中断后增加 HTTP Range 续传与有限四次尝试；失败时在核验 manifest 中记录并保留分片路径，成功解包后立即删除 tar.gz。早期批次曾使用 `/tmp`，其中可续传分片直接续取后删除。原始选中 COG 与数据核验 manifest 存入外置卷，不提交影像载荷至 Git。

## 固定预处理与退化

所有方法使用同一 `float32` 目标和 LR：

1. S1 两波段按照官方 AllClear `s1_preprocess_mode="default"` 规则映射：先将低于 −40 的值截至 −40；VV 使用 `clip(VV + 25, 0, 25) / 25`，VH 使用 `clip(VH + 32.5, 0, 32.5) / 32.5`。不按图像或按 split 估计 min/max，不作额外 dB 物理解释。
2. Optical 采用官方表列波段顺序中的 RGB（B4、B3、B2，即 1-based band 4/3/2），固定 `clip(value, 0, 10000) / 10000`。RGB 选择以 AllClear 官方 13-band 表为准；其余 10 个波段不输入本轮模型。
3. 官方 cloud/shadow 栅格第 2 与第 5 波段用于云/影有效区；在 HR 坐标将 cloud 与 shadow 合并为无效掩膜。训练损失与 screen 指标对所有方法使用同一个 SAR 样本 mask；Optical 输入在无效区置零，另附其有效性通道。
4. 固定退化仅为归一化 HR SAR 上的 `AvgPool2d(kernel_size=2, stride=2)`；LR 为 128×128、HR 目标为 256×256。无随机模糊、噪声注入、随机裁剪退化或 test-time re-degradation。归一化后 HR、LR、RGB、mask 的派生张量保存并写入哈希 manifest；之后所有方法复用相同文件。

该任务的目标是同一已配准栅格上的受控 ×2 表示域重建。S1/S2 网格相同并不能单独证明所有地物在不同采集时刻具有亚像素光谱/散射对应；时间和配准不确定性需作为限制保留。

## 产物与通过条件

正式数据 run 目录保留：源包 URL/大小/SHA256/下载耗时，三类 COG 路径、文件大小和 SHA256，原始角色与 source group，时间差，CRS、仿射变换、extent、shape、dtype、NoData、每波段分布统计，统一预处理版本，derived input 哈希和环境信息。

全量样本必须完整覆盖 1,000 train / 200 development、250 / 200 source group，pair 文件集合与冻结 manifest 一致，所有 pair 内 SAR/S2/mask 网格相同且像素间距 10 m。未完成项在状态表中保持进行中；不以两个探针通过替代全量资格。

## v1.1 执行补充：分数云影像元

F3 全量值审计发现，官方 COG 的 cloud/shadow 第 2 或第 5 波段会出现 0.5 等 `[0,1]` 内分数值，因此不能把读取值逐个断言为严格 `{0,1}`。AllClear 论文将第 2 波段定义为 binary cloud mask、第 5 波段定义为 binary shadow mask；官方 loader 也固定读取这两波段。为恢复冻结协议所需的二值像元掩膜，v1.1 对两个通道分别使用严格 `>0.5` 判为无效，再取并集；恰为 0.5 的像元归为有效。该规则在训练前冻结，未更改 F2 样本、角色、指标、训练计划或晋级门槛。[AllClear 官方补充材料](https://streetstyle.cs.cornell.edu/assets/allclear_supp.pdf)；[官方数据集 loader](https://github.com/Zhou-Hangyu/allclear/blob/main/allclear/dataset.py)

对全部 1,200 个 train/development 样本的只读比较显示：F2 cloud+shadow 元数据与实际第 2/5 波段均值之和逐样本一致；按 `>0.5` 还原二值并集后的最大覆盖率为 9.86328%，0 个样本超过 10%。如果把任意正分数值都算作整像元云影，5 个样本会超过 10%，最高 13.51471%；这会把重采样边界分数错误当作整像元类别。两种算法的逐样本结果均保存在 `experiments/phase_f_20261130_v1/f3_mask_semantics_audit_run01/`，审计说明见 `docs/research/PHASE_F3_MASK_SEMANTICS_AUDIT.md`。
