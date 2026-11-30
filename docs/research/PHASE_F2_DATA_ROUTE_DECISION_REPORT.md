# F2 数据路线资格审查（2026-11-30）

## 决定

AllClear 仅作为**受控 ×2 表示域 optical 配对效用 screen** 的候选来源，进入F3实际栅格核验与F4/F5实验。它不具备clean SAR ground truth，也不是实测低分辨率SAR恢复benchmark；本路线不支持“真实SAR去斑/传感器SR已验证”或跨项目、跨地理泛化主张。

F2状态为 `CONDITIONAL_READY`，条件是F3必须逐样本核实实际栅格合同。F2冻结清单为1,000个官方train配对（250个ROI/source group）和200个官方validation配对（200个组）；其中40组用于checkpoint selection、160组用于一次screen evaluation。全清单SHA-256：`a7d9213eb24f9e8a2a1ad1e13aafe7b5460e67cfa42ed9261c7655a35985dbdb`。清单和筛查摘要位于 [`f2_allclear_screen_run04`](../../experiments/phase_f_20261130_v1/f2_allclear_screen_run04/)。

## 路线资格矩阵

| 路线 | F2判断 | 本轮处理及边界 |
|---|---|---|
| AllClear官方train/validation | **受控Optical效用screen有条件可用** | 使用S1 VV/VH GRD作为有噪HR pseudo-target，对同一影像固定AvgPool2生成LR；配对S2作为候选先验。研究对象是归一化表示域的受控×2重建，不是原生SR/clean SAR。依据见[AllClear论文](https://papers.nips.cc/paper_files/paper/2024/file/60095e1d7ebb292dbba93c4d8f7b2463-Paper-Datasets_and_Benchmarks_Track.pdf)、[官方预处理实现](https://github.com/Zhou-Hangyu/allclear/blob/main/allclear/dataset.py)和[官方数据页](https://allclear.cs.cornell.edu/)。官方页面标注CC BY-NC 4.0；不提交原始影像。 |
| SARptical（柏林单城） | **已完成有限SAR-only pilot；不适合作为独立主效用cohort** | 先前获批的250 m空间分组最多28组，不能满足train/development/confirmation各20组。冻结pilot结果中Flow相对任务适配SwinIR的组等权ΔPSNR为−2.6412 dB，高回波护栏0/8组可评价，按冻结规则停止。保留为负向pilot证据，详见[路线复核](PHASE_E_BROAD_SAR_DATA_ROUTE_REVIEW_20261128.md)及[SARptical结果](PHASE_D_SARPTICAL_SPATIAL_PILOT_RESULTS_20261126.md)。 |
| Mendeley GT25 Sentinel-1 | **不是新独立来源** | Phase E Task B已使用多时相融合参考；它不是clean SAR，也没有单景输入到GT25的直接同轨配对键。不得重复计作新增独立cohort。 |
| SAR-NDIP/FANS | **当前不具备获取/训练资格** | 现有作者说明不足以确定逐样本来源、可用train/development分组及上游数据许可汇总；FANS目标可能带平滑偏差。不能因patch数量大就视为独立场景。 |
| Umbra/2025 Data Fusion Contest | **不满足本轮配对Optical效用条件** | 已审元数据未提供可用的Optical验证输入；重访SAR也不足以证明clean参考。保留为未来SAR结构/配准线索，不用于本轮训练。 |
| GUSO | **本轮不获取** | 已审作者资料报告约413 GB压缩包且有书面许可要求；体量和授权条件均不适合本轮。 |
| QXS-SAROPT、OSDataset/OSDataset2.0、OpenEarthMap-SAR | **不作为当前主路线** | 已审来源存在区域集中、任务/目标不匹配或版本/许可未核等缺口。具体证据保留在[更广数据路线复核](PHASE_E_BROAD_SAR_DATA_ROUTE_REVIEW_20261128.md)，不因patch数量将其包装为独立场景级恢复benchmark。 |

## AllClear冻结候选与筛选条件

- 只选择官方train与validation角色；不读取、下载或派生AllClear confirmation/test及历史受保护载荷。
- 每个S1–S2配对时间差不超过48小时；元数据cloud+shadow不超过10%；使用F2记录的同网格、10 m和source-group信息。
- train/development按ROI/source group隔离；固定角色分别为250/200组，来源组交集为零。
- 160个screen-evaluation组在模型、checkpoint与评价规则锁定前不得打开指标；40个checkpoint-selection组只供F4选epoch。
- 与历史C1场景的地理footprint crosswalk仍未确认。因此AllClear development只能支持新数据集角色分离的探索性screen，不能称为相对于项目历史数据的地理独立泛化。
- AllClear本身是以S2云去除为任务的数据集，S1是辅助模态，缺少clean SAR目标。F4构造的是明确的受控伪退化映射；全程称`noisy pseudo-target`、`表示域`与`固定AvgPool2`，不得升级为辐射物理结论。

## 冻结来源组中心距离复核

对冻结清单中的唯一ROI/source group中心坐标，以球面Haversine复算组内最近邻：train 250组最近中心约12.60 km；development 200组最近中心约11.12 km；两角色之间最近中心约11.12 km。各角色内均无中心距离小于3.62 km的ROI组。该计算是中心距离审计，不单独证明每个栅格的footprint无重叠；F3另按实际COG尺寸、投影和仿射变换核验单个SAR–Optical pair的网格合同。该结果不解决AllClear与历史C1场景的跨数据集footprint交叉。

## F2输入、证据与隔离

冻结候选、ROI/source-group分配、时间差、云影覆盖、角色及SHA-256记录见 [`筛查摘要.json`](../../experiments/phase_f_20261130_v1/f2_allclear_screen_run04/筛查摘要.json) 与 [`冻结样本清单.csv`](../../experiments/phase_f_20261130_v1/f2_allclear_screen_run04/冻结样本清单.csv)。F2是train/validation metadata筛查，不是影像载荷审计；F3的栅格证据和最终资格另行记录。

F2冻结清单只包含train与development角色。F3–F6各次运行分别写入test与confirmation隔离标记；项目历史test的累计访问状态按既有记录保留，不在此处重写。
