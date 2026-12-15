# Phase K 真实 SAR 数据路线核验

日期：2026-12-13
范围：核验后续真实数据研究候选及可执行条件；不下载数据、不访问历史受保护载荷、不启动真实 SAR 训练。

## 核验结论

当前没有已取得且同时满足来源、许可、表示、配准和研究角色条件的真实 SAR 训练队列。Phase K 的算法研究继续使用受控合成强度数据；本路线不构成真实数据资格或模型性能证据。

| 候选 | 适用任务与可核验信息 | 当前缺口 | 状态 |
|---|---|---|---|
| Sentinel-1 多时相标注数据集（Mendeley Data，2026；既有来源） | 数据页标注 CC BY 4.0；512×512 全球 VV/VH、升/降轨样本，单景影像与 5/10/15/20/25 景融合参考，附 WorldCover 与地理/GEE 元数据；项目记录确认 Phase E Task B 已使用其 GT25 VV | 既有任务中单景包与 GT25 无同地点/轨道/极化直接配对键；既有模型输入来自 GT25 的表示域合成退化，因此不能视为新真实配对 cohort。参考不是 clean truth，不含光学/SR 配对；不重下载、不重用既有 split/roles | **许可与元数据复核完成；不是新来源候选** |
| SDS-SAR | 作者仓库介绍仅用 SAR 强度影像的自监督去斑，并提供数据包下载入口 | 可见仓库根目录未列代码 LICENSE；README 未确立数据包的独立来源清单与使用许可；数据包来源、极化/产品级别和数值域待核 | 暂不使用 |
| SAR2SAR | 作者发布仓库含 GPL-3.0 代码及 SAR 数据/示例下载入口；方法利用多时相序列并处理时间变化 | GPL-3.0 只确认代码许可，不能推出仓库内/外链数据的许可；数据包许可、极化/产品级别、日期和地理组仍待核；多时相目标不是 clean truth | 未来强度域候选 |
| MERLIN | 作者关联的 `deepdespeckling` 仓库列出 MIT 代码许可；README 要求复数 SLC 实虚分量并列出 Sentinel-TOPS 模式 | MIT 只适用于代码；数据访问权、SLC 元数据、地理/采集身份和数据许可须另核；不可把 SLC 方法直接移到 normalized PNG | 未来复数域候选 |
| Speckle2Void | 作者仓库称训练/测试示例来自 ESA archive 的 TerraSAR-X，并针对 complex SLC 做 speckle decorrelation | 可见仓库根目录未列 LICENSE；具体 ESA acquisition 的使用条款、产品元数据和数据角色仍需逐项核验 | 当前不使用 |
| Copernicus Sentinel-1 | 欧盟 Copernicus Sentinel 数据政策允许免费、开放使用并要求归属标注；Sentinel-1 产品可作为新来源候选 | 需要按具体产品核验数据级别、极化、单位、网格、足迹/来源组和配准；平台账户/服务访问条件与数据许可需分开记录 | 可继续做产品级资格审查 |

## 2026-12-13 官方页面复核

只读打开 Mendeley 数据集页，确认版本1、DOI `10.17632/6nzd6x25vw.1`、512×512 VV/VH 升/降轨样本、5/10/15/20/25 景多时相参考及 CC BY 4.0 标注仍在页面上；此信息不改变它已在 Phase E 使用、不是新 cohort 的判断。复核了 [SAR2SAR 作者仓库](https://github.com/quantau/SAR2SAR)，其仓库列出 GPL-3.0 代码许可；[deepdespeckling/MERLIN 作者关联仓库](https://github.com/hi-paris/deepdespeckling)列出 MIT 代码许可，并要求复数实/虚部输入，示例包含 Sentinel-TOPS 模式。官方 [Copernicus Sentinel 数据法律声明](https://ewds.climate.copernicus.eu/licences/ec-sentinel)说明 Sentinel 数据依欧盟规则免费、全面、开放使用，同时要求传播/分发时注明数据来源；这不替代对具体产品级别、极化、数值域、足迹与获取权限的核验。

## 来源记录

- Sentinel-1 多时相标注数据集：[Mendeley Data 数据页](https://data.mendeley.com/datasets/6nzd6x25vw/1)列明 CC BY 4.0、512×512 全球 VV/VH 与升/降轨影像、5–25 景参考及坐标/GEE ID；[配套 Data in Brief 论文](https://doi.org/10.1016/j.dib.2026.112999)说明影像来自 Sentinel-1 GRD-HD，参考由多时相平均构建。项目[Phase E 冻结协议](PHASE_E_TASK_B_GLOBAL_SENTINEL1_PILOT_PROTOCOL_20261126_V3.md)及[来源身份纠正](PHASE_E_BROAD_SAR_DATA_ROUTE_REVIEW_20261128.md)确认该来源已用于 GT25 VV 表示域合成代理；本次仅复核来源与许可，不下载、不重新读取或重用旧 split/roles。它不是新独立 cohort，也不含 SAR–optical 配对。
- SDS-SAR：[作者仓库](https://github.com/YYF121/SDS-SAR)公开强度域方法说明和数据/权重下载入口；可见文件列表未列 LICENSE，README 也未给出数据许可，因此不下载或复用其数据包。
- SAR2SAR：[作者发布仓库](https://github.com/quantau/SAR2SAR)显示 GPL-3.0 代码许可及数据/结果目录。代码许可不自动覆盖随仓库或外链的数据。
- MERLIN：[作者关联的 deepdespeckling 仓库](https://github.com/hi-paris/deepdespeckling)显示 MIT 代码许可，并说明 MERLIN 输入为复数 SLC 实虚分量；README 同时列出 SAR2SAR 的实幅度输入。方法/代码许可不能替代数据许可。
- Speckle2Void 作者仓库：[diegovalsesia/speckle2void README](https://github.com/diegovalsesia/speckle2void/blob/master/README.md)；仓库说明其数据与 SLC decorrelation 预处理：[DLR D-SDA collection permissions FAQ](https://eoweb.dlr.de/faq/datasets_and_order_processes.html)仅用于说明档案集合权限会因 collection 而异，不能代替对作者引用之具体 ESA 产品条款的核验。
- Sentinel 数据政策：[Copernicus Sentinel data legal notice](https://ewds.climate.copernicus.eu/licences/ec-sentinel)；[Sentinel-1 数据目录与产品说明](https://dataspace.copernicus.eu/data-collections/copernicus-sentinel-missions/sentinel-1)。政策开放使用要求保留来源标注；目录列出 RAW/GRD/SLC 与 SLC bursts，具体产品可用性和产品级别仍须逐项检查。

## 研究边界与下一步

数据包或代码的开放许可不能替代对影像数据许可、产品来源和使用条件的核验。多时相去斑参考须作为独立 noisy target 任务评估，并审计时间变化、共注册、辐射差异和残余散斑；不能称为 clean ground truth。MERLIN/Speckle2Void 的复数域设置也不能直接验证当前 intensity-domain SR 候选。

本地 2,000 对 normalized PNG 的原始产品来源和物理量纲仍未确证，不作为上述任何来源的替代。后续获取数据时，应先针对新产品建立来源、许可、产品级别、日期、极化、footprint、网格、有效掩膜与角色 manifest，再冻结新的训练/评价队列；不得复用历史 test、confirmation 或 Screen。

**本阶段状态：** 路线核验完成；数据获取、真实训练与真实 SAR 结论均未完成。外部认证或许可未齐备不会阻塞 Phase K 合成算法研究。

**K8 来源/许可调查结论：** 所核验的 Mendeley 公开数据许可明确，但它是 Phase E 已使用的既有来源，不计为新数据；其 SAR 单景与 GT25 没有直接配对，不含光学/SR 目标。所核验的 SAR2SAR、MERLIN、Speckle2Void、SDS-SAR 代码或示例数据许可也不能提供本项目已取得、可独立划分的真实训练 cohort。K8 来源/许可桌面调查完成；本阶段不下载或启动真实训练，继续完成合成路线。


## 2026-12-15 Phase K 终态

本阶段真实 SAR 来源/许可桌面核验完成，但没有本阶段新取得、来源许可、数值域、配准和 group 身份均能核验的训练 cohort，因此真实 SAR 训练状态为 **NOT_RUN**。这不阻塞合成实验；Phase K 最终裁决只来自受控合成强度 Screen。

后续如启动真实 noisy-target 工作，需先对新产品冻结来源与许可、acquisition/footprint group、时间关系、极化、产品量纲、共注册、有效掩膜和独立 train/validation/评价角色；多时相平均仍属于 noisy reference，不写作 clean ground truth。旧 test、confirmation、JR6 Screen 和已消费 split 不重命名、不复用。
