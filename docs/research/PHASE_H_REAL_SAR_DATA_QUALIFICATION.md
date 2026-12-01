# Phase H5：真实 SAR 数据与参考资格审查

**日期：** 2026-12-02<br>
**结论：** 本轮没有获得可立即执行的全新真实 SAR pilot 数据包；新真实 SAR 联合恢复的来源、许可、独立组和可信参考资格未建立。H5 只完成来源与方法路线审查，未下载影像、读取历史受保护载荷或启动 pilot。

## 候选路线资格矩阵

| 路线 | 已核验事实 | 当前资格与缺口 | 可支持的有限结论 |
|---|---|---|---|
| Sentinel-1 IW 输入 / SM 参考 | Amieva 等报告 10 个 IW/SM 配对区域，升轨 VV/VH；SM 与最近 IW 的时间差 1–12 天。由 SLC 处理并做辐射/地形处理，SM 参考经过 Lee 滤波、转换到 dB 并用 GéFolki 配准。按完整图像划分为 5/2/3 train/validation/test；原文报告 3 幅测试场景。 | 这是直接 JDSR 先例，但不是新本地 cohort。公开可复现的已处理影像包/明确数据许可未核实；10 个区域与独立 footprint/group 的对应、相邻产品切片关系和可下载产品 ID 仍需逐项核对。不同成像模式、1–12 天变化、Lee 后残余噪声和配准误差意味着 SM 不是 clean ground truth。论文还称按 band 的全局 0.1/99.9 百分位在整组影像拆分前统计；这是对留出影像分布的预处理使用，影响程度未知，但不等同于使用测试标签训练或选模。 | 可做任务定义和候选数据检索；若未来拿到来源清单，可作为跨模式观察一致性/联合恢复先导，不可按无噪声真值评分。论文声称的结果不可替代本地基线。 |
| Sentinel-1 多时相参考 | 官方目录可查询 SLC/GRD 产品；OData 元数据包含采集时间、footprint/geofootprint、内容长度与 checksum 等字段，下载需要目录授权令牌。SAR2SAR 说明真实多时相去斑需要精确配准并补偿时间变化；短间隔也不保证无时间变化或独立斑点。 | 项目本地没有本轮新筛出的、已获许可且 footprint 分组完毕的多时相堆栈。须先锁定 AOI、轨道、模式、极化、时间间隔、产品级别与产品 ID，再做 group split；平均影像只能叫 noisy pseudo-target，不能称 clean。 | 可支持有时序参考的去斑/一致性探索；必须分析残余噪声和时序相关。不能作为干净参考 SR 质量的直接证明。 |
| 真实测量上的受控人工降质 | 若获取辐射定标并有明确表示域的 SLC/GRD，可在已知数字算子下建立输入与目标的算子关系。官方产品说明指出 IW GRD HR 的像元间距 10×10 m，而空间分辨率约 20×22 m；SLC 保留复数 I/Q 和相位，二者不是同一种表示。 | 无本地合格的新源/许可/场景清单。本路线产生的是已测量 noisy target 的受控降质版本；目标自身含 speckle 与传感器处理痕迹，不能用来宣称 clean SAR despeckling。必须固定产品级别、量纲、动态范围、滤波与下采样算子。 | 可检验超分观测算子、插值和结构恢复在真实 SAR 外观上的行为；去斑只能报告相对 noisy target 的一致性或其它具备资格的自监督证据。 |
| SAR2SAR | 论文使用 co-registered multitemporal SAR，含变化补偿和 speckle-statistic loss，属于半监督去斑方法。 | 需真实多时相栈及可审查配准、时间变化与源组；不含 SR，也不是光学引导联合恢复基线。作者公开的准备数据与其可复现许可/本地对应关系未建立。 | 若满足数据资格，可作为仅去斑或 noisy-target 路线参照；不得替代任务匹配 SR/JDSR 对照。 |
| MERLIN | 方法依赖复数 single-look SAR 的实部/虚部及 transfer-function 假设下的统计关系；作者讨论 Sentinel-1 IW 时要求额外 deramping/相关性处理。 | 不能直接用于 normalized PNG 或检测后的 GRD；需要 mode-specific SLC、复数值及相应去斜/统计验证。没有合格本地输入。 | 仅在复数 SLC、模式假设和独立性经验证后作为单图自监督去斑路线；不能据其结果推断 SR 或本项目 PNG 任务。 |

## 数据身份、许可与独立性边界

本地已知 `data/sar` 与 `data/opt` 是文件名为 8000–9999 的 2,000 对 normalized 8-bit PNG；它们没有原始 SLC/强度/功率定标元数据，不能作为真实物理量来源。本轮不把已用于 Phase E 的 Mendeley、Phase D SARptical development 或 Phase F AllClear 数据重新标为新来源。没有读取历史 test/confirmation 图像或指标。

Copernicus 数据目录的可检索性不等于本地文件、许可和分组已就绪。Sentinel 产品的像元间距不能代替空间分辨率；8-bit PNG 不能逆推出复数相位、辐射量纲或真实 ENL。来源级拆分需根据 acquisition、轨道、footprint 和相邻/重叠切片关系构建，不能按 patch 文件名随机拆分。

## 最小解锁清单

在未来 pilot 前至少要有：

1. 产品 ID、原始来源页面、适用许可/访问条件和下载校验信息；
2. 产品级别、模式、极化、轨道、采集时间、像素间距与有效分辨率；
3. 复数/幅度/强度/功率/dB/显示 PNG 的精确转换链；
4. 配对参考的来源时间、共享观测关系、滤波处理及残余 speckle 说明；
5. 逐 acquisition/footprint 的空间分组表，及与历史 C1/Phase E/F/D 来源的 crosswalk；
6. 按来源组划分的 train/development/confirmation 清单和重叠审计；
7. 至少数十个可独立分组的探索性样本，另冻结可实现的方法、指标、失败条件和预算；
8. 下载体积、持久化空间、GPU/CPU 和数据治理条件。

满足上述条件前不启动真实 SAR pilot。来源资格审查不改变当前研究阶段状态。

## 一手来源

- [Amieva et al., DOI 10.1016/j.actaastro.2025.07.071](https://doi.org/10.1016/j.actaastro.2025.07.071)；[机构仓储全文 PDF](https://academica-e.unavarra.es/server/api/core/bitstreams/05cc73a9-ba52-4b8c-af6e-8c51d8011f28/content)。
- [ESA Sentinel-1 Product Definition](https://sentinels.copernicus.eu/documents/247904/1877131/Sentinel-1-Product-Definition.pdf)；[Copernicus Data Space Sentinel-1](https://dataspace.copernicus.eu/data-collections/copernicus-sentinel-missions/sentinel-1)；[OData API 文档](https://documentation.dataspace.copernicus.eu/APIs/OData.html)。
- [SAR2SAR primary paper](https://arxiv.org/abs/2006.15037)；[MERLIN primary paper](https://arxiv.org/abs/2110.13148)。

详细项目数据路线历史审计见 [Phase D source audit](PHASE_D_BROAD_SAR_DATA_SOURCE_AUDIT_20261125.md)、[Phase E route review](PHASE_E_BROAD_SAR_DATA_ROUTE_REVIEW_20261128.md) 和 [Phase F source qualification](PHASE_F_DATA_SOURCE_QUALIFICATION.csv)。
