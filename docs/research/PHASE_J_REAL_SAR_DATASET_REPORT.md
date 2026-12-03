# Phase J 真实 SAR 数据集与获取报告

## 数据源与产品域

数据取自 Digital Earth Africa 公开 `s1_rtc` Sentinel-1 RTC 产品，STAC 查询端点为 `https://explorer.digitalearth.africa/stac`，匿名 S3 bucket 为 `deafrica-sentinel-1`、区域 `af-south-1`。官方规格说明该产品为 RTC gamma-0，`VV` 是线性后向散射强度 `float32`；`MASK==1` 为有效，`MASK==0` 为 NoData，`MASK==2` 为阴影/近阴影无效。官方网格为 EPSG:4326、0.0002 度像元间隔、约 20 m 产品分辨率。[产品规格](https://docs.digitalearthafrica.org/en/latest/data_specs/Sentinel-1_specs.html)；[AWS 开放数据目录](https://registry.opendata.aws/deafrica-sentinel-1/)

本文读取的是地理上固定的 256×256 RTC 产品窗口，不是完整 RTC tile。组标签仅标识查询位置；未使用外部土地覆盖数据证明其为“自然地表”“荒漠”或其他地类。数据适合研究 RTC 产品域的真实时序散斑与参考一致性，不提供 clean SAR ground truth，也不证明传感器原生分辨率提升。

## V2 候选搜索与冻结

冻结的 V2 查询计划覆盖 8 个区域，日期范围为 2024–2025。STAC 元数据按平台、成像方向、相对轨道分组，满足条件的组优先选取 32 期并冻结 Q/A/B/I 角色。8 个区域的分页搜索均完成；6 个区域具备 32 期候选序列，Botswana 与 Zambia 分别只有 17/20 期，未纳入日期冻结。六组冻结为 2 个开发组与 4 个评价组，共 192 个日期；各组均为 Q8/A11/B11/I2。

| 组标签 | DE Africa 1° tile | 角色 | 冻结期数 | Q 状态 |
|---|---|---|---:|---|
| Tanzania_natural | S04E031 | 开发 | 32 | 完整 8/8 |
| Namibia_arid | S21E017 | 开发 | 32 | 完整 8/8 |
| Kenya_inland | S02E036 | 评价 | 32 | 完整 8/8 |
| Mozambique_inland | S18E035 | 评价 | 32 | 7/8 成功，1 期读取超时 |
| Ethiopia_inland | N08E036 | 评价 | 32 | 完整 8/8 |
| Senegal_inland | N13E015 | 评价 | 32 | 完整 8/8 |

日期、角色及每组 Q bbox 交集窗口见 [V2 日期/角色冻结](../../experiments/phase_j_real_sar_reference_pilot_20261203/group_date_freeze_v2.json)。Q 获取最终归档为 [q_windows.npz](../../experiments/phase_j_real_sar_reference_pilot_20261203/q_windows.npz)，SHA-256 为 `c3abc26e87b4bbce9c44e5c8b0d9fc0d97cc3565640ec2cf52d473440b91c15c`。获取清单记录 5 个完整组和 1 个不完整组；总响应体字节数为 282,796,711。超时成员为 Mozambique `2025-07-04T03:08:34.930489Z`，没有收到响应体，未重试；其余日期继续获取。Q 组数组形状为 `[8,256,256]`，不完整组在归档中以 `_partial` 键保存，失败日期为 NaN/无效 mask，不能进入资格统计。

V2 结果机器清单：[获取清单](../../experiments/phase_j_real_sar_reference_pilot_20261203/q_ingest_manifest_v2.json)、[Range 请求/ETag 访问日志](../../experiments/phase_j_real_sar_reference_pilot_20261203/access_log.jsonl)、[累计传输预算](../../experiments/phase_j_real_sar_reference_pilot_20261203/transfer_budget.json)。未下载完整 COG 对象；仅以 ETag/Content-Range 校验的最多 1 MiB HTTP Range 片段读取必要图像块。新栅格对象完整下载数为 0，访问过的栅格角色只有 Q。

## V2 Q 阶段结果

五个完整 V2 组的每期 mask 与 finite VV 有效率均为 100%，相对 Q 参考的最大平移估计为 0.247 像元，低于 0.5 像元门槛。独立 Q-only 选择的 32×32 低/中/高强度候选 ROI 都满足空间异质性筛选，但每组 ROI 的 ±10% 时间等效检验均失败；稳定覆盖率为 0–6.25%，低于 70% 门槛。因此五组均未通过 Q 阶段，Mozambique 因缺失一项 Q 观测而标记 `UNCERTAIN`。没有 V2 组读取 A/B/I。

该结果说明 32 期年度跨度在这些候选区域会遇到实质时间变化；它没有证明整个 RTC 数据源都不适合多时相参考。

## V3 短跨度独立搜索

为响应 V2 观察到的时间变化风险，V3 只改变候选区域与日期窗口长度，使用 2024 单年元数据搜索并冻结最低 24 期设计；所有 V2 门槛和结果原样保留。8 个新位置均完成 STAC 分页；其中 3 个满足同平台/轨道和日期数量要求，另 5 个不足 24 期。

| Tile 标签 | 预设角色 | 冻结期数 | Q/A/B/I | 日期跨度 |
|---|---|---:|---|---:|
| S23E015 | 开发 | 24 | 6/8/8/2 | 348.0 天 |
| S31E020 | 评价 | 24 | 6/8/8/2 | 348.0 天 |
| S32E024 | 评价 | 24 | 6/8/8/2 | 276.0 天 |

V3 冻结和 Q 分析完成。三组共 18 个 Q 窗口，VV 与 MASK 有效率均为 100%；Q 配准最大平移为 0.0164、0.0244、0.0199 像元。

| 组标签 | 角色 | 稳定覆盖 | 32×32 ROI 时间等效 | Q 状态 | 后续栅格读取 |
|---|---|---:|---|---|---|
| S23E015 | 开发 | 100% | 3/3 通过 | `Q_STAGE_PASS` | 读取 A8/B8/I2；参考分析只使用 A/B，I 未用于统计 |
| S31E020 | 评价 | 0% | 0/3 通过 | `Q_STAGE_FAIL` | 未读取 A/B/I |
| S32E024 | 评价 | 0% | 0/3 通过 | `Q_STAGE_FAIL` | 未读取 A/B/I |

S23E015 的 6 期 Q 时间中位图选出低/中/高强度三个 32×32 ROI，所有逐日期区间均落入冻结的 ±10% 等效界。两个评价组因没有稳定覆盖块而失败，未为它们构建 A/B/I 获取请求。V3 日期/角色冻结、Q 归档和 Q-only 决策分别见 [冻结清单](../../experiments/phase_j_real_sar_reference_pilot_20261203/group_date_freeze_v3.json)、[Q 归档](../../experiments/phase_j_real_sar_reference_pilot_20261203/q_windows_v3.npz)、[获取清单](../../experiments/phase_j_real_sar_reference_pilot_20261203/q_ingest_manifest_v3.json) 和 [机器决策](../../experiments/phase_j_real_sar_reference_pilot_20261203/q_analysis_v3.json)。Q 归档 SHA-256 为 `fbc535bd713ed93152007c3084cb1de425c2ae9d7b813f60cc5abfd458c32b6a`。

由于 S23E015 通过 Q 阶段，读取了冻结的 8 期 A、8 期 B 和 2 期 I，共 18 个窗口；A/B/I 归档 SHA-256 为 `ea4b1cb7990e9380a680d8a958a31a0b2e0c496c45d2da219ee4f3136432771c`。A/B 参考资格分析没有使用 I 像素。开发组参考的 ENL 增益门未通过，因此该开发组不具备完整参考资格；J4 还要求一个独立评价组先通过 Q 与完整 A/B 资格门，V3 没有评价组满足此前置条件。V3 详细结果见[参考构建报告](PHASE_J_REFERENCE_CONSTRUCTION_REPORT.md)和[恢复 pilot 报告](PHASE_J_RESTORATION_PILOT_REPORT.md)。

随后执行只查元数据的 V4 查询：8 个新评价位置全部完成 STAC 分页，2 个位置满足最低 24 期设计。V4 角色冻结为每组 Q6/A8/B8/I2，评价像素读取前已冻结。两个候选组 S22E016 与 S30E016 各尝试读取 6 个 Q 窗口；两组分别有 5/6 窗口完整返回，另一个窗口因读取超时失败。失败分别发生于 S22E016 的 `2024-09-15` 和 S30E016 的 `2024-06-04`；冻结获取协议的 `max_retries=0`，未重试。完整成员规则下，两组均为 `INCOMPLETE`，故没有对部分序列运行 Q 资格检验，也没有读取任何 V4 A/B/I 像素。由于没有完整 Q 组，采集器没有写出 `q_windows_v4.npz` 或最终 ingest manifest；保留的 [V4 checkpoint](../../experiments/phase_j_real_sar_reference_pilot_20261203/q_acquisition_checkpoint_v4.json) 与两份 `q_cache_v4_*.npz` 记录冻结 SHA、成功窗口哈希、两次失败和部分响应字节。V4 查询冻结、候选目录分别见 [日期/角色冻结](../../experiments/phase_j_real_sar_reference_pilot_20261203/group_date_freeze_v4.json)、[候选目录](../../experiments/phase_j_real_sar_reference_pilot_20261203/candidate_catalog_v4.json)；没有更改门槛或补造日期。

跨三个冻结轮次共形成 11 个新候选地理组：3 个开发角色、8 个评价角色。V2 有 47/48 个 Q 窗口完整读回，V3 有 18/18 个 Q 窗口完整读回，V4 有 10/12 个 Q 窗口完整读回；另 V3 开发组读取 A8/B8/I2 共 18 个窗口。合计 75 个有效 Q 窗口与 18 个 A/B/I 窗口（93 个完整 VV/MASK 窗口记录），3 个 Q 日期读取失败。只有 V3 的一个开发组通过 Q 门；没有独立评价组通过完整资格门。

## 可复现和资源

- 冻结输入：V2/V3 candidate query plans、catalog JSON、日期/角色 freeze JSON、J1/J3 协议与 SHA-256 清单。
- 像素数据：仅固定 256×256 Q 窗口 NPZ；逐数组 SHA-256、日期、STAC item ID、mask 码计数和范围读取日志均在获取 manifest/access log 中。
- 资源：GPU 使用 0 小时；截至 V4 Q 读取累计响应体 541,308,382 字节，低于 3 GiB 上限；读取器只用匿名公开 Range 请求，不需要 Earthdata 或 Copernicus 凭证。阶段 worktree 已移入 JDSR 根目录并保留分支。工作区清理只删除有生成器与哈希清单证明可重建的合成数组及已归档重复缓存；真实源数据、checkpoint、评价结果与失败记录保留，详见[存储清理审计](../../experiments/phase_j_real_sar_reference_pilot_20261203/workspace_storage_cleanup_20261203.json)。
- V1 首轮 metadata 搜索曾发生请求超时；V2 catalog 改为逐区域持久 checkpoint，最终 V2/V3 查询均完成。V2 单个像素窗口超时被作为缺测保留。

## 规则冻结时间边界补充

独立审查核对发现：V2 评价组 Q 像素读取早于本轮 `j3_q_stability_analysis_v1` 的冻结时间。该轮 V2 Q 统计因此只作为探索性数据，不用于正式资格判断。V3/V4 按后续冻结的 Q 规则与评价规则执行；既有 V2/V3/V4 评价组 A/B/I 像素均未读取。
