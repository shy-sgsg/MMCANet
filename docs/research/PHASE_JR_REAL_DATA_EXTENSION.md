# Phase JR5 公开地理组扩展

## 结果

JR5 按预先冻结的公开 DE Africa `s1_rtc` 协议查询了 Garissa（`N00E039`）和 Kumasi（`N06W002`）两个开发候选组。两组均取得同平台 Sentinel-1A、IW、VV、升轨且相对轨道固定的 2023 年元数据，每组各选 12 个日期；随后按 STAC `proj` 元数据冻结 256×256 窗口，再读取有限 Q 日期。**没有组满足继续读取剩余日期的条件，新增合格组数为 0。**

- **Kumasi：** 六个冻结 Q 日期各有完整 VV/MASK 窗口，但每个窗口 65,536 个 MASK 值均为 0，VV 全为 NaN；按本项目已核验的 DE Africa mask 语义，该窗口没有有效像元，工程覆盖筛查失败。
- **Garissa：** 两个 Q 日期的 VV/MASK 窗口完整，覆盖有效；第三个 Q 日期的 VV 读取在冻结的最多两次瞬时网络重试后仍遭遇 DNS 临时故障。后续 Q 日期没有读取，因此该组状态为“网络读取未完成/不可判定”，不作为覆盖失败或通过。
- 因此没有获取剩余 A/B/I 日期，也未形成参考、滤波评价或资格结论。没有替换日期、移动冻结坐标或换组重筛。

## 访问与资源记录

- 协议 SHA-256：`af144cda9d2a569f10ba335f6600b2f9899b4e72836d781961e5dc0d6823cba6`。
- 元数据查询响应体累计 1,218,837 bytes；截至运行清单生成，所有元数据与 COG Range 响应体累计 36,571,959 bytes（上限 3 GiB）。持久化输出 3,783,697 bytes（上限 2 GiB），磁盘余量约 23 GiB，高于 5 GiB 预留线。
- 所有像元窗口读取使用冻结强 ETag 和 `If-Match` Range 请求；未下载完整景。失败的部分读取及网络访问日志保留。
- test、历史 confirmation、ANGLE/AREA 像元未访问；未读取独立评价数据。两个组均标记 development-only；不声称独立确认或 clean reference。
- 冻结候选坐标来自既有 Phase I6R shortlist。协议中说明地表覆盖未独立核验；本轮没有读取 WorldCover 或其他土地覆盖栅格，因此不对站点类别作事实判断。

## 实现与验证

JR5 读取程序加入了 `read-q`、`screen-q`、`read-remaining` 子命令，并让已耗尽重试的 Q 组保留失败记录、继续处理其他独立组。针对该路径新增回归测试。`tests/test_phase_jr5_public_data.py` 与既有 `tests/test_phase_j_public_data.py` 共 24 项通过；`python -m py_compile scripts/phase_jr5_public_data.py` 通过。组级失败隔离没有改变窗口坐标、阈值、mask 语义或读取上限。

## 可复核产物

- 冻结协议：[JR5 V1](../../protocols/mmcanet_phase_j/jr5_public_geographic_extension_v1_20261207.json)
- 运行清单：[jr5_run_manifest.json](../../experiments/phase_jr5_public_development_20261207_v1/jr5_run_manifest.json)
- STAC 元数据选择：[metadata_discovery_manifest.json](../../experiments/phase_jr5_public_development_20261207_v1/metadata_discovery_manifest.json)
- 像素窗口冻结：[window_freeze.json](../../experiments/phase_jr5_public_development_20261207_v1/window_freeze.json)
- 窗口访问记录：[window_data_manifest.json](../../experiments/phase_jr5_public_development_20261207_v1/window_data_manifest.json)
- Q 筛查：[q_screen_summary.json](../../experiments/phase_jr5_public_development_20261207_v1/q_screen_summary.json)
- 网络预算与访问日志：[network_budget.json](../../experiments/phase_jr5_public_development_20261207_v1/network_budget.json)、[network_access.jsonl](../../experiments/phase_jr5_public_development_20261207_v1/network_access.jsonl)
- 官方数据说明：[DE Africa Sentinel-1 RTC 规格](https://docs.digitalearthafrica.org/en/latest/data_specs/Sentinel-1_specs.html)。
