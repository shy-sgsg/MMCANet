# Phase I6-R 实际数据获取报告

日期：2026-12-03。工作分支：`codex/phase-i6r-open-sar-data`。基线：`1c8fb34113a88c7a10f0fd81d8b51919dfc0e8ab`。

## 来源与序列

使用 Digital Earth Africa 官方公开 Sentinel-1 RTC S3 桶，匿名 HTTPS；未使用 Earthdata、ASF、Copernicus Data Space 凭据或签名 URL。选择规则和像素窗口在读取像元前冻结，协议 SHA-256 为 `d3ceeac579349ac56aa8a80409fb175edda9758d708a83e940464c84077160d9`。

| 顺序 | 日期 | item ID | 角色 |
|---:|---|---|---|
| 0 | 2023-01-04 | `S27E024_2023_01_04_0596F8` | input |
| 1 | 2023-02-09 | `S27E024_2023_02_09_05A895` | reference A |
| 2 | 2023-03-05 | `S27E024_2023_03_05_05B474` | reference B |
| 3 | 2023-04-10 | `S27E024_2023_04_10_05C62E` | reference A |
| 4 | 2023-05-16 | `S27E024_2023_05_16_05D750` | reference B |
| 5 | 2023-06-21 | `S27E024_2023_06_21_05E71B` | reference A |
| 6 | 2023-07-15 | `S27E024_2023_07_15_05F1DB` | reference B |
| 7 | 2023-08-20 | `S27E024_2023_08_20_0602B1` | reference A |
| 8 | 2023-09-25 | `S27E024_2023_09_25_06149D` | reference B |
| 9 | 2023-10-31 | `S27E024_2023_10_31_062694` | reference A |
| 10 | 2023-11-24 | `S27E024_2023_11_24_0632A3` | reference B |
| 11 | 2023-12-30 | `S27E024_2023_12_30_0644CD` | input |

共同网格为 EPSG:4326，5000×5000，0.0002°。冻结窗口行列偏移 `(4621,3522)`，大小 256×256，地理范围 `[24.7044,-26.9754,24.7556,-26.9242]`。所有期次没有 warp/resize。最终本地保存 48 个输入窗口 GeoTIFF（12 期 × VV/MASK/ANGLE/AREA）及 3 个统计派生 TIFF；四类资产均覆盖相同 12 个 item，且辅助资产检查了 CRS、仿射变换、尺寸与有限值。ANGLE 为 uint8，AREA 为 float32。辅助摘要见 [`auxiliary_qualification_v2.json`](../../experiments/phase_i6r_deafrica_20261203/auxiliary_qualification_v2.json)；每轮逐项获取记录在 `auxiliary_round2/3/4/acquired_windows.jsonl`。原始栅格没有纳入 Git。

## 传输和资源

- VV/MASK 的 HTTP 206 Range 响应体精确合计 36,555,112 字节；ANGLE/AREA 的辅助 Range 精确合计 32,964,608 字节，总成功栅格 Range 字节为 69,519,720。早期一次无 Range 200 GET 声明 Content-Length 78,994,593，但日志不能证明实际收取字节；账本按该上界计入。累计网络精确组件 76,660,378，下界 76,660,380，保守上界 157,817,659 字节，低于 1 GiB。该上界包含之前响应体长度不确定的请求。
- 首轮 4,927/5,400 秒；首轮截止时间仍为 2026-12-03 05:18:29 UTC，没有延长或重定义。之后的辅助栅格读取有独立补充冻结和各自日志。含 v3 资格输出的任务数据/运行持久化快照为 8,112,461 字节，低于 2 GiB；free-space 复核约 36.9 GB，高于 5 GiB 保留线。GPU 使用 0 秒。
- **补充轮时间偏差：** ANGLE/AREA v1 的 acquisition manifest 落盘于 05:40:22.895 UTC（截止 05:40:24 前约 1.1 秒），但最后一份 GDAL 日志 mtime 为 05:40:51.177 UTC，故该轮墙钟上限合规无法确认；ANGLE/AREA v2 的本地像元资格摘要于 05:57:46.572 UTC 写出，晚于 05:55:58.615 截止 107.957 秒。ANGLE 单次重试日志于 05:53:59.149 写出，早于 05:54:30.763 截止。以上均按原冻结时间披露，不事后重定义。主轮 90 分钟仍在上限内；补充轮超时/不确定性不改变资格失败结果。
- acquisition helper 将 HTTP 字节标为待 GDAL 日志计量；它本身不在单个 HTTP 响应流中强制累计字节上限。此次运行的字节合规性依据独立 GDAL Range 日志与资源账本事后逐轮核算；未来复用需先加带响应计量的外层预算守卫。该实现限制已列入独立审查跟进。
- 未读取 test/confirmation 图像、测量值或消费载荷。

VV/MASK 逐资产 ETag、来源、SHA-256、窗口见 [`acquired_windows.jsonl`](../../experiments/phase_i6r_deafrica_20261203/acquired_windows.jsonl)；ANGLE/AREA 记录位于辅助轮次目录。HTTP 账本见 [`cog_http_accounting.json`](../../experiments/phase_i6r_deafrica_20261203/cog_http_accounting.json) 与 [`auxiliary_http_accounting.json`](../../experiments/phase_i6r_deafrica_20261203/auxiliary_http_accounting.json)，总资源见 [`resource_ledger.json`](../../experiments/phase_i6r_deafrica_20261203/resource_ledger.json)。
