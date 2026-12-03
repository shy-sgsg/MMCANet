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

共同网格为 EPSG:4326，5000×5000，0.0002°。冻结窗口行列偏移 `(4621,3522)`，大小 256×256，地理范围 `[24.7044,-26.9754,24.7556,-26.9242]`。所有期次没有 warp/resize。最终保存 24 个输入窗口 GeoTIFF（VV/MASK）及 3 个统计派生 TIFF，共 27 个文件、3,285,162 字节；哈希在窗口 manifest 与资格 JSON 中。

## 传输和资源

- 成功窗口的 HTTP 206 Range 响应体精确合计 36,555,112 字节；GDAL 日志未发现无 Range GET。数据文件仅为窗口，不含完整场景。
- 两次失败读取已留日志。一条早期无 Range 200 GET 声明 Content-Length 78,994,593，但日志不能证明实际收取字节；账本按该上界计入。累计网络精确组件 43,695,770，下界 43,695,772，上界 124,853,051 字节，冻结上限 1 GiB。
- 栅格获取后可用磁盘 38,403,981,312 字节，高于 5 GiB 保留线。当前新增持久化快照约 4.7 MB，低于 2 GiB。GPU 使用 0 秒。
- 未读取 test/confirmation 图像、测量值或消费载荷。

逐资产 ETag、来源、SHA-256、窗口和接收字节数见 [`acquired_windows.jsonl`](../../experiments/phase_i6r_deafrica_20261203/acquired_windows.jsonl)；HTTP 账本见 [`cog_http_accounting.json`](../../experiments/phase_i6r_deafrica_20261203/cog_http_accounting.json)，总资源见 [`resource_ledger.json`](../../experiments/phase_i6r_deafrica_20261203/resource_ledger.json)。
