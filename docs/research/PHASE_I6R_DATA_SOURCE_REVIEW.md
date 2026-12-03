# Phase I6-R 公开 SAR 数据源审查

## 审查范围与当前判定

首选来源为 Digital Earth Africa（DE Africa）公开 Sentinel-1 RTC 数据。其 AWS Open Data Registry 标明 Sentinel-1 桶 `deafrica-sentinel-1` 位于 `af-south-1`，匿名访问不要求 AWS 账户，并列出 `s1_rtc` 产品及 STAC 入口。文档列出对象路径 `s1_rtc/<tile>/<year>/<month>/<day>/<datatake>/`，每个 tile 提供 STAC JSON 和 CARD4L XML 元数据。本地已通过匿名 HTTPS 实测到 STAC 根目录与 S3 清单；STAC 根目录指向的 `s1_rtc` collection 详情端点返回 200 状态但正文为 371 字节内部错误 HTML，故当前检索改用同一公开桶的 ListObjectsV2 与对象级 STAC/CARD4L 侧车。

截至本报告撰写时，已读取一个真实 STAC 元数据侧车和一个 CARD4L XML 侧车；尚未读取任何 SAR raster 像元。2023 年 `S27E024` 的 S3 清单有 736 个对象键、未截断，其中包含 92 个 acquisition metadata 文件。批量侧车查询仍在进行，最终候选数量、12 日期同轨资格、像元网格及数据内容尚未判定。

## 官方数据属性与许可证

- AWS Registry：产品为 Digital Earth Africa Sentinel-1 Radiometrically Terrain Corrected；Sentinel 数据可免费、完整、开放访问；匿名 S3 示例无需 AWS 账户。桶位于 `af-south-1`。
- DE Africa Sentinel-1 规格：产品为 IW 模式、C 波段、VV+VH 双极化，输出 `gamma-0` 辐射地形校正后向散射；规范文档报告输出网格为 EPSG:4326、0.0002° 网格间距。时间覆盖自 2018-01-01 起并按日更新。
- 规范数据类型：`vv`/`vh` 为 `float32` 线性后向散射强度，NoData 为 NaN；`mask` 为 `uint8`，0=NoData、1=Valid、2=无效（位于/靠近雷达阴影）；`area` 为归一化散射面积；`angle` 为局部入射角（度）。这些定义只适用于 DE Africa 产品，不能套用到 OPERA mask。
- 官方处理说明称产品由 Sinergise Sentinel Hub 使用 ESA Sentinel-1 GRD 与 Copernicus DEM 处理并进行 RTC。输出像元间距不是传感器真实分辨率。将产品称为单视原始 SAR 或把合成实验的 `L` 直接赋给本产品均无依据。
- 论文 *An Operational Analysis Ready Radar Backscatter Dataset for the African Continent* 描述了 GRD 输入、RTC、质量掩膜、角度和散射面积元数据；其结论不能替代本地版本和每景产品元数据检查。若正文对多视、重采样或滤波细节没有明确列出，本阶段不推断等效 looks，也不宣称“未经处理的原始 SAR”。

## 实测目录与侧车证据

- STAC 根目录 `https://explorer.digitalearth.africa/stac/`：匿名 HTTPS 返回 HTTP 200、`application/json`、19,161 字节；根目录的 child link 明确列出 `/collections/s1_rtc`。
- `/stac/collections/s1_rtc`：两次请求（含 `Accept: application/json`）均返回 HTTP 200、`text/html`、371 字节，正文标题为 “Server error / Internal error”。这证明 collection 详情路径本次不可用，不证明整个 STAC 服务或数据不可用。
- S3 ListObjectsV2 对 `s1_rtc/S27E024/2023/`：匿名 HTTP 200、XML、实测 209,725 字节、736 个对象键、`IsTruncated=false`。其中观察到的 asset 命名为 `VV.tif`、`MASK.tif`、`ANGLE.tif`、`AREA.tif`、`metadata.json`、`metadata.xml` 与 `userdata.json`。
- 示例 STAC item `S27E024_2023_01_04_0596F8`：`platform=sentinel-1a`、`sar:instrument_mode=IW`、`sar:polarizations=[VV,VH]`、`sat:orbit_state=ascending`、`sat:relative_orbit=14`、`proj:epsg=4326`、`odc:product=s1_rtc`。asset href 是匿名公开桶的 `s3://` 路径；item 暴露 `vv`、`mask`、`angle`、`area`、`vh` 与 CARD4L `metadata` asset。
- 该示例 CARD4L XML 记录了两个 source GRD `ProductID`，说明一个 RTC tile 可能由多个源 GRD 覆盖/拼接；来源清单须按产品 metadata 保存所有 ID，不能假设一景输出只对应一个源 GRD。示例元数据报告 `ProductColumnSpacing`/`ProductRowSpacing=2.0E-4`。
- 第一次元数据扫描的代码在排序字典记录时失败；该次只发出一个 S3 清单请求、无 sidecar 文件、无 raster 像元读取。因为失败程序未持久化该次响应体字节数，资源账本将其按冻结的 2 MiB 单请求上限保守计费。

## 科学适用性边界

本数据是 GRD 派生、经 RTC 和固定地理网格重采样的产品。其时间序列会受到地表含水量、植被、耕作、降雨、几何、轨道及处理误差影响。多时相平均只有在同平台、同相对轨道/方向、同覆盖网格、可靠掩膜、亚像元配准与稳定地物检查通过后，才可称作**低散斑统计近似参考**。不得称为无噪声真值，也不得因目录开放就直接认定满足 JDSR 的真实传感器超分任务。

一个固定 tile 的多日期序列只构成一个时序组，不等同于多个独立地理场景。DE Africa 位于非洲，与项目历史 Amieva 代表点不重叠，但项目历史 patch 的完整地理来源 crosswalk 未知；因此本阶段不宣称已证明与所有历史数据来源独立。Confirmation/test 与已消费评价组载荷均不参与本轮。

## 官方来源

- [AWS Open Data Registry：Digital Earth Africa Sentinel-1 RTC](https://registry.opendata.aws/deafrica-sentinel-1/)
- [DE Africa Sentinel-1 产品规格](https://docs.digitalearthafrica.org/en/latest/data_specs/Sentinel-1_specs.html)
- [DE Africa Direct Access（公开 S3、COG 与 STAC）](https://docs.digitalearthafrica.org/en/latest/platform_tools/direct_access.html)
- [Yuan 等，An Operational Analysis Ready Radar Backscatter Dataset for the African Continent，Remote Sensing 14(2), 351 (2022)](https://doi.org/10.3390/rs14020351)
- [DE Africa STAC 根目录](https://explorer.digitalearth.africa/stac/)

## 2026-12-03 实际窗口获取补记

按冻结协议从公开 S3 取得同一 tile、同一平台/轨道的 12 个时相，每个时相仅保存冻结的 256×256 VV 与 MASK 窗口，没有下载完整影像。所选组为 `S27E024`、`sentinel-1a`、IW、ascending、relative orbit 14；12 个日期覆盖 2023-01-04 至 2023-12-30。所用掩膜为 `MASK==1`，官方类别 0/1/2 含义见上方产品规格链接。

栅格读取验证了 EPSG:4326、5000×5000、0.0002° 网格、VV float32 与掩膜类别；窗口内 12 期均有 100% 有效像素，VV 零值比例为 0。0.0002° 是产品网格间距，不是物理传感器分辨率。时序组与地理场景仍只有一个，不能替代跨场景验证。

首个读取尝试暴露了本地写入模式错误；第二次读取在成功取回 Range 后遇到 Rasterio `filesize` 属性错误。两次失败证据均保留并计入账本。后续首轮 VV/MASK 读取使用 HEAD 与 HTTP 206 Range，成功窗口读取精确传输 36,555,112 字节。以下为首轮快照：累计网络保守上界 124,853,051/1,073,741,824；首个无 Range 的 HTTP 200 响应实际响应体大小无法从日志确认，因此按其 Content-Length 78,994,593 字节上界计费。后续 ANGLE/AREA 补充轮次后的累计值见下方补记。详见 [获取报告](PHASE_I6R_ACQUISITION_REPORT.md)、[HTTP 账本](../../experiments/phase_i6r_deafrica_20261203/cog_http_accounting.json)。

参考资格未通过 CPU pilot 前置门槛：最大线性时序趋势为 3.606（阈值 0.1），A/B 空间相关系数为 0.895（阈值 0.9）；无独立同质 ROI，ENL 门槛未判定。不能据此称数据已证明低散斑或 clean reference。

### ANGLE/AREA 辅助资产补记

后续分开的辅助预算轮次对同一冻结 12 个 item 取得了全部 12 期 ANGLE 与 AREA 窗口，没有改选 tile、时相或窗口。24 个窗口都与冻结网格一致，有限值比例为 1.0。ANGLE 为 uint8，AREA 为 float32。ANGLE 的像元时间范围均值为 0.01849、p95 为 0、最大为 1；AREA 对应为 0.02885、0.04771、0.27108。它们是辅助资产描述，不改变 VV/MASK 资格算法或 `NOT_QUALIFIED_FOR_CPU_PILOT` 结论。

累计网络统计更新为精确已计量组件 76,660,378 字节、下界 76,660,380 字节、保守上界 157,817,659 字节；上界低于首轮冻结的 1 GiB 资源限额。原首轮截止时间与预算未重定义，辅助轮次各自有补充协议。详见[获取报告](PHASE_I6R_ACQUISITION_REPORT.md)和资源账本。
