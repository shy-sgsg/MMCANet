# Phase I 真实 SAR 数据检索与获取记录

## 状态

**元数据检索已完成；真实栅格获取与资格检查仍受认证/访问链阻塞；I6 pilot 未通过资格门。** 截至 2026-12-03，用户报告当前暂时无法配置 Earthdata 与 Copernicus Data Space 两类认证。本记录不把候选产品、CMR 在线标记或一次 HTTP 状态写成已获取数据。

### 2026-12-03 本机认证状态复核

为排查是否已有可用本机凭证，只检查了相关环境变量名是否设置，以及 `/home/shy/.netrc` 中的服务主机名；没有输出账号、密码或 token 值。检查到的 `.netrc` 只有 `api.wandb.ai`，未发现 Earthdata 或 Copernicus Data Space 主机项，相关已检查环境变量也均未设置。这只说明当前检查的本机位置未发现这两类凭证，不代表用户在其他设备或服务端没有账户。

官方 AWS Registry 将 OPERA RTC-S1 S3 bucket 标为 `Controlled Access`，并指向 ASF S3 凭证说明；ASF `/s3credentials` 需要 Earthdata Bearer/JWT 认证，未认证请求会被重定向至 Earthdata Login。因此，本机不能通过匿名 S3 读取绕过 Earthdata 登录。Copernicus 官方 OData 说明产品下载必须携带授权 token。本次没有再次发起数据下载请求，I6 继续保持 `BLOCKED_EXTERNAL_AUTH`。[OPERA AWS Registry](https://registry.opendata.aws/nasa-operal2rtc-s1v1/)、[ASF S3 凭证与认证要求](https://cumulus.asf.alaska.edu/s3credentialsREADME)、[Copernicus OData 下载认证要求](https://documentation.dataspace.copernicus.eu/APIs/OData.html#product-download)

## OPERA RTC-S1 检索

使用 ASF Search API 检索 NASA OPERA RTC-S1 V1。查询点为 Amieva（Sames）代表坐标 `(-5.129049, 43.269661)`，它只是一个代表点，不是行政区边界。检索时间窗为 2023-01-01 至 2024-01-01，burst 为 `T154-329451-IW2`，并在检查影像前按采集时间均匀选取 12 个日期。

ASF 返回 32 条产品记录、30 个不同采集时间；选出的 12 个日期覆盖 2023-01-02 至 2023-12-28。12 项均匹配 Sentinel-1A、IW2 burst、相对轨道 154、降轨及 VV/VH 极化。每项均有 CMR 匹配，CMR 元数据报告 `online_access_flag=true`，单产品估计大小合计约 171.50 MB。12 次观测共享同一 burst 和地理覆盖，因此是一个时间序列组，不是 12 个独立地理场景。

### 2026-12-03 扩展 OPERA 元数据候选

在 Amieva 代表点检索之外，对 Houston、Yakima、Oregon、Mojave、Delaware 五个窄 AOI 执行了 ASF Search API 元数据检索，时间窗为 2023-04-14 至 2026-12-03，`dataset=OPERA-S1`、`processingLevel=RTC`、`polarization=VV`，每个 AOI 的 `maxResults=500`。在返回元数据内，按 burst、Sentinel-1A、相对轨道及飞行方向分组，选取 5 个有重复观测的时序候选；每组从排序后的采集时间中均匀选择 12 景，共 60 个具体产品。产品名、采集时间、footprint、极化、ASF 下载 URL、CMR ID、CMR 在线标记与目录大小均保存在 [候选 JSON v2](../../experiments/phase_i_structure_speckle_20261202_run02/evidence/i6_opera_aoi_candidates_20261203_v2.json)（SHA-256 `6773ea52318b6c6dbd2a897235da072f584918abfe915fe6dffc83284f5dbc37`）和 [候选 CSV v2](../../experiments/phase_i_structure_speckle_20261202_run02/evidence/i6_opera_aoi_candidates_20261203_v2.csv)（SHA-256 `78deff7543abae86bc5da1d5ad24f53284998c0a7f154ddea742982c8d5b60a1`）。60/60 条产品元数据有唯一 CMR 匹配，`online_access_flag=true`；CMR `granule_size` 在 12.36–14.45 MB 之间，平均约 13.50 MB，合计约 809.83 MB。这些只是目录估计，不是本地字节数，也不是单层 VV/mask 大小。

五组分别为 Houston `T143_305905_IW1`（98 个返回的 S1A 采集时间）、Yakima `T115_245660_IW2`（94）、Oregon `T115_245677_IW3`（79）、Mojave `T173_370310_IW3`（62）、Delaware `T106_225762_IW2`（96）。Oregon 和 Mojave 查询各达到 500 条返回上限，候选总数可能被截断。五个标签只是元数据查询 AOI 名称，不是通过栅格核验的地表类别；五个时序候选不等于目标的 60 个独立地理场景组，真实 footprint overlap、地理独立性、land cover、像元网格和时间稳定性均未验证。此次选择只基于元数据，未查看影像。

OPERA RTC-S1 是从 Sentinel-1 IW SLC 生成的辐射地形校正产品，提供 gamma-naught 后向散射和 30 m 网格间距；网格间距不能解释为独立空间分辨率。官方产品说明列出每极化的单波段 32-bit float COG 及含 layover/shadow 信息的掩膜；AWS Registry 当前列出 CC BY 4.0。AWS Registry 同时把对应 S3 bucket 标为 **Controlled Access**，因此不能按匿名公共 bucket 直接读取。ASF 另提供需要 Earthdata 登录的临时 S3 凭证；官方说明这些凭证约一小时过期且受 AWS 同区域请求条件限制。本轮采用 ASF HTTPS 产品链接尝试下载，没有改走 S3 临时凭证流程。实际栅格头、单位元数据、像元网格、掩膜比例和实际文件大小仍未通过本地读取验证。[OPERA AWS 数据集说明与许可](https://registry.opendata.aws/nasa-operal2rtc-s1v1/)、[ASF OPERA RTC-S1 产品指南](https://hyp3-docs.asf.alaska.edu/hyp3-docs/guides/opera_rtc_product_guide/)、[ASF S3 凭证说明](https://cumulus.asf.alaska.edu/s3credentialsREADME)

候选清单保存在：

- [首轮候选 JSON](../../experiments/phase_i_structure_speckle_20261202_run01/data/real_sar_metadata/opera_t154_2023_candidates.json)（SHA-256 `96433cc0e6e8e3c6e3461fd32c6c0bb9ab231811e47d5ba923688a6bb9305c67`）
- [首轮候选 CSV](../../experiments/phase_i_structure_speckle_20261202_run01/data/real_sar_metadata/opera_t154_2023_candidates.csv)（SHA-256 `ff87b0dc1da100857805dc2c676912fab07b6d364a1c038a92926d045bb0b9ba`）
- [独立下载尝试候选 JSON](../../experiments/phase_i_structure_speckle_20261202_run02/i6_metadata_try01.json)（包含本次尝试时重新取得的 ASF/CMR 元数据）
- [下载尝试逐文件记录](../../experiments/phase_i_structure_speckle_20261202_run02/i6_metadata_try01_download_attempt.json)（SHA-256 `bebc8318f356636486f9889dfafe6525796d37bfdab8a69a42b1f19e0d124992`）
- [无凭据直接访问探测](../../experiments/phase_i_structure_speckle_20261202_run02/evidence/i6_direct_raster_access_probe_v1.json)：HTTP HEAD 返回 403。

I6 代码提供 `inspect_opera_geotiffs()`：使用 GDAL 检查 VV/mask 是否为可读单波段、同 CRS/仿射网格，并记录文件哈希、NoData、值域、分位数和 mask 原始值频数。下载清单解析器现同时读取 ASF 产品 `opera.additionalUrls` 中的 Cumulus COG 链接和 CMR 官方链接，并仅接受 HTTPS ASF 主机。新增回归测试先以 `TypeError` 失败，再通过；[GeoTIFF qualification 测试记录](../../experiments/phase_i_structure_speckle_20261202_run02/evidence/i6_geotiff_qualification_red_green_v1.json)（SHA-256 `cbfcf4b072e88164f42fdd9ba92f13d4a929ab9c0b81166bb432d0d1c7a3fcd8`）是先前合成 16×16 fixture 的测试证据，不是对 OPERA 产品的资格结论。单位、实际产品 mask 编码、像素配准、时序稳定性和 pilot 资格仍未验证。后续定向验证使用 AISAR 环境；`PROJ_LIB=/usr/share/proj` 用于本机 PROJ 数据库解析， loopback 下载 mock 测试需在允许本地绑定的环境运行。

2026-12-02 的原下载器请求使用 `requests.Session()`，ASF 产品 URL 重定向到 `urs.earthdata.nasa.gov` 后返回 HTTP 401 `HTTP Basic: Access denied.`。`requests` 可能读取本机 netrc，但该次逐文件记录没有记载是否实际发送 Authorization，因此不能称为已证实的匿名请求，也不能据此判定用户登录失败或具体的 Earthdata 账户状态。ASF 官方排障页列出缺失/无效凭据及 Study Area/EULA 状态等可能检查项。[ASF 401 排障说明](https://docs.asf.alaska.edu/api/troubleshooting/)

2026-12-03 另用 `curl --netrc-file /dev/null`、不提供 Authorization/token，对 ASF 元数据列出的 Cumulus VV URL 发起跟随重定向的 GET；另对一个构造的 Data Pool 替代路径及先前一次性 HEAD 观测对应的 S1D 产品再次 GET。三次最终状态分别为 401、404、401，均写入 0 字节；最终响应主机、重定向次数及 Location 链未记录。[无凭据下载尝试记录](../../experiments/phase_i_structure_speckle_20261202_run02/evidence/i6_noauth_download_attempts_20261203.json)。因此可报告的是这些无凭据请求链没有取回栅格；404 只适用于那个构造路径，不能作为认证结论或数据不存在的证据。会话摘要曾记录 S1D 一次 HEAD 返回 200，但没有保留响应头文件，后续 GET 未复现为可下载栅格；该 HEAD 不计为数据获取成功。没有尝试 S3 凭证或其他认证绕行。目标目录无栅格文件，mask 和 HDF5 文件没有请求。

### 用户侧认证步骤

需要在本机完成以下操作；不要把密码、token 或 `.netrc` 内容发到聊天或提交到 Git：

1. 登录 Earthdata Login，确认账号已激活且 Profile 中 Study Area 已选择。
2. 在 Earthdata Login 的 **Applications → Authorized Apps** 中使用 **Approve More Applications**，搜索并授权 ASF 下载应用；也可以在 ASF 登录跳转页出现授权请求时直接批准。[Earthdata 应用预授权说明](https://urs.earthdata.nasa.gov/documentation/for_users/how_to_preauth_app)
3. 在 `~/.netrc` 中保留现有条目，并追加以下三行，替换为真实 Earthdata 登录名和密码：

   ```text
   machine urs.earthdata.nasa.gov
     login <Earthdata 用户名>
     password <Earthdata 密码>
   ```

4. 执行 `chmod 600 ~/.netrc`。Earthdata 官方命令行流程使用 `urs.earthdata.nasa.gov` 的 `.netrc` 条目，并要求预先授权对应应用。[Earthdata curl/wget 说明](https://urs.earthdata.nasa.gov/documentation/for_users/data_access/curl_and_wget)
5. 完成后告知“已配置”。我会重新运行下载，并先核对下载结果 JSON；认证通过后再读取栅格头并开始单组资格检查。

若改用 AWS S3 直接访问，不要把 ASF 临时凭证写入 `.netrc` 或提交到仓库；它们是短时 STS 凭证，且官方文档指出需要从 AWS 同区域资源发起请求。[ASF 临时 S3 凭证限制](https://cumulus.asf.alaska.edu/s3credentialsREADME)

OPERA 下载器与 GeoTIFF qualification 实现位于 [`phase_i_real_sar.py`](../../experiments/phase_i_structure_speckle_20261202_code/phase_i_real_sar.py)；收到本地可用凭证后，仍需实际下载并对真实 VV/mask 文件运行检查器。当前没有真实栅格检查输出。

### Copernicus Data Space（IW/SM SLC）认证步骤

此路线的授权与 Earthdata Login 分开。Copernicus 官方 OData 文档要求产品下载请求携带 CDSE access token；官方 token endpoint 为 `https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token`，客户端 ID 为 `cdse-public`。[CDSE OData 授权和下载说明](https://documentation.dataspace.copernicus.eu/APIs/OData.html#product-download)

1. 在 [Copernicus Data Space](https://dataspace.copernicus.eu/) 创建并验证账号。
2. 按官方文档在本机申请 access token；账号密码和返回的 access/refresh token 都不要发到聊天、日志或 Git。
3. 将 token 通过本机安全的短时环境配置交给后续下载进程。不要把 token 写入仓库配置或命令记录。
4. 配置后只需告知“CDSE token 已配置”，我会先做一个无内容泄漏的 Range/小文件访问验证，再按 15 GiB 上限下载一对候选。

截至当前，1 字节 Range 请求已实测返回 `401 Token not found`；还没有 CDSE token 下载器连接到该本地凭证，因此不能报告任何 SLC 下载成功。

## IW/SM 元数据配对检索

使用 Copernicus Data Space 官方 OData 产品目录开展检索。第一次检索把 SM 的 `productType` 错写为 `SM_SLC__1S`。对论文 Table 2 的一个 SM 产品精确查询后，官方属性显示其 `operationalMode=SM`、`productType=S4_SLC__1S`；SM 的 `productType` 编码包含波束号。因此，旧结果中的“0 个 SM”无效，旧 JSON 作为失败查询证据保留，不能继续引用该零值。IW 的 `IW_SLC__1S` 条件仍适用于本次 IW 过滤。官方 OData 支持用属性、时间和地理相交条件筛选产品。[Copernicus OData 文档](https://documentation.dataspace.copernicus.eu/APIs/OData.html)

修正后的代表点复查使用 `operationalMode=SM`、同一代表点和 2014–2026 年 13 个年度窗口，所有请求成功，结果为 0 个相交 SM 产品。该结论只适用于 `(-5.129049, 43.269661)` 代表点，不是全球无 SM 的结论。机器查询及逐年结果见 [代表点 SM 查询 v3 JSON](../../experiments/phase_i_structure_speckle_20261202_run02/evidence/i6_copernicus_amieva_point_sm_metadata_2014_2026_v3.json)（SHA-256 `46768f37e46d49309535cb584032dc536555e26ad947a4d6d46485187bc994f5`）。`v2` 中的 13 个 HTTP 400 是错误 POINT 字面量的失败记录，保留但不作为数据结论。

随后将 Amieva 等论文 Table 2 的全部 10 个 SM SLC 文件名逐项与官方 OData 精确匹配，10 项均找到唯一产品 ID、时间、footprint、在线状态和 `ContentLength`。按预先写明的操作规则，对每个 SM footprint 查询升轨、VV+VH、IW SLC；只保留与 SM footprint 相交、采集开始时间在 ±14 天内的候选，再按绝对时间差排序。10 个 SM 产品均至少找到 3 个 IW 元数据候选。完整原始查询、属性、footprint、尺寸和前 10 个 IW 候选见 [IW/SM 配对 JSON](../../experiments/phase_i_structure_speckle_20261202_run02/evidence/i6_amieva_iw_sm_candidate_pairs_v2.json)（SHA-256 `a5a654c6700bb43a4898e5eca8a1809a1dbc37ed4da14029e00290cf69f3ba2a`）及 [配对 CSV](../../experiments/phase_i_structure_speckle_20261202_run02/evidence/i6_amieva_iw_sm_candidate_pairs_v2.csv)（SHA-256 `dff856f39b735f33bcf4d08bd5d4bbf3fcb065e30208e15c2f81b7a3ddfdf1fe`）。表中这些是我们按 OData footprint 与时间规则得到的候选，不是论文未披露的原始配对，也不是已验证的同地像素配准结果。论文 Table 2 给出的 Δt 是“与已选 IW 数据时间最近的 SM”，不等同于本次对全目录执行的最近候选搜索；两者不完全一致。

例如，按当前目录规则筛到的一对 SM/IW 产品 `S1B_S4_SLC__1SDV_20170124T170703_20170124T170714_003993_006E40_5CC7.SAFE` 与 `S1A_IW_SLC__1SDV_20170123T171604_20170123T171632_014962_0186C5_6CD5.SAFE`，OData `ContentLength` 合计 `11,137,131,359` 字节（约 11.14 GB），低于本轮 15 GiB 下载上限；但二者平台/相对轨道信息不同，不能只凭 footprint 与日期认定为可训练配对。官方下载端点只请求 1 字节 Range 且不发送 Authorization 时，两个产品均返回 HTTP 401、`DAT-ZIP-604: Token not found`；未读取产品内容、未下载栅格。HEAD 返回 405，仅说明该端点不支持 HEAD。逐项记录见 [匿名 Range 探测 v2](../../experiments/phase_i_structure_speckle_20261202_run02/evidence/i6_copernicus_iw_sm_download_probe_v2.json)（SHA-256 `289776b8c1517760a522a51538460602ba0da3f51b1e30cba043b4f6b322a404`）。CDSE 官方说明产品下载需要授权 token。[CDSE OData 产品下载说明](https://documentation.dataspace.copernicus.eu/APIs/OData.html#product-download)

目前获得的是可复核的候选清单和元数据级配对，不是实际获取的 SLC。要继续这一条路线，需要用户在本地配置 Copernicus Data Space 账号及短时访问 token；不要在聊天或 Git 中提供凭证。候选即使下载成功，也仍须读取并验证影像覆盖、公共区域、像素网格、成像几何和配准，才能称为合格配对。

## 来源分组与独立性边界

- OPERA 的 12 个时间点属于同一 burst、同一相对轨道和同一代表区域，最多可构成一个候选时间序列组。
- 代表点相交不能替代实际 footprint 几何、边界缓冲和有效像元检查。
- 没有读取 SAR 栅格、历史 test 图像或历史 confirmation 图像；没有建立 train/development/final 地理分组。
- 本地历史 patch 的可核验地理来源 crosswalk 不完整，因此尚不能证明这些产品与历史样本在地理上独立。
- 尚未拆分参考成员与输入成员，不能构造多时相低散斑近似参考。

## 当前判定

| 检查项 | 状态 | 依据 |
|---|---|---|
| ASF/CMR 候选元数据 | 已完成（探索性） | Amieva 12 景；另有 5 个 AOI × 12 景的 60 个具体产品，60/60 CMR 匹配；仅 5 个时序候选，不是 60 个独立地理组 |
| Earthdata 栅格下载 | 阻塞/未验证授权成功 | 12-02 downloader 最终 HTTP 401（是否发送 netrc 凭据未记录）；12-03 明确无凭据请求链 401/404/401，0 字节；无栅格落盘 |
| OPERA 产品栅格头和网格 | 未验证 | 没有本地 GeoTIFF |
| 60 个独立地理场景组 | 未达到 | 仅 5 个元数据时序候选；实际 footprint、分组独立性及 land cover 未核验 |
| 36/12/12 来源组划分 | 未执行 | 缺少足量可核验地理来源 |
| 多时相参考 | 未执行 | 没有本地 acquisition 栅格及分半参考 |
| Amieva 代表点 SM | 未找到 | 2014–2026 年 13 个正确 `operationalMode=SM` 年度查询均成功，点位相交数为 0 |
| 论文 SM 产品元数据 | 已核实 | 10/10 个 Table 2 产品在 OData 精确匹配 |
| 论文候选 IW/SM 配对 | 元数据级候选 | 10/10 有 footprint 相交的升轨 VV+VH IW SLC 候选；不等于原论文配对或像素配准 |
| Copernicus SLC 下载 | 阻塞 | 匿名 1 字节 Range GET 返回 HTTP 401 `Token not found`；需要 CDSE token |
| 真实 SAR pilot | 未通过资格门/未运行 | 输入栅格、mask、共同网格及独立多时相参考均未获取/验证 |
