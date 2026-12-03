# Phase I 真实 SAR 有限 Pilot 结果

## 状态：未运行；I6 外部认证阻塞

本阶段没有本地 OPERA RTC-S1 栅格、有效像元掩膜、栅格网格记录或多时相参考，因此没有运行 Bicubic、Lee+Bicubic、EDSR、损失候选、条件模型或 SSDC-Net 的真实 SAR 推理和评价。没有 PSNR、SSIM、ENL、边缘、亮结构或参考稳定性结果可报告。

这是明确的外部认证阻塞，不是模型结果。2026-12-03 用户回复目前暂时无法配置 Earthdata 或 Copernicus Data Space 认证。OPERA 检索已形成 Amieva 代表点 12 景以及 5 个查询 AOI × 12 景的 60 个具体目录候选；60 景只对应 5 个候选时序，尚非独立地理组。无凭据 ASF 下载请求链没有取回栅格；Copernicus IW/SM 已匹配 10 个论文 SM 产品并生成元数据级配对候选，但匿名 1 字节 Range GET 返回 HTTP 401 `Token not found`。这些状态不证明用户登录状态、许可已获批或候选影像不存在。逐产品、尺寸、访问探测和限定见[真实 SAR 获取记录](PHASE_I_REAL_SAR_DATA_ACQUISITION.md)、`experiments/phase_i_structure_speckle_20261202_run02/i6_metadata_try01_download_attempt.json`、`evidence/i6_noauth_download_attempts_20261203.json` 与 `evidence/i6_copernicus_iw_sm_download_probe_v2.json`。Earthdata 与 CDSE 是两套独立授权。

本次只检查相关认证变量名是否存在及 `.netrc` 主机名；未发现 Earthdata/CDSE 凭证，且没有输出任何凭证值。官方资料确认 OPERA AWS bucket 为受控访问、ASF S3 临时凭证需要 Earthdata 认证，CDSE 产品下载需要 token；没有免认证下载路径可继续尝试。详见[认证状态复核](PHASE_I_REAL_SAR_DATA_ACQUISITION.md#2026-12-03-本机认证状态复核)。

已实现 GDAL 头信息/网格/值摘要检查函数，并以合成 GeoTIFF fixture 完成 3 项定向测试；测试结果只证明检查代码可运行。GeoTIFF 物理单位、mask 编码、实际配准、时序稳定性和参考质量仍未验证，因为当前没有真实栅格。

截至 2026-12-03，真实产品下载、栅格资格审查、footprint/source-group crosswalk、36/12/12 划分、多时相分半参考和任何真实 SAR 推理均未执行。I6 状态为 `BLOCKED_EXTERNAL_AUTH`；这不是负的恢复质量结果，也不能用合成 Screen 代替。

## 获得授权后的最小执行顺序

1. 重新尝试下载冻结候选中的 VV 与 mask，并保存每个文件的字节数及 SHA-256。
2. 读取 GeoTIFF CRS、仿射网格、尺寸、数据类型、NoData、gamma0 单位元数据和质量掩膜；检查 VV 与 mask 完全同网格。
3. 先对一个候选 burst 时间序列检查配准、有效覆盖和时间稳定性；按 acquisition 日期固定输入/参考成员，不允许输入参与参考融合。
4. 生成均值、稳健融合和分半参考，比较边缘/亮结构变化；不得仅凭 ENL 增大判定参考有效。
5. 只有网格与参考检查通过后，才在新的唯一目录运行 Bicubic 与训练充分的 EDSR 描述性 pilot；报告仅限于该 burst 时间序列。

截至本报告，以上步骤均未执行。不得将其写成真实数据结果、定量证据或跨地理泛化结论。
