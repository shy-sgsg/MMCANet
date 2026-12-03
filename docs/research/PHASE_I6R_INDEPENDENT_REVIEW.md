# Phase I6-R 独立代码审查记录

## 初审范围与结论

独立审查以分支 codex/phase-i6r-open-sar-data 相对基线 1c8fb34113a88c7a10f0fd81d8b51919dfc0e8ab 为范围。审查未读取栅格像素、未联网、未运行测试或 GPU 任务。未发现 Critical 项；审查结论为“修复后可合并”，即补齐若干 Important/Minor 项后再复核。

## 初审发现与处置

| 严重度 | 发现 | 当前处置 |
|---|---|---|
| Important | 冻结协议要求 ANGLE/AREA，但首轮只取得 VV/MASK。 | 已由独立补充轮次为相同冻结 12 期取得完整 24 个 ANGLE/AREA 窗口；无日期、区域或窗口替换。现有辅助摘要检查了网格和有限值。 |
| Important | GDAL 窗口读取代码未在传输过程中实施累计字节硬上限。 | 本次运行的 Range 字节逐轮计量，不确定响应按保守上界计费，合计上界低于冻结限额；代码层传输中止能力仍缺失，已在获取报告、风险和 D010 中如实列为未来复用前置条件，等待跟进审查判断是否阻断本分支交付。 |
| Important | 原资格入口写入路径与决策引用不一致，未绑定生成 TIFF 哈希，重复运行可能改写报告后失败。 | 资格入口新增输出目录/报告路径参数、写入前检查存在路径、独占创建输出，并在结果 JSON 中绑定 24 个输入与 3 个输出 TIFF 的 SHA-256、尺寸、shape、dtype、NoData。新规范报告为 reference_qualification_v3.json。 |
| Important | 原定向测试未覆盖 gate 结果或参考写入。 | 测试现覆盖 acquisition mocked-COG 路径、趋势失败阻断 pilot、ENL 未测语义、输出哈希、掩膜 nodata 和拒绝覆盖；本轮 17 项定向测试通过。 |
| Important | 空间/时间残差相关、亮结构及边缘宽度/梯度诊断缺失。 | 已在资格结果、参考报告、机器决策中显式列为未测；没有按默认通过解释，也没有根据像元结果调整门槛。 |
| Minor | 新增持久化字节字段与较新快照不一致。 | resource ledger 已按 data 与 run artifact 最新文件总量更新为 8,112,461 字节。 |
| Minor | 实施计划的参考脚本/测试/复核请求路径过期。 | 已修正为仓库实际交付路径。 |
| Minor | mocked COG 测试原先未断言传入的窗口偏移。 | 后续测试已对 col/row offset 与窗口大小作显式断言。 |
| Minor | auxiliary_qualification.json 是截断的无效 JSON。 | 保留为失败证据，不纳入提交；有效摘要为 auxiliary_qualification_v2.json。 |

## 初审未核验项

审查者未判定栅格像素数值、当前官方许可页面、运行测试/编译结果；这些项目由本地证据或后续独立审查补足。初审未读项目 test/confirmation 数据。

## 跟进

同一审查者完成只读 follow-up：初审主要问题已解决；本次一次性获取的保守总网络上界低于 1 GiB，因此传输中硬字节守卫缺失不阻断本次提交，但作为未来复用的必要前置条件。审查未重跑测试或编译，也未读像元。

跟进后再次核对本地落盘时间，发现需补记辅助轮墙钟偏差：ANGLE/AREA v1 acquisition manifest 在 05:40:24 截止前约 1.1 秒写出，但最后 GDAL 日志时间为 05:40:51，无法确认该轮严格按时结束；v2 辅助资格 JSON 在 05:55:58 截止后约 108 秒生成；单次 ANGLE 重试日志则在 05:54:30 截止前完成。以上偏差已同步到最终报告、机器决策和资源账本，不重定义 deadline。

**跟进结论：** 有条件可以提交一次性结果；不代表批准合并主分支。提交时排除原始 TIFF 与截断的 auxiliary_qualification.json。

## 后续描述性诊断补记

独立审查 v2 复核时确认共同有效像元亮点掩膜修正正确，同时指出入口未 fail-closed 校验 selected_series_freeze.json 的 SHA、12 期日期和 2/5/5 角色映射。当前序列 SHA 与资格报告一致，但原 v2 脚本未强制并未在输出记录此绑定。按新冻结协议已修复入口，另产出 supplemental_diagnostics_v3.json；v1/v2 文件保持不变并标为已取代。


## v3 最终跟进审查

- **结论：** v3 已修复序列绑定缺口，独立只读复核未发现阻断项。
- **核对：** 脚本在读取序列栅格前比对序列冻结 SHA 与资格报告 SHA，检查 12 期唯一升序日期、冻结 role indices 和实际 2/5/5 角色，并把序列 SHA、日期和角色计数写入 JSON。v2 的 common-valid 亮点定义保留；v3 协议、资格报告、序列、源文件和机器决策输出哈希相符。qualification 仍为 NOT_QUALIFIED_FOR_CPU_PILOT，pilot=false，gate/selection 未变。
- **次要建议：** 可再补充逆序/重复日期及角色映射错误的直接单测；实现已包含对应拒绝逻辑。本轮不扩展测试矩阵。
- **审查边界：** 审查者未读取栅格像元、联网或运行代码/测试；21 项定向测试与 py_compile 结果由主代理执行并留档。
