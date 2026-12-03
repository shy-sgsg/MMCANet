# Phase I6-R 最终报告

## 结论

已完成公开 SAR 来源审查、匿名窗口级获取和固定 2/5/5 统计参考资格审查。DEA Sentinel-1 RTC 提供了可获取的、GRD 派生的线性 VV/VH 表示；本轮对同一 12 日期序列取得 VV、MASK、ANGLE、AREA 共 48 个冻结窗口。Earthdata/CDSE 凭据当前未配置，但本轮匿名 DE Africa 来源无需它们。A/B 统计均值已经生成，资格门槛未通过，因此不能称为已验证低散斑参考，也未启动 CPU pilot。即使 CUDA 可见也不改变数据资格门；项目既有 H1/H4 及 C2/B1 阶段状态不变。

## 关键证据

- 12 期统一平台、IW、升轨、relative orbit 14；每期输入/参考角色固定；48 个 VV/MASK/ANGLE/AREA 窗口与 3 个 A/B/稳定掩膜派生 TIFF 保存在 `data/phase_i6r_deafrica_20261203/`。
- 共同覆盖 100%、稳定像素比例 98.90%、平移最大 0.035 px；A/B 均值差 1.42%、边位置 p95 1 px。
- 线性趋势最大 3.606，A/B 空间相关 0.895；ENL 无独立同质 ROI，门槛未测定。综合决定 `NOT_QUALIFIED_FOR_CPU_PILOT`。
- VV/MASK 与 ANGLE/AREA 成功 Range 响应共 69,519,720 字节；累计精确组件 76,660,378、保守上界 157,817,659 字节，低于 1 GiB。总新增数据/运行快照 8,152,157 字节；GPU 0 秒；test/confirmation 未访问。首轮 4,927/5,400 秒符合首轮预算，但辅助 v1 的日志最终写入时间有 27 秒偏晚、v2 的本地资格摘要超出 480 秒轮次上限约 108 秒；准确证据和不确定性见资源账本，未重定义截止时间。
- 资格门仍因时序趋势最大 3.606（阈值 0.1）与 A/B 相关 0.8947（阈值 0.9）失败；独立同质 ROI ENL 与 edge width 仍未测。CPU pilot 未运行。
- 非门槛补充诊断 v3 使用 65,536 个共同有效像元（其中 64,812 个共同稳定像元）：去趋势相邻时相残差相关为 −0.0842；3×3 高通残差 lag-1 相关中位数为横向 0.2933、纵向 0.1348，但该量混合地物纹理与斑点，不能解释为纯 speckle。按全部共同有效像元上两个输入的 pooled p99.9 定义 94 个亮结构像元；输入峰值/积分和为 17.359/20.968 与 287.285/349.565，参考 A/B 峰值为 19.106/16.315、积分和为 281.301/293.643。边缘并集上的梯度中位数相对差为 1.53%。这些描述量不改变资格门。完整结果见 [supplemental_diagnostics_v3.json](../../experiments/phase_i6r_deafrica_20261203/supplemental_diagnostics_v3.json)。v1 的亮点掩膜限于稳定像元；v2 未绑定序列清单哈希，均保留为已取代记录。
- v3 修正后 21 项 Phase I6-R 定向测试通过，全部 4 个脚本与 4 个测试文件通过 `py_compile`。新增 mocked COG 测试覆盖 `acquire_windows` 冻结窗口偏移；4 项补充诊断测试覆盖已知时序残差相关、亮结构掩膜及冻结序列 SHA/日期/角色校验。直接文件入口曾因包导入路径失败，改用模块入口后成功。尚未执行完整项目回归或论文构建；不适用投稿准备结论。

详见 [数据源审查](PHASE_I6R_DATA_SOURCE_REVIEW.md)、[获取报告](PHASE_I6R_ACQUISITION_REPORT.md)、[参考资格](PHASE_I6R_REFERENCE_QUALIFICATION.md) 与 [Pilot 报告](PHASE_I6R_PILOT_REPORT.md)。

独立审查及跟进见[审查记录](PHASE_I6R_INDEPENDENT_REVIEW.md)。v3 最终只读跟进未发现阻断项；审查者未读取栅格或重跑测试。获取 helper 传输中硬字节限制仍是未来复用前置条件。本报告披露的补充轮时间偏差保留为本次协议偏离。v3 交付已快进推送至隔离分支 codex/phase-i6r-open-sar-data；交付推送后 origin 远端 SHA 与本地一致，为 fc59d90efeaad58e1428685d5d4cc9d9a871f90a。最终发布核验见 D014。

机器决定：[`phase_i6r_decision.json`](../../experiments/phase_i6r_deafrica_20261203/phase_i6r_decision.json)。权威数值报告为 [`reference_qualification_v3.json`](../../experiments/phase_i6r_deafrica_20261203/reference_qualification_v3.json)，生成参考 TIFF 哈希列于报告中。旧 v1/v2 记录保留。

审查后的交付已快进推送到隔离分支 codex/phase-i6r-open-sar-data；发布时远端 origin 的 ls-remote SHA 与本地 HEAD 一致。发布过程与时间偏差见 D011 和资源账本。
