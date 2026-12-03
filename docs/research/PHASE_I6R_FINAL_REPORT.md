# Phase I6-R 最终报告

## 结论

已完成公开 SAR 来源审查、匿名窗口级获取和固定 2/5/5 统计参考资格审查。DEA Sentinel-1 RTC 提供了可获取的、GRD 派生的线性 VV/VH 表示；本轮只读取 12 个时相的 VV 与 MASK 冻结窗口。A/B 统计均值已经生成，但资格门槛未通过，因此不能称为已验证低散斑参考，也未启动 CPU pilot。项目既有 H1/H4 及 C2/B1 阶段状态不变。

## 关键证据

- 12 期统一平台、IW、升轨、relative orbit 14；每期输入/参考角色固定；24 个窗口资产与 A/B 派生 TIFF 保存在 `data/phase_i6r_deafrica_20261203/`。
- 共同覆盖 100%、稳定像素比例 98.90%、平移最大 0.035 px；A/B 均值差 1.42%、边位置 p95 1 px。
- 线性趋势最大 3.606，A/B 空间相关 0.895；ENL 无独立同质 ROI，门槛未测定。综合决定 `NOT_QUALIFIED_FOR_CPU_PILOT`。
- 成功 Range 响应 36,555,112 字节；累计上界 124,853,051 字节，低于 1 GiB；GPU 0 秒；test/confirmation 未访问。
- 定向测试 13 项通过，三个 Python 脚本 `py_compile` 通过。尚未执行完整项目回归或论文构建；不适用投稿准备结论。

详见 [数据源审查](PHASE_I6R_DATA_SOURCE_REVIEW.md)、[获取报告](PHASE_I6R_ACQUISITION_REPORT.md)、[参考资格](PHASE_I6R_REFERENCE_QUALIFICATION.md) 与 [Pilot 报告](PHASE_I6R_PILOT_REPORT.md)。

机器决定：[`phase_i6r_decision.json`](../../experiments/phase_i6r_deafrica_20261203/phase_i6r_decision.json)。权威数值报告为 [`reference_qualification_v2.json`](../../experiments/phase_i6r_deafrica_20261203/reference_qualification_v2.json)。
