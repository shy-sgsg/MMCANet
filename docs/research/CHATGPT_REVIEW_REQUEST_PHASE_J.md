# Phase J 独立代码审查请求

## 审查目标

请独立审查 Phase J 第一轮实现与结果记录是否符合冻结协议、资源预算和证据边界。重点检查网络字节守卫、Range/ETag/截止时间/失败续记，角色冻结与跨轮次地理位置排除，统计方法与空间区块区间，Q 失败后的 fail-closed 行为，以及文档数字是否与 manifest/checkpoint 一致。

## 建议审查文件

- 数据获取：`scripts/phase_j_public_data.py`、`scripts/phase_j_cog.py`、`scripts/phase_j_catalog.py`、`scripts/phase_j_acquire_q.py`、`scripts/phase_j_acquire_ab_i.py`
- 统计与参考：`scripts/phase_j_statistics.py`、`scripts/phase_j_simulation.py`、`scripts/phase_j_q_analysis.py`、`scripts/phase_j_reference_analysis.py`、`scripts/phase_j_speckle_downsample.py`
- 协议：`protocols/mmcanet_phase_j/`
- 对应测试：`tests/test_phase_j_*.py`
- 结果：`experiments/phase_j_real_sar_reference_pilot_20261203/` 中的冻结、manifest、机器决策与小型汇总
- 报告：`docs/research/PHASE_J_*.md`

## 必须确认的边界

1. `q_analysis_v3.json` 的唯一通过组是开发组；其 A/B 参考资格因 ENL 门失败，不得解锁 J4。
2. V3 两个评价组 Q 阶段失败；V4 两个评价组各有一个 Q 日期超时，不能对不完整序列做资格分析。
3. V2/V3/V4 评价组 A/B/I 像素均未读取；不得报告恢复指标或最佳基线。
4. Phase I6-R 仍是 `NOT_QUALIFIED_FOR_CPU_PILOT`；研究总纲 v1.9、历史门槛、C2 与 C3-B 状态没有被此分支改写。
5. RTC 产品域结果不等于 SLC/定标真值，也不支持原生传感器空间分辨率翻倍主张。
6. CUDA 可用，但 Phase J 冻结 GPU 预算为 0 小时，实际使用也为 0。

## 需要报告的问题

- 是否发现影响正确性、数据隔离、统计解释或可复现性的阻断缺陷？请给出文件/行号、触发条件与最小修复建议。
- 自动采集和部分组失败处理是否足够清楚，是否会误把失败日期填充值纳入统计？
- 资格指标是否确实按地理组和 ROI 计算，是否存在将未显著当成等效或在评价侧调阈值的路径？
- 阶段报告、资源账本、哈希与决策 JSON 是否互相一致？
- 哪些检查因环境或外部状态未执行？

审查期间请勿运行训练或访问其他阶段的受保护数据。若发现需修改的缺陷，先说明对冻结结果的影响，不得覆盖历史 run。


## 独立审查结果与修正（2026-12-03）

独立审查确认 J0 V1 calibration/null holdout seeds 重叠，M3 原实现未按冻结协议 studentize；J3 成员 ROI 与共同有效率门未进入资格布尔逻辑；全无效 MASK 会被记成完整缓存。审查也指出 V2 Q 规则冻结晚于该轮首次像素读取，因此 V2 Q 输出降为探索性。

已新增 J0 V2 协议、seed 两两不交验证与逐 ROI studentized M3 实现；V1 数值保留但不再用于资格判断，V2 完整模拟尚未运行。已在 J3 覆盖门重算中显式检查冻结的 0.95/0.90 门槛，支持部分有效 ROI 的区块 ENL bootstrap，零有效 MASK 会阻止组被标为完整；定向测试和开发组 archive-only 重算通过。

仍未完成：完整 J0 V2 模拟；网络读取期间硬取消/总 deadline 的独立中断验证；先验 region 排除由冻结程序强制检查。未启动任何新数据请求。
