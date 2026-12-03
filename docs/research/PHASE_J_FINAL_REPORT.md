# Phase J 第一轮最终报告

## 阶段结论

Phase J 第一轮完成了公开 RTC 时序检索与冻结、Q 组窗口读取、一个开发组的独立 A/B 参考分析，以及存储清理。独立审查随后发现 J0 V1 的校准与 null holdout 随机种子重叠，且 M3 实现没有执行协议要求的 studentization；因此 V1 的独立留出误拒率、检出率和相关门槛结论均作废，原始输出保留供审计。J0 V2 已冻结但未运行。J3 补齐覆盖率门后，S23E015 仍因 ENL 门失败；没有独立评价组通过完整资格，J4 未启动。Phase I6-R 历史 gate 和研究总纲 v1.9 均不变。

本阶段决策为 **REFINE**：原趋势门槛不适用，当前新统计规则尚未通过误拒绝校准，参考 ENL 门也未由开发组满足；先改进资格检验、数据获取完整性与可用来源，再开展新的独立 pilot。

## 对十二个问题的回答

1. **原趋势指标是否具有合理误拒绝率？** 尚无有效的独立留出判断。V1 的 M0 数值来自与校准集重叠的 null seeds，只能作为历史模拟输出，不能支撑误拒率结论；V2 尚未运行。
2. **哪种新变化统计方法表现最好？** 当前没有可用于方法筛选的有效 J0 结论。V1 报告的 M1–M3 误拒率/检出率和排序因 null seed 重叠及 M3 统计定义不符而作废；V2 协议冻结，完整模拟未运行。
3. **实际取得多少独立地理组及真实观测？** 三轮共冻结 11 个新候选位置（3 个开发、8 个评价）。读回 75 个完整 Q VV/MASK 窗口，另有 V3 开发组 A8/B8/I2 共 18 个完整窗口；合计 93 个完整窗口记录。3 个 Q 日期超时（V2 1 个、V4 2 个）。11 组中只有一个开发组通过 Q 门；独立评价组完整资格通过数为 0。
4. **真实 RTC 散斑与合成 Gamma 散斑有什么差异？** V2 读取规则冻结晚于首次像素读取，其 Q 空间相关结果降为探索性描述，不作资格证据。V3 Q 稳定开发组的 lag-1 空间相关约为行 0.569、列 0.605；独立同分布 Gamma 模拟没有相应空间相关。该差异可能混合多视处理、重采样、滤波和亚像元纹理，不能只由 ENL 反推传感器视数或物理噪声模型。
5. **多时相参考降低了多少噪声？** V3 归档的 A/B 4/8 期 ENL 增益点估计为 1.230–1.498；8 期估计均未达到预登记 1.5 门。V4 覆盖门重算确认每成员 ROI 有效比例为 1.0、稳定支持上的共同有效比例为 1.0；S23E015 仍因 ENL 门失败。
6. **增加参考成员是否改善质量？** 在该组的六个 ROI×参考比较中，8 期 ENL 增益点估计均高于 4 期，增幅为 0.011–0.096；仍未达到 1.5。只有一个开发地理组，不能外推为跨区域收益。
7. **双参考不确定性估计是否可靠？** 仅在已知真值模拟中的独立、无偏参考条件下，交叉参考误差均值近似无偏。共享随机误差会使估计偏高，共同系统偏差会使估计偏低；真实 A/B 条件独立、无偏与同场景假设未验证。真实数据上不称其为已校准不确定性或已知真实 MSE；R2 GLS 因 Q 残差平均两两相关为 −0.196，按冻结规则不可用。
8. **是否至少获得一个合格的新参考？** 没有。一个开发组通过 Q，但完整参考 ENL 门失败；独立评价组为 0 个完整合格组。
9. **是否完成真实 SAR 产品域联合恢复 pilot？** 否。冻结激活条件未满足，没有运行推理或评价。
10. **哪种基线表现最好、主要问题是什么？** 无结果。B0–B4 均未运行，故不对 bicubic、Lee、SAR2SAR 或 EDSR 排名；没有把开发参考分析当成恢复基线比较。
11. **下一阶段模型应重点解决什么？** 先解决可信参考及其不确定性，再以普通残差 CNN 为 SAR 主干，研究训练侧 Q 统计条件化、独立参考可信度加权、边缘/亮结构保持和固定面积平均观测一致性。提案和消融见[下一模型设计](PHASE_J_NEXT_MODEL_DESIGN.md)；没有开始训练，也未解锁 C3-B。
12. **最终研究决策是什么？** `REFINE`。J0 V1 结果失效，V2 完整模拟待运行；保留不依赖 J0 的真实 RTC 观察。取得合格的独立评价参考前不启动 J4，也不宣称方法效果。

## 产物与审查入口

- [指标校准报告](PHASE_J_REFERENCE_METRIC_VALIDATION.md)
- [真实数据与获取报告](PHASE_J_REAL_SAR_DATASET_REPORT.md)
- [真实散斑统计报告](PHASE_J_SPECKLE_STATISTICS_REPORT.md)
- [参考构建报告](PHASE_J_REFERENCE_CONSTRUCTION_REPORT.md)
- [恢复 Pilot 报告](PHASE_J_RESTORATION_PILOT_REPORT.md)
- [后续模型设计](PHASE_J_NEXT_MODEL_DESIGN.md)
- [独立代码审查请求](CHATGPT_REVIEW_REQUEST_PHASE_J.md)
- [机器决策](../../experiments/phase_j_real_sar_reference_pilot_20261203/phase_j_decision.json)
- [J0 V1 有效性补充](../../experiments/phase_j_real_sar_reference_pilot_20261203/j0_v1_validity_addendum.json)、[J0 V2 协议冻结记录](../../experiments/phase_j_real_sar_reference_pilot_20261203/j0_v2_freeze_manifest.json)
- [J3 覆盖门重算 V4](../../experiments/phase_j_real_sar_reference_pilot_20261203/reference_qualification_v4.json)

执行与证据范围详见 [Phase J 实施计划](PHASE_J_IMPLEMENTATION_PLAN.md)、冻结协议、日期/角色清单、获取记录与实验登记。全部结论限于本阶段实际冻结的 RTC 窗口和模拟条件；没有 clean SAR ground truth、原生传感器 ×2 分辨率证据、独立恢复评价或 optical 增量效用证据。

## 实现验证

- `PYTHONPATH=./scripts python -B -m pytest -q -p no:cacheprovider tests/test_phase_j_*.py`：58 项通过（包含 seed overlap、M3 studentization、覆盖率门、零有效 MASK 与读取 deadline 约束测试）。
- `py_compile`：21 个 Phase J 脚本和测试文件通过。
- 44 个协议/结果 JSON 与 JSONL 严格解析；J0 V2 协议哈希、J3 V4 指标协议哈希、来源 manifest 哈希、V3 Q/A-B-I 归档及 V4 参考产品 SHA 绑定核验通过。
- Phase J 报告与状态文件的 587 条本地链接通过。Git 差异以 `git -c core.whitespace=cr-at-eol diff --cached --check` 检查通过；另对 84 个新增文本文件逐一执行 CRLF-aware no-index whitespace 检查，均通过。栅格窗口及派生数组 NPZ 未纳入 Git。
- CUDA 可用性已记录；本阶段遵守冻结 GPU=0 小时，不启动训练或推理。

## 独立复核更正

独立审查后完成了三项正确性修复：J0 seed 流两两不交检查与 V2 协议；M3 按每个预登记 ROI 的 bootstrap 标准误 studentize；J3 覆盖率 fail-closed 门及零有效 MASK 不完整状态。V1 J0 输出仍完整保留，但其独立留出和 M3 结论失效；V2 完整模拟尚未运行，因此本报告不再给出有效 J0 校准结论。J3 开发组 V4 重算通过覆盖门，最终仍因 ENL 增益不足而失败。V2 Q 资格结果降为探索性。网络读取期间的硬取消仍待单独验证；没有启动新网络请求。Phase J 只能按当前证据报告为 `REFINE`，不能报告 J0 完成有效校准或 J4 pilot 完成。
