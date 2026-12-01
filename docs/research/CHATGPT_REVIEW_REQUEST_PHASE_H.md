# Phase H 独立审查请求

请从研究治理、代码正确性、统计实现和证据一致性角度独立审查本分支。审查结论应指出可复现的文件/行证据和严重性；不要把运行测试通过等同于科学 gate 通过，也不要以新数据/调参建议替代审查当前冻结结果。

## 审查范围

- 分支：`codex/phase-h-research-20261202`
- 基线提交：`0fb8d3fcb9ab77221010ead38aa91930432fd5e3`
- 当前目标提交：审查时该分支的 HEAD
- 目标：用户授权的 Phase H H0–H5 独立复核、强噪声研究和真实 SAR 来源资格报告。

## 优先审查

1. H0 三个亮点指标是否公式正确、共同裁剪/裁剪前诊断清晰，治理是否拒绝旧 `replication_pass=true` 自动晋级。
2. H1/H4 新 group namespace、角色互斥、seed 与 checkpoint 冻结、一次性评价锁和 protected-access flags 是否形成一致证据链；原 Phase G 文件是否未修改。
3. H1 双向 seed/group bootstrap 的实现、独立审计及 H1 gate 条件是否一致；报告中的 L4 `FAIL`、L1 `FAIL` 是否由 JSON/CSV 可复算。
4. H4 A/B/C/D 的训练/评价噪声条件与主对比是否正确；`D−A@L1`、`C−A@L1`、`D−A@L4` 的区间、guardrail 和机器决策是否相符。关注 `L` 未被误说为真实 ENL。
5. H2/H3 的未判定状态是否正确遵守前置条件，且未生成/打开其评价组。
6. H5 对 Amieva、SAR2SAR、MERLIN 和官方产品说明的数据来源、参考噪声、表示域、footprint/group 独立性及本地资格结论是否有直接一手依据。
7. Phase H 最终报告、CURRENT_STATE、README、登记与下一步是否一致；外部文献主张是否有清楚链接；证据包是否排除了 checkpoint/大型原始数据。
8. H1/H4 runner 与审计是否拒绝保留 ID 但更改内容的协议；H1 independent audit v2 是否核验每个 `(group_id, looks)` key、运行 manifest 中的文件 SHA、freeze lock SHA 与源码快照。

## 返回格式

- `Critical` / `Important` / `Minor` findings，按影响排序；每项指出文件位置、违反的具体要求和建议最小修正。
- 若没有 Critical/Important 问题，明确写“未发现阻止交付的 Critical/Important 问题”，并列出仍然开放的科学问题，而非把它们作为代码缺陷。
