# Phase H 独立审查请求

请从研究治理、代码正确性、统计实现和证据一致性角度独立审查本分支。审查结论应指出可复现的文件/行证据和严重性；不要把运行测试通过等同于科学 gate 通过，也不要以新数据/调参建议替代审查当前冻结结果。

## 审查范围

- 分支：`codex/phase-h-research-20261202`
- 基线提交：`0fb8d3fcb9ab77221010ead38aa91930432fd5e3`
- 当前目标提交：审查时该分支的 HEAD
- 目标：用户授权的 Phase H H0–H5 独立复核、强噪声研究、真实 SAR 来源资格报告，以及运行后补做的 H1 SwinIR 描述性比较。

## 优先审查

1. H0 三个亮点指标是否公式正确、共同裁剪/裁剪前诊断清晰，治理是否拒绝旧 `replication_pass=true` 自动晋级。
2. H1/H4 新 group namespace、角色互斥、seed 与 checkpoint 冻结、一次性评价锁和 protected-access flags 是否形成一致证据链；原 Phase G 文件是否未修改。
3. H1 双向 seed/group bootstrap 的实现、独立审计及 H1 gate 条件是否一致；报告中的 L4 `FAIL`、L1 `FAIL` 是否由 JSON/CSV 可复算。
4. H4 A/B/C/D 的训练/评价噪声条件与主对比是否正确；`D−A@L1`、`C−A@L1`、`D−A@L4` 的区间、guardrail 和机器决策是否相符。关注 `L` 未被误说为真实 ENL。
5. H2/H3 的未判定状态是否正确遵守前置条件，且未生成/打开其评价组。
6. H5 对 Amieva、SAR2SAR、MERLIN 和官方产品说明的数据来源、参考噪声、表示域、footprint/group 独立性及本地资格结论是否有直接一手依据。
7. Phase H 最终报告、CURRENT_STATE、README、登记与下一步是否一致；外部文献主张是否有清楚链接；证据包是否排除了 checkpoint/大型原始数据。
8. H1/H4 runner 与审计是否拒绝保留 ID 但更改内容的协议；H1 independent audit v2 是否核验每个 `(group_id, looks)` key、运行 manifest 中的文件 SHA、freeze lock SHA 与源码快照。
9. SwinIR 正式模型评价是否只使用新评价 IDs 200768–200895，同时准确说明训练使用冻结的 512 个训练组和 64 个 L4 选择组；是否披露 post-run 单测曾重建父 H1 200640/L4、父 H1 audit v3 曾读取旧 manifests/逐组指标；该访问是否没有导致旧组推理、SwinIR 选模或 gate 修改。检查 v2 访问 amendment、run manifest 与 audit v3 是否一致；终稿递归 `rg` 扫描无法排除旧 H1 文本被搜索的披露是否清楚且没有误称精确范围。
10. 补充评价组是否在 12 个 checkpoint 冻结后一次开启；父 EDSR/M2/M3 权重 SHA 是否与 H1 freeze manifest 一致；3,072 行是否完整；SwinIR 补充 audit v3 是否用独立于 runner 的参考实现重算 72 项配对比较并通过已知答案测试；是否将其对新组的审计范围与父 H1 audit v3 对旧指标的读取/重算区分清楚。
11. 更新后的 Phase H tests 是否不再物化父 H1 已用 evaluation IDs；它们是否只触及训练/新补充评价组或静态角色元数据。
12. SwinIR 描述是否准确区分 L4/L1，注意 L4 的负向 PSNR/SSIM 及 L1 的 edge-strength 代价；补充不得改变父 H1 `FAIL` 或解除 H2/H3 前置条件。检查 80,556 参数、5,000 updates/seed 与报告中的 wall time 是否和 run manifest 一致。
13. H4 audit v4 的新增 `phase_h_data.py` 运行字节快照是否与 runtime SHA 完全匹配，source snapshot manifest 与报告是否指向同一文件；v4 是否复算后保持三个 gate 决策为 `false`。

## 返回格式

- `Critical` / `Important` / `Minor` findings，按影响排序；每项指出文件位置、违反的具体要求和建议最小修正。
- 若没有 Critical/Important 问题，明确写“未发现阻止交付的 Critical/Important 问题”，并列出仍然开放的科学问题，而非把它们作为代码缺陷。
