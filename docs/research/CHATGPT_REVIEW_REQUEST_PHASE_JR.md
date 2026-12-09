# Phase J-R 独立审查请求

请对当前分支 `codex/phase-jr-reference-noise-and-edge-restoration` 相对基线 `8998faaa72b85ca1efc69310a0e0d3b6b940cf62` 的最终改动进行独立、只读审查。本次目标是审查并发布 JR0–JR7 的代码、协议和阶段记录，不合并到 `main`。

## 审查重点

1. 检查 JR1–JR6 结果转述是否与冻结协议、summary、运行 manifest 和决策文件一致，尤其是 `FAIL`/`UNCERTAIN`、主指标、非劣护栏与置信区间。
2. 检查是否把 noisy-reference consistency 写成 clean-reference 恢复质量，或把单场景/受控模拟结果写成独立泛化与物理结论。
3. 检查历史 Phase J/I gate、confirmation/test 访问边界是否被误改；核对实验记录中的访问 flags。
4. 审查 JR6 训练恢复、checkpoint/协议绑定、batch 与 Screen 一次性执行、相对输出目录修复及对应回归测试。
5. 检查 JR5 的有限重试、组间故障隔离及失败记录是否保留原协议的日期/坐标/掩膜含义。
6. 检查提交范围是否只含阶段代码、测试、协议和文档，没有纳入运行输出、数据、checkpoint、token 或其他工作区改动。
7. 检查研究总纲与当前状态、下一步、风险、实验登记、决策记录及假设/缺口记录是否一致。

## 权威材料

- 目标：`/home/shy/.codex/attachments/95cb946c-3fde-4c5e-8d0f-0d1beebaa13f/goal-objective.md`
- 仓库规则：`AGENTS.md`
- 阶段最终答复：[PHASE_JR_FINAL_REPORT.md](PHASE_JR_FINAL_REPORT.md)
- TE1 复核：[PHASE_JR_TE1_REPLICATION_REPORT.md](PHASE_JR_TE1_REPLICATION_REPORT.md)
- 当前状态：[CURRENT_STATE.md](CURRENT_STATE.md)
- 实施计划：[PHASE_JR_IMPLEMENTATION_PLAN.md](PHASE_JR_IMPLEMENTATION_PLAN.md)
- JR6 机器决策与 manifest：`experiments/phase_jr_te1_replication_20261204_v1/screen_evaluation_v1/`

如果发现问题，请按严重程度指出文件/位置、可复核证据、实际影响和最小修复建议。无需改文件、运行 Screen、访问 test/confirmation 或触碰主 worktree。
