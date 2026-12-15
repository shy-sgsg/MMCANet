# Phase K ChatGPT 独立审查请求

日期：2026-12-15
目标分支：codex/phase-k-decomposed-joint-restoration
协议冻结基线：d9b62e32679b795f10e2e0cbbd816c569abd9429
最终报告：[Phase K 最终研究报告](PHASE_K_FINAL_RESEARCH_REPORT.md)

## 审查目标

请独立核对 Phase K v5 的实现、恢复链、统计代码和研究裁决是否符合冻结协议，并指出阻止接受报告的确定性缺陷。不要为改善结果而修改 gate 或填补缺失值。审查对象是该隔离分支推送后的最新远端提交；本报告记录协议冻结基线和关键产物哈希，提交 SHA 由远端分支 ref 定位。

## 冻结与主要证据

- Phase K v5 protocol SHA256：453ed78dbadc7a28c97006115e1deccf9911c04defd4ee68fcf48d2af5886da4。
- checkpoint freeze SHA256：0057e7952a2236697abfdf7f4fb4cf425a604cfc429f3a3c3c7334882d7b9bf2。
- 唯一 Screen：26 个 frozen run × Screen-A/B/C × 每 cohort 512 groups；screen_access_count=1；test 与历史 confirmation/JR6 Screen flags 均为 false。
- Canonical 去重 CSV SHA256：c0ddf80d082e99099ff8786d3be1c1057cb6a9d570f74cb4d38d9f1c35258d95；其压缩审查副本解压后同 SHA。完整逐组 CSV 已确定性 gzip。
- Route B noisy-MSE 对 clean-MSE：Screen-A −0.0171 dB，95% CI [−0.0465,+0.0126]；Screen-B +0.0001 dB，95% CI [−0.0077,+0.0075]；A/B 非劣与护栏通过。Screen-C −0.0604 dB，95% CI [−0.1617,+0.0386]，未过 −0.15 dB 非劣界，但通过冻结 −0.5 dB catastrophic point floor。
- Route A 选定 CSD 为 K-A3-C2。主 edge_amplitude_mae bootstrap 对缺失值 fail-closed，状态 NOT_EVALUABLE；Screen-A 亮峰误差护栏失败，A/B PSNR 点差 +0.0382/+0.0495 dB。
- 最终方向裁决：CONTINUE_NOISY_SUPERVISION；不声明真实 SAR 能力或投稿准备。

## 请逐项审查

1. 检查 Phase K 网络、损失和数据实现是否与 protocol v5 一致，尤其 CSD 的 2×2 area-average 定义、比例有效 mask、PixelShuffle 顺序、noisy-target 数据隔离与 Gamma NLL FP32/失败策略。
2. 核查 Screen 行 writer 原始缺陷及精确去重恢复是否只删去整行字段完全相同的重复项，恢复后覆盖与组元数据是否完整；原始 gzip 解压 SHA 是否与 failure record 一致。
3. 检查 official analyze-screen 的 edge 指标缺失是否应维持 NOT_EVALUABLE；确认没有从可用子集删行、插补、换统计量或事后修改 gate。
4. 独立重算 Route B 主比较、两层 bootstrap 区间、A/B 13 项护栏和 Screen-C point floor；确认 C cohort 的 −0.15 dB 非劣失败被如实披露，且总体 gate 只依冻结 C 规则判定。
5. 检查逐组与 seed 摘要 CSV 的 grouping、有效值计数和来源 SHA；确认它们能够追溯 26×3×512 的唯一结果，并与 screen_analysis.json 一致。
6. 审查图件是否使用固定样本规则、统一显示范围及白底布局；确认图像展示变换未进入指标。
7. 核查测试和 py_compile 报告；检查所有正式方法的训练更新数、seed、checkpoint freeze、环境、模型参数和延迟来源。
8. 判断最终裁决是否可由证据支撑，并列出需要降级或保留为未知的主张。

## 重点代码与文档

- scripts/phase_k_models.py、phase_k_losses.py、phase_k_data.py、phase_k_metrics.py、phase_k_statistics.py、run_phase_k.py
- scripts/phase_k_screen_recovery.py、phase_k_screen_partial_analysis.py、phase_k_screen_integrity.py、phase_k_screen_validation.py、phase_k_screen_capture.py
- scripts/phase_k_figures.py
- protocols/phase_k/phase_k_protocol_v5.json
- experiments/phase_k_synthetic_20261211_v5/screen_analysis.json
- experiments/phase_k_synthetic_20261211_v5/screen_per_group_metrics.csv.gz
- experiments/phase_k_synthetic_20261211_v5/screen_seed_summary.csv 和 screen_seed_summary_manifest.json
- docs/research/PHASE_K_FINAL_RESEARCH_REPORT.md 与各 Phase K 专题报告

## 输出格式

请按以下结构返回审查意见：

- **阻塞缺陷：** 文件/函数、可复现证据、会改变的结果或结论。
- **非阻塞问题：** 可改进项及其是否涉及冻结协议。
- **证据核对：** hashes、覆盖、test flags、统计点估计/区间。
- **裁决建议：** 接受 / 有条件接受 / 退回修复，以及对应理由。
- **后续研究建议：** 仅根据本阶段证据提出，不重开本阶段 Screen、不改本阶段 gate。
