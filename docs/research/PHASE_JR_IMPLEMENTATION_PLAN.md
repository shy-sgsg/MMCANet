# Phase J-R 实施计划

**目标：** 在既有 Phase J 证据上完成参考噪声与边缘恢复研究线 JR0–JR7，并把可复核代码、协议、结果和阶段结论留在 JDSR 仓库内。

**工作区：** 复用 `phase_j/` 现有 worktree；分支 `codex/phase-jr-reference-noise-and-edge-restoration`，基线 `8998faaa72b85ca1efc69310a0e0d3b6b940cf62`。不新建阶段 worktree 或目录。项目主 worktree 保持原样。

**依据：** `/home/shy/.codex/attachments/95cb946c-3fde-4c5e-8d0f-0d1beebaa13f/goal-objective.md` 与仓库 `AGENTS.md`。

## 全局约束

- 仅用 development 数据；不打开 confirmation/test 图像或读取其测量结果。
- 先核验已有 Phase J/I 清单、协议和指标，再运行任何新实验；所有正式新输出使用唯一目录。
- 总 CPU 与网络预算不超过 6 小时，网络不超过 3 GiB，新增长期数据不超过 4 GiB，并保持至少 5 GiB 可用空间。
- 用户已于 2026-12-04 明确授权启动 JR6 GPU 训练，且明确取消 6 GPU 小时上限；记录实际 GPU 用量、显存和运行时。该授权只适用于新 JR6，不追溯修改 Phase I/Phase J 历史预算。
- 继续使用现有 `experiments/`、`docs/research/` 等目录；阶段材料集中在 JDSR 根目录内，不复制完整仓库。
- 原始数据、重要 checkpoint、汇总结果、协议、manifest 与失败证据均须保留；只清理已确认可重建且有汇总结果支撑的大型中间产物，并留下记录。

## 阶段任务与验收

### JR0：资源、数据与环境审计

- [x] 复核磁盘余量、CPU/RAM、Python/PyTorch/CUDA、GPU 可见性和工作区状态；GPU 训练由用户明确授权后启动。
- [x] 核对 Phase J `S23E015` development 清单、NPZ 哈希、来源与访问角色；受保护 confirmation/test 保持未访问。
- [x] 核对 Phase I TE1 代码、冻结配置、checkpoint、run manifest 和已知指标的来源链。
- [x] 记录可复用输入、认证阻塞、命令和资源上限；本轮 JR5 仅使用公开 DE Africa，无凭证。

### JR1：J0 V2 参考噪声仿真

- [x] 审查 V2 计算热点、随机数与抽样定义；冻结有限优化方案和 M4 ROI 规则。
- [x] 用不重叠 seed 完成 M1/M2/M4 核心模拟、压力分层、性能预检和误差汇总；M2 `UNCERTAIN`，M4 不授予真实组资格。
- [x] 独立审查后从已有 CSV 重建 M4 场景状态率与精确区间；空间 ROI 真值/覆盖不可恢复，补充结果明确标为不完整，不回写旧 run。
- [x] M3 单场景成本约 271 CPU 秒，按冻结计划仅作成本诊断，没有启动超预算 M3 全矩阵。

### JR2：纹理/散斑方差分解

- [x] 明确纹理变化、乘性噪声、时间/空间相关与均值边缘项的估计量和可识别条件。
- [x] 完成 17,640 行已知真值模拟，比较 S0–S3 及时间/空间相关失效条件。
- [x] 以单独冻结 JR2.3 V1R1 协议描述 S23E015 development 固定 ROI；A/B split spread 下降、空间 ENL 增益趋缓，但不作纹理因果归因。首次 V1 运行误把堆叠 NPZ 中 I 角色 mask/有限性纳入共同支持；保留旧输出并追加 post-run amendment，V1R1 排除 I mask/像元值且结果表 SHA 与 V1 相同。
- [x] 代码审查补充验证：I 角色即使带无效独特 MASK 类也不能影响 A/B 支持或指标；纠正纹理限制空间方差/ENL 增益的表述。

### JR3：时间相关估计修正

- [x] 验证中心化残差逐像元和为零、独立情形平均相关为 `−1/(T−1)`；历史 `−0.196` 与 T≈6 相符。
- [x] 冻结并比较 C0–C3，完成 86,400 行已知相关模拟；C3 依赖真值，C1 有共享参考偏差，C2 无明显改进。
- [x] 没有可靠的无真值估计器，不启动 GLS；所有 summary 与访问标记已保存。
- [x] 依审查更正统计目标：从既有 86,400 行 CSV 为 C0/C1/C2 使用全时间对平均 `rho_bar_T` 重算 bias/RMSE；C3 保持 lag-1 目标；原运行文件保留。

### JR4：真实 SAR 恢复基线

- [x] 固定 S23E015 的 noisy reference、SAR 输入、ROI/mask、RTC 线性强度域和尺度。
- [x] 实际运行 Bicubic 与 Lee7+Bicubic；两种方法均对 R1_A/R1_B 分别评价。
- [x] 保存逐图指标、配对 MSE、图像、环境与 manifest；明确不具 clean-reference 或独立泛化资格。
- [x] 用新的小型已知真值模拟测试无偏独立、共享偏差、预测误差相关参考条件；新增 v3 manifest 命令字段勘误且保留原 manifest。

### JR5：公开地理组扩展

- [x] 下载前验证取消、范围读取/恢复、预算与截止控制；冻结不超过两次瞬时网络重试、ETag/If-Match 和磁盘保留线。
- [x] 冻结两个公开候选组并完成元数据与 Q 窗口读取；Kumasi Q 全部 NoData，Garissa 一日期重试耗尽，最终没有组通过 Q。
- [x] 未替换日期/坐标/组，未读取剩余 A/B/I；保存像元窗口、访问日志、manifest 和失败证据；新增合格组为 0。
- [x] 修正脚本将所有最终失败笼统判为网络故障的问题；为网络、源完整性、本地 I/O 分别记录类别，并测试 `os.replace` 后 PENDING 窗口无网络读取地恢复。

### JR6：TE1 独立复核

- [x] 冻结新的合成 cohort：训练 8,192 组、Selection 256 组、同生成器 Screen 512 组、第二生成器 Screen 512 组；覆盖 L=1/2/4/8 和空间相关散斑压力条件。
- [x] 冻结 3 个全新训练 seed、普通 EDSR、M0=L1 与 M1=L1+0.05×TE1 edge loss、40,000 updates、相同 checkpoint 选择规则和预登记 guardrail。
- [x] 用户已明确授权 GPU 训练且取消 JR6 GPU 小时上限。M0/M1 × 三个 seed 均完成 40,000 updates；六条 run 的记录 elapsed 合计 161,665.59 秒（44.91 小时），每个 EDSR 为 194,817 参数，训练峰值分配约 243–250 MiB。RTX 3050 Laptop、batch32；未改变冻结的数据/loss/seed/更新数/选择规则。完整运行信息见 [TE1 复核报告](PHASE_JR_TE1_REPLICATION_REPORT.md)。
- [x] 预登记 Screen 已运行一次，30,720 行，test 与历史 confirmation flags 均为 false。边缘幅值 MAE 主指标未过，PSNR 非劣通过，6 项误差护栏中 4 项未通过非劣要求；总体 gate=`FAIL`，不晋级 TE1。不得重跑 Screen 或据此追加训练。结果与文件 SHA 见 [TE1 复核报告](PHASE_JR_TE1_REPLICATION_REPORT.md)。
- [x] 独立审查后仅由已有逐组 CSV 按 generator role 分层重算 aggregate bootstrap；原 Screen 输出不变，gate 仍 `FAIL`。亮点指标仅允许按空 `bright_regions` 元数据缺失，其他缺值失败；训练 checkpoint manifest 必须匹配当前 `data_manifest.json` SHA。
- [x] 先复核旧 TE1 5,000-update 运行锚点并完成 batch 预检；冻结 batch32，batch64 中位吞吐增益 7.1% 未达到协议中 10% 选择门槛。下一轮再预检更大 batch/并行度。

### JR7：下一模型方案

- [x] 已根据 JR1–JR6 证据更新 N0–N4 条件方案、训练信号、消融、风险和停止条件。N1（TE1）及其组合不晋级；N0 仅保留为未来 SAR-only 任务基线。
- [x] JR5 合格新地理组数为 0；因此不启动真实 RTC 训练。N2/N4 等待无真值噪声估计与观测模型验证。见[下一模型设计](PHASE_JR_NEXT_MODEL_DESIGN.md)。

## 阶段记录、验证与交付

- [x] 已同步 `CURRENT_STATE.md`、`MASTER_RESEARCH_PLAN.md`、`EXPERIMENT_REGISTRY.md`、`DECISION_LOG.md`、`NEXT_ACTIONS.md`、`RESEARCH_RISKS.md` 与受影响的假设/缺口记录。
- [x] JR0–JR7 命令、测试、manifest/hash、阶段评审请求和最终 10 项问题答复已归档；独立代码审查的 8 项重要与 3 项次要发现均按证据修正或明确记录限制，原始 gate/outputs 不回写。
- [x] 审查后定向测试、编译与输入/协议哈希核对已执行；主 worktree 改动及运行数据/checkpoint 排除在提交之外。
- [ ] 最终检查改动并将授权范围内的代码、协议和结果记录提交推送至当前隔离分支。

## 已执行的空间整理

- 阶段 worktree `phase_d/`、`phase_i/`、`phase_i6r/`、`phase_j/` 均已位于 JDSR 根目录；本计划复用 `phase_j/`，分支为 `codex/phase-jr-reference-noise-and-edge-restoration`，不添加第五个工作区。
- 已删除 Phase D 基线目录中四类逐样本预测目录里的 2,811 个 `.npy`，共 1,217,756,544 字节（1,161.3 MiB）。这些输出已有汇总 CSV/JSON；清理保留文件前后对比 92 个 SHA-256 均一致，磁盘可用空间增加 1,172.3 MiB。四个预测目录已移除。
- `baseline_comparison.md`、`baseline_reproduction_report.md`、配置、CSV/JSON 指标与清单、8 个 checkpoint 和原始 `SARptical_data.zip` 均保留；清理不涉及主 worktree。
- Phase I 的固定噪声/场景数组与 JR6 复核证据先保留；在证明可重建且不影响 JR 阶段后再评估是否清理。
