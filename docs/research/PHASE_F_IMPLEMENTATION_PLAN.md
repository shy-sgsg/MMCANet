# F 阶段实施计划：光学信息效用、生成失稳诊断与路线重构

**日期：** 2026-11-30  
**证据基线：** codex/phase-e-taskb-pilot-20261128，71dcaadd2418ff683142bbc9fd29e30ab5cae061  
**隔离工作树：** /tmp/JDSR_phaseE_20261128  
**正式研究总纲：** v1.8，不修改历史门槛。

## 研究目标

优先回答两个可检验问题：

1. Phase E 残差 DDIM 失稳的可复核数值机制是什么，似然引导为何放大失稳？
2. 在空间来源组隔离、时间配对与光学质量受控的新数据上，正确配对 Optical 是否优于容量匹配 SAR-only 方法？

AllClear 只作为方向 A 的表示域受控实验候选：S1 GRD 影像作为 noisy SAR pseudo-reference，固定 ×2 算子生成 LR，S2 L1C TOA 作为光学条件。不得将结果描述为 clean SAR 恢复或真实物理观测模型验证。

## 工作包与依赖

| 工作包 | 状态 | 研究问题与输入 | 实施方法 | 资源预算 | 完成标准 / 停止条件 | 依赖 |
|---|---|---|---|---|---|---|
| F0 计划与资源 | DONE | 继承冻结提交、现有产物、GPU、磁盘和用户修改状态 | 建立独立 worktree、唯一实验目录和资源基线；保留原始工作区 | GPU 只做检测；文档和元数据小于 1 GB | 基线、预算、状态表可复核 | 无 |
| F1 生成失稳诊断 | DONE | Phase E 候选 A checkpoint、既有 train log、固定 development 输入 | A–K 已知答案；四个 development 中心小块的分 timestep ε/x0 误差、无引导采样与一次似然梯度轨迹；不训练不调参 | GPU 峰值约 164 MB；约数秒 | 报告区分已证实、强机制证据与脚本缺失造成的未决项 | F0 |
| F2 数据路线 | CONDITIONAL_READY | AllClear 官方 train/validation 元数据、历史数据路线记录 | 已核许可、逐角色 JSON 可执行队列、≤48h 配对、10 m 同 CRS、NaN、cloud/shadow 和来源组；冻结 250×4 train 与 200 个 development 组 | 元数据 317,384,463 字节；450 个 ROI 包按样例估计约 55.7 GB 网络流量 | 至少 1,000 train 对、200 development 对、20+ development 组；train/dev 中心距离≥8 km；完成实际影像验证和跨历史数据风险记录 | F0 |
| F3 数据与固定输入 | DONE | F2 冻结样本清单；仅官方 train 与 validation 角色 | 逐项核验 1,200 对载荷与 10 m 同网格；明确分数 cloud/shadow 栅格以各 band `>0.5` 转二值并取并集；生成 1,200 对固定 HR/LR SAR、HR/LR Optical 与有效率张量 | 选定影像与派生输入存于外置卷；原始来源文件按清单及 SHA-256 保留 | 1,000/200 对与 250/200 组完整；合同通过。C1 跨数据集地理 footprint 交叉仍未知 | F2 |
| F4 可靠确定性基线 | DONE | F3 固定 train/development manifest、固定 LR | Bicubic、SwinIR、SAR-only EDSR 与匹配 Optical EDSR；三方法各 30 epoch，40 组选择 checkpoint | RTX 3050 4 GiB；不设 3 GiB 空闲门槛，训练按真实峰值记录 | M0/M1/M2 均成功；最佳 epoch 为 29/24/29；训练日志、checkpoint、运行/显存记录保存在外置卷 | F3 |
| F5 Optical 效用 screen | STOPPED_BY_EVIDENCE | F4 checkpoint 与冻结的 40 组选择 / 160 组 screen 分配 | 完成 matched、permuted、missing、水平/垂直 ±4 HR 像素错位、SAR-only 与 bicubic 共 8 条件；仅用 160 个 screen 来源组 | GPU 推理 115.73 秒；峰值分配 232 MB；无 OOM | `OPTICAL_UTILITY_NOT_SUPPORTED`：ΔPSNR +0.03069 dB（95% CI [0.02506, 0.03560]），未达冻结的 +0.05 dB；其余 12 项门槛通过 | F3、F4 |
| F6 Optical 信息与残差 | DONE | SAR-only checkpoint、开发集固定输入、已配对 Optical 与 mask | 对 160 组计算 11 项预登记解释变量、残差频谱/亮区统计、Spearman bootstrap 与定性图 | CPU；统计 10,000 次来源组 bootstrap | 探索性分析完成；不作因果/机制晋级。M2 MSE 降低率与 ΔPSNR 数学等价，ρ=1 仅作代数一致性检查 | F3、F4、F5 |
| F7 生成路线决策 | DONE | F1、F3–F6 证据 | 联合复核三阶段 Flow/DDIM 负结果、F1 数值机制与确定性基线/Optical screen | 不新增训练 | 停止当前 Flow/DDIM 配置；无新独立 development 与生成价值证据前不申请追加生成训练 | F1、F3–F6 |
| F8 研究决策审查 | DONE | C2、C3-A、Phase D/E/F 证据与现有研究日志 | 完成跨阶段证据表、12 个研究问题、风险、下一步与审查提示 | 文档整理 | C2 v2 仍为 `UNJUDGED`，C3-B 仍关闭；不更改 v1.8 或历史 gate | F0–F7 |

## 冻结边界与停止规则

- 不读取任何 AllClear test 角色任务 JSON、影像或测量；AllClear official validation 映射为本项目 development。此次没有新的 confirmation 载荷。
- 不访问 C1 v2 confirmation/test，不加载任何 Optical confirmation/test。
- AllClear 元数据筛查只处理显式 train/validation 清单与对应任务 JSON、S1/S2 角色表；不运行官方全量下载器。
- 固定 development 共 200 组：40 组只选 checkpoint，160 组只用于最终探索性 screen。不得用后 160 组选择 epoch、阈值或示例。
- 固定 Optical 质量阈值为 cloud_percentage_30 + shadow_percentage_30 <= 10%；配对时间差 <=48 h；SAR 与 Optical 同 ROI、同 CRS、10 m、NaN比例为0。不得看结果后放宽。
- 固定训练样本为250个 train ROI，每组4个不同 SAR 与 Optical acquisition；development 为200个不同 validation ROI，每组1对。来源组按10°经纬网格分层抽取。
- 生成式候选不因 F1 完成而自动恢复。C2 v2 仍 UNJUDGED，C3-B 不自动解锁。
- 用户明确要求 GPU 提权可见、按实际是否 OOM 判断。因此检查未知 CUDA 进程或 3 GiB 空闲显存不作为门槛；每次仍记录运行前后资源状态。
- 所有研究文档及项目新增的面向用户终端摘要使用简体中文；路径、API、配置键、标准术语可保留原文。

## 当前决策

F2 的 AllClear 路线资格为 `CONDITIONAL_READY`；F3 已按冻结清单完成 1,200 对影像/固定输入合同，F4 三种基线均完成训练。F5 的 Optical 效用主 gate 未通过，因为 Matched 相对 SAR-only EDSR 的组等权 PSNR 增益 +0.03069 dB，虽 95% CI 高于 0，仍低于预冻结的 +0.05 dB 阈值。F6 仅提供同一 development screen 内的探索性描述。停止当前 Flow/DDIM 候选；C2 v2 不因 AllClear screen 改判，C3-B 继续关闭。历史 confirmation/test 未访问；AllClear confirmation/test 载荷未访问。跨 AllClear 与历史 C1 的地理 footprint 交叉仍未知。
