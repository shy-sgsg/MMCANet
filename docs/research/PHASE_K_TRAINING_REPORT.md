# Phase K 训练与计算记录

日期：2026-12-13
工作分支：`codex/phase-k-decomposed-joint-restoration`
父提交：`d9b62e32679b795f10e2e0cbbd816c569abd9429`
当前协议：v5，SHA256 `453ed78dbadc7a28c97006115e1deccf9911c04defd4ee68fcf48d2af5886da4`
状态：七个 A 初筛候选已完成20k Selection；正式 A 多 seed 队列进行中；本报告不是阶段最终结论。

## 1. 运行环境与固定设置

- GPU：NVIDIA GeForce RTX 3050 Laptop GPU，4 GiB 显存；PyTorch 2.8.0+cu128，CUDA 12.8。
- 运行环境：`/home/shy/anaconda3/envs/AISAR/bin/python`，Python 3.13.7。
- 所有候选共同 batch64、Adam、学习率 `3e-4`、CUDA FP16 autocast；v5 固定 `GradScaler(init_scale=4096, growth_interval=1000000)`。
- Train/Selection/Screen 均由 Phase K 确定性生成器按新 group ID 产生；训练和 Selection 数组在线物化，不复制为大型像素文件。
- GPU 训练、日志和 checkpoint 位于系统 NVMe 上；1TB 与 2TB 外置盘未作为本阶段输入或输出。

冻结方法、预算、seed、Selection 规则和 Screen 访问条件以[协议 v5](../../protocols/phase_k/phase_k_protocol_v5.json)为准。GPU 小时数为工作量估计，不是硬上限；长训练前后检查分区余量，最低保留5 GiB。

## 2. AMP 失败与重启依据

v4 K-A0 使用动态 GradScaler，在 step 4,081 检出非有限梯度并停止。step 4,000 的完整恢复 checkpoint 和训练/Selection 记录保留，Selection PSNR 为30.2303 dB；该 run 标记 `FAIL`，不作为完整模型结果。相同 checkpoint 与 RNG 状态重放时，scale 已增长至262,144，只有最终输出卷积 bias 梯度非有限。临时副本将 scaler 固定在4096后，同一步梯度范数为0.6050705、bias 梯度为−0.2519531，均有限。

故障细节与同步骤探针见[AMP 诊断记录](../../experiments/phase_k_synthetic_20261210/diagnostics/a0_amp_overflow_replay_v1.json)。v5 保留 v4 原协议与失败产物，从新输出根目录新建 run，不接续旧 checkpoint。七个 A 候选共同 batch64 的固定 scaler CUDA 前向/反向与梯度有限性预检均通过；SwinIR 的 batch128 预检曾 OOM，因此正式比较统一使用 batch64。

## 3. v5 A 初筛与正式训练状态

每个候选先跑10,000 updates，每1,000 updates 使用固定 clean Selection 评价。若任一候选在8k→9k及9k→10k两个区间均提升至少0.05 dB，则所有候选按同一学习率轨迹继续到20,000；否则保留10,000步结果。Screen 尚未读取。

七个初筛候选均依照冻结规则完成20,000更新；末段条件触发全体统一延长。下表列出 Selection 终点值，仅用于按预登记规则选点，不作独立泛化或算法晋级判断。

| 候选 | Selection PSNR（20k） | 状态 |
|---|---:|---|
| K-A0 EDSR-Joint | 30.9842 dB | 完成 |
| K-A1 容量匹配 direct-HR | 30.1435 dB | 完成 |
| K-A2 CSD 无辅助项 | 30.2682 dB | 完成 |
| K-A3-C1 CSD 辅助权重 C1 | 30.2373 dB | 完成 |
| K-A3-C2 CSD 辅助权重 C2 | 30.2714 dB | 完成 |
| K-A4 轻量 SwinIR-Joint | 29.3456 dB | 完成 |
| K-A5 DN→SR 级联 | 31.3731 dB | 完成 |

冻结 Selection 规则选择 K-A3-C2 作为正式 CSD 候选；此决定仅安排路线 A 配对训练，不说明其优于其他方法。Selection 与训练曲线仍属复用的 development 证据，Screen 尚未打开。

正式 A 比较包括 K-A0、K-A1、K-A3-C2、K-A4 和 K-A5，各三个新 seed、20,000 updates。截至2026-12-13，K-A0 与 K-A1 三个正式 seed 均已完成：

| Seed | 更新数 | Selection 最佳 PSNR | 最佳步数 | 耗时 | 峰值 allocated | best.pt SHA256 |
|---|---:|---:|---:|---:|---:|---|
| K-A0 / `2026121101` | 20,000 | 30.9317 dB | 19,000 | 6,592.9秒 | 460.4 MiB | `e38ce886c8df6d766f0f443d9ac80e1e899c8eb054add6ed8c95b7a530dff206` |
| K-A0 / `2026121102` | 20,000 | 30.9377 dB | 18,000 | 7,092.6秒 | 460.4 MiB | `50b8887631ff2a3cce5640b55ecf9240ab2fd9b7622b748a36ad790ecec26de6` |
| K-A0 / `2026121103` | 20,000 | 30.9919 dB | 20,000 | 6,904.4秒 | 460.4 MiB | `8955cd65b1206a282548d1f41e14b8ac4179dc48ec2b5ff169b1f9ecf9b2af59` |
| K-A1 / `2026121101` | 20,000 | 30.1241 dB | 19,000 | 11,290.8秒 | 366.9 MiB | `3d492877d8a9c18eab60772fd3b6be7d4ca4056acff72cd86f02ffd0ab12f6f6` |
| K-A1 / `2026121102` | 20,000 | 30.0465 dB | 18,000 | 13,983.2秒 | 366.7 MiB | `a2943c9705c3d7ba70b9891bec67b4cfec890c3d772790a8c6da1e383c9c9412` |
| K-A1 / `2026121103` | 20,000 | 30.2266 dB | 20,000 | 13,844.9秒 | 365.7 MiB | `1773958b60add3e8ff65e572d58ce817c34ca79c476f8c277a59835a6fc41d49` |
| K-A3-C2 / `2026121101` | 20,000 | 30.1946 dB | 20,000 | 9,904.9秒 | 467.9 MiB | `f7251c7f41084d7bf113902db234a8d84884103d7e8e8a21c336a5297ee4e194` |
| K-A3-C2 / `2026121102` | 20,000 | 30.1808 dB | 20,000 | 5,942.7秒 | 469.2 MiB | `7236ff3669d885275a00f6139d409c05ff08d3076401d1f7145c2893c7542821` |

K-A1 三个 seed 在20,000步的 Selection 终点分别为30.1233、30.0427与30.2266 dB。前两者 `peak_reserved_bytes=876609536`（约835.8 MiB）；seed `2026121103` 的峰值 allocated/reserved 为383,444,480/446,693,376 bytes（365.7/426.0 MiB）。上述 MiB 数均按原始字节除以 `2^20` 换算；此前文档将十进制 MB 值误标为 MiB 的情况已更正，原始 checkpoint 与 runtime 数值未改变。

服务重启时，K-A1 seed `2026121103` 最后完整日志与 Selection 记录均为step11,000，elapsed 7,681.7秒；当时 `resume_state.pt` 大小2,613,949 bytes。恢复使用原 `train-formal-a --resume` 命令，完成 manifest 报告20,000 updates；A0 三 seed 和 A1 前两 seed 被识别为 complete 后跳过。重启前未记录该恢复 checkpoint 的 SHA256，恢复后 checkpoint 依正常周期更新；该证据缺口在[恢复诊断](../../experiments/phase_k_synthetic_20261211_v5/diagnostics/phase_k_a1_s2026121103_restart_recovery_20261213.json)中明确披露。最终 best checkpoint SHA、配置与运行哈希均以完成 manifest 为准。

seed `2026121103` 曾于step10800停滞并由step10500完整状态恢复；恢复事件、未检查点日志和checkpoint副本均见对应诊断目录。训练得分是 Selection 选点记录，不构成算法效果或独立泛化结论。完整 manifest、日志和 checkpoint 留在本地正式 run 目录。

## 4. 后续训练与冻结顺序

1. 七候选初筛已完成；Selection 规则选择 K-A3-C2 为正式 CSD 候选，且按规则将全体初筛延长到20k。
2. 正式 A 队列单进程执行 K-A0、K-A1、K-A3-C2、K-A4、K-A5，各三个配对新 seed `2026121101–2026121103`，每条20,000 updates；K-A0 与 K-A1 三 seed 均已完成；K-A3-C2 seed `2026121101` 已完成20,000步，K-A3-C2 seed `2026121102` 已完成20,000步，best/终点 Selection PSNR 30.1808 dB（step20,000），elapsed 5,942.7秒，peak allocated/reserved 469.2/590.0 MiB，best SHA256 `7236ff3669d885275a00f6139d409c05ff08d3076401d1f7145c2893c7542821`。seed `2026121103` 已完成20,000步，best/终点Selection PSNR 30.1454 dB（step20,000），elapsed 5,927.5秒，peak allocated/reserved 470.4/590.0 MiB，best SHA256 `a7b45c80c8d15a885eb59f6e3d70466c5a76063f5533120548474fde6acd0c59`；三项checkpoint SHA与manifest一致，训练日志201行和Selection日志20行步序唯一且数值有限，6项源码指纹匹配快照，test flags false。K-A4 seed `2026121101` 已完成20,000更新，best Selection PSNR 29.0275 dB（step19,000）、终点29.0272 dB；elapsed 11,645.3秒，峰值allocated/reserved 1,599.1/2,088.0 MiB，best.pt SHA256 `af95e5578577f6eeb6923159e4d32c2a166f720f19ef8d40c44ada3b6fa2dadd`。训练日志201行与Selection日志20行步序唯一且数值有限，三项checkpoint SHA与manifest一致，6项源码指纹匹配闭包快照，test flags false。 K-A4 seed `2026121102` 已完成20,000更新，best Selection PSNR 29.1566 dB（step18,000）、终点29.1508 dB；elapsed 11,030.1秒，峰值allocated/reserved 1,599.7/2,088.0 MiB，三项checkpoint SHA与manifest一致，训练日志201行、Selection日志20行步序唯一且数值有限，6项源码指纹与闭包匹配，test flags false。K-A4 seed `2026121103` 已完成20,000更新，best/终点 Selection PSNR 为29.3157/29.3127 dB（best step18,000）；elapsed 11,131.3秒，峰值allocated/reserved 1,600.3/2,090.0 MiB；三项checkpoint SHA与manifest一致，训练日志201行、Selection日志20行步序完整且数值有限，6项源码指纹与闭包匹配，test flags false。原串行队列已进入 K-A5 seed1 `2026121101`，训练与Selection完成20,000/20,000步，best/终点 Selection PSNR 31.3482/31.3482 dB（step20,000）；elapsed 11,928.4秒，峰值 allocated/reserved 767.3/2,090.0 MiB，best checkpoint SHA256 `9fa4e35ac02e53ec359ba01ff085937cf55881f2914a5335895db48db09f6d8d`；三项checkpoint哈希与manifest一致，训练日志201行和Selection日志20行步序唯一递增且数值有限，6项源码指纹与闭包匹配，test flags false。原串行队列已启动 K-A5 seed2 `2026121102`，训练与Selection完成20,000/20,000步，best/终点 Selection PSNR均为31.3223 dB（step20,000）；elapsed 11,781.2秒，peak allocated/reserved 770.0/2,090.0 MiB，best checkpoint SHA256 `76dd231a75ad197805c5f7c6a3d1ea2958478e57a3f524bf2d9700c81171041f`；三项 checkpoint SHA 与 manifest 一致，训练日志201行、Selection日志20行步序唯一递增且数值有限，6项源码指纹与闭包匹配，test flags false。队列已启动 K-A5 seed3 `2026121103`，训练与Selection完成20,000/20,000步；best/终点 Selection PSNR 31.3507/31.3507 dB（best step20000）；elapsed 11741.8秒，peak allocated/reserved 770.0/2090.0 MiB，1.7033 updates/s，best checkpoint SHA256 `a22506dd1b9f23e09c477561df2798ca5c2723dfe0e1549ed522ebe7e57faee2`；三项 checkpoint SHA 与 manifest 一致，日志201/20行步序唯一且数值有限，6项源码指纹与闭包匹配，test flags false。A路线正式训练队列已完成；B1/B3 主比较运行中，K-B1 seed `2026121102` 完成20,000/20,000更新；best/终点 Selection PSNR 30.0215/30.0146 dB（best step18,000）；elapsed 5359.9秒；peak allocated/reserved 370.9/428.0 MiB；3.731 updates/s；best SHA256 `43cddb7e20df9eeb01d21343b363c4031226152f54a961720bd96125911fab3e`；manifest SHA256 `af1a5622db2d9e59ddb547e8b6504863e7195cb933665a2e5a24108bb217816e`，checkpoint、日志、6项源码闭包核验通过，test flags false。K-B1 seed `2026121103` 完成20,000/20,000更新；best/终点 Selection PSNR 30.0629/30.0629 dB（best step20,000）；elapsed 5360.0秒；peak allocated/reserved 372.1/428.0 MiB；3.731 updates/s；best SHA256 `34f1d323afcd03159560a8aaad9042efc4a371967ceca9c3159f40f74e7cf75f`；manifest SHA256 `e19b75dade36b6f57d89f580a4aecbf44ab5440ee25c3122c7e083d2c0345968`，checkpoint、日志、6项源码闭包核验通过，test flags false。K-B3 seed `2026121101` 完成20,000/20,000更新；best/终点 Selection loss 0.024700/0.024700（best step20,000）；elapsed 5361.1秒；peak allocated/reserved 373.4/430.0 MiB；3.731 updates/s；best SHA256 `29744c9e26f61386be89d8c0b54abe42c49e325238620ecf6db21b18db847c76`；manifest SHA256 `f81c8b6016daca291da54c2c7ac440c19dc8e526d667a3cc7220026ae5258e20`，checkpoint、日志、6项源码闭包核验通过，test flags false。K-B3 seed `2026121102` 已完成20,000/20,000更新；best/终点 Selection loss 0.024694/0.024694（best step20,000）；elapsed 5360.7秒；peak allocated/reserved 392.8/453.0 MiB；3.731 updates/s；best SHA256 `95ff8cbff2d3728dbe2c0d56b27bf3be3948e802eb01374b6b2da356b0ded89b`；manifest SHA256 `130b1a53ac9902449e8661902f6de89df2196f8bdb31dd9c407825a8d2435c1e`。K-B3 seed `2026121103` 已完成20,000/20,000更新；best/终点 Selection loss 0.024672/0.024672（best step20,000）；elapsed 5362.7秒；peak allocated/reserved 390.2/453.0 MiB；3.729 updates/s；best SHA256 `22fd6e2a0f3d00d8b45094e7e9e827a29999976dd3885da2dc09340701984506`；manifest SHA256 `a3aa4798e049bf9ead1a56d3b646a0f96313128d72463a2617666b4808ef571c`。两项 B3 run 均通过三项 checkpoint 哈希、201/20 行有限唯一日志、六项源码闭包及 test flags 核验。B1/B3 主比较队列全部完成。当前 K-B2 seed `2026121001`（noisy_l1）按10,000更新协议运行至step9,100（训练日志92行）；step1,000至9,000 Selection loss依次0.106884/0.105910/0.105497/0.105376/0.105234/0.105156/0.105097/0.105088/0.105062（step9,000当前最低），Selection日志10行；config中test flags均为false。B4/B5和有限鲁棒训练待后续串行推进；；；K-B1 seed `2026121101` 完成20,000/20,000更新；best/终点 Selection PSNR 29.9599/29.9599 dB（step 20,000）；elapsed 5359.1秒；peak allocated/reserved 369.7/426.0 MiB；3.732 updates/s；best SHA256 `d311bfe716cbea26f5c705ff4d8ac1498fa039dedb10954aeb9f62724e32dc22`；manifest SHA256 `dbaa2b68133332822f4ce573ef126cbef17c7aa7e07f5fdcbf2e217e98ce4b9d` 且 checkpoint、日志、6项源码闭包均核验通过，test flags false；CUDA为RTX 3050 Laptop，Screen/test/confirmation未访问。
3. 随后依次完成 B1 clean-MSE 与 B3 noisy-MSE 三 seed 主比较、B2/B4/B5 单 seed 探索和三项有限鲁棒训练。
4. 所有训练结束后，补齐训练依赖源码指纹与分析入口完整性校验，完成全量测试、编译、Selection-only 输出范围检查及 profiling；再核对 checkpoint 身份、配置与覆盖并 freeze。
5. 仅在 freeze 通过后一次性打开 Screen-A/B/C；汇总逐 seed、逐场景与成本记录，失败或未运行项如实标记，不用训练完成代替 gate 通过。

## 5. 资源和结果边界

训练启动前系统 NVMe 可用空间约59 GiB；当前约39 GiB。一次 GPU 权限视图显示总显存使用1,634/4,096 MiB、GPU利用率100%；Phase K runner 约576 MiB，另一个 RadarDistill 项目的训练进程约418 MiB。未发现第二个 Phase K runner，未干预另一项目进程。A0 单 seed elapsed 为6,592.9–7,092.6秒；A1 三 seed elapsed 为11,290.8、13,983.2与13,844.9秒，峰值 allocated 为366.9、366.7与365.7 MiB；reserved 分别为835.8、835.8与426.0 MiB。该耗时差异目前是观察；待后续方法完成后再更新矩阵成本估计，不据此改变冻结设置。当前没有候选的独立 Screen 结果，也没有真实 SAR 数据或物理量纲证据；所有算法结论限定在受控 `[0,1]` synthetic intensity 表示域。

阶段完成后在本报告补充每个 run 的更新数、seed、Selection checkpoint、实际耗时、峰值显存、异常、独立 Screen 结果和资源合计，并保持与[实验登记](EXPERIMENT_REGISTRY.md)及[当前状态](CURRENT_STATE.md)一致。


## 2026-12-14 队列进展

K-B2 `noisy_l1` seed `2026121001` 已完成10,000/10,000更新。noisy-validation Selection 最佳/终点 loss 均为0.1050602328（step10,000），耗时2,741.3秒，峰值allocated/reserved 365.7/426.0 MiB。三项checkpoint哈希与manifest一致；训练日志101行、Selection日志10行步序唯一且数值有限；6项源码指纹匹配；test flags均为false。best SHA256 `67d76d89212640f2c6c20d99edfeb0c18bbe58ccca3041f90acc1097d096754e`，manifest SHA256 `4768929b29252448551dc2096033ff732dc34bd80dcd6782151a0483e3631b89`。

K-B4 `gamma_nll` seed `2026121001` 在step1,768因梯度范数非有限而中止，最后完整恢复点为step1,500。使用同一恢复状态、数据和随机数在GPU上精确重放，确认step1,767梯度有限且step1,768再次溢出；此时fixed GradScaler为4,096，预测最小值为`2.98e-8`，target含零值。Gamma NLL的敏感项本身按FP32计算；溢出发生在AMP缩放反向传播。协议要求固定scale并fail-closed，因此不作未登记的epsilon、loss或scale调整，B4记为`FAIL`，失败证据及未覆盖原始日志/恢复点见[诊断记录](../../experiments/phase_k_synthetic_20261211_v5/diagnostics/k_b4_s2026121001_nonfinite_gradient_20261214/failure_record.json)。该结果不是Gamma NLL数学性质的普遍结论。

下一步按已记录失败状态跳过B4，完成B5及三项冻结鲁棒训练；随后补齐源码闭包、完整性测试、profiling和checkpoint freeze，再一次性执行Screen。


K-B5 `multi_noisy_mse` seed `2026121001` 正在训练，step1,000 Selection noisy-validation loss为0.0082143836；step1,000训练loss为0.0093985330。该值仅是预登记 noisy-validation 选择记录，test flags false，尚无完整run结论。


K-B5 step2,000 noisy-validation Selection loss为0.0077801149，优于step1,000的0.0082143836；step2,000训练loss为0.0061692074。训练继续，尚无完整run结论。


K-B5 step3,000 noisy-validation Selection loss为0.0076611568，低于step2,000的0.0077801149；当前best checkpoint选择步为3,000。训练继续。


K-B5 step4,000 noisy-validation Selection loss为0.0075810800，低于step3,000的0.0076611568；当前best step为4,000。


K-B5 step5,000 noisy-validation Selection loss为0.0075370756，低于step4,000的0.0075810800；当前best step为5,000，训练完成一半。


K-B5 step6,000 noisy-validation Selection loss为0.0075053701，未优于当前best step5,000的0.0075370756；训练继续。


K-B5 step7,000 noisy-validation Selection loss为0.0074866952，仍未优于当前best step5,000的0.0075370756；训练继续。


## 2026-12-15 K-B5完成

K-B5 `multi_noisy_mse` seed `2026121001` 已完成10,000/10,000更新。noisy-validation Selection best/终点loss为0.0074695756（step10,000）；Selection step1k–10k完整曲线见对应run。耗时4,929.5秒，峰值allocated/reserved 369.7/426.0 MiB，吞吐2.029 updates/s。best SHA256 `d7a825a9e078920381207facde5b1ad575e981652a181f7c76db294828143bfb`，三项checkpoint SHA与manifest一致；训练日志101行、Selection日志10行均有限且步序唯一；6项源码指纹匹配当前源码及`phase_k_source_closure_before_b5_20261214.json`；test flags false。

当前开始三项冻结鲁棒训练，Screen仍未访问。


## 2026-12-15 鲁棒训练进展

冻结队列第一项 `k_b3_rho_0p3_s2026121001` 已到step1,000 Selection，noisy-validation loss为0.0160550487（elapsed 288.0592秒）；train log 已记录到step1,400。单个训练writer保持运行，`local_10pct` 与 `shift_0p5` 尚待串行执行。此进度仅为 Selection 记录；Screen-A/B/C、历史test、confirmation均未访问。


K-B3鲁棒run `k_b3_rho_0p3_s2026121001` 的step2,000 noisy-validation Selection loss为0.0157017353（elapsed 577.7415秒），较step1,000的0.0160550487下降；train log已到step2,100。该run继续中，其余两项冻结条件待串行执行。Screen/test/confirmation仍未访问。


K-B3鲁棒run `k_b3_rho_0p3_s2026121001` 的step3,000 Selection loss为0.0156034187（elapsed 880.0467秒），低于step2,000的0.0157017353；train log已到step3,100。该run按冻结协议继续训练。


K-B3鲁棒run `k_b3_rho_0p3_s2026121001` 的step4,000 Selection loss为0.0155500876（elapsed 1,219.1855秒），较step3,000的0.0156034187下降；train log 与 Selection log均到step4,000。该run继续执行，尚不形成最终鲁棒性结论。


K-B3鲁棒run `k_b3_rho_0p3_s2026121001` 已完成10,000步协议的一半。step5,000 Selection loss为0.0155120442（elapsed 1,534.5586秒），较step4,000的0.0155500876下降；train log已到step5,100。


K-B3鲁棒run `k_b3_rho_0p3_s2026121001` 已完成6,000/10,000更新；step6,000 Selection loss为0.0154841657（elapsed 1,814.5046秒），低于step5,000的0.0155120442。两份日志步序正常推进。


K-B3鲁棒run `k_b3_rho_0p3_s2026121001` 完成7,000/10,000更新；step7,000 Selection loss为0.0154647053（elapsed 2,094.9562秒），较step6,000的0.0154841657下降。训练日志已到step7,100。


K-B3鲁棒run `k_b3_rho_0p3_s2026121001` 已完成8,000/10,000更新；step8,000 Selection loss为0.0154575348（elapsed 2,379.2996秒），低于step7,000的0.0154647053，训练日志同步到step8,000。


K-B3鲁棒run `k_b3_rho_0p3_s2026121001` 已完成9,000/10,000更新；step9,000 Selection loss为0.0154507172（elapsed 2,665.2623秒），低于step8,000的0.0154575348；train log到step9,100。


## rho_0p3 鲁棒条件完成

`k_b3_rho_0p3_s2026121001` 完成10,000/10,000更新；best noisy-validation Selection loss为0.0154496186（step10,000），elapsed 2,994.5秒，峰值allocated/reserved 369.7/426.0 MiB，throughput 3.339 updates/s。best/last/resume_state哈希、101/10行有限唯一日志、6项源码闭包及test flags通过核验；best checkpoint SHA256 `d4af4a460ab8d9504de8a7099383f93ccb0fd39a282f99c7819e251561bd95ec`，manifest SHA256 `69e55d854f1e6e8cf0846f9234faa238cdf7758da2693f7ae5a2f7713c47fd3a`。

第二项 `k_b3_local_10pct_s2026121001` 正在训练，step2,000 Selection loss为0.0253449546，train log到step2,500；Screen/test/confirmation未访问。


`k_b3_local_10pct_s2026121001` 已到4,000/10,000更新；Selection loss为0.0251343101（elapsed 1,159.5641秒），较step2,000的0.0253449546下降；训练日志到step4,100。


`k_b3_local_10pct_s2026121001` 已完成5,000/10,000更新；step5,000 Selection loss为0.0251019830（elapsed 1,451.2103秒），较step4,000的0.0251343101下降；train log到step5,200。


`k_b3_local_10pct_s2026121001` 完成6,000/10,000更新；step6,000 Selection loss为0.0250637480（elapsed 1,740.6927秒），低于step5,000的0.0251019830；train log到step6,200。


`k_b3_local_10pct_s2026121001` 已完成7,000/10,000更新；step7,000 Selection loss为0.0250448077（elapsed 2,024.2897秒），较step6,000的0.0250637480下降，训练日志到step7,100。


`k_b3_local_10pct_s2026121001` 已完成8,000/10,000更新；step8,000 Selection loss为0.0250369979（elapsed 2,311.2155秒），较step7,000的0.0250448077略低；train log到step8,100。


`k_b3_local_10pct_s2026121001` 已完成9,000/10,000更新；step9,000 Selection loss为0.0250289969（elapsed 2,590.9856秒），较step8,000的0.0250369979下降，训练日志到step9,100。


## local_10pct 鲁棒条件完成

`k_b3_local_10pct_s2026121001` 完成10,000/10,000更新；best noisy-validation Selection loss为0.0250277412（step10,000），elapsed 2,872.5秒，峰值allocated/reserved 370.9/428.0 MiB，throughput 3.481 updates/s。best/last/resume_state SHA、101/10行有限唯一日志、6项源码指纹及test flags核验通过；best SHA256 `8b31f2a1de38076000cc37ec500683f22c567e2901c863ae0221dc62d53e8b45`，manifest SHA256 `a946731984302f363c50faca282ea770dab530e7c00bf9c78d25a6d53aff331c`。

最后一个鲁棒run `k_b3_shift_0p5_s2026121001` 已启动，训练日志到step200。


最后一项鲁棒run `k_b3_shift_0p5_s2026121001` 已到step1,000 Selection，loss为0.0138944184（elapsed 279.3266秒）；train log到step1,100。该值只作此条件的Selection记录，不与其他鲁棒条件直接比较。


`k_b3_shift_0p5_s2026121001` 已完成2,000/10,000更新；step2,000 noisy-validation Selection loss为0.0134933094（elapsed 564.7484秒），train log到step2,100。该值仅用于错位条件的Selection过程记录。


`k_b3_shift_0p5_s2026121001` 已完成3,000/10,000更新；step3,000 Selection loss为0.0133778640（elapsed 903.4712秒），训练与Selection日志同步到step3,000。


## 2026-12-15 鲁棒训练队列完成与全套核验

| 条件 | 更新数 | best Selection loss/step | elapsed (s) | allocated/reserved (MiB) | updates/s | best SHA-256 |
|---|---:|---:|---:|---:|---:|---|
| `rho_0p3` | 10,000 | 0.0154496186 / 10,000 | 2,994.5 | 369.7 / 426.0 | 3.339 | `d4af4a460ab8d9504de8a7099383f93ccb0fd39a282f99c7819e251561bd95ec` |
| `local_10pct` | 10,000 | 0.0250277412 / 10,000 | 2,872.5 | 370.9 / 428.0 | 3.481 | `8b31f2a1de38076000cc37ec500683f22c567e2901c863ae0221dc62d53e8b45` |
| `shift_0p5` | 10,000 | 0.0131888125 / 10,000 | 2,828.0 | 372.1 / 428.0 | 3.536 | `fd19d282453c6896c2dcb9dc1db986a2d3304772ba4652d666d870b3029afe22` |

三组best/last/resume_state的实际哈希均与manifest匹配；每组训练/Selection日志各101/10行，步序唯一递增且全数有限；当前六项训练源码指纹与预登记闭包一致，test flags均为false。对应manifest SHA-256依次为`69e55d854f1e6e8cf0846f9234faa238cdf7758da2693f7ae5a2f7713c47fd3a`、`a946731984302f363c50faca282ea770dab530e7c00bf9c78d25a6d53aff331c`、`76de623187ba2cc2f28d2c2697b2ebbba5eb2eb138fff3350eb6be33d301246c`。队列聚合摘要见`experiments/phase_k_synthetic_20261211_v5/robustness_training_runs.json`；四个新run（B5+三鲁棒）完整源码与run闭包见[JSON](../../experiments/phase_k_synthetic_20261211_v5/diagnostics/phase_k_final_training_closure_20261215.json)。

Phase K 全套 `tests/test_phase_k_*.py` 现为78项通过（含5项Selection量程审计测试）；Screen完整性/捕获/cohort定向测试17项通过；全部Phase K源码与测试`py_compile`通过。全仓测试未整体通过：裸`pytest tests`在AISAR因缺`rasterio`和`tifffile`无法收集3个Phase J模块；按已有环境与`PYTHONPATH=scripts`分区后，AISAR其余测试660通过、53失败，base环境栅格测试8通过、5失败，其中至少包含冻结绝对deadline已过的旧协议测试。该结果按部分验证披露，不影响独立Phase K测试通过的事实。

当前`model_cost_profile.json`已生成；A0/A1/CSD-C1/K-A4/K-A5推理中位数为3.758/3.079/3.944/7.191/7.129 ms，均为RTX 3050 Laptop、batch=1、64×64输入的GPU测量。CSD-C2使用同构C1成本近似，SwinIR卷积MACs未作估计。NVMe剩余约27 GiB；1TB外置盘未用于本阶段。

## 2026-12-15 冻结前Selection输出量程审计

使用脚本[`phase_k_selection_range_audit.py`](../../scripts/phase_k_selection_range_audit.py)和CUDA batch 16，对预登记的26个checkpoint分别使用clean `selection`或含噪`noisy_validation`角色推理512组样本；没有保存预测数组，也未读取Screen/test/confirmation。模型由对应构造器严格加载；逐项记录Selection manifest/数组、run manifest、配置、checkpoint哈希，协议哈希与训练闭包哈希。结果文件SHA256为`24b36572ac1928e9327bbda33c679ce02ce2dd40ea445ed4d2bdcbf17485a4ce`，大小35,662字节。

K-A0、K-A4、K-A5约有0.56%–0.63%的Selection预测像素超出[0,1]；选定正式候选K-A3-C2最高越界比例约`2.26e-6`。 clean正式方法的逐run平均raw与[0,1] clipped PSNR差小于0.0017 dB。B3 `rho_0p3` noisy-validation的单图最大绝对PSNR差为0.1259 dB，且其目标最大值为3.5813；这是乘性含噪目标下的目标一致性诊断，不用于筛选clean恢复质量。没有修改正式raw输出评价规则或增加裁剪后处理。

首次运行在K-B2处因错误地要求noisy-validation target位于[0,1]而停止，已保存失败记录；修正后有限值检查通过，5项新定向测试通过，完整26项审计成功。审计代码SHA256为`1e6fb3702312361b42bd5efb4e073feee501e6576d51fd1e9431a1947ab3f262`。当前NVMe剩余约27 GiB。

## 2026-12-15 checkpoint freeze完成

freeze前按v5的`_required_checkpoint_keys()`核对所需26项均有且仅有一个完整run；B4 `gamma_nll`通过其有效`failure.json`排除。Selection输出量程审计中的26条run记录与覆盖集合完全一致。随后显式调用`python -m scripts.run_phase_k freeze`一次写入`checkpoint_freeze_v2.json`。runner的`_load_frozen_runs()`对全部26项重新核对best checkpoint、run/config/input/source hashes、environment、train log、Selection log和protocol并成功返回26项；freeze的Screen access count为0，test flags为false。freeze SHA256为`0057e7952a2236697abfdf7f4fb4cf425a604cfc429f3a3c3c7334882d7b9bf2`。

执行时Screen capture目录、Screen cohort manifest、访问开始/完成标记、逐组CSV和analysis均不存在；GPU可用，RTX 3050 Laptop空闲显存约2,807 MiB，NVMe可用约27 GiB。Screen尚未读取。后续唯一入口为`python -m scripts.phase_k_screen_capture`，它在同一调用内启动`runner.evaluate_screen`并保存定性capture；不要再单独调用`evaluate-screen`。


## 2026-12-15 Screen 与最终训练状态

v5 正式 A 矩阵 K-A0、K-A1、K-A3-C2、K-A4、K-A5 各三个新 seed，全部完成20,000 updates；B1 clean-MSE/B3 noisy-MSE 各三个配对 seed、每个20,000 updates；B2 noisy-L1、B5 four-target mean-MSE、三项 B3 训练目标扰动各一 seed、每条10,000 updates。B4 Gamma NLL 在 step 1,768 非有限梯度，恢复重放复现，按冻结规则 FAIL，不纳入冻结 checkpoint。

正式 Screen freeze 覆盖26项。一次 Screen 访问完成后，Route B 通过冻结 A/B gate 与 Screen-C point floor；Route A 主 edge 指标因定义域内未定义值而 NOT_EVALUABLE，Screen-A 亮峰护栏失败。训练和评价细节见[最终报告](PHASE_K_FINAL_RESEARCH_REPORT.md)、[恢复清单](../../experiments/phase_k_synthetic_20261211_v5/diagnostics/phase_k_screen_csv_recovery_20261215.json)与[机器分析](../../experiments/phase_k_synthetic_20261211_v5/screen_analysis.json)。

最终图件和 seed 级 CSV 已生成。RTX 3050 Laptop 4 GB 级设备上，正式训练共同 batch64；SwinIR 的 batch128 预检 OOM，所以没有单独放宽其 batch。1TB 外置盘未用于本阶段。82份训练与Selection CSV日志已按原始字节打包为[ZIP归档](../../experiments/phase_k_synthetic_20261211_v5/diagnostics/phase_k_run_csv_logs.zip)，逐文件哈希见[归档清单](../../experiments/phase_k_synthetic_20261211_v5/diagnostics/phase_k_run_csv_logs.manifest.json)；ZIP为378,343字节，SHA256为`d139d203592fe9e54ebbdf3622380b677e9815011308c9cf8b8b8cbec789b1ae`。82份未压缩日志、展开的逐组CSV及被v2替代的旧图已在哈希核验后清理；恢复命令见[最终研究报告](PHASE_K_FINAL_RESEARCH_REPORT.md)。大型checkpoint、最终定性预测张量和原始失败Screen压缩归档留在本机；Git包含代码、报告、清单、图件、压缩日志与压缩逐组结果。
