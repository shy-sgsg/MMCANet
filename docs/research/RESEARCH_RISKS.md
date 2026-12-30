## 2026-12-30 07:56 CST Phase L最终风险与限制

- L6 EDSR noisy-M1非劣门失败（ΔPSNR−1.0930 dB，对−0.15 dB门槛）；DN→SR noisy-M1次要差值−0.9112 dB。随机M8相对fixed-M8压力PSNR−0.3743 dB，质量与容量匹配门均失败。结构/辐射护栏虽通过，不能替代主质量门；不得把conditioned-M8的描述性压力表现当作预登记候选晋级。
- L6评估仅对程序化normalized intensity和固定合成组/退化分布成立；L5是4个已访问RTC探索组的noisy-pseudo-target一致性结果。clean-reference真实SAR质量、来源地理外推和采集独立性仍未获证据。
- 项目test flags仍为false且保持封存；L6 evaluation/stress已打开，不能再用于新一轮模型选择。后续开发必须使用新的、预登记且可追溯的cohort。
- 当前系统分区仅约4.4 GiB可用、使用率约100%。当前已确认无安全清理候选；新训练前先解决容量，不触碰原始数据、checkpoint、历史结果或失败证据。
- 训练已结束；当前执行环境的`nvidia-smi`无法连接driver，因此只依据冻结run中的CUDA环境记录描述训练设备，不声称此刻GPU在线状态。

## 2026-12-30 22:11 CST post-gate诊断风险补充

- v1e在256个程序化development group上观察到方法间PSNR差值随`looks`与输入强度缩放显著变化。该单cohort、固定生成器的描述结果未作多重比较控制；不能解释为跨场景泛化、真实SAR效用或候选晋级证据，也不替代L6预登记门。
- post-gate development像元已经访问；它不能成为后续untouched confirmation。L6 evaluation/stress也已打开；project test仍未访问、未使用。
- 输出目录约28 MB，系统盘约4.3 GiB可用；没有发现可安全删除的当前任务文件。新长训练启动前仍需解决容量问题。CUDA诊断运行已在manifest登记为RTX 3050 Laptop；结束后的`nvidia-smi`无法连接driver。

# 2026-12-22 06:47 CST L6执行风险续记

第5个run到10,000/20,000步；selection继续仅用于训练过程。4/21矩阵进度和6个stage只读预审范围没有改变，不能外推为完整正式审计。保留所有日志和checkpoint；evaluation、stress与project test保持封存。

# 2026-12-22 06:20 CST L6执行风险续记

第5个run日志达到5,100步，step5,000的development selection仅可用于checkpoint过程记录。L6矩阵仍为4/21，真实全矩阵审计尚未执行；不把当前selection解释为独立性能证据。所有训练日志、checkpoint和manifest继续保留，evaluation512、stress4096及project test继续封存。

# 2026-12-22 05:57 CST L6执行风险续记

L6 v1a训练矩阵当前4/21；现有独立只读预审通过范围为4个完整run、6个stage，不能代替剩余17个run的审计。第5个run仍在训练，训练日志、checkpoint及运行状态必须继续保留。原runner源码清单集合比较缺陷由独立恢复器处理，真实全矩阵审计尚未执行；evaluation512、stress4096和project test继续封存。未发现需要改变协议或当前队列的新增证据。

## 2026-12-21 10:37 CST Phase L 组合训练状态

- L4 v3a数据银行已构造完毕；fixed臂当前step3,800/20,000，step3,500 Selection 29.7750 dB。step3,800 loss与gradient norm有限，训练正在GPU上执行。早期数据银行CPU高负载/GPU低占用已结束，不能代表训练期资源表现。
- 四臂全体仍在运行，未完成任何arm冻结或最终审计；evaluation_l4、L6 evaluation、stress、test仍关闭。L2/L3报告汇总图v5经字体修正、类别轴检查和PDF实际渲染；失败v1/v2与被视觉优化替代的v3/v4输出及记录保留，未混入正式图件。最近分区余量约20 GB，不删除任何历史或归属不明文件。

## 2026-12-22 02:11 CST L6 CUDA队列资源状态

- L6第二个正式run达到15,300/20,000 updates，loss与gradient norm有限；训练manifest为1/21 complete且evaluation/stress/test均false。`nvidia-smi`的一次独立监控查询曾报驱动不可通信，但训练日志持续增长；不据此重启或改动冻结训练。
- 项目分区约20 GB可用，本次L6 run目录约9.6 MB。持续监测资源；没有发现可安全清理且属于当前任务的临时文件，不删除历史证据、checkpoint或归属不明文件。

## 2026-12-22 02:37 CST L6队列更新

- 前两个正式EDSR-M1 run已完成20,000步，第三个DN→SR clean stage1正在运行；manifest记录2/21 complete。训练日志与manifest一致，sealed evaluation/stress及project test仍未访问。队列依旧较长，按冻结配置串行推进，不以此刻的GPU/日志状态估算方法胜负。

## 2026-12-22 02:43 CST DN→SR stage1进度

- `l1_e_s20261222`的DN→SR clean stage1达到1,500步，loss/gradient norm有限。manifest仍为2/21 complete，评价封存标记为false；报告中的运行状态已同步到最新日志。

## 2026-12-22 02:49 CST DN→SR stage1进度

- 第三个正式run的DN→SR clean stage1达到3,000步，loss与gradient norm有限；matrix manifest仍为2/21 complete，evaluation/stress/project test均false。长队列继续按原顺序运行，不以单次stage进度推断恢复性能。

## 2026-12-22 02:59 CST DN→SR stage1进度

- 第三个正式run的stage1达到5,100步，当前loss与gradient norm有限；manifest仍为2/21 complete，evaluation/stress/project test均false。磁盘余量约20 GB且L6产物占用很小，暂不清理任何历史数据或证据。

## 2026-12-22 03:07 CST DN→SR stage1进度

- 第三个正式run的stage1达到7,000步，loss与gradient norm有限；manifest仍为2/21 complete，sealed evaluation/stress/project test均未访问。维持原顺序及训练预算，避免将耗时观察误作模型质量证据。

## 2026-12-22 03:12 CST DN→SR stage1进度

- 第三个正式run的stage1达到8,100步，loss与gradient norm有限；manifest仍为2/21 complete，evaluation/stress/project test保持封存。队列继续按冻结顺序运行。

## 2026-12-22 03:21 CST DN→SR stage1进度

- 第三个正式run的stage1达到10,000步，loss与gradient norm有限；manifest仍为2/21 complete，evaluation/stress/project test保持封存。没有据中途状态修改正式矩阵或门槛。

## 2026-12-22 03:26 CST DN→SR clean stage2启动

- stage1已按协议完成10,000步，stage2运行至1,000步且日志值有限；run整体尚未完成，matrix仍为2/21 complete。evaluation/stress/project test保持封存，阶段内selection记录不得解释为方法性能。

## 2026-12-21 Phase L 状态补记（2026-12-21 10:13 CST）

- L4 v3单因素25臂全部完成且各自独立审计PASS；v3分析仅基于256个development组。组合中选`looks=1`与`intensity_scale=0.6`遵循冻结阈值，但screen与因子选择仍有development复用/选择偏差，不能视为独立鲁棒性或泛化证明。
- v3a组合训练正在CPU构造银行，CUDA梯度更新尚未开始；此时低GPU利用率不代表模型训练期间吞吐。分区余量约20 GB；暂无已确认可安全删除的当前任务临时数据。评价封存标记均false。

## 2026-12-15 Phase K 训练结束、Screen待执行

- 三项冻结鲁棒训练均完成10,000更新并通过checkpoint、101/10行日志、六项源码指纹、test flags与训练后源码闭包核验；source closure记录包含B5和三项鲁棒run。`profile-models`已完成。Screen捕获链目前核验捕获脚本、validator源码与定性协议SHA；图件入口核验并记录开始/分析完成marker哈希。Phase K全套73项测试及相关Python编译通过。
- 全仓裸`pytest tests`在AISAR因缺少`tifffile`/`rasterio`无法收集3个Phase J测试模块。使用已有环境分区后仍有跨Phase I/J失败：AISAR其余测试660通过、53失败；base环境Phase J栅格测试8通过、5失败，包含固定deadline已过的协议测试。不要将该部分验证表述为全仓通过。
- 当前系统盘可用约25 GiB，高于协议5 GiB最低值；1TB外置盘未使用。freeze与所有Screen marker尚不存在；不得根据Selection或Screen之外的值提前裁决，下一步完成覆盖审计、freeze与单次Screen。

# 研究风险与证据边界

## 2026-12-21 23:43 CST L6执行监控

- L6 v1a仍处首个正式run（8,000/20,000 updates），一次独立`nvidia-smi`查询报驱动不可通信；训练CSV之后继续推进。当前可确认的是训练循环仍在写日志，不能据此声称GPU驱动监控已恢复。若训练日志停止增长或run退出，先保存退出证据并按run/config/checkpoint/source哈希恢复；evaluation/stress继续等到21个checkpoint全部冻结审计通过。
- L6绘图脚本与两项CPU测试已经通过；实际图件生成、PDF/PNG视觉检查以及正式gate分析尚未运行，须等待evaluation产物。

## 2026-12-21 22:01 CST L5训练进度

- L5 v1z VV五阶段及VH EDSR-M1/M3-equal/RRNS和DN→SR stage1均完成5,000步，当前开始最后的VH DN→SR stage2；模型尚未统一冻结/审计，因此4个已访问开发组的评价仍未开放。
- 训练过程loss/gradient有限，单卡CUDA利用率约98%、显存约1.7/4 GiB；低显存占用不表示设备闲置。项目分区约20 GB可用，L6长队列须继续监控checkpoint增长。
- v1z开发组已用于探索并非独立确认；M3是含噪pseudo-target，没有clean SAR ground truth，结果仅支持该RTC表示域的一致性描述。

## 2026-12-21 L4组合evaluation与L5运行风险

- L4 v3a只有单seed。conditioned在所选组合输入下比fixed高9.148 dB，但名义条件低0.891 dB；必须由L6配对三seed和结构/辐射门槛判断该权衡，当前不能晋级。
- L4组合因素及组合级别由development筛选确定；evaluation_l4一次性使用后不得再用于调参或改gate。统计只描述这次程序化normalized-intensity任务。
- L5 12个地理组均曾读像元，v1z的4个开发组不是untouched holdout；M3是noisy pseudo-target，不能作为clean SAR ground truth或干净恢复准确率。
- 普通沙箱里的CUDA不可见；后续CUDA工作须使用已授权GPU执行路径并在启动前核对解释器、设备和分区空间。此次普通shell CUDA失败发生在L4评价目录创建前，没有消耗一次性评价；提权PyTorch检查和冻结评价均通过。


## 2026-12-21 L6 runner/analyzer复核更新

- **已修正：** L6 analyzer原先把formal方法逐组行数按两条/组计算；评价器实际每个method×seed×cohort×group输出一行。现按`7×3×(512+4096)=96,768`条核验，并增加纯函数回归测试。
- **已修正：** L6 evaluation成功后training manifest的evaluation/stress访问标记为true；重复恢复入口原先仍要求这些标记为false。现在只接受与evaluation complete状态、摘要SHA及封存标记一致的正常终态，同时保留最终manifest提交间隙的恢复路径。
- **验证与边界：** L6定向14项通过，`py_compile`与`git diff --check`通过；CPU假运行覆盖失败后resume、正常完成后复核与最终manifest提交间隙。未运行L6模型、未读取L6 development/evaluation/stress/test payload。


## 2026-12-20 Phase L 当前状态补记

L4 v3单因素矩阵完成并独立审计20/25臂。`random_shift_px_s20261220`完成10,000 updates，best/final Selection为30.4908193424/30.4802809879 dB，独立审计13/13通过；elapsed3,394.57秒、2.94588 updates/s、峰值allocated/reserved 524,528,128/914,358,272 bytes。当前`conditioned_shift_px_s20261220`训练日志到5,100步，最近落盘状态为5,000步；Selection 30.2337499931 dB且为当前best，elapsed1,702.91秒，数值有限，checkpoint SHA与manifest匹配。单臂仅用于development筛选；evaluation_l4、L6 evaluation、stress和test继续封存。

## 2026-12-19 Phase L 当前风险（L4 v3运行中）

- **L1单seed解释范围：** 六臂20k矩阵已完成，best clean-development Selection中noisy相对clean差0.3082/0.6767/0.3525 dB；8个阶段斜率均未触发共同延长。development曾重复用于checkpoint选择，这些数值只支持探索性骨干筛选，不支持独立泛化或投稿主张。
- **DN→SR stage1 target hash错绑：** E/F run manifest的`clean_development_target_sha256`记录为clean-HR数据hash，但runner的实际stage1选择target为clean-LR；selection role明确为`clean_development_lr`。收敛JSON披露了逐臂错绑并按冻结日志斜率计算，不修改历史run。后续训练前应修复runner，再以新run记录一致指纹。
- **L2计算时间与并发：** RTX3050 Laptop为4 GiB设备，正式运行环境见每臂manifest。clean控制、noisy M=1及M=2 fixed/dynamic已完成20,000步。M=2 fixed best/final 30.2676/29.9046 dB；M=2 dynamic best/final 30.5667/30.5068 dB，相对clean best低0.1081 dB，单seed且仅development。M=2 dynamic elapsed 6,694.47s、2.988 updates/s、peak allocated/reserved 491.7/880.8 MB，独立完整性审计通过。M=4 fixed已完成20,000步，best相对clean控制低0.1812 dB，独立审计通过。M=4 dynamic已完成20,000步，best相对clean控制低0.0838 dB，独立审计通过。M=8 fixed完成20,000步，best/final 30.5656/30.4744 dB，best相对clean控制−0.1092 dB且独立审计通过；L2八臂矩阵已完成；M=8 dynamic best/final 30.5671/30.5004 dB，独立审计通过。reference-draw诊断用固定32组train、每臂64 draws完成，迹值按M总体下降至M=8数值零附近；因各臂模型checkpoint不同，不将跨臂差异解释为单独的M因果效应。结果仅为单seed development，test/evaluation/stress仍封存。batch64和冻结配置已按协议完成。此前r92/r93为重启前共享GPU快照，不能当作当前负载。保留checkpoint、日志和恢复记录；本次外部会话退出143后从6500步续跑，恢复数值字段与中断日志一致。按用户指示不设GPU小时硬上限。
- **新队列隔离：** L2、L3、L4 development各自使用独立256 group IDs；L4 evaluation另512组，L6 evaluation保留原512组，stress 4,096组封存。cohort范围见冻结协议。禁止为了增加样本把L1 development、L4 evaluation或stress合并复用。
- **L2机制范围：** Gamma参考独立、looks=4、PSF sigma=0.8及no-change只代表受控合成normalized-intensity队列。即使多参考改善development Selection，也不等同真实SAR多时相收益；报告需同时给clean控制、noisy M=1和固定/动态reference策略。
- **RRNS目标偏差：** 现有机制Monte Carlo显示当前可靠性权重在独立参考下也可能引入负目标偏差；changes/misregistration扰动下的bias gate失败，mask存在误报/漏报。模型级L3须保留等权对照并报告偏差，oracle只作机制诊断。 冻结L3 target audit已实测：equal-mean MSE 0.002660，median/RRNS MSE 0.004900/0.005080且负bias约−0.035/−0.0336；RRNS mask排除13.66%，有效区MSE不可与全像素MSE直接比较；oracle近似equal target但推理不可用。该证据支持按冻结设计继续模型screen，不支持预写权重改进。
- **L3开发筛选结果：** 六臂独立审计均PASS；equal mean相对single的256组paired差+0.1361 dB（95% bootstrap CI [+0.1123,+0.1626]）。该区间以用于best checkpoint选择的同一development估计，存在选择偏差，不能替代独立验证。Median/RRNS/mask target具有负偏差且模型均值PSNR低约3.7–4.0 dB；mask覆盖与全像素损失不同。Oracle相对A略高但不可推理。v1a评估未访问evaluation/stress/test；下一项为L4冻结screen。
- **L4运行与条件可用性：** v3 single-factor screen已启CUDA，EDSR-Joint、25臂、每臂10,000步、batch64；fixed anchor及`random_looks`、`conditioned_looks`均完成并通过独立审计。anchor首轮审计器误将类别字段按数值解析；失败与修订记录均保留。两个looks模式的best均来自step9,000，单臂Selection不用于跨臂推断；`rrns_looks`已通过独立完整性审计；当前`random_psf_sigma`已通过独立完整性审计；`conditioned_psf_sigma`已通过独立完整性审计；`rrns_psf_sigma`已完成10,000步并通过独立审计v1b（13项全通过；best step7,000、26.4518904 dB）；两轮审计器误判均已留档并由v1b纠正。`random_intensity_scale`已完成10,000步并通过独立审计v1（13项全通过；best step4,000、26.3659994 dB）；运行峰值分配/保留显存约518/891 MB。`conditioned_intensity_scale`已完成10,000步并通过独立审计v1（13项全通过；best step5,000、29.88135695 dB）；峰值分配/保留显存约521/893 MB。`rrns_intensity_scale`已完成10,000步，best step2,000、development Selection PSNR 25.6780303 dB、elapsed 12,584.60秒、峰值分配/保留显存525,578,240/897,581,056 bytes；独立完整性审计13/13项通过。该单臂结果不用于因素间比较或晋级。当前`random_input_noise_spatial_sigma_s20261220`推进至9,500/10,000步（elapsed 12,018.82秒），本步loss、gradient_norm和learning_rate均有限。本次训练会话返回143；resume_state在6,500步，6,600与6,700步的loss、gradient_norm、learning_rate及target字段与原日志备份一致，elapsed因恢复延长。恢复记录见[恢复JSON](../../experiments/phase_l_robust_noisy_supervision_20261216/l4_v3_single_factor_seed20261220_u10000_b64_v1/runs/random_input_noise_spatial_sigma_s20261220/recovery_20261219/recovery.json)。 恢复检查点哈希核验通过。共享GPU导致吞吐下降的资源快照见D-2026-12-19-138/140及D-2026-12-19-142；保留其他作业并按冻结配置运行。RTX3050 Laptop为4 GiB显存；运行保持batch64与单卡串行。Conditioned模型只接收协议假定可由采集/校准元数据提供的输入端参数，不把它们声称为从单幅影像估计值；参考端污染参数在推理时不可得。组合因素必须过预登记的目标/质量阈值及协方差可行性检查；evaluation_l4保持未访问。
- **L5真实产品、时序与动态范围：** PC v1t成功读取96个GRD-derived RTC gamma-naught窗口，12组均满足同组窗口网格对齐，v1s WorldCover 2021 broad class diversity通过；这只是有限12-site panel，不代表完整影像级配准或所有RTC产品资格。v1u图像空间Pearson与四时相像素CV混合场景结构/变化、残余配准和测量误差，不能分离speckle-noise correlation。全部96窗的manifest最大值达1,191.6078，69窗有像元超过1，窗口中位数总体较低；MSE可能被稀疏亮散射点主导。v1x虽做了8/4组隔离，但所有组均已读取，不是独立confirmation。v1y现已只用8个训练组冻结VV/VH p99.9尺度42.8465253/8.03979567；v1z冻结了受控2×2退化、参考目标、基线、预算与一次开发报告，但尚无模型结果，且scale不能消除真实场景变化/时相噪声相关或亮点对MSE的影响。WorldCover距2026采集约五年且自身使用S1/S2，仅作辅助描述。无clean SAR reference，禁止报clean恢复精度。CDSE匿名产品仍HTTP401，AWS Requester Pays未请求；PC为本轮成功路径。
- **L6封存边界：** 目前test/evaluation/stress均未访问。最终方法与checkpoint冻结前不读这些组的图像或指标；L4 evaluation不得替代L6独立evaluation。
- **验证记录：** 已有收敛/曲线定向测试6项、数据/多参考/梯度方差定向测试15项、L5 v1x–v1z测试16项通过；本轮v1x/v1y/v1z Python编译通过。定向软件测试不等于模型正确、训练收敛之外的质量证据或真实数据资格。

## 2026-12-15 Phase K Selection量程核验

- **输出域与指标差异：** 在不读取Screen/test/confirmation的前提下，按冻结Selection或noisy-validation角色对26个checkpoint各推理512张。K-A0/K-A4/K-A5约0.56%–0.63%的输出像素超出[0,1]；clean正式方法的逐run raw/clipped PSNR均值差小于0.0017 dB。B3 `rho_0p3` 的noisy-validation单图最大绝对差0.1259 dB。该核验说明裁剪可能影响个别含噪目标样本，不能据此改变既定raw预测评价器、增加后处理或选择checkpoint。
- **诊断失败与修正：** 首次脚本将noisy-validation target误判为必须落在[0,1]而在K-B2停止；乘性噪声参考本来允许超过1。失败事件已单独留档，未产生结果文件；修复后要求预测和target为有限值、并记录target范围，第二次运行完整覆盖26项。结果见[Selection量程审计](../../experiments/phase_k_synthetic_20261211_v5/diagnostics/phase_k_selection_output_range_audit_20261215.json)。
- **解释范围：** clean Selection差异仅用于说明当前raw输出合同；noisy-validation的PSNR对含噪目标只代表目标一致性。不得把此诊断描述为Screen性能或clean-reference恢复质量。

## 2026-12-13 Phase K 服务重启恢复风险

- **服务重启恢复与进程视图：** Codex 服务重启时，A1 seed `2026121103` 最后完整记录在step11,000；随后按原命令 `train-formal-a --resume` 恢复至20,000更新。runner 跳过了全部已完成 seed，没有重新初始化该 run。恢复前仅能确认命令会话列表为空且低权限 `nvidia-smi` 不可用，未记录 checkpoint SHA；恢复后 GPU 权限视图确认只有一个 Phase K runner，同时另有 RadarDistill 训练进程占用同一 GPU。今后重启训练前须先用 GPU 权限进程视图核查计算进程，再启动恢复命令。详见 A1 seed 3 重启诊断。

## 2026-12-12 Phase K 执行风险更新

- **并发恢复：** 服务重启后，低权限进程清单未显示由授权 GPU 上下文运行的旧作业；曾有三个相同 `train-formal-a --resume` 进程竞争写同一 run。该尝试及其日志/状态均已原样归档，标为无效。此后重启前必须通过 GPU 权限进程视图确认是否已有训练实例；不能只按不完整的进程列表判断“无任务”。
- **checkpoint 间隔：** v5 每500步保存完整恢复状态。单进程恢复会按 checkpoint step 截断 `train_log.csv` 与 `selection_log.csv` 的未提交尾行，再按 RNG/optimizer 状态确定性续训；checkpoint 与日志可追溯。若确认存在并发写入、checkpoint 来源不明或无完整状态，则整次 attempt 原样归档，不将其拼入正式 run。
- **长时间无进展：** K-A0 seed `2026121102` 的唯一进程曾保持存活但三小时以上没有超过 step6200 的日志更新；从step6000恢复后已完成20,000更新。seed `2026121103` 再次在step10800后停滞约2小时45分；日志、checkpoint、stdout均已哈希归档，step10500完整状态的配置/源码及优化器、调度器、scaler、RNG合同通过核验，单进程从此状态恢复并完成20,000更新。后续仍以实际日志/设备状态判断停滞，不并发写入。
- **统计与样本：** Screen 的单侧 bootstrap p 值已在开屏前改为零假设中心化；定性样本协议冻结为按 group ID 预选并全量展示，禁止按模型得失删选。两者仍须在 Screen 完成后审计实际 manifest 与行覆盖。
- **Screen cohort 与完整性：** 独立审查发现旧 runner 比较 A/B/C group ID 的跨 cohort 相等性，与 v5 不同 namespace 冲突；同时原实现没有把 scene/looks 等 CSV 元数据绑定到 cohort manifest。新增 cohort-aware 校验及 CSV、capture manifest、cohort/prediction NPZ 的 SHA 链已完成定向测试；正式 `analyze-screen` 尚待训练结束后接入 helper，再验证。
- **噪声/场景混杂：** 冻结 v5 中 looks 完全由 group index `%4` 分配，而 scene type 由 `%8` 分配；Screen-C stress 也按 `%4` 分配。因每个 scene type 只对应单一 looks 和 stress，分层差异不能独立归因到噪声等级或 stress 条件；不得据此晋级或声称独立噪声鲁棒性。
- **源码闭包：** 独立审查发现旧训练指纹漏掉 `phase_k_theory.py` 的传递依赖，capture 之后的旧分析入口也未校验 Screen CSV SHA。训练运行中不改已冻结源文件；队列结束后需把理论依赖补入 runner 指纹并修复 analyze-screen 哈希/metadata 校验，历史 run manifest 保持原样并披露闭包缺口。
- **Selection/Screen PSNR：** `_selection_value` 对 raw prediction 计算 PSNR，统一评价器会先剪裁到 `[0,1]`。checkpoint freeze 前需仅用既有 Selection 数据核查正式模型输出范围并量化两种 PSNR 差；若存在越界，按现有 Selection 记录说明差异，不读 Screen/test 后改选 checkpoint。
- **K8 来源身份：** Mendeley 2026 Sentinel-1 多时相数据页列 CC BY 4.0，但本地 Phase E 记录确认同一 DOI 已用作 GT25 VV 表示域合成代理，不是新独立来源；单景 SAR 与 GT25 没有直接配对键，且数据不含光学配对。页面许可证不免除底层 Sentinel-1/WorldCover 归属要求。
- **状态：** A0 seed `2026121102` 已完成正式20k训练，Selection最佳30.9377 dB；完整 A/B 与 robustness 矩阵仍在进行。Screen/test/confirmation 未访问；Phase K 主结论仍未形成。

## 2026-12-11 Phase K v5 训练中风险更新

- **计算成本：** 共同 batch64、LR `3e-4`、FP16 AMP 预检通过；初始估计核心矩阵约54–62 GPU小时，尚未含所有验证与写盘开销。当前 A0 三 seed elapsed 为6,592.9–7,092.6秒，A1 两 seed elapsed 为11,290.8/13,983.2秒；A1 两次观察均较 A0 更长，仍要等待完整矩阵后再重估总时长。该数值仅为预计工时；不设 GPU 小时硬上限，运行时记录更新数、实际吞吐和磁盘空间。
- **显存余量：** 当前 GPU 为4 GiB。SwinIR batch128 出现真实 CUDA OOM，batch64通过；初筛和正式训练固定 batch64，运行过程中留意桌面占用、峰值分配与真实 OOM。
- **表示域：** 数据是 `[0,1]` normalized synthetic intensity，Gamma speckle 是受控合成退化，不是经传感器定标的真实 SAR 乘性模型；不得作真实辐射或跨传感器主张。
- **数据/统计：** Screen 是一次性新队列，需在冻结全部正式、探索、鲁棒 checkpoint、manifest、统计代码和协议 SHA 后访问。v4 对 A/B 分别预登记13项 Bonferroni 单侧护栏和最小有效覆盖，分析必须保持 A/B/C 分层、seed/group 配对；不得因失败重开 Screen。
- **监督适用性：** noisy-target 无偏结论依赖 `E[N2|X,Y]=1` 与配准/场景稳定等假设；输入—参考相关、辐射偏差、局部变化及错配会产生偏差。合成压力结果不能直接证明真实多时相 SAR 可用性。
- **真实数据：** 当前没有确认许可、来源组和可配准独立日期的真实训练队列；K8 只核查来源和实现，不启动无资格真实训练。
- **训练状态：** v4 的 A0 在4081步遇到动态 scale 262144 时，最终输出 bias 梯度非有限；同 checkpoint、同 RNG、scale4096 的重放到该步梯度有限。v5 A0 已在新目录从头启动，52项定向测试与七候选 batch64 CUDA 梯度预检通过；后续 run 仍对任何非有限 loss/梯度 fail-closed，不把中途 Selection 或训练完成解释为 gate 通过。

## 2026-12-09 Phase J-R 结项风险更新

- **资格器仍不足：** JR1 M2 误拒率单侧 95% 上界 0.05184，略高于 0.05；M1 功效不足。M4 的原计划敏感性 JSON 缺失，补充重分析只能恢复场景级状态率，缺空间 ROI 真值和覆盖，因此仍不是可用资格器。JR5 未产生合格独立地理组，真实 formal J4 未运行。
- **纹理归因限度：** JR2 模拟支持纹理限制空间 ENL 增益；S23E015 的 A/B spread 随平均期数下降、ENL 增益趋缓，但该单组无法分离纯纹理、时变、残余噪声、配准与 RTC 处理贡献。
- **JR2.3 访问偏差：** V1 的 I-role mask/有限性误入共同支持；旧 run 输出已追加 amendment，V1R1 修正并成为分析依据。堆叠 NPZ 仍会解码 I 像元，但 V1R1 的 I mask/像元不进入支持或指标。
- **时间相关估计：** 自身均值造成 `−1/(T−1)` 负相关。C0/C1/C2 的全时间对相关目标已从原 CSV 更正为 `rho_bar_T`；C1 对修正目标仍有明显偏差，C3 用真值，故 GLS 研究暂停。
- **含噪参考：** S23E015 的 noisy A/B 均值不是 clean truth；JR4 的 PSNR/SSIM 仅为同一 noisy reference 下的一致性分数，六个日期不能当独立地理样本。已知真值模拟显示参考共享偏差、参考噪声与预测误差相关时，配对 MSE 差出现明显偏差；真实 A/B 参考尚未证明满足无偏与独立假设。
- **TE1 不晋级：** 六条 40,000-update 训练和唯一 Screen 已完成。分层 bootstrap 补充重分析后，边缘幅值 MAE 主指标仍未改善（相对改善区间 [−0.345%, −0.125%]），PSNR 非劣通过，4/6 护栏未满足非劣要求；预登记 gate=`FAIL`。不重跑、不追加训练、不调整门槛。
- **GPU 资源与实际消耗：** 六条 `runtime.json.elapsed_s` 合计 161,665.59 秒（44.91 小时，记录 elapsed 而非纯 kernel time），单条峰值分配约 243–250 MiB；Screen 峰值分配 173,803,008 字节。batch64 吞吐增益 7.1%，未达到 10% 门槛，因此本轮维持 batch32。
- **运行源码时间差：** Screen 后脚本仅修复相对 `--output-root` 路径归一化；一次成功运行使用默认绝对输出根目录。运行 manifest 所记脚本哈希为运行时哈希，报告披露其与修复后的当前源码哈希不同；回归测试覆盖修复。

## 2026-12-03 Phase J 资格与恢复风险

- **J0 V1 无效：** calibration/null holdout seed 全部重叠，且 M3 未按协议 studentize；9,450 场景原始文件保留，但误拒率、检出率和方法排序均不具独立资格。V2 虽已冻结，尚未完整运行。
- **独立真实组不足：** 11 个候选中仅一个开发组通过 Q；V2/V3 评价组均未过 Q，V4 两组各缺一个 Q 日期。开发组 A/B 的 ENL 增益未过 1.5 门；独立评价合格参考为 0，J4 未运行。
- **RTC 表示边界：** DE Africa VV 为 RTC 线性后向散射产品，不是 SLC/clean truth；约 0.4–0.6 的空间 lag 相关可能混合多视、重采样、滤波与真实纹理，ENL 不能直接解释为传感器视数。
- **参考相关性：** Q 残差平均相关为负，R2 GLS 未按冻结规则启用。A/B 是否独立无偏仍未知，真实交叉参考误差不构成校准 MSE 或不确定性。
- **获取故障：** V2 有一个、V4 有两个 Q 读取失败；V4 由于 `max_retries=0` 没有可用完整组。后续需另冻结有界重试策略，不能修改本轮门槛或补齐既有组。
- **范围：** 真实 pilot、SAR恢复基线排序、原生传感器分辨率结论和 Optical 增量均未获得证据；CUDA 可用但 Phase J GPU 预算冻结为 0 小时。

## 2026-12-03 Phase I 风险更新

- **确认与多重比较：** TE1 是单训练 seed、Selection 参与选权重后的探索结果；N4 是同一 Screen 上一个恢复 seed/估计器的描述结果。二者区间只覆盖当前固定模型下场景组变化，不覆盖训练 seed，不做多重比较校正；不得用于算法晋级。
- **候选与基线预算：** I4 C0–C3 各 7k；D3 EDSR 40k；SwinIR 与学习级联各 5k×3。结果混合训练预算、容量和架构，不能解读为充分调优的通用排名。I5 没有候选通过 A/B screen，Final 未开启。
- **损失/条件作用：** TE1 均值有利但未独立复核；T4 组合恶化。N4 在 L=1/2 改善固定 L4 的 PSNR但边缘及亮点误差变高，L=6 低于固定 L4，不能称为跨噪声普遍稳健。
- **真实数据缺口：** OPERA 60 个目录候选只覆盖5个可能时序，source group 独立性未建立；OPERA/CDSE 匿名请求未取回 raster。本机复核未发现 Earthdata/CDSE 凭证；OPERA bucket 为受控访问且 ASF 临时 S3 凭证依赖 Earthdata，CDSE 下载依赖授权 token。用户暂不能配置认证；产品单位、参考稳定性、配准和输入/参考独立性均未知。详情见[本机认证复核](PHASE_I_REAL_SAR_DATA_ACQUISITION.md#2026-12-03-本机认证状态复核)。
- **预算偏差：** 46份 `runtime.json` 的 `elapsed_s` 总和为29,390.103秒（8小时9分50秒），比冻结的28,800秒总 GPU run elapsed 上限多590.103秒。训练/诊断项扣除5次预检和N4推理评价后为28,770.483秒，但仍含Selection评价与局部失败诊断；纯optimizer time未单独记录。按冻结总量口径记录超限；完成核账后没有继续GPU工作。
- **报告边界：** 合成全局归一化强度不代表定标 SAR。Phase H 文本搜索的既有访问披露继续保留；本阶段没有读取历史图像、checkpoint、confirmation/test payload。

## 2026-12-01 Phase G 方向和证据边界

- **合成到真实域差异：** Task A 使用程序参考、Gaussian PSF、area downsample 和 Gamma 强度噪声。新组复核来自同一生成器；它增加了场景实例和训练 seed，但不证明跨生成器、真实 SLC/GRD、定标精度或真实 SAR 泛化。
- **强噪声稳定性：** L=1 三种子配置 M3−EDSR PSNR 区间跨零；SSIM 与已测亮点绝对平均偏差护栏未通过。M3 不支持强噪声稳健性主张，不能将 L=4 的正结果外推。
- **成本与部署：** M3 有 83,761 参数，约为 EDSR 的 2.75 倍；当前 CPU 单场景中位延迟约为 EDSR 的 4.48 倍，并比等参数 M2 慢约 59%。该计时只来自一个 diagnostic 组；GPU latency、吞吐和峰值显存未测，效率是否值得尚未定。
- **亮点指标定义：** 任务定义写“亮点均值偏差”，候选协议字段却命名为 MAE；实现计算 `abs(mean(pred-reference))`，不是 `mean(abs(pred-reference))`。L=4 已测绝对平均偏差差值上界 +0.00894，但不能据此声称 pixel-MAE 通过；完整候选 gate 未判定。L=1 的 +0.0198 护栏失败也只针对已测绝对平均偏差。原协议、CSV 与自动决策记录保持不变，解释修正见[指标语义勘误](PHASE_G_METRIC_SEMANTIC_ERRATUM.md)。
- **训练 seed 独立性：** 三个配置 seed 中 `20261201` 与原 screen 训练 seed 相同，且 M2/M3 5,000 步轨迹逐步一致，只有两个新增训练随机轨迹。两向 seed/group bootstrap 按原冻结方案计算，但不能称为三个全新独立初始化；下一次复核应预登记三个未用于筛选的 seed。
- **级联解释：** SR→DN 首阶段是 noisy-input HR 重建器，监督目标为已知 HR reference，因此可能已抑噪，不能解释成纯 SR。方法排序只适用于当前任务和训练预算；不支持 Joint 必然优于 Cascade。
- **Task B/C 资格：** F5 AllClear 所有选定角色已用且目标是 noisy pseudo-target；SARptical development 已用于历史选择。没有新合格来源组或可信低散斑 reference，不能把旧开发组重新命名为独立 test/confirmation。
- **历史路线边界：** Phase F 光学分支处于 LR 网格，故其效用结果不否定保留 HR 信息的 Optical。C2 v2 仍 `UNJUDGED`、C3-B 仍关闭；本次不改变它们。历史 C1/AllClear confirmation 与 test payload 不在本轮访问范围内。
- **计算条件：** CUDA driver 不可访问。Task A 首轮与多种子复核实测 CPU 墙钟合计 11,363.07 秒，低于冻结 14,400 秒上限；没有 GPU smoke、训练或显存数据。CPU 结果不能代替 GPU 成本测量。

## 2026-11-30 F 阶段实验风险更新

- **F5 效用不达门槛：** Matched−M1 ΔPSNR 为 +0.03069 dB、95% CI [+0.02506,+0.03560]，低于预冻结 +0.05 dB；其他 12 项护栏通过也不能抵消该门槛失败。只适用于单 seed、160 个 AllClear development screen 来源组。
- **均值与组内表现差异：** Matched−Permuted 均值 +0.05353 dB，但中位数 +0.00066 dB，正向组约 59.4%；均值区间通过不代表普遍获益或泛化。
- **目标域与来源：** AllClear S1 是 noisy pseudo-target；固定 AvgPool2 产生受控 ×2 LR，不代表真实传感器降采样或 clean SAR。AllClear 与历史 C1 的地理 footprint crosswalk 未知。
- **解释分析依赖：** F6 为同一 160 组上的探索性相关；M2 MSE 降低率与 ΔPSNR 严格单调对应，ρ=1 不能当作独立解释证据。F6 的 Optical 边缘改进相关区间跨零，不能声称已识别可迁移 Optical 机制。
- **生成路线：** F1 的数值机制证据强，但归档历史脚本 hash 与当前代码不同，历史准确根因仍有不确定性；不同阶段的 Flow/DDIM 负结果仅否定各自冻结配置，不否定所有生成方法。
- **受保护数据：** 本轮 F3–F6 flags 均为 AllClear confirmation/test 与 C1 v2 受保护载荷未访问；项目历史 C1 confirmation 已访问的累计事实不得覆盖。
- **资源与磁盘：** F4/F5 无 CUDA OOM。外置卷约余 74 GiB、`/tmp` 约余 5.8 GiB；不得为节省空间删除 checkpoint、预测、源影像、固定输入或失败日志。

## 2026-11-28 Phase E 生成失败与广域来源风险

- **当前生成负结果：** 两项 Task B 生成候选在同一 70 组表示域 synthetic proxy 上远低于 EDSR。候选 A 的样本残差方差过大、两端饱和；候选 B 的矩匹配高斯似然不是精确 Gamma 加权和密度，单位系数引导未恢复结构并增加重投影 MAE。两者使用已选择过的 development，不能提供独立泛化结论；失败原因未被完全定位，不据此泛化否定生成模型。
- **Mendeley pseudo-reference：** Phase E 已使用该来源的 GT25 VV，但同源单景 SAR 包没有同地点/轨道/极化直接配对键，因此被排除。现有模型结果是 GT25 上的合成表示域代理；时间变化、配准误差、均值平滑及 8-bit 表示域限制其物理解释。
- **Umbra source grouping：** STAC bbox 经纬度平面重叠组件只是粗筛，不是米制距离、场景 ID 或独立来源组。10 个组件内的 11 对重访尚无栅格共配准、地表稳定、独立噪声、定标证据；公开对象清单有约 1.35 TB 数据资产，本轮仅约 1 MB 元数据。
- **AllClear：** 五份 train/validation 任务 JSON 中没有显式清单外 ROI；额外 34 个 train 角色 ROI 均无 JSON 实例，清单内 334/13 个 train/validation ROI 也无任何所查对应 JSON 实例，逐项原因未知。中心距离不替代 footprint 审计；S2 输出云去除与无 clean SAR target 仍导致任务不匹配。CC BY-NC 4.0，默认下载器会获取所有角色影像，未运行。
- **Mendeley 来源身份：** 这不是待下载的新候选；GT25 融合归档已用于既有 Task B，`fusion.rar` 保存在外置卷。官方 files API 匿名 401 仅限制新查文件清单。当前主要数据风险是其单景 SAR 包没有可核验的直接配对关系，已有 GT25 代理不可解释为真实输入/目标配对、clean SAR 或 joint SR ground truth。
- **SAR-NDIP / DG-SARFM：** 作者称百万级 noisy/FANS-denoised patch 来自八个公开 SAR 数据集；现有 README 未提供逐样本场景清单、固定 split、包体量或 SAR-NDIP 数据许可汇总。上游许可证和与本地历史数据的重叠不明；patch 数不等于独立来源组。FANS 结果是 pseudo-target，可能带平滑偏差，且不提供 Optical/SR 监督。
- **GUSO/OSDataset/QXS：** GUSO 下载约 413 GB 且二次开发要书面许可；OSDataset2.0 国别数与 patch 数不等于 restoration 独立源组；QXS 只覆盖少量城市且完整许可不清。不得按 patch 数宣称来源多样性。
- **资源与证据：** 12 小时探索账本剩余约 9.28 小时，但本轮两候选名额已耗尽；预算不能替代新 protocol。checkpoint/预测未入 Git，需保留外置卷路径和归档索引。完整边界见[Phase E 结果](PHASE_E_TASKB_GLOBAL_PILOT_RESULTS_20261128.md)与[数据路线复核](PHASE_E_BROAD_SAR_DATA_ROUTE_REVIEW_20261128.md)。


## 2026-11-26 SARptical pilot 已观察到的风险

- **局部亮回波不可评价：** 冻结高回波阈值在 306 张 development 中产生 0–6 个像素的 mask，低于 16 像素下限，因此 0/8 来源组可用于护栏。按冻结规则判失败并停止当前 Flow；不能把 NA 解释为通过，也不能回看该 development 后调低阈值。
- **单城区外推边界：** SARptical 只覆盖柏林一处城区。空间网格减少局部 patch 相邻，但八组 development 不是跨城、跨轨道或跨传感器独立确认。
- **监督目标：** target 是 SAR dB noisy observation；bicubic ×2 是表示域受控退化。当前 PSNR/SSIM 仅衡量对 noisy pseudo-target 的重建一致性，不是 clean-reference 去斑证据。
- **候选失败与开销：** Flow 单 draw 对 SwinIR ΔPSNR −2.6412 dB，SSIM/EPI 也下降；背景偏差 8/8 组恶化。单 draw 推理约为 SwinIR 的 4.73 倍，四 draw 为 18.65 倍。该成本/结果针对本配置，不泛化至所有生成模型。
- **记录完整性：** 两个早期失败 run（损坏归档、训练入口 `NameError`）保留；有效重试和 finalizer replay 的逐图指标一致。finalizer 不重训、不改 checkpoint 或评价门槛。
- **数据与保护集：** 获准的 916/306 train/development SAR 样本已用；306 张 confirmation 仅保留分组 metadata，未读图像载荷；test 和 Optical payload 未读。外部结果目录含 checkpoint/预测，不入 Git。

完整证据和决策见[2026-11-26 Research Decision Review](PHASE_D_SARPTICAL_SPATIAL_PILOT_RESULTS_20261126.md)。

## 2026-11-25 SARptical pilot 与更广来源数据风险

本节是执行前风险快照；“完整设计尚待确认”和“图像载荷尚未解码”的状态已由 2026-11-26 运行记录取代。

- **空间覆盖：** SARptical 仅覆盖柏林单一城区。候选 spatial-block split 为 28 组、角色 12/8/8；即使 pilot 通过，也不是跨城或跨地区独立泛化证据。
- **目标解释：** SAR target 为 dB 幅度观测，没有 clean SAR ground truth。拟议 x2 bicubic 是表示域受控退化，模型指标衡量 noisy pseudo-target 一致性，不能证明真实去斑。
- **模态对齐：** 官方资料只支持 SAR/Optical patch 中心近似对应，成像几何不同。当前 pilot 不读 Optical；未来不能直接将其用作像素级监督。
- **更广数据：** BigEarthNet v2/reBEN 的 `s1_name` acquisition 时间代理在官方 train/validation 间有 241 个共享组，覆盖两角色 97.86%/99.95% 的记录；这不是完整产品级 scene ID。patch 单元代理无同格交集，但有 23,453 对八邻接格点，足迹/米制间距未核。官方 validation 不可直接用作独立来源组 development；必须重划且保留 test payload 不用。数据为 10 m 分类 patch，无 clean SAR reference。
- **跨数据源身份：** C1 v2 train/development staging 只提供 `ROIs1158_spring`、`ROIs2017_winter` 和数字 scene/patch ID，没有坐标或采集时间。由于 BigEarthNet 同为 Sentinel 数据，不能证明本地 C1 与其不重叠；需要官方 ROI 地理/时间 crosswalk 或可核验的不同源数据。
- **容量与路径：** 根卷可用 6.05 GiB、`/tmp` 可用 7.45 GiB、挂载 NTFS 卷可用 89.15 GiB；BigEarthNet S1 压缩档约 54.4 GB。大载荷只可在核实来源组、C1 重合和流式提取方案后下载；不完整解包，训练前重算峰值空间。
- **协议审批：** 高层 pilot 范围已获用户接受；完整方法设计尚待用户确认，确认前不生成 split、不读 SAR payload、不训练。

证据见[SARptical pilot 设计](PHASE_D_SARPTICAL_SPATIAL_PILOT_DESIGN_20261125.md)、[数据源审计](PHASE_D_BROAD_SAR_DATA_SOURCE_AUDIT_20261125.md)与[BigEarthNet 元数据报告](PHASE_D_BIGEARTHNET_METADATA_AUDIT_20261125.md)。

## 2026-11-24 Phase D D1/D2 与新数据获取风险更新

- **EDSR 结果范围：** EDSR 仅一个 seed；development 200 张/19 组已反复用于训练和选择。ΔPSNR 正向且区间不跨零是探索信号，不等于独立泛化、投稿级提升或发表 SAR 方法比较。SSIM/EPI/亮点区间包含零。
- **基线内容绑定：** EDSR run 当时未在读取前核验 SwinIR 来源 manifest 或记录预测 SHA-256；SwinIR 自身任务 checkpoint 也未由 source manifest 记录其 SHA。训练后哈希审计将解释限定为探索性配对，不替代未来的预运行绑定合同。
- **D2 guidance 实现缺口：** 当 `z<0,y>0`，频域振铃可让正值观测落在 clamp 零梯度区；posterior guidance 无法修正该残差。新增诊断测试验证这一实现事实。当前 Pilot 已停止，缺口不用于解释所有失败，也不支持按旧协议重跑。
- **数据获取认证阻塞：** TUM 页面列出 SEN1-2 与原始论文，但 MediaTUM 记录返回 HTTP 429。匿名 rsync 清单返回认证失败；公开口令只在非官方来源找到，自动审查拒绝使用。未触及 payload；继续需官方凭据或用户明确批准。
- **磁盘：** 2026-11-24 收尾复测根分区可用 16.71 GiB、`/tmp` 可用 2.93 GiB；Phase D worktree 约 1.589 GiB，主仓库 `data/` 约 8.677 GiB。`/tmp/gmti-cuda-run-20261124` 属于其他任务，未清理；本轮清理两次专用 `.pyc` 临时缓存共 91 个文件（1,991,907 字节）。checkpoint、预测样本和失败证据有复用价值，保留。
- **阶段资格：** C2 v2 仍 `UNJUDGED`，新独立 development 尚未取得，C3-B 不启动；旧 development 不可当作新泛化验证。


## 2026-11-24 SAR-only Published Baseline / Diffusion 结果风险

- **证据范围：** 所有模型结果来自单 seed 和历史重复使用的 C1 v2 development（200 张/19 组）；组 bootstrap 区间不消除 split 复用、来源地理独立性未知或多重试验风险，不能宣称独立泛化。
- **目标表示：** 8-bit normalized noisy pseudo-target 的 PSNR/SSIM 是表示域一致性分数，不是 clean SAR 恢复质量、辐射定标误差或物理一致性证据。
- **生成分布：** 每臂只有 4 draws；样本 spread、CRPS、energy score 与 variogram score 均没有真实或校准后验参照，不能命名为可信不确定性或真实 speckle 分布。
- **结果与主张：** 当前 Conditional 和 SwinIR-centered Residual DDPM 均在主要像素/结构指标上落后于确定性参照；停止这两种具体设置，但不将单 seed 负结果外推为所有 diffusion 无效。Residual 条件改善了直接 Conditional DDPM 的退化，仍未达到基线。
- **方法谱系：** SwinIR 是随机初始化的 SAR 单通道任务适配版；C2 是项目内部基线；DSRKD 作者代码/权重尚未取得，CD-SW 作者身份、许可、代码树与报告配置存在未核实项。不得称为发表方法精确复现或强发表基线比较。
- **连续性缺口：** Residual 训练从 epoch 24 checkpoint 恢复并成功完成 30 轮；epoch 1–23 的逐图选模记录没有保留，只能重建逐轮标量日志，并在报告中披露。最终 200 张逐图生成/评价结果完整。
- **计算成本与空间：** Residual 四 draw 采样约为 SwinIR 单次推理的 110.8 倍；续训、采样和汇总记录未见 CUDA OOM，Residual 原进程 epoch 24 后退出原因未知。最终临时分区约剩 1.8 GiB；checkpoint、固定输入和生成样本均有后续复用价值，不作自动清理，启动新任务前需重查余量。
- **阶段资格：** 本轮无 Optical 输入，不能更新匹配光学效用假设。C2 v2 gate 仍未判定、新 independent development 不存在、C3-B 未获本轮授权；不把 SAR-only 结果用于解锁 C3-B。

完整结果和限制见 [2026-11-24 Research Decision Review](SAR-only%20Published%20Baseline%20与%20Diffusion%20决策复核_20261124.md)。

## 2026-11-23 SAR-only Published Baseline / Diffusion 启动时风险快照（历史）

- **外部 baseline 身份：** 当前可执行 SwinIR run 使用发表通用架构的单通道 SAR 任务适配版、随机初始化及本地 noisy pseudo-target 数据，不是论文 SAR 方法或作者权重复现。C2MatchedJoint 是内部对照。DSRKD 作者代码/权重尚未取得；不可用重写实现冒充。
- **直接 SAR 扩散代码：** 题名对应的 CD-SW 公开仓库已找到，但维护者与论文作者身份未核实；发布状态在 IOP 正文访问受限时无法由出版方页面复核。README 的训练脚本与代码树不符，配置的默认数据/随机退化和当前固定输入不同，扩散步数硬编码 4 而 README 写 1,000，预训练权重待发布，根目录无通用 LICENSE。暂不能将仓库报告指标映射到本地，也不能称作可复现官方结果。
- **训练状态与资源：** SwinIR 已完成 20/30 轮，当前 best development 组均衡 PSNR 为 21.5696 dB（第 15 轮）。训练仍在运行，不能报告为最终结果。用户允许并行 GPU 评价且取消 3 GiB 门槛；最近 GPU 快照已用 2,190/4,096 MiB、利用率 99%，SwinIR 峰值 allocated 558.4 MiB，无 OOM。若出现真实 OOM，按预登记新目录回退配置并保留失败证据。
- **磁盘观察：** `/tmp` 尚有约 6.8 GiB，本轮 SwinIR run 目录约 31 MiB；`/home` 分区可用空间快照在约 26–42 GiB 间变化，未归因于本轮输出。暂未找到可安全清理且归属明确的历史内容；扩散生成前再次核对空间。
- **数据与证据：** development 已重复用于历史训练/选择；单 seed、单 split 只支持范围受限探索。归一化 8-bit noisy pseudo-target 的 PSNR/SSIM 不等同 clean SAR 恢复质量或辐射物理保真；4 draws 的 CRPS/energy/variogram 分数有明显小样本局限，不称校准不确定性。
- **阶段资格：** 本轮只用 SAR 数据。HSFMamba 需 optical 输入且 C2 gate 未判定、新独立 development 缺失；不在本轮访问 optical，也不将 SAR-only 结果解读为 optical 增益证据。

## 2026-11-23 C3-A 获准后仍受外部 CUDA 计算与显存门槛阻塞

- **资源观察：** 提权设备可见；14:24 第 49 次预检重新看到 AISAR Python PID `589855`（166 MiB）；GPU 空闲约 2.91 GiB、利用率 73%，仍低于 3 GiB 门槛，且存在并行 CUDA 计算。此前 PID `426517` 已结束；显存快照会波动。等待外部任务结束并满足显存门槛后再运行，不降低门槛。
- **执行边界：** 训练入口已在读取影像前拒绝启动，未创建 run。不得终止外部任务、与其并行训练、改用 CPU 或降低协议门槛。待进程结束后再做一次新鲜预检。
- **实现风险：** 原预检把桌面 `nautilus`、`resources` 图形上下文也识别为计算阻塞；经 `nvidia-smi` 名称核验后仅从阻塞列表排除这两个程序，未知进程仍 fail-closed。该修正没有改动冻结协议的 `concurrent_gpu_training=false` 或 3 GiB 配置。
- **结论边界：** 目前没有 C3-A 模型训练、生成样本或性能结果；95 项软件回归不能替代真实 GPU 实验。来源、划分和 development 重复使用的限制仍然有效。详见[GPU 预检报告](../../experiments/diagnostics/c3a_gpu_preflight_20261123_v1/报告.md)。

## 2026-11-22 C-Transition 数据、训练与观测主张阻塞

- **新开发集缺口：** C1 v2 的 131 个来源组已全部分配，既有 development 已重复用于选择；现有目录互斥不证明地理/采集/footprint 独立。数字编号 2k PNG 没有来源 crosswalk。正式 optical 增益与频率迁移仍缺未使用的合格 development 来源组。
- **训练阻塞：** 用户训练暂停仍有效。GPU 可见且 CUDA 可用，但快照空闲显存 1,971 MiB、利用率 98%，低于冻结 C3-A 的 3 GiB 门槛；不得据 CUDA 可用自行训练。
- **物理表示：** C3-A target 是 8-bit normalized noisy pseudo-target，没有定标幅度/强度/功率及经核验成像模型；不可据该数据宣称真实 speckle 或 SAR 物理一致性。
- **评价覆盖：** 冻结 C3-A v3 不含 TBR、亮区 MAE、前向观测残差；不可将这些指标说成已完成，也不可追溯改协议。需另版方案且满足数据资格后才可实施。

具体证据与最小解锁条件见[C-Transition 准备度审查](C_TRANSITION_READINESS_REVIEW.md)。

## 2026-11-14 频率分辨 LMMSE 数值核验仍有显著表示域外推风险

纯合成复高斯单频实验验证了闭式风险差实现与频率趋势，但不包含图像空间结构、真实光学–SAR 跨模态关系、局部形变、乘性 speckle 或网络训练。理想化模型中的“高频/高位移方差→较低线性增益”只能作为可检验假设，不能解释为真实数据配准规律或光学效用证据。继续真实数据 screen 前仍需核验来源/配准依据并预先冻结合格 split。见 D-2026-11-14-018 与[核验报告](../../experiments/synthetic_cpu/optical_shift_frequency_lmmse_cpu_20261114_v1r2/results/报告.md)。

## 2026-11-09 通用生成机制先例不可外推为 SAR 方法证据

CODSR 的单步扩散、梯度区域先验激活与 LQ 特征调制均在自然图像超分语境下验证；条件 Flow Matching 贝叶斯后验工作针对模拟式推断。它们限制宽泛新颖性措辞，但不能支持本地 SAR 任务可行性、匹配 optical 的增益、SAR 观测一致性或光学错配安全性。未经本地任务匹配实验，不得据此移植模块或推断有效。来源与限制见[审查报告](../../experiments/literature_audits/flow_and_one_step_sr_prior_art_20261109_v1/审查报告.md)。

## 2026-11-09 通用后验/控制结果不可外推为 SAR 物理证据

ICLR 2026 的已知后验统计基准使用离散 Lévy 先验与线性逆问题；MPC-Flow 本轮只核验到出版方摘要。二者不能证明本地 normalized-PNG/noisy-pseudo-target 具有可用后验似然，也不能证明 Flow 推理控制适用于 SAR 斑点、光学引导或亮散射体。已完成的六维高斯混合 CPU 评分实验仅验证该合成后验下的 CRPS/边际覆盖行为；严禁把它描述成真实 SAR 校准、生成模型结果或 C3-A 晋级证据。MPC-Flow 正文未读取，细节只能在获得新可读一手来源后补核。见[文献审查](../../experiments/literature_audits/posterior_sampling_statistical_benchmark_20261109_v1/报告.md)及[CPU 诊断](../../experiments/synthetic_cpu/posterior_score_calibration_cpu_20261109_v1r1/报告.md)。

## 2026-11-09 方法诊断首轮维度实现偏差

已知后验诊断首轮代码使用 `d=5`、32 个高斯成分，而预登记协议规定 `d=6`、64 个成分。新增维度检查发现不一致；首轮数值不采纳，但原脚本、CSV、JSON 与失败记录均保留。v1r1 只将实现对齐原协议，未改变模型、样本数、指标或成功阈值，且输出到新唯一目录。该事件说明方法脚本的关键配置仍需增加与预登记参数直接绑定的断言。见[首轮状态记录](../../experiments/synthetic_cpu/posterior_score_calibration_cpu_20261109_v1/运行状态.md)和[v1r1 结果](../../experiments/synthetic_cpu/posterior_score_calibration_cpu_20261109_v1r1/报告.md)。

## 2026-11-09 固定亮点阈值受目标均值与乘性分布影响

整数形状 Gamma 的解析诊断显示，在背景均值 0.04、目标均值 0.12–0.45、形状 4/16/64 的设定下，固定阈值 0.25 的单 draw 命中率从 8.72×10⁻¹² 到 0.999989；独立像素假设下整图至少一次误报率随形状从 0.002674 降至极小值。整图概率基于 64×64 单目标、16 draws 和像素/draw 独立，真实空间相关、归一化映射及模型误差均未覆盖。故不能把 0.25 当通用阈值或将解析误报率解释为真实 SAR 风险；局部量保持未启用候选。见[阈值敏感性报告](../../experiments/synthetic_cpu/c3a_bright_scatterer_threshold_sensitivity_cpu_20261109_v1/报告.md)。

## 2026-11-09 稀疏亮点与图幅会影响全图分差的解释

合成单亮点扫描中，图幅从 64×64 增至 256×256 时，目标密度降低 16 倍，三项全图评分的漏检−正确绝对分差约缩小 15–16 倍。共享噪声条件下仍有较高正差比例，但该比例不是模型层面的检出概率，且跨图幅原始分差会混入目标密度。局部统计阈值 0.25 只在本次预设亮度和噪声下测试，尚无跨背景、幅值、噪声强度或真实模型证据。故把图幅/目标密度作为分数解释边界，局部护栏仅保留为候选；不改变 C3-A v3 或 gate。见[评分敏感性报告](../../experiments/synthetic_cpu/c3a_bright_scatterer_metric_sensitivity_cpu_20261109_v1/报告.md)及[图幅敏感性报告](../../experiments/synthetic_cpu/c3a_bright_scatterer_resolution_sweep_cpu_20261109_v1/报告.md)。

## 2026-11-09 SEN12MS train_list 正文及跨版本身份无法核验

官方作者训练清单页面未展示正文，当前 raw 访问接口不可用；三个仅限 C1 train 角色的精确检索未得可核验结果。清单曾在先前审计中按哈希读取，但正文没有保留，因而不能在本地完成当前 C1 train/development 的逐文件 join。不得把检索无结果解释为无匹配，也不得把 SEN12MS GeoTIFF 的地理参考应用到 C1 v2 PNG。地理、采集和 patch footprint 独立性继续未知。见[获取尝试报告](../../experiments/data_audits/c1_sen12ms_trainlist_access_attempt_20261109_v1/report.md)。

## 2026-11-09 C1 来源版本之间尚无地理坐标身份连接

SEN12MS 发布版提供 georeferenced GeoTIFF 和可解析的 ROI/patch 命名，但当前没有证据把这些文件逐项连接到冻结 C1 v2 SEN1-2 PNG。直接把相同 seed/season/patch 字符串视作同一坐标会越过版本身份验证；分类训练清单也不能替代 C1 冻结划分。维持 C1 地理、采集与 footprint 独立性未知。见[路线复核](../../experiments/data_audits/c1_sen12ms_georeference_crosswalk_recheck_20261109_v1/report.md)。

## 2026-11-09 方向与距离覆盖仍有未验证范围

横纵相关值互换的受控合成案例中，逐边变差分数能检出轴向错配，但 h=8 的逐目标排序比例仅为 0.593；相关强度 sweep 另有 ρ=0.4、RBF 真值条件未过排序门槛。两项结果说明不能只报告一个相关强度、真值方向或 lag，也不支持将四尺度等权设置视为普遍选择。非平稳结构、复杂边缘、亮散射点和本地 SAR 表示仍未验证。见[轴向错配报告](../../experiments/synthetic_cpu/c3a_spatial_variogram_anisotropy_cpu_20261109_v1/report.md)及[相关强度报告](../../experiments/synthetic_cpu/c3a_spatial_variogram_correlation_sweep_cpu_20261109_v1/report.md)。

## 2026-11-09 多尺度变差分数的区分能力依赖相关强度和真值方向

相关强度敏感性实验在 8 个 ρ/真值条件中有 7 个达到预登记门槛，但 ρ=0.4、RBF 真值的正确排序比例为 0.600，低于 0.65，即使配对平均差区间仍高于零。该差异表明单一协方差配对上的平均表现不能保证不同参数与真值方向都具有良好逐目标区分力。仍未测试非平稳纹理、散射点、边缘、真实 SAR 或模型集合；不得把 lag={1,2,4,8} 等权配置直接用于正式评价。见[敏感性报告](../../experiments/synthetic_cpu/c3a_spatial_variogram_correlation_sweep_cpu_20261109_v1/report.md)。

## 2026-11-09 只用近邻变差分数会漏掉长程依赖差异

预登记的 AR(1)/RBF logistic-normal 诊断让两模型保持相同边际及 1 像素相关。`h=1` 变差分数逐目标排序接近机会水平，而 `h={1,2,4,8}` 等权平均在本构造中能识别正确协方差。此结果提示未来空间评分应明确距离支持范围；但它仅覆盖一个小型平稳可分离场，不证明四尺度或等权最适合 SAR。正式使用前须在多种已知结构案例中预验证，并在补充协议中固定 lag、权重、边界与汇总。不得据此修改 C3-A v3。见[报告](../../experiments/synthetic_cpu/c3a_spatial_variogram_multiscale_cpu_20261109_v1/report.md)。

## 2026-11-09 IOP 直接 SAR JDSR 线索仍只有二手摘要

对精确题名的 `edu.cn`、机构仓储及 arXiv 搜索没有发现新的可读取全文；这不证明作者稿不存在。当前不能从 ResearchGate 摘要确认具体方法、数据协议、代码或结果，须继续避免把它写成已核实先例或与本地方法比较。IOP 正文入口受限时不反复请求；仅在出现新的可验证一手全文/作者稿时恢复。见[路线补查](../../experiments/literature_audits/frequency_enhanced_sar_jdsr_source_check_20261107_v1/report.md)。

## 2026-11-09 C3-A 缺少可识别的训练 checkpoint

当前没有识别到绑定冻结 C3-A v3 的训练 run 和 `best.pt`，因此不能借现有评价器在 CPU 上验证模型输出。不能用随机初始化或其他任务/协议的权重代替。训练保持暂停，C3-A 质量仍未知；恢复训练并生成可复核 run 后再做 development 评价。见[预检报告](../../experiments/diagnostics/c3a_cpu_evaluation_checkpoint_preflight_20261109_v1/report.md)。

## 2026-11-09 复数 SAR PDE 扩散去斑已存在，但不能迁移为本地物理证据

PCSDD 报告了复数 SLC 上的 PDE 漂移、扩散 score 修正、blind-spot 自监督和强度域 Gamma 似然。泛称“物理引导扩散去斑”或“复数 SAR 扩散去斑”不应作为本项目独占主张。该方法未解决超分观测算子、光学增益或错配回退；其 SLC/Gamma 假设与本地 normalized 8-bit PNG/noisy pseudo-target 不同，直接移植会引入未验证的表示与噪声假设。正文对盲点掩码 `M` 的符号约定与输入式、监督集合定义不一致；实际代码实现未核实，不推断发生泄漏。作者公开全文已审阅，但代码、版本关系及场景级划分仍未核实。见[审查报告](../../experiments/literature_audits/pcsdd_complex_diffusion_despeckling_fulltext_20261109_v1/report.md)。

## 2026-11-09 评分函数单图 CPU 耗时不能代表完整评价预算

当前实现对一个 `[16,256,256]` 合成集合的单图中位耗时约为 7–17 ms；该测量不含模型采样、输入/输出 I/O、批处理开销或统计重抽样，也未测峰值内存。它只适用于本次主机与实现，不足以推断 200 张开发集的真实耗时或任何 GPU 运行时间。正式补充评价的资源预算仍需按冻结的模型、图像、draw 数和输出策略另行核算。

## 2026-11-09 候选评分量代码通过已知案例仍不等于正式图像评价

`scripts/distribution_metrics.py` 在小型 `[0,1]` 合成数组上通过 10 项定向 CPU 测试，覆盖三种候选评分量的有限已知值与输入校验。测试不检查高维真实生成集合、不同掩膜/边权、分组不确定性或实际成本，也不证明分数适合当前 SAR/noisy pseudo-target 任务。工具未接入冻结 C3-A v3；不得据此解释模型质量、校准或阶段 gate。未来启用前仍须依照补充设计冻结数据身份、样本数、汇总、空间边、存储及分析协议。

## 2026-11-09 合成多样本评价诊断不能直接确定本地 draw 数或校准

二维双峰诊断显示能量分数和模态统计可区分指定例子中的均值塌缩、单峰矩匹配及模态偏置；图像域已知案例显示逐像素 CRPS 会漏掉边缘分布相同的空间依赖错误，而邻接变差和归一化整图能量分数在该构造中能识别它。评分规则来源还指出，能量分数对相关结构失配的敏感性可能有限；变差分数虽适当但非严格适当，可能漏掉其所选配对幂矩未编码的联合分布差异。因此任何单项指标都不够。样本数敏感性观察仅在二维例子中成立。实验未覆盖真实 SAR 高维结构、真实 draw 相关性、场景分组或运行成本；N=16/32 不得转成真实模型 draw 数建议或统计保证。未来本地生成分布评价须另行预登记方法并保留重算所需的样本/统计产物。见[评分规则来源核验](../../experiments/literature_audits/proper_scoring_rules_multisample_eval_20261109_v1/report.md)、[二维评价量诊断](../../experiments/synthetic_cpu/c3a_distribution_metric_sanity_cpu_20261109_v1/report.md)、[样本数诊断](../../experiments/synthetic_cpu/c3a_distribution_draw_count_cpu_20261109_v1/report.md)与[图像域诊断](../../experiments/synthetic_cpu/c3a_image_distribution_metrics_cpu_20261109_v1/report.md)。

## 2026-11-07 Amieva 论文的整集百分位归一化发生在场景拆分之前

全文描述以完整影像集合的每 band 第 0.1/99.9 百分位设定归一化，再做整景 train/validation/test 拆分。这会使保留场景的像素值分布参与预处理尺度，是评估隔离风险；目前不清楚输入与参考统计量是否分别计算，也没有证据证明 test 标签参与训练、按 test 指标选模或调参。不得将“分布暴露”升级表述为“标签泄漏”或断言其结果已被量化污染。此论文数据/任务不同，不据此推断本地管线存在同样问题。见[全文审查](../../experiments/literature_audits/amieva_direct_fulltext_followup_20261107_v1/report.md)。

## 2026-11-07 直接 SAR 联合扩散 DOI 线索仍缺一手全文

二手条目指向题为 *Frequency-enhanced diffusion prior network for joint SAR image despeckling and super-resolution* 的 IOP 论文及 DOI `10.1088/1361-6501/ae8686`；IOP 正文访问受限，公开检索未找到可验证作者稿。虽然题名与直接 SAR JDSR 高度相关，当前不能据摘要确认具体任务、数据、指标或方法，更不能据此比较本地方法。完整获取路径和二手证据边界见[来源报告](../../experiments/literature_audits/frequency_enhanced_sar_jdsr_source_check_20261107_v1/report.md)。

## 2026-11-07 项目分区余量低且短时读数波动

本次复核的最新只读 `df` 读数为 20,336,058,368 字节可用（约 18.94 GiB，96% 使用率）；此前同日读数在约 12.30–21.76 GiB 间变化，波动原因未定位。仓库目录约 12.96 GB，主要是 `data/` 约 9.43 GB 和历史 `experiments/` 约 1.72 GB。当前新增相关样本诊断约 60 KB、IOP 来源审查约 4.5 KB；Amieva 与 ICSP 两个审查目录磁盘占用约 28 KB，均不能解释多 GB 波动。数据和历史结果/失败证据/checkpoint 均没有安全清理依据，因此保留。任何后续训练或长评价启动前重新核对分区、估算输出和缓存需求；不得为释放空间删除归属不明或可复用产物。

## 2026-11-07 生成 draw 相关性会限制像素均值收益

共同 Gamma 分量纯合成诊断显示，K=8 时 draw 相关系数从 0 增至 0.5、0.9、1，PSNR 增益从约 9.03 dB 降至 2.49、0.40、0 dB。真实模型的 draw 相关性尚未测量；因此不能把独立噪声的均值收益外推到真实 Flow/Diffusion 输出。未来若报告聚合点估计，须记录随机种子、draw 数与输出关系，并分别报告单 draw 与集合/分布评价。此模拟不构成相关性校准或模型证据。见[诊断报告](../../experiments/synthetic_cpu/c3a_correlated_draw_mean_cpu_20261107_v1/report.md)。

冻结的 C3-A v3 只输出逐 draw 标量指标、逐像素标准差和组级汇总，不保存预测图或计算均值图/分布/显式依赖统计。协议未要求这些项目，因此当前没有实现缺陷；未来若需回答均值或生成分布问题，现有结果文件不足以事后恢复预测图，须在运行前另设协议与所需产物。见[C3-A 静态审查](C3A_MULTI_SAMPLE_DEPENDENCE_AUDIT_20261107.md)。

## 2026-11-07 多样本像素均值可能混淆生成真实性与点估计质量

独立 Gamma 合成诊断显示，多 draw 像素均值会降低 speckle 方差、提高 ENL 与 PSNR；因此仅凭均值图 PSNR 上升，不能推断单次生成样本更逼真或 SAR 结构更可信。该关系仅在预设独立 Gamma 模型下验证，不能假定学习模型 draw 独立。C3-A 现有逐 draw 汇总未发现此实现问题，无需改协议；未来报告须区分单 draw、样本波动和像素均值点估计。详见[CPU 诊断](../../experiments/synthetic_cpu/c3a_sample_mean_variance_cpu_20261107_v1/report.md)。

## 2026-11-07 SAR 两阶段潜扩散超分先例降低宽泛新颖性空间

MONTI 2026 非归档作者稿已有 SAR-only“结构超分后扩散生成散斑”路线。它不覆盖 optical 条件、联合去斑/超分的任务匹配比较、SAR 观测一致性或错配回退；本项目只能围绕这些具体问题提出主张。其 train/validation 场景分配与代码版本未核实，不将论文作者结果当成本地复现。见[全文审查](../../experiments/literature_audits/monti_two_stage_sar_sr_20261107_v2/report.md)。

## 2026-11-07 正式执行入口曾让资源错误遮蔽授权错误

无 GPU 时，部分正式入口先检查 CUDA，导致冻结授权或 checkpoint/input 绑定错误未能优先显现。相关顺序已调整并由合成测试覆盖；正式推理/评价仍要求 CUDA。当前唯一未通过的软件用例是历史 B1 产物与当前源码的 pinned hash 不一致，属于历史来源可追溯性闸门，不通过改写旧 hash 消除。详见[核验报告](FORMAL_PREFLIGHT_CPU_AUDIT_20261107.md)。

## 2026-11-07 C2 全 development 描述结果受重复使用限制

v5 CPU 诊断覆盖每条件 200 个 development 样本和 19 个来源组，但这些样本已用于训练/模型选择；来源组等权描述不能替代未用于选择的独立验证，也不能改变 C2 v2 fail-closed gate。目标—背景对比误差不是总体 SAR 恢复质量指标，不能从其小幅变化推断 optical 总体有用或无用。维持非门槛解释，confirmation/test 继续封存。

## 2026-11-07 SAR 条件 Flow 文献版本与拆分信息不完整

SAR-to-optical flow 的 IEEE 索引记录提供摘要级信息；全文来自同题名 ICLR Workshop 作者稿。期刊全文与 workshop 稿的逐版关系、按城市/场景分组的 train/test 划分及可复现代码未核实。该文只能用于收窄通用方法主张，不能作为本地任务的实验或公平性证据。

## 2026-11-07 C1 数字 PNG 与冻结来源 SHA-512 无精确交集

既有本地 PNG 上游哈希交叉表与冻结 C1 train/development 的 3,600 个来源模态 SHA-512 命中为零，无法恢复数字文件名映射。零字节哈希命中不等于像素不相同，也不排除重编码内容；本地 PNG 的来源和版本仍未证实。该路线只使用元数据，未读取影像、confirmation/test 或结果；不把历史 validation 当作模型证据。见[来源映射审计](../../experiments/data_audits/c1_v2_numeric_png_source_crosswalk_20261107_v1/report.md)。

## 2026-11-07 10:01 项目分区剩余 16.85 GiB

当前项目所在分区剩余 `18,095,988,736` 字节（16.85 GiB，使用率 91.3%）。本轮产物体量轻，无需清理；不删除归属不明的历史结果、checkpoint 或数据。任何长训练/评价启动前重新检查空间。

## 2026-11-07 C3-A 角色限定取数路径符合冻结范围

源码显示 C3-A runner 只为 train/development 加载 SAR LR 与 pseudo-target；confirmation/test/optical 载荷标记必须为 false。该结论不代表数据载荷实际读取或训练结果已验证；本轮仅核对代码。见 D-2026-11-07-034。

## 2026-11-07 C3-A 续训绑定路径错误已修正

C3-A 代码摘要清单曾指向不存在的旧模块路径，会阻塞续训绑定构建。现改为实际导入的 `MMCANetV2/phase_c2_matched.py`，并以隐藏 GPU 的纯合成续训回归验证。该修复仅解除软件阻塞，不是模型结果，也不构成恢复训练授权。见 D-2026-11-07-033。

## 2026-11-07 C3-A 公式与实现相符仍不证明模型质量

冻结条件流目标与 Heun 采样在当前源码中一致；这排除了所审查路径的直接公式偏差，但尚无训练收敛、预测质量或 C3-A 阶段证据。不能把协议一致性写成性能结论。见 D-2026-11-07-032。

## 2026-11-07 C1 文件命名相容性不能替代地理交叉表

C1 v2 的 train/development 路径格式与 SEN12MS 作者仓库 README 示例相容，SEN12MS 论文也称沿用 SEN1-2 的随机 ROI 与季节定义；这些事实不足以证明 C1 场景编号、坐标、采集记录或 patch footprint 与 SEN12MS 一一对应。没有角色隔离的一手元数据交叉表前，仍只能报告来源场景文件夹互斥。见 D-2026-11-07-031。

## 2026-11-07 09:05 项目分区可用空间持续波动

08:51 至 09:05，可用空间由 `20,657,430,528` 降至 `18,089,914,368` 字节（约 16.85 GiB，97% 使用）；同期纯合成实验和审查记录仅产生轻量文件，不能解释约 2.4 GiB 变化。没有删除归属不明内容；长任务启动前须重新核对空间。

## 2026-11-07 共享 Yeo–Johnson 参数的高斯化幅度依赖信号强度

固定 `L=8` 的合成 `Y=sN` 对照中，共享 `lambda` 在五档信号水平都降低条件标准化后的 KS 距离，但改善幅度并不相同。结果依赖拟合混合、独立校准方式和有限信号网格；不说明变换保持辐射量关系，也不证明对项目 PNG/noisy pseudo-target 适用。见 D-2026-11-07-028。

## 2026-11-07 08:51 项目分区可用空间短时下降

08:45 至 08:51，可用空间从 `23,313,403,904` 降为 `20,657,430,528` 字节（约 19.24 GiB，96% 使用）。同一时段的 log-Yeo–Johnson 合成实验仅新增轻量文件，无法解释该波动。归属不明内容未清理；后续运行长任务前重查空间，并只清理由当前授权任务生成且可重建的产物。

## 2026-11-07 log-Yeo–Johnson 高斯化结果不可外推到本地 SAR 表示

纯合成 Gamma 对照中，拟合样本确定的 log-Yeo–Johnson 变换在独立随机流上降低了标准正态 KS 距离；这只适用于本次设定的随机变量、`L` 范围及标准化规则。真实 SAR 观测、项目 8-bit PNG 表示和 noisy pseudo-target 的分布与变换适用性仍未验证。不能将该模拟写成物理证据、C3-A 方法效果或移植依据。见 D-2026-11-07-027。

## 2026-11-07 DiffusionSAR 相关性边界与产品术语不一致

一手全文已确认 DiffusionSAR 是 SAR 观测条件扩散去斑，含 Gamma speckle 合成与 log-Yeo–Johnson 处理；因此宽泛的“条件扩散 SAR 去斑”或“Gamma diffusion”不能独占为新颖性。它没有 SR 或 inference-time optical，不能支撑本地联合任务或 optical 价值。论文对真实场景的 single-look intensity/SLC 表述不一致，不能推断数据物理域。本地 C1 8-bit PNG/noisy pseudo-target 与论文数据假设不同，禁止直接照搬其变换。见 D-2026-11-07-026。

## 2026-11-07 跨文档检索意外显示历史 confirmation 汇总文字

为同步 C1 元数据路线所作的跨文件检索，终端至少显示一行既有 confirmation 汇总文字。未复制或使用该文字；没有打开底层 confirmation/test 载荷或逐样本结果。该内容已按 D-2026-11-07-025 隔离，confirmation 继续封存，后续只读取明确路径并避免统计词宽搜。事件不改变 gate 或阶段资格。详见[隔离记录](../../experiments/diagnostics/confirmation_summary_text_exposure_20261107_v1/report.md)。

## 2026-11-07 C1 到 SEN12MS 的 ROI 子目录编号映射尚未验证

同一作者团队的 SEN12MS 论文称其沿用 SEN1-2 的随机 ROI 和季节定义，并提供 GeoTIFF 地理参考；这是潜在元数据路线。论文也记载两版数据有不同的场景筛选和处理结果，且没有明确承诺 ROI 子目录数字编号逐一对应。直接按相同数字映射会有误配风险。TUM 1474000 本轮 HTTP 429；没有取得 GeoTIFF 或坐标。继续只报告来源组互斥，地理/采集/patch footprint 独立性未知。若官方元数据可得，先验证 train/development 场景身份，再读取有限元数据；confirmation/test 维持封存。见 D-2026-11-07-024 与[路线审查](../../experiments/data_audits/c1_geospatial_crosswalk_route_20261107_v1/report.md)。

## 2026-11-07 项目分区短时可用空间大幅波动，来源未知

可用空间从 05:42 的约 19.48 GiB 降至 06:01 的约 14.64 GiB，随后 06:11 回升至约 19.35 GiB。本轮新增报告/manifest 约 24 KiB，清理的自有临时目录约 6 MiB，不能解释这几 GiB 的变化；未删除归属不明内容。长任务启动前重新检查余量。详见[当前状态](CURRENT_STATE.md)。

## 2026-11-07 C3-A v3 evaluator 延迟读取错误统计字段，现已修复

冻结 v3 JSON 的 bootstrap 字段位于 `metrics`，评价器原先在完整采样后访问不存在的 `statistics`，会在写结果前失败；单 seed 下的 per-metric offset 亦未在协议声明。现在在协议读取时校验，统一用冻结 seed 并校验 19 组覆盖。未运行正式评价，修复需要 future evaluation version 的审核与运行验证；当前训练暂停。详见 D-2026-11-07-018 与[核验报告](../../experiments/diagnostics/c3a_v3_bootstrap_contract_cpu_20261107_v1/report.md)。

## 2026-11-07 confirmation 统计字段已绑定，但旧协议不可执行

一次性 confirmation 校验器原先没有将协议统计字段绑定到实现；现已核验 cluster unit/count、组权重、bootstrap 次数/seed 和 interval。旧协议的实现哈希不匹配，且相关代码现有新变更，不能用旧协议重跑；任何未来 confirmation 都需要新版本协议与合格的独立样本。纯合成验证不提供 confirmation 结论。见 D-2026-11-07-017 与[核验报告](../../experiments/diagnostics/c2_confirmation_statistics_contract_20261107_v1/report.md)。

## 2026-11-07 C2 bootstrap 统计字段漂移现已 fail-closed

C2 screen 统计汇总器原先只读取冻结协议中的 bootstrap 次数和 seed，未校验重采样单位、组权重、区间定义、正组比例语义或来源组数。现已绑定支持的统计语义并检查每个摘要的 19 组覆盖，纯合成回归通过。冻结协议与 gate 未改；这只是实现合同证据，不是模型效果结果。详见 D-2026-11-07-016 与[核验报告](../../experiments/diagnostics/c2_source_group_bootstrap_synthetic_20261107_v1/report.md)。

## 2026-11-07 C2 统计合同定位检索显示历史 confirmation 汇总文字

为定位来源组 bootstrap 合同的 `rg` 检索覆盖研究文档，终端匹配输出显示三份研究记录中的历史 confirmation 汇总数值。未打开 confirmation/test 载荷或逐样本结果文件；该文本不用于分析、选模、调参或阶段决策。后续只通过明确路径核对代码、协议及合成样例。见 D-2026-11-07-015。

## 2026-11-07 C1 官方地理/采集交叉表未取得

TUM MediaTUM 条目 1436631 再次返回 HTTP 429；可访问的官方论文网页摘要只确认数据集总体规模及全球/季节覆盖，未展示逐场景坐标/日期/footprint 表，PDF 本次直连超时。继续限定结论为来源组/文件身份互斥；不声称地理或采集独立。分区空间也从 04:54 的约 25.56 GiB 降至 05:04 的约 17.06 GiB，变化来源未知；不清理归属不明文件。详见 D-2026-11-07-014 与[C1 路线复查](C1_OFFICIAL_METADATA_ROUTE_RECHECK_20261107.md)。

## 2026-11-07 确认判定器旧协议源码哈希失配；禁止旧协议重跑

C2 确认判定器现已修正为读取全部嵌套阈值，但旧确认协议冻结了七项实现源码哈希。当前工作树五项哈希不匹配，旧协议的校验会阻止重跑。本轮没有修改旧协议或既有结果；以后如需执行新确认，必须使用新版本化协议及仍合格的独立确认样本。当前五项差异中有两项并非本轮明确编辑，来源尚未归因。详见 D-2026-11-07-013。

## 2026-11-07 C2 固定输入 seed/条件漂移风险已增加 fail-closed 校验

固定退化生成器先前将调用方 seed 与冻结 C2 协议值分开接受，也未将代码中的四组 scale/Gamma 参数与协议字段对照，存在错误输入虽记录相同 protocol ID/hash 的风险。现已在 CUDA 检查、输出目录和图像访问前绑定 `degradation_seed_base` 与全部条件参数，并用 CPU 合成错配用例验证。冻结协议及有效退化未改变，C2 gate 未判定，用户暂停训练期间没有生成正式输入。详见 D-2026-11-07-010 与[C2 核查报告](C2_FIXED_GENERATION_PROTOCOL_BINDING_20261107.md)。

## 2026-11-07 项目分区可用空间短时波动来源未知

03:29 至 03:34（中国标准时间）可用空间从约 25.12 GiB 降至 19.25 GiB，而本轮仅新增轻量文档，仓库内没有对应的大型授权产物。变化来源未知；不删除历史数据、实验或归属不明文件。下次长训练/评价前重新检查分区余量，并只清理由当前任务产生且确认可重建的文件。

## 2026-11-07 C1 v2 文件来源链已核实，地理/采集独立性仍未知

C1 v2 train/development 的 3,600 个文件由冻结清单绑定到 MediaTUM 条目 1436631 与官方 SHA-512 索引，暂存记录显示逐文件核验完成。旧 `fixed_train_dev2k` / `fixed_val_dev2k` 的哈希审计范围不同，零精确匹配不适用于 C1 v2；`./data/` 数字命名子集仍未映射。来源清单没有坐标、采集日期、轨道或 patch footprint，因此不能把来源组隔离上升为地理/采集独立，也不能排除精细空间重叠。线上 TUM/OAI-PMH 当前返回 HTTP 429，影响在线刷新，不影响留存的获取记录。详见 D-2026-11-07-009 与[C1 来源链核查](C1_OFFICIAL_SOURCE_METADATA_AUDIT_20261107.md)。

## 2026-11-07 C3-A 条件高于 target 上界，但冻结流合同一致

部分 SAR LR 条件大于 1，而 noisy pseudo-target 位于 `[0,1]`；静态代码检查确认输入不裁剪、流速度无界、Heun 不裁剪、仅指标边界裁剪，和冻结协议相符。该不对称仍可能影响未来速度场学习与采样越界，但没有真实训练输出，不能量化或据此调整模型。沿用预登记 v3 的 raw 低/高端越界记录；用户恢复训练前不运行模型训练。详见 D-2026-11-07-007 与[C3-A 合同审计](C3A_NUMERIC_DOMAIN_CONTRACT_AUDIT_20261107.md)。

## 2026-11-07 旧 pilot 稿的历史测试摘要不属于当前证据

未跟踪的 2026 年 7 月英文 pilot 稿使用旧 1,900/100 文件级协议，和冻结 C1 v2 的 1,600/200/200 来源组划分不同。稿件生成表内含历史 test 汇总；本轮定位时被动可见该摘要，未打开底层 test 数据或逐图 CSV，未复算、调参或据此改动阶段判断。该旧集合不得继续用于模型选择或结论调优；当前稿件仅作历史档案。完整边界与证据见 D-2026-11-07-006 及[审计记录](PAPER_CLAIM_EVIDENCE_AUDIT_20261107.md)。

## 2026-11-07 C2 零背景诊断是指标失败子集观察，不是 optical 效用结论

新诊断仅覆盖原 C2 v2 median-TBR fail-closed 的 6 条“条件×样本”development 记录，来自 2 个来源组，且同一样本跨退化条件重复。matched 相对 SAR-only 的目标—背景对比误差方向随条件和统计量而异；每条件仅 1–2 条，不能支持总体效果或独立泛化。指标处于归一化 PNG noisy pseudo-target 表示域。C2 原 gate 仍未判定；confirmation/test 未访问。CPU 前向通过不构成 CUDA 数值一致性验证；GPU 回归因用户暂停而未运行。见 D-2026-11-07-005 与[诊断报告](../../experiments/diagnostics/c2_zero_background_contrast_cpu_20261107_v4/report.md)。

## 2026-11-07 C3-A 输入上界超出 noisy pseudo-target 范围；v3 增加越界方向诊断

冻结 train/development 的 LR 中约 21.6%/22.2% 像素大于 1；模型实际使用的双线性上采样条件中约 14.9%/15.3% 大于 1，而 noisy pseudo-target 的值域限制在 [0,1]，其中恰为 1 的比例约 1.2%/1.3%。这些是当前表示域观察，不是物理量或亮点饱和证据；可能使原来合并的 `最终裁剪比例` 难以区分负值与高端越界。尚无训练输出，不能推断实际裁剪风险或调整模型。已在未运行的多次采样协议 v3 和评价器中加入互斥的 raw 输出低端/高端越界比例，并严格检查两者之和等于总裁剪比例；不改 C3-A 的主指标、选模或 gate。用户要求继续暂停训练。详见[数值域审计](../../experiments/diagnostics/c3a_representation_range_audit_20261107_v1/report.md)及[协议更新记录](../../experiments/diagnostics/c3a_representation_range_audit_20261107_v1/protocol_update.md)。

## 2026-11-07 C1 v2 元数据支持来源组互斥，地理与精细空间独立仍未知

冻结清单复核确认 train/development/confirmation 的 `source_group_id` 两两互斥，train/development 的 SAR/optical 路径及官方文件哈希无交集。裸 `scene_id`、`patch_id` 会跨季节根目录复用；将其误当全局样本 ID 会产生伪冲突。现有证据只支持来源场景文件夹和文件身份互斥；没有坐标、采集时间及 patch footprint，不能声称地理/采集独立或排除部分空间重叠。该元数据 audit 不读取载荷，不改变阶段 gate。详见[审计报告](../../experiments/data_audits/c1_v2_split_identity_metadata_20261107_v1/report.md)。

## 2026-11-07 流逆问题与 SAR 回波生成已有先例；本地任务边界仍待实验

ICML 2026 的 MS-Flow 已覆盖通用流先验逆问题与多重射击轨迹优化；UAV SAR Imaging 预印本已覆盖仿真 MIMO-OFDM 回波上的扩散后验重建和运动补偿。后续论文若使用“流逆问题”“SAR 生成式观测一致性”或“扩散 SAR 成像”作宽泛贡献，可能忽略直接先例。两项工作未验证本地 8-bit raster pseudo-target、optical utility 或 SAR JDSR；本地 C3-A 仍因用户暂停而无模型结果。按任务和表示域收窄主张，保持 C4/C6 阶段门槛。见[文献审计](../../experiments/literature_audits/sar_echo_and_flow_trajectory_prior_art_20261107_v1/report.md)。

## 2026-11-07 00:26（中国标准时间） C3-A epoch 续训状态合同已通过 CPU 回归；效果未知

新增恢复路径会绑定冻结协议、输入清单、相关代码和关键环境，并保存优化器、随机数与两个专用 generator 状态；针对 best/last 写入间中断的测试也已覆盖。CPU 合成等价测试和 67 项 C3-A 定向回归通过，降低了断点恢复改变训练状态或误接入另一运行的实现风险。剩余未知仍包括真实硬件上的驱动兼容性、实际训练收敛及重建质量；这些问题需在用户解除暂停且资源满足冻结门槛后验证。此次未运行训练、GPU 等待器或正式评价，也未访问 optical、confirmation 或 test 载荷。

## 2026-11-06 23:37 C3-A SAR 输入完整性已核验；模型效果仍未知

CPU 预检按冻结 C3-A `x2_light` 输入检查了 train/development 的 LR 与 noisy pseudo-target 文件哈希、尺寸、dtype、有限值和值域；1,600/200 个样本及 92/19 个来源组均符合冻结记录。该检查降低了启动前输入损坏或合同不匹配风险，但不验证 SAR 定标、样本地理独立性、Flow 收敛或重建效果。没有读取 optical、confirmation 或 test 载荷；CUDA 未初始化，GPU 训练按用户要求暂停。见[预检 manifest](../../experiments/diagnostics/c3a_cpu_data_preflight_20261106_v1/manifest.json)。

## 2026-11-06 23:25 CPU 软件核验通过；C3-A 模型效果仍未知

CPU 合成诊断验证了 Adam 单步更新、Heun 对线性向量场的二阶收敛、固定逐样本噪声映射、张量合同，以及评价器输入清单 fail-closed 行为；没有运行项目数据上的 SAR 训练或读取图像。因此，C3-A 是否能收敛、是否优于确定性 SAR-only 基线、以及开发集指标均仍未知。用户要求暂缓训练，v8 等待器已停止；不能将 CPU 代码验证改写成模型方法有效证据，也不应自动重启 GPU 任务。

## 截至 2026-11-06 20:54 总纲 v1.7 已批准；共享磁盘波动持续观察

v1.7 已正式批准并同步；这不会解除任何数据或实验 gate。该时段项目分区观测在约 4.45–15.69 GiB 间快速波动，20:54 快照约 15.06 GiB；仓库检查未见可解释变化的大型新文件。来源仍未知，不删除来源不明内容。C3-A 等待器在低于 2 GiB 时继续等待；GPU 同样未满足启动门槛。

## 磁盘读数回升但波动来源仍未知 — 2026-11-06 18:35（中国标准时间）

约四分钟内，独立可用空间从 4.88 GiB 回升到 13.47 GiB，等待器同期读 13.611 GiB；仓库没有对应大文件增删。来源未知，不能据此判断其他文件“无用”。继续按资源门槛等待；仅清理当前任务可重建缓存，保留所有源数据、历史结果、checkpoint 与其他项目内容。

## 磁盘快速下降、来源未知 — 2026-11-06 18:31（中国标准时间）

- v8 等待器与独立读数在 10:30 UTC 一致显示约 4.9 GiB 可用；约 11 分钟前为 12.135 GiB，下降约 7.23 GiB。
- 仓库当天无新增大于 10 MiB 文件，`data`、历史 `experiments`、输出与 checkpoint 不应被当成清理目标。未确认变化来源，也未删除其他项目/来源不明内容。
- 当前仍高于既定 2 GiB 门槛；GPU 也未满足要求。继续监视，任何一项门槛未满足时都不启动训练；只清理当前任务确定产生且可重建的缓存。

## C3-A 等待重启与短时磁盘波动 — 2026-11-06 18:20（中国标准时间）

- v7 等待会话不再存在，退出原因无法从现有证据确认；训练/评价目录没有创建。不要把旧 manifest 的“等待中”当作仍在运行或当作训练完成。
- v8 已以唯一目录重启。最近 GPU 快照仍未满足冻结门槛，因此训练不应启动。等待期间不得终止其他 CUDA 任务或读取影像。
- 项目分区的独立短时读数不一致，且可用空间波动；等待器按预登记保护低于 2 GiB 时阻止启动。仓库当天无新增大文件，数据和历史实验目录没有可确认的本任务垃圾；不得清理其他项目或来源不明文件。
- 文献记录已把 arXiv:2609.12953 的现行 v2 题名校正为 FIRM。理论仍限定在线性算子与加性高斯噪声；本地表示和目标不足以支持迁移其物理/似然假设。

## C3-A GPU/磁盘等待器 v7 — 2026-11-06 17:07（中国标准时间）

- **等待会话：** v4 退出原因未知但现场保留；v5、v6 均在训练前安全中断。v7 会话 `87305` 正运行，09:07:00 UTC RTX 3050 空闲 890/4,096 MiB、5 个其他 CUDA 计算进程；近期曾出现显存降至 318–460 MiB 和进程数增至 5 的短暂波动。GPU 门槛仍要求零其他进程且至少 3,072 MiB 空闲。独立 `nvidia-smi` 曾一次退出码 9；等待器之后连续多轮查询成功且无错误，暂记为瞬时查询异常，继续观察。
- **磁盘保护：** 共享分区可用空间曾在 03:57 UTC 降至 5.646 GiB、03:59 UTC 回升到 16.4 GiB，04:03 UTC 为 12.326 GiB、04:20 UTC 为 9.882 GiB、04:26 UTC 为 5.599 GiB、04:27 UTC 回升至 16.328 GiB、04:31 UTC 降至 12.321 GiB、04:43 UTC 实时约 9.992 GiB、04:51 UTC 实时约 7.891 GiB、05:54 UTC 回升至 16.519 GiB、06:28 UTC 约为 16.429 GiB、06:37 UTC 为 16.408 GiB、06:40 UTC 为 16.406 GiB、06:46 UTC 约为 16.40 GiB、06:53 UTC 为 16.368 GiB、06:57 UTC 为 16.347 GiB、07:11 UTC 为 16.334 GiB、07:21 UTC 为 16.323 GiB、07:34 UTC 为 16.321 GiB、07:41 UTC 为 16.318 GiB、07:56 UTC 为 16.231 GiB、08:03 UTC 降至 11.966 GiB、08:09 UTC 回升至 15.852 GiB、08:17 UTC 再降至 9.593 GiB、08:22 UTC 为 8.073 GiB、08:27 UTC 回升至 15.178 GiB（独立实时测量 14.76 GiB）、08:33 UTC 再降至 11.879 GiB、08:36 UTC 回升至 15.919 GiB（独立实时测量约 15.85 GiB）、08:40 UTC 降至 11.596 GiB（独立实时测量 9.84 GiB）、08:44 UTC 再降至 9.585 GiB、09:03 UTC 回升至 11.807 GiB、09:07 UTC 再回升至 15.606 GiB（独立实时测量约 15.33 GiB）。`data`、`experiments`、`outputs`、`checkpoints` 最近核查大小为 8.677、1.579、0.003、0.218 GiB，C3-A 训练与评价目录不存在；本任务没有新增的大型可清理结果，分区波动原因尚未确认。依据模型参数与输出构成，v7 采用 2 GiB 可用空间门槛，训练和评价开始前分别检查；低于门槛只等待，不自动清理。
- **数据边界：** 当前没有 C3-A 训练或评价输出，也没有可安全清理的大型本任务结果；只清理本轮测试生成的字节码和 pytest 缓存。原始/派生数据和历史实验保留；根目录 `AGENTS.md` 已补入长期空间管理边界。confirmation/test/optical 仍关闭。

## C3-A 跨日资源与存储快照 — 2026-11-06 10:11（中国标准时间）

- **GPU 门槛：** 等待记录 v4/工具会话 `23990` 仍运行；2026-11-06 02:11:19 UTC 快照为空闲 1,153/4,096 MiB、3 个其他 CUDA 计算进程、利用率 100%。训练不会在门槛外启动，也不会终止其他进程。
- **磁盘：** 分区可用约 17.74 GiB，C3-A 训练和评价目录尚不存在；继续观察共享分区波动，只清理本仓库可确认可再生的缓存。
- **数据边界：** 等待期间未读图；confirmation/test/optical 标记为 false。C3-A 成功后对 development 的诊断只作表示域描述，不构成独立泛化证据。


## C3-A v2 结构诊断与当前算力状态 — 2026-11-05 21:32（中国标准时间）

- **资源占用：** 等待记录 v3 意外终止，空 manifest 已保留；当前 v4 等待器最近一次（14:12:34 UTC）观察到 RTX 3050 空闲 1,349/4,096 MiB、3 个其他 CUDA 计算进程、利用率 100%。仍须满足零并发计算进程和至少 3,072 MiB 空闲，等待器不会结束他人任务。
- **协议版本：** 多次采样协议 v2 SHA-256 为 `8d886f26023f9d929265b3f70ad9f51314f94788b1e4a01f269af5c1f0a589fc`；已补入固定 edge mask manifest、EPI 和边缘强度比。v1 未运行且在任何载荷访问前被替代。
- **解释边界：** 结构指标在归一化 noisy pseudo-target 的固定边缘区域上计算，只表示表示域边缘相似性/幅值比，不表示干净结构恢复、散射体保真或物理一致性。development 已被用于选轮，只能作描述性诊断。
- **运行状态：** C3-A 与共享评价器回归 44 项通过并完成 `py_compile`，但尚无完整训练或 development 指标；等待期间未读影像。仓库分区 13:32 UTC 约有 17.3 GiB 可用，13:37 UTC 降至约 11.2 GiB，13:50 UTC 回升到约 16.2 GiB，13:58 UTC 为 13.37 GiB，14:05 UTC 为 11.18 GiB，14:12 UTC 为 9.56 GiB；仅清理 4.83 MiB 可再生缓存，没有清理来源不明的缓存或历史结果。若运行中创建结果后失败，保留现场，不覆盖或伪装成完成。

## C3-A 补充诊断与资源风险 — 2026-11-05 16:18（中国标准时间）

- **资源占用：** 2026-11-05 16:03 观察到 3 个其他 CUDA 计算进程、1,303/4,096 MiB 空闲、96% 利用率；16:26 UTC 有 3 个进程、1,197/4,096 MiB 空闲；08:43:44 UTC 仍有 3 个进程、1,167/4,096 MiB 空闲。单一等待会话 `28461` 按 60 秒轮询。训练和多次采样评价均要求零其他计算进程且至少 3 GiB 空闲；等待流程不终止他人任务，也不在低于门槛时启动。
- **开发集复用：** 四次 draw 评价仍复用用于 C3-A 选轮的 development，只能作描述性诊断，不是独立泛化证据；确认集与 test 均保持关闭。
- **伪目标和表示域：** PSNR/SSIM 仅衡量对归一化 noisy pseudo-target 的一致性；像素标准差不代表校准不确定性，4 次 draw 不代表完整生成分布。
- **多次采样成本：** 每身份 4 draw、每次 8 步 Heun/16 NFE，推理成本显著高于确定性 baseline；需实测时间与显存，当前尚无数据。
- **执行失败：** 等待器只对 GPU 资源前置失败重试；训练或评价创建输出后若失败则保留 manifest/现场并停止，避免覆盖或把半成品当作成功。

## GPU 等待与 C3-A 资源量 — 2026-11-05

- 最新训练器检查发现 3 个其他 CUDA 计算进程；显存快照为 1,192/4,096 MiB 空闲且利用率 96%。活动等待器只在 0 个进程且空闲显存至少 3,072 MiB 时启动，并由原训练器复核。等待不等于运行；当前没有 C3-A 训练结果。
- 323,617 参数与 1.23 MiB FP32 权重占用仅为静态计算；不含梯度、Adam 状态和激活，不能据此降低 3 GiB 预检门槛或声称实测效率。

## 最新 C3-A 资源状态 — 2026-11-05

- 第八次预登记入口启动检测到 5 个其他 CUDA 计算进程；GPU 对执行器可见，但训练未启动。保留并发保护与 3 GiB 门槛，不结束他人任务。见[预检 v8](../../experiments/diagnostics/c3a_gpu_preflight_20261105_v8/manifest.json)。
- C3-A 正式筛选尚无训练、development 完整指标或效果结论。对比差函数的合成验证不能补足该实验，也不能晋级 C3/B1。

## 本轮新增证据边界 — 2026-11-05

- **零背景统计：** 新增对比差诊断可以在背景均值或中位数为零时保持定义，但绝对差与 TBR 回答不同问题；不能把该诊断追溯套入 C2 v2 gate，也不能仅凭合成测试声称 SAR 恢复有效。
- **验证范围：** 当前实现通过合成边界及旧 C2/evaluator 回归共 43 项测试，未在真实模型输出上运行；测试集与 confirmation 影像均未访问。若使用 development 做新指标比较，结果仍受反复选模影响，只能作为探索观察。
- **GPU 资源：** 第七次预登记 C3-A 启动检测到 4 个其他 CUDA 计算进程，训练未启动；完整记录见[预检 v7](../../experiments/diagnostics/c3a_gpu_preflight_20261105_v7/manifest.json)。保持并发训练禁用和 3 GiB 门槛。

## C3-A SAR-only flow 筛选的运行与解释边界 — 2026-11-05

- **算力阻塞：** RTX 3050 首次预检仅有 1.06/3.67 GiB 空闲显存，随后五次预检均发现 3 个其他 CUDA 计算进程。本轮 `AISAR` 入口仍在读图前退出，未创建运行目录；不得并发挤占 GPU，也不在状态未变化时重复轮询。见[最新预检记录](../../experiments/diagnostics/c3a_gpu_preflight_20261105_v6/manifest.json)。外部 CUDA 任务退出后再做新鲜预检，满足协议门槛后运行冻结命令。
- **数值域：** C2 `x2_light` 的 `upper_clamp=false`，SAR LR 可超过 1；一个 train 样本抽查范围为 0.0226–2.5269。将 LR 裁到 `[0,1]` 会改变冻结输入，代码保留原值。noisy pseudo-target 仍在 `[0,1]`，最终生成结果仅在指标阶段裁剪，并记录裁剪比例。
- **方法新颖性：** 以 LR 表示为中心的 flow source 已有自然图像 SR 先例 RFMSR；该筛选只问 SAR-only 表示域目标上的方法可行性，不支持通用 flow 新颖性。
- **统计边界：** 单 seed、5 轮、单一 `x2_light` 条件；development 已用于 C2 选模，故配对 bootstrap 只作探索性继续/停止信号，不是独立泛化或正式 gate。
- **证据边界：** 目前只有合成单元测试和真实 train/development 各一张的 CPU 通路检查；没有完整训练、完整 development 指标、生成质量或观测一致性结果。C2 和 B1 阶段状态不变。

## C1 v2 confirmation 复核的协议偏差与有限效应 — 2026-11-05

- **执行偏差：** confirmation 载荷访问后，评价流程因置换表路径字段及决策阈值字段的层级映射错误先后失败；其中一次完成了推理并在内存计算指标，但没有写出或查看指标。修订只对齐已冻结字段，未改变样本、模型、指标或阈值。技术恢复后结果只作描述性复核，不能替代严格预注册确认。
- **效应大小：** 四条件 matched−SAR-only PSNR 为 −0.0114、−0.0108、+0.0048、−0.0098 dB；没有条件达到 +0.05 dB 且 bootstrap 下界大于零。matched−permuted 点估计约 +0.0035 至 +0.0047 dB，区间除 x4_light 外跨零。总体为 `inconclusive`，不支持稳定 optical 增益，也不证明 optical 无效。
- **样本独立性：** train/development/confirmation 按来源场景文件夹互斥，但地理位置、采集时间和精细空间重叠未核验。20 个 confirmation 来源组不能自动代表地理/采集独立。
- **确认集使用边界：** confirmation 已访问并用于固定模型的一次性描述性复核；此后不得用于训练、调参、筛模型或再次挑选结果。测试集未访问。本次结果不改变 C2 v2 fail-closed gate 或 B1/B2/B3 状态。
- **后续：** 方法探索回到 train/development，并明确标注其已用于选模；用新冻结方案检验 SAR-only 生成模型，避免将当前 confirmation 结果写为阶段晋级或普遍泛化证据。证据见[确认报告](../../experiments/phase_c2_confirmation_c1_v2_20261105_amended_v2/report.md)、[执行修订](../../protocols/mmcanet_phase_c2/c2_confirmation_20261105_v1/)和[决策记录](DECISION_LOG.md)。

## C2 v2 正式评价因 median TBR 未定义而未判定 — 2026-10-31

- **指标定义风险：** 冻结 screen 遇到 2 个 development 身份的 target 背景中位数为零，导致必需的 median TBR 误差未定义；按 C2 v2 fail-closed 规则，正式 gate 整体未判定。诊断只确认 target 背景零像素比例为 53.1%–71.2%、背景均值为正；不能通过临时加 epsilon、删除样本或忽略指标来修补原结果。
- **非门槛观察：** 单独诊断保留全部 200 个 development 身份，仅不提供两项 median TBR 误差。matched optical 对 SAR-only 的四条件 PSNR 增益为 −0.0055 至 +0.0061 dB，区间均跨零且低于预设继续阈值；matched 对 permuted optical 为正。该结果仅为同一 development 集、单 seed 描述性观察，不等于 gate 或稳定 optical 效用。
- **来源独立性边界：** C1 v2 train/development 的 92/19 来源组互斥，文件级官方 SHA-512 与 PNG 结构核验通过。来源组—地理/采集交叉表及精细空间扫描仍缺，因此只可描述为 source-folder-disjoint development screen，不能声称地理或采集独立。
- **确认集与历史测试污染：** 本轮 C1 v2 confirmation/test 访问标记均为 false；200 个 confirmation 身份继续封存。项目累计 `test_set_accessed=true`、`test_set_used=true` 源于旧本地训练使用旧 `test_100` 的 13 个样本，该历史事件与本轮 C1 v2 划分无关。
- **下一步：** 在新版本协议中审查 median TBR 的零值定义和必要替代统计量，并做针对性已知样例验证；不改写 C2 v2，也不启动三 seed follow-up。见 D-2026-10-31-007、[失败 manifest](../../experiments/phase_c2_c1_v2_20261031_v1/screen/execution_manifest.json)、[非门槛诊断](../../experiments/phase_c2_c1_v2_20261031_v1/non_gate_diagnostic_20261031_v1/diagnostic_report.md)和[训练矩阵](../../experiments/phase_c2_c1_v2_20261031_v1/matrix/)。

## 通用流后验采样不等于 SAR 观测模型或物理证据 — 2026-10-30

D-Flow SGLD 和贝叶斯流匹配将通用条件流后验推断扩展到科学／PDE 反问题，但没有验证 SAR 去斑、联合超分、光学条件或项目 PNG 表示。前者依赖观测算子与似然梯度；后者需先验预测样本进行离线训练，且在强集中后验、先验预测尾部观测时准确性下降。若直接迁移，容易把通用采样机制误写成已验证的 SAR 物理一致性。候选 v1.4 仅收窄方法新颖性，仍待批准；阶段门槛和实验资格不变。见 D-2026-10-30-007 和[审查报告](../../experiments/literature_audits/flow_posterior_sampling_frontier_20261030_v1/report.md)。

## OGSFlow 仅有 README 级架构说明 — 2026-10-30

作者 README 描述了两阶段的结构估计／条件流生成，并称两阶段均使用可靠性门控引导融合。这进一步压缩了通用架构与门控的新颖性空间，但来源未提供可核验的源码版本、正式论文、详细协议或效果；把 README 叙述写成已证实实现会超出证据。候选 v1.3 仅收窄 §9，仍待批准；不新增矩阵条目，不改变假设或阶段门槛。见 D-2026-10-30-006 和[审查报告](../../experiments/literature_audits/ogsflow_readme_details_20261030_v1/report.md)。

## DiSpeckle 仅有书目元数据，尚不能用于物理一致性新颖性判断 — 2026-10-30

ORCID 的 Crossref 来源条目支持题名、作者、期刊、年份和 DOI；出版方全文与作者稿未取得。二手摘要不能支撑该论文的随机微分方程、物理假设、数据或评价结论。若将其写入候选总纲或正式文献矩阵，会把书目信息误当成方法证据。保持为待核验线索，直到可访问的一手全文或作者实现出现。见 D-2026-10-30-005 和[来源审查](../../experiments/literature_audits/dispeckle_metadata_route_20261030_v1/report.md)。

## 自适应参考门控已有先例，但门控值本身并未校准 — 2026-10-30

Ada-RefSR 直接研究自然图像扩散式参考超分辨率中的自适应门控，并报告模糊、仿射和无关参考控制；STMP-DiT 报告了 LLaVA 语义先验错误诱发虚构纹理的案例。这些来源表明，通用自适应门控或多模态置信度条件注入不足以单独构成新颖性主张。其任务不能证明 SAR 输出恢复存在有效的 光学 可靠性信号。后续 C5 证据必须在任务匹配协议下，将推理可用的可靠性值与配对恢复损害及安全 仅 SAR 回退联系起来；门控激活本身不等于校准。Ada-RefSR 的公式/代码差异只是静态来源观察，不是方法无效的证据。见 D-2026-10-30-004 和[审查记录](../../experiments/literature_audits/adaptive_reference_guidance_prior_art_20261030_v1/report.md)。

## 条件流映射逆问题先例不能直接迁移为本地 SAR 证据 — 2026-10-30

VFM 展示了通用图像逆问题中的条件流映射方法，包括在已知算子和加性高斯观测噪声下的 ImageNet ×4 超分辨率。冻结 C2 链可解析得到一个作用于已含噪伪目标的候选连续域 Gamma 似然，但该密度、完整 VFM 后验目标和有限精度处理尚未验证；VFM 的高斯似然不能直接迁移。任何后续结果最多说明与表示域伪目标的一致性，不能说明干净 SAR 恢复或物理似然。BFM 的速度结果属于通用生成任务，不能在质量和一致性门槛通过前用于选择架构。不得把这些论文结果迁移为本地结论，也不能据此使 C3/C4 获得实验资格。见 D-2026-10-30-001/002/003 和[审查记录](../../experiments/literature_audits/flow_inverse_generation_prior_art_20261030_v1/report.md)。

## Historical pilot-test prose is excluded from current reasoning — 2026-10-29

The source-brief-required paper read surfaced test-associated outcome prose from the internal pilot, and a bounded formal-paper README search surfaced a fixed-test artifact reference. This is text-only exposure; no underlying test payload or metric file was opened and no value informed a decision. Do not use the old mini identities or surfaced results for method design, tuning, selection, or claims. Record current-task access as `test_set_accessed=true`, `test_set_used=false`; cumulative flags remain `true/false`. See D-2026-10-29-030 and [exposure group 518](../../experiments/data_audits/research_text_read_exposure_20261029_v1/report.md#group-518--source-brief-review-reread-historical-pilot-test-prose).

## Historical validation/oracle gates remain closed — 2026-10-29

The reviewed legacy B1/B1R/B1F, current-source B1 v2, and Phase 1-R/S/T reports preserve failed/not-promoted/stopped outcomes on reused development, B1F inner-development, or target-assisted diagnostic evidence. These records cannot support clean-reference restoration, independent generalization, or a later gate bypass. Candidate §14 correctly preserves them and the B1/B2/B3 boundaries. Keep them out of future tuning and promotion; see D-2026-10-29-031.

## C2 source-manifest and runner binding are not enforced — 2026-10-29

The C2 protocol pins the C1 v2 sample-manifest hash, but current generation/reading accepts a caller-supplied manifest without comparing it to that pinned value. The only discovered staging helper is bound to an older train/val cohort. Independently generated condition directories have no accepted parity audit, and no runner enforces the frozen eight-training/checkpoint rule, all paired optical controls, complete identity/group coverage, or runner-level CUDA/resource/output preflight. Treat any future inputs or results as ineligible until these bindings and checks are implemented and reviewed. This does not modify C2 protocol v2 or authorize a run. See D-2026-10-29-029 and the [acceptance audit](../../protocols/mmcanet_phase_c2/execution_acceptance_audit_20261029_v1.md).

## Text-only exposure of historical test-associated prose — 2026-10-29

The required manuscript/project-document review surfaced historical test-associated result text. No test image, fixed-input/prediction payload, metric file, checkpoint, or test manifest was opened; no value informed a decision. The current-turn flags are `test_set_accessed=true`, `test_set_used=false`; cumulative project flags remain `true/false`. Keep the surfaced prose out of future design and selection. See D-2026-10-29-027 and [exposure group 517](../../experiments/data_audits/research_text_read_exposure_20261029_v1/report.md).

## C2 metric contract is not yet enforced by an end-to-end runner — 2026-10-29

The frozen C2 v2 policy requires the whole evaluation to fail when a required metric is undefined, but `ratio_metrics` may return a null edge-correlation value with a status and `compute_c2_metrics` passes it through. The effective ratio epsilon (`1e-8`) is inherited from the shared helper default, and the fixed-mask helper does not return coverage fractions. Since no C2 end-to-end runner exists, enforcement and persistence are unverified. A future authorized runner must bind evaluator revision/effective epsilon, record per-mask coverage and thresholds, and reject undefined required values before any data generation or training. See D-2026-10-29-026 and the [C2 acceptance inventory](RESEARCH_CHARTER_SUPPORTING_AUDIT_20261029.md#c2-metric-formula-and-mask-coverage-contract-review-2026-10-29).

## SAR task-order discussion is not a matched joint-versus-cascade result — 2026-10-29

ISSMSAR's publisher-indexed text directly discusses despeckling→SR and SR-first auxiliary despeckling, and argues qualitatively that the former can lose detail and amplify errors. Its reported comparison set does not isolate both task orders and training coupling against a direct-joint control. Do not use the framing as a measured ranking or claim that joint restoration is superior. H8 remains an untested, prospective quality–cost question and is gated on valid source/target provenance and a verified development cohort. See D-2026-10-29-025 and the [audit addendum](../../experiments/literature_audits/issmsar_fulltext_audit_20261023_v1/report.md#addendum-2026-10-29-sar-task-order-framing).

The follow-up source screen found a joint SAR restoration method and alternative SR supervision targets, but no accessible primary protocol that verifies a matched order/coupling comparison. A separate journal-indexed claim of cascade superiority remains unverified because the publisher article/PDF routes returned 403. Treat it as a retrieval lead only; do not transfer a ranking to local PNG restoration or use it to change H8. See D-2026-10-29-028 and the [source review](../../experiments/literature_audits/sar_task_order_source_review_20261029_v1/report.md).

## Current SEN1-2 cohort cannot support calibrated physical consistency — 2026-10-29

Official source documentation describes stored SEN1-2 SAR as 8-bit sigma-nought dB, but the retained artifacts have no byte-to-dB mapping or raw calibrated values. C1 v2's selected PNGs are byte-matched to official source, which verifies lineage and storage type only. The separate earlier B1 v2 protocol applies a synthetic Gamma multiplier in normalized representation space to a noisy pseudo-target. A physical SAR likelihood, sensor-look, or absolute-radiometry interpretation is unsupported for PNG-based work. Keep “physics-consistent” conditional in the charter proposal and use representation-domain language unless new measurement-domain evidence is verified. See D-2026-10-29-024 and the [C1 v2 eligibility audit](../../protocols/mmcanet_phase_c1/v2/c1_development_eligibility_20261028.md).

## CN122694669A remains unverified against an official item record — 2026-10-29

The CNIPA publication-announcement page opened but exposed no item-specific result through the text reader. The linked PSS route returned HTTP 412 and the publication portal timed out. A secondary index renders the patent abstract and claims for optical-guided SAR SR, but official publication details and claims remain unverified. Keep the matrix row provisional; do not treat it as peer-reviewed evidence, efficacy, a controlled mismatch result, or a confirmed novelty boundary. Revisit the claims only if an item-specific official document becomes accessible. See D-2026-10-29-023 and the [route audit](../../experiments/literature_audits/cn122694669a_official_route_20261029_v1/report.md).

## Official SEN1-2 catalog route has not yielded a scene crosswalk — 2026-10-29

The official ISPRS release page points to TUM mediaTUM record `1436631`, but the catalog returned HTTP 429 and the focused official-source search did not surface coordinates, source-product IDs, acquisition dates, or a scene crosswalk. This does not establish that no metadata exists. Keep C1's claim at source-scene-folder-disjoint; geographic/acquisition independence and confirmation spatial independence remain unverified. Resume only after material access changes or an authoritative versioned sidecar appears. See D-2026-10-29-022 and the [route audit](../../experiments/data_audits/sen1_2_official_catalog_metadata_route_20261029_v1/report.md).

## Reliability-aware SAR–optical classification gate is adjacent prior art — 2026-10-29

Vulli et al. (2026) publish a learned, sample-dependent reliability gate for Sentinel-1/Sentinel-2 patch classification under synthetic optical degradation. A generic sample-adaptive gate is not a standalone contribution candidate. The task is classification, not SAR reconstruction; the publisher-indexed discussion reports heavy-noise instability and data from almost one region-season. Do not transfer its results to SAR-output fidelity, joint despeckling/SR, physical consistency, geometric-mismatch safety, or SAR-only reconstruction fallback. The direct publisher file routes were rate-limited, so retain the bounded indexed-source evidence level. See D-2026-10-29-021 and the [audit](../../experiments/literature_audits/reliability_aware_sar_optical_classification_20261029_v1/report.md).

## Generic optical-guided flow SAR-SR and reliability gating are prior art — 2026-10-29

The OGSFlow public README describes optical-guided UAV-SAR super-resolution using flow matching and reliability-gated guide fusion. Treat these generic ingredients as prior art when framing the inactive charter's contribution candidates. The evidence remains a mutable repository README: no paper citation, manuscript, implementation source, detailed split/degradation protocol, or reported result was verified. It does not establish joint despeckling/SR, SAR observation consistency, measured optical utility, controlled mismatch robustness, or fallback. See D-2026-10-29-019 and the [repository audit](../../experiments/literature_audits/ogsflow_public_repo_screen_20261024_v1/report.md).

## GLCdiffcr's optical consistency loss is not SAR data consistency — 2026-10-29

GLCdiffcr's publisher abstract describes pixel/SSIM consistency for generated cloud-free optical output. That does not establish a likelihood or forward-model constraint for SAR restoration. Its output task is optical cloud removal, and the full article/protocol was inaccessible; do not use the method name “conditional consistency” to claim local SAR physical consistency. See D-2026-10-29-018 and the [audit](../../experiments/literature_audits/glcdiffcr_sar_guided_optical_cloud_consistency_diffusion_abstract_20261029_v1/report.md).

## DMDiff's cloud robustness does not establish geometric mismatch safety — 2026-10-29

DMDiff uses a learned gate for cloud-corrupted optical input while reconstructing optical output from SAR and cloudy optical imagery. Cloud occlusion is distinct from residual geometric misregistration, wrong-scene pairing, and SAR-output fallback. The publisher-indexed text reports Luojia real-data experiments with two selected train/test ROIs but does not expose their assignment in the reviewed passage; the linked repository currently contains only a README. Do not transfer its cloud-removal results to SAR restoration or claim an executable reproduction. See D-2026-10-29-017 and the [audit](../../experiments/literature_audits/dmdiff_optical_cloud_removal_diffusion_fulltext_excerpt_20261029_v1/report.md).

## CDD is abstract-level optical–SAR clustering prior art — 2026-10-29

The official abstract for Liu and Chang's CDD paper describes SAR-conditioned optical generation for clustering, not SAR-output restoration. The full article and exact dataset/split/mismatch details remain unreviewed because the institutional PDF link returned HTTP 403. A surfaced repository candidate is not linked to the authors by the reviewed primary source. Do not transfer clustering results or describe the method as mismatch-safe restoration. See D-2026-10-29-016 and the [audit](../../experiments/literature_audits/conditional_dual_diffusion_optical_sar_clustering_abstract_20261029_v1/report.md).

## SDIF semantic-label availability is unclear at inference — 2026-10-29

Zhang et al.'s SDIF includes a semantic cross-entropy term in the reverse-sampling objective and describes ideal landscape labels for FLCNet training, but the article does not clearly explain how those labels are available when the sampler runs. This is a reproducibility and deployment-protocol ambiguity, not evidence of test-label leakage. The paper also reports that some fusion parameters rely on manual experience and identifies robust parameter selection and computational complexity as future work. Keep the method as adjacent optical–SAR fusion prior art and do not transfer its metrics or label-conditioned setup to SAR-output JDSR. See D-2026-10-29-015 and the [full-text audit](../../experiments/literature_audits/sdif_remote_sensing_image_fusion_fulltext_20261029_v1/report.md).

## SAR measurement-domain diffusion does not validate the local raster likelihood — 2026-10-29

Gao et al.'s split-Gibbs manuscript is direct prior art for combining a learned SAR diffusion prior with a complex Fourier measurement likelihood. Its additive complex-Gaussian measurement model differs from the local 8-bit normalized, already-noisy pseudo-target and synthetic raster degradation. Its two-scene Sentinel-1A branch does not report patch counts, source-product identities, train/test allocation, or overlap control, and its real-scene sampling count differs between prose and result-table captions. Keep the physical-likelihood and data-independence claims local and unresolved; do not transfer the authors' gains. The same-author IEEE conference record remains separate until a version relation is established. See D-2026-10-29-014 and the [full-text audit](../../experiments/literature_audits/sar_split_gibbs_posterior_imaging_fulltext_20261029_v1/report.md).

## Flow posterior guidance is not automatically posterior-faithful — 2026-10-29

FlowDPS supplies general likelihood-guidance methodology, but the 2026 posterior-transport preprint gives a controlled 2D example where a FlowDPS-style trajectory correction misweights a multimodal posterior. The same source says exact source importance sampling becomes intractable with dimension and explicitly treats its image-scale solver as heuristic. These findings do not show that guidance will fail for SAR; they show that “posterior sampling” needs separate distributional evidence. Any later SAR use also depends on a data-supported likelihood, which current normalized-PNG pseudo-targets do not establish. Keep this as an open method risk, not a result or gate change. See D-2026-10-29-013 and the [audit](../../experiments/literature_audits/flow_posterior_transport_source_review_20261029_v1/report.md).

## Scene-folder separation is not a local acquisition/footprint audit — 2026-10-29

The SEN1-2 paper describes non-overlapping ROI/scene sampling and says scene-level splits can create independent sets, which supports C1 v2's whole-scene grouping. The retained C1 manifests do not provide coordinates, footprints, Sentinel product IDs, or acquisition dates. Therefore the exact C1 assignment has not been independently checked for cross-root geographic overlap or shared acquisitions. Preserve the claim boundary at source-scene-folder-disjoint; do not call the allocation geographically or acquisition independent until authoritative mapping and checks are available. See D-2026-10-29-012 and the [audit](../../experiments/data_audits/sen1_2_scene_split_metadata_review_20261029_v1/report.md).

## July pilot results are not current submission evidence — 2026-10-29

The root MMCANet draft is an internal July engineering pilot whose 100-pair mini subset is labelled held-out/test in the manuscript. The local source/group provenance is not established, and the project restricts mini sets to smoke/debug use. Do not reuse its result claims for selection, gate changes, or a formal benchmark. This review exposed historical test-associated manuscript prose and numeric values but used none; no underlying test image or result file was accessed. See D-2026-10-29-011 and the [audit](../../experiments/literature_audits/manuscript_draft_status_review_20261029_v1/report.md).

## SAR-to-EO flow matching does not establish SAR-output utility or mismatch safety — 2026-10-29

ContraFM-S2O and ReFlowSET are recent flow-matching preprints for SAR-to-EO generation, so generic claims that flow matching is new to SAR/optical generation are unsupported. Their SAR-conditioned optical outputs do not establish optical-guided SAR restoration, joint despeckling/SR, or fallback. ReFlowSET mentions local misalignment but reports no controlled shift/warp tolerance experiment in the reviewed manuscript. The current 132-row matrix has 54 entries with unresolved original membership; the inventory remains incomplete. See D-2026-10-29-010 and the [source audit](../../experiments/literature_audits/sar_to_eo_flow_matching_preprints_20261029_v1/report.md).

## γ-Bridge is relevant SAR-only prior art, not local physical validation — 2026-10-29

The arXiv preprint reports a Gamma–Lévy bridge trained on synthetic corruption of natural images and zero-shot despeckling of released PNG/JPG SAR products with no-reference metrics. This narrows broad generative Gamma-despeckling claims, while leaving optical utility, spatial SR, local calibration, and clean-reference recovery untested. Its paper-linked repository returned 404 in this review. Do not treat the preprint’s results as validation of the project’s normalized-PNG observation model; see D-2026-10-29-008.

## Proposed C1–C6 generative charter is not adopted — 2026-10-29

The full generative JDSR charter, including a possible physical-observation claim, remains a review-only proposal. Current PNG/pseudo-target and source-group evidence cannot establish calibrated SAR likelihoods, clean-reference recovery, broad generalization, or an optical reliability signal. The title must be narrowed if the future data route cannot justify “physics-consistent.” The prospective C1–C6 pathway must not silently override the historical B1 stop/B2-B3 gates; any policy transition requires approval and a recorded `AGENTS.md` update. The candidate now explicitly prioritizes source-verifiable SEN1-2 data, but its coverage review remains documentation-only. Literature coverage is bounded, and the 131-row related-work matrix includes 53 entries with unresolved original membership. No new run or model claim follows from this document work. See D-2026-10-29-006 and the [supporting audit](RESEARCH_CHARTER_SUPPORTING_AUDIT_20261029.md).

## Possible test-associated text traversal during charter review — 2026-10-29

A broad status-text `rg` search ran across `experiments/` to locate B1/Phase-1 state and may have traversed test-associated text artifacts. No test metric values appeared in returned output or were used; no test image or confirmation payload was opened. Because exact file traversal cannot be proven, D-2026-10-29-005 records the review as `test_set_accessed=true`, `test_set_used=false`. Keep test identities, measurements, and all selection/tuning use closed. This does not change the C2 protocol's separate false/false flags or any historical gate.

## C2 execution acceptance remains incomplete — 2026-10-29

The C2 screen v2 JSON/Markdown freeze the protocol design, and D-2026-10-29-004/007 distinguish that artifact from execution acceptance. Static inspection found permutation, mask, metric, group-summary, fixed-reader, CUDA model-forward, and CUDA generator components, but no C2-specific staging entrypoint, end-to-end training/evaluation runner, runner-level preflight, or runner test. The generator accepts an already staged root. Fresh GPU preflight and current C2 input verification are also outstanding. Do not stage C1 data or train based solely on the frozen artifact. This review does not change the protocol or historical gates. See the [acceptance inventory](RESEARCH_CHARTER_SUPPORTING_AUDIT_20261029.md#c2-execution-acceptance--static-inventory-2026-10-29).

## C2 candidate synthetic degradation — 2026-10-29

Four conditions (`×2/×4 × L=8/2`) are available in a CUDA-only fixed-input generator and synthetic contracts pass. Here `L` is a Gamma shape/rate in the normalized PNG representation domain; it is not physical ENL or calibrated speckle. The target is already-speckled SAR, so adding another multiplier is a composite-noise assumption. Protocol v2 freezes the design, but no actual C1 arrays or trained results exist and the end-to-end evaluator/training runner is not accepted. Do not interpret the screen as real-SAR restoration evidence or as a performance improvement. See D-2026-10-29-003/004.

The C2 fixed reader and generator have only synthetic input evidence; no real C1 data were generated or loaded through them. The frozen protocol design does not replace a complete, accepted execution pipeline. See D-2026-10-29-002/003/004.

The C2 matched control has only synthetic GPU contract evidence. Its direct HR optical conditioning may inject incorrect structure under misregistration; it has no measured reconstruction performance. Identical outputs with absent optical were checked using identical weights, not independently trained checkpoints. C2 design is frozen in protocol v2, but inputs have not been generated and evaluation has not run. See D-2026-10-29-001/004.

C1 v2 development eligibility is limited to documented source-scene-folder separation and checked samples. The 115 suppressed optical windows, unverified cross-folder geography/acquisitions, fine registration and untouched confirmation overlap prevent a full independence claim. The current ×2-only model and crop paths cannot support a fair ×4 comparison without versioned changes. See D-2026-10-28-075.

The completed C1 narrow-overlap screen found no candidate translations, but excluded a repeated signature hit by 115 optical windows. It has no general guarantee for resampled, fractional-shifted or sub-47×47 intersections. Confirmation imagery remains untouched; scene-footprint and acquisition crosswalks remain unavailable. See D-2026-10-28-074.

The completed C1 v2 128×128 window scan cannot detect exact shared strips narrower than 128 pixels; the historical 51–52-pixel leakage geometry demonstrates that this limitation matters, but does not show C1 v2 has such overlap. See [integrity decision](c1_v2_split_integrity_decision_20261028.md).

The C1 v2 train/development payloads matched official hashes and passed PNG schema checks. The fixed-grid window audit found no cross-role matches, but cannot rule out arbitrary-offset partial overlap, shared geography/acquisitions, or fine registration error. Confirmation imagery remains unexamined. See D-2026-10-28-071.

## Historical C1 v2 metadata-stage risk snapshot — 2026-10-28 (later audits completed the listed checks)

The official spring/winter directory inventory now retains all 131 per-group rows, file sizes, and SHA-512 values, and C1 v2 freezes group roles and sample membership at the metadata level. Exact byte duplicates across candidate groups and against historical B1 v2 inputs are absent. These checks do not detect transformed copies, arbitrary-offset partial spatial overlap, shared geography/acquisitions, or fine SAR–optical residuals. Train/development payload hash, PNG schema, representation, decoded-pixel, and bounded-window checks remain pending. Keep confirmation payload untouched and claim only metadata-level source-folder separation until those checks and stronger source metadata are available. See D-2026-10-28-069 and the [C1 v2 report](../../protocols/mmcanet_phase_c1/v2/source_group_split_20261028_v1/report.md).

## Historical C1 v1 cache had no unused confirmation groups — 2026-10-28

The verified 1,800-pair cohort spans 30 official scene folders, all already used by B1 v2. That inspected cache did not provide unused confirmation groups; the subsequent official spring/winter listing revealed a separate candidate pool. The numeric-name 2,000-pair subset remains unmapped. Do not reuse historical groups as an untouched confirmation set or infer geographic independence from scene-folder labels. See D-2026-10-28-067/068 and the [C1 protocol](../../protocols/mmcanet_phase_c1/protocol_report.md).

## Representation endpoints and pseudo-targets are not calibrated SAR evidence — 2026-10-28

The verified source describes 8-bit sigma-nought-dB SAR, but the current records do not provide the byte-to-dB mapping or calibrated linear values. The 2.609% SAR DN=255 count is an endpoint frequency, not verified sensor saturation. The current target is a noisy normalized pseudo-target, and its Gamma degradation/PSNR/SSIM/ENL-like diagnostics remain representation-domain evidence. Do not claim clean-SAR recovery, physical ENL, or calibrated scatterer fidelity from these audits. See the [representation report](../../experiments/data_audits/mmcanet_phase_c1_representation_profile_20261028_v1/report.md), [target audit](REFERENCE_TARGET_AUDIT.md), and [degradation audit](DEGRADATION_MODEL_AUDIT.md).

## Tool-catalog visibility does not establish Drive access — 2026-10-28

Google Drive actions appeared in the tool catalog, but three metadata-only searches and one `list_drives` call returned backend `Unknown tool`. No file metadata or content was obtained. Do not interpret this as evidence that no source-group record exists, and do not retry the same calls until the backend changes or an alternate authoritative artifact is available. Keep the local numeric-name 2k cohort unmapped and model selection paused. See D-2026-10-28-066 and exposure group 515.

## Cloud-degraded semantic fusion must not be overstated as SAR restoration — 2026-10-28

CloudLULC describes feature-level optical-reliability modulation for cloud-contaminated SAR–optical semantic LULC mapping. This narrows generic novelty claims for reliability-guided fusion under degraded optical input, but it does not demonstrate SAR despeckling, SR, pixelwise SAR restoration, geometric-mismatch tolerance, or safe SAR-only fallback. Cloud contamination and geometric misregistration are distinct reliability failures. The arXiv abstract and repository README do not establish split/source-group independence, full implementation, or paper-to-run lineage; the full manuscript and journal status were not verified. Keep this as adjacent prior art and do not transfer its reported segmentation metrics to the local restoration task. See D-2026-10-28-065 and the [audit](../../experiments/literature_audits/cloudlulc_cloud_degraded_semantic_fusion_20261028_v1/report.md).

## Matching-paper metadata must not be treated as restoration evidence — 2026-10-28

The newly indexed “Direction-aware structural and semantic alignment for SAR-optical image matching” is verified only at publisher-metadata level; the article text and implementation were not accessible. Do not infer its modules, data protocol, mismatch tolerance, or results from secondary summaries or the title. Matching performance would not establish that optical guidance improves SAR intensity restoration or that a fusion model can safely fall back under local mismatch. Do not use the paper to set a local displacement threshold or revise B1/B2 gates. See D-2026-10-28-064 and the [metadata audit](../../experiments/literature_audits/direction_aware_sar_optical_matching_metadata_20261028_v1/report.md).

## SAR-temporal change masks do not establish optical reliability — 2026-10-28

MTDN uses a SAR-derived temporal change-detection cue to guide dual-polarization despeckling when multiple SAR acquisitions are available. That precedent does not show that SAR–optical agreement or an optical quality score can safely control optical contributions to SAR restoration. Do not transfer the MTDN change mask, its author-reported ENL/EPD values, or its dual-temporal setup to the local single-SAR-plus-optical SR task. See D-2026-10-28-063 and the [audit](../../experiments/literature_audits/mtdn_adjacent_multitask_despeckling_20261028_v1/report.md).

## Shift-invariant flood-label loss does not establish restoration alignment — 2026-10-28

Ma et al.'s ±2-pixel min-over-shifts objective is for SAR flood-mask predictions against S2-derived labels; the paper's separate CVAE is SAR-only. Treat it as downstream label-alignment prior art. **Inference:** applying the same minimum-over-shifts objective to restored SAR intensities could reward a displaced reconstruction and hide localization error. Any future use would need fixed-coordinate radiometric/structural evaluation alongside a declared shift analysis. The preprint also reports choosing S2 patching/stride after held-out test benchmarking. This is a boundary in that paper's protocol, not evidence about the local test set. See D-2026-10-28-061 and the [row-restoration audit](../../experiments/literature_audits/flood_mapping_shift_invariant_row_restore_20261028_v1/report.md).

## OSR-Net source citation does not establish its implementation lineage — 2026-10-28

The official MDPI index lists nine OSR-Net authors, but the article's cited arXiv DOI resolves to a distinct MultiResSAR review by Wenfei Zhang et al., not an OSR-Net preprint. Treat that reference as dataset/review context only. The OSR-Net study uses an unspecified low-resolution subset, and its sample count, split independence, reference-point protocol, and code/run lineage remain unresolved. Do not use its registration RMSE to set local residual thresholds or infer restoration utility. See D-2026-10-28-059 and the [source audit](../../experiments/literature_audits/osr_net_publisher_indexed_text_update_20261028_v1/report.md).

## PLISA registration results do not measure local natural residuals — 2026-10-28

PLISA is relevant optical–SAR registration prior art, but its APLM pseudo-label stage assumes already co-registered pairs. The publisher-indexed SEN1-2 split counts do not establish parent-scene separation or independently referenced checkpoints, and the article's benchmark does not identify the native residual distribution of this project's numeric 2k cohort. Keep it out of local alignment thresholds and restoration-utility claims. See D-2026-10-28-058 and the [audit](../../experiments/literature_audits/plisa_optical_sar_registration_publisher_indexed_20261028_v1/report.md).

## Sigmoid range compatibility does not establish bright-scatterer preservation — 2026-10-28

The v4 default sigmoid output is compatible with the canonical `[0,1]` SAR target normalization, including fixed-protocol targets. The current source audit cannot establish whether trained outputs saturate or preserve high-value bright structures; no prediction or target payload was inspected. Do not change the head or claim bright-target fidelity without an eligible prospective development evaluation on the approved CUDA profile. Keep the B1 `not_promoted` / `stop_at_b1` gate and the test boundary intact. See D-2026-10-28-057.

## ICSP 2024 SAR diffusion SR remains abstract-level technical evidence — 2026-10-28

The IEEE proceedings table of contents verifies the author metadata, while the IEEE Xplore abstract gives only a high-level method and author-reported evaluation summary. The full paper was not reviewed, so target construction, noise/degradation, source-group split, metric protocol, implementation, and paper-to-run linkage remain unknown. Do not treat the abstract’s comparative wording as independently verified efficacy, and do not transfer it to optical-guided joint restoration. Reopen only if a publisher or author full-text route becomes accessible. See D-2026-10-28-052 and the [metadata audit](../../experiments/literature_audits/icsp2024_sar_diffusion_sr_metadata_20261028_v1/report.md).

## RGSNet abstract-level reliability claims do not transfer to SAR restoration — 2026-10-28

The RGSNet SSRN abstract and linked README introduce frequency-evidence reliability-guided SAR–optical fusion for segmentation, but no full paper or executable implementation is available through the reviewed routes. Treat this as a novelty boundary, not evidence that the proxy measures reliability for restoration. Do not claim optical reliability, SAR-output fidelity, mismatch robustness, or safe fallback from segmentation results. Reopen only if a full paper or versioned code becomes accessible. See D-2026-10-28-045 and the [audit](../../experiments/literature_audits/rgsnet_reliability_guided_sar_optical_segmentation_20261028_v1/report.md).

## Bibliography-to-matrix drift and incomplete historical membership — 2026-10-28

The 2026-10-25 audit recorded two misalignment-aware works as added, but the current CSV lacked both; they are restored, and a relevant SAR–optical matching citation from the formal bibliography has been added at abstract level. This repairs current coverage but does not recover the original title list or prove historical membership. Continue to treat 40 rows as unresolved additions and do not use the current matrix count as completeness evidence. See D-2026-10-28-043 and the [crosswalk audit](../../experiments/literature_audits/bibliography_matrix_crosswalk_20261028_v1/report.md).

## DPS1-SAR temporal-reference and source-group risk — 2026-10-28

DPS1-SAR offers real Sentinel-1 inputs with temporal mean/median pseudo-references, but the public DataPort metadata does not establish per-file source groups or independent splits. The descriptor does not state that the first acquisition is omitted from the reducers, so input-to-target overlap is a live, unverified risk. Its SAR-only despeckling task does not validate the local optical-guided SR protocol. Treat it as a conditional candidate until file metadata/code and reuse terms can be reviewed; see D-2026-10-28-042 and the [audit](../../experiments/literature_audits/dps1_sar_source_screen_20261028_v1/report.md).

## Adjacent-dataset split and target semantics — 2026-10-28

Do not transfer validation independence from these adjacent resources to the local cohort: 3MOS reports 50%-overlap crops followed by a random 6:2:2 split, Capella SAR SR splits patches after crop extraction without establishing source-scene holdout, and SOMA-1M does not describe explicit source-group-disjoint allocation in the reviewed paper. SAR400 `gt` semantics, generation, grouping, and reuse terms remain unresolved. See the [crosswalk audit](../../experiments/literature_audits/related_work_matrix_literature_review_crosswalk_20261028_v1/report.md).

## Sim2Real physical-reference and sidelobe-evaluation limits — 2026-10-28

The Sim2Real paper is relevant adjacent SAR-only joint-restoration prior art, but its reflectivity target is an effective candidate rather than a measurable physical reference, and the MOCEM background maps do not contain modeled radar backscatter. Its real-image evaluation reports ENL and qualitative sidelobe inspection without a quantitative sidelobe measure. Do not use it to validate the local PNG degradation/target semantics, claim measured sidelobe restoration, or support an optical-guided SR claim. Keep it as prior-art context only; see D-2026-10-28-040 and the [full-text audit](../../experiments/literature_audits/sim2real_joint_despeckling_sidelobes_20261028_v1/report.md).

## Joint compression results do not transfer to joint SR — 2026-10-28

ADAM reports joint SAR despeckling/compression gains over a MERLIN→JPEG2000 cascade, but it does not perform super-resolution or use optical guidance. Its Hamburg reference averages 21 co-registered HH acquisitions and may include temporal-change error; the reviewed text does not establish source-group-disjoint train/test allocation. Keep these author-reported compression results separate from local JDSR claims and do not use ADAM as the task-matched SAR-only joint baseline. See D-2026-10-28-036 and the [full-text audit](../../experiments/literature_audits/adam_joint_compression_despeckling_20261028_v1/report.md).

## Reproducibility of direct joint-restoration prior art — 2026-10-28

DSRKD is directly relevant joint SAR despeckling/SR prior art, but its training-data description remains conflicting and the current ResearchGate page says no full text is available; its protocol cannot yet define a matched local baseline. HSFMamba is direct optical-guided joint SAR SR/denoising prior art with a reviewed full text, but the checked author-linked index has no implementation entry. Do not treat either work as locally reproducible from these routes, infer that code is absent globally, or transfer reported paper metrics into local evidence. Reopen when a public primary manuscript or author-controlled versioned implementation appears. See D-2026-10-28-034/035.

## Muzeau paper-to-run configuration lineage — 2026-10-28

The EUSAR paper's reviewed SR section reports 100 epochs, while the author's reachable public repository history contains no versioned 100-epoch configuration: all seven config-bearing commits set 10, and three earlier config revisions have no epoch field. Without a run-bound config/checkpoint or another versioned artifact, the paper's results cannot be reproduced from or attributed to the current public base config. Keep the code/run lineage open and the reported metrics separate from local evidence. See D-2026-10-28-038 and the [history audit](../../experiments/literature_audits/muzeau_author_repository_config_history_20261028_v1/report.md).

## Existing manuscripts are not current submission evidence — 2026-10-28

The formal 2k preview is archived after a source/target-overlap audit; its fixed-set tables cannot support independent generalization or current model selection. The separate July pilot is an engineering report with one seed and no validation. Neither is a submission-ready paper. The current B1 screen did not pass its registered gate, so do not convert old positive pilot comparisons into a contribution claim. The manuscript-source review also surfaced historical pilot test-metric prose (group 473); it was not used, and the 100 identities remain excluded from selection/tuning. See D-2026-10-28-031.

## Synthetic degradation correctness versus physical validity — 2026-10-28

Sixteen synthetic-only tests verify normalization, FFT filtering, blur behavior, Gamma multiplier moments, pre-speckle replay, and canonical adapter bindings. They do not establish that local 8-bit PNGs represent calibrated intensity or amplitude, or that applying the configured speckle to the existing noisy pseudo-target is a sensor-faithful model. Keep `representation` domain results as controlled synthetic stress tests; do not claim physical ENL or sensor fidelity without source-product and target evidence. See D-2026-10-28-027.

## Model-run interface CPU fallback closed — 2026-10-28

The reusable Cascade/SFT, JointJDSR, OGSRN, and SwinIR-Joint train/inference interfaces and the remaining model-forward CLIs under `scripts/` now reject CPU/auto, preflight CUDA before data/output work, and fail closed when CUDA is unavailable. The generic shell launchers and matrix runners pass `--device cuda` explicitly. A fresh CUDA preflight in the approved GPU profile is still required before each future model run. This interface repair adds no model evidence and does not change the B1/B2/B3 gate. See D-2026-10-28-022/023/024/026/062.

## MHFNet uncertainty mechanism scope — 2026-10-28

The official publisher-indexed text describes US-Loss as downweighting detector training examples affected by cross-modal box-label shifts. This narrows the interpretation to annotation/example-level detection supervision; it is not evidence of pixelwise optical reliability for SAR restoration. The publisher names QXS and Suez, but exact partitions and controlled offset sweeps remain unverified. Direct page access returned HTTP 403. Do not transfer the method's detection results to SAR image restoration. See D-2026-10-28-021 and the [source recheck](../../experiments/literature_audits/mhfnet_publisher_indexed_text_recheck_20261028_v1/report.md).

## Registration confidence is not restoration reliability — 2026-10-28

Lian et al. (2026) add structure-confidence weighting to optical–SAR feature detection and matching. This is relevant registration prior art, but its accessible evidence does not show that the confidence map predicts whether optical information improves reconstructed SAR or protects SAR output under local residual shifts. Keep registration correspondence quality and restoration-time optical utility as separate quantities. See D-2026-10-28-030 and the [publisher-indexed audit](../../experiments/literature_audits/registration_structure_confidence_phase_congruency_20261028_v1/report.md).

## Nullable metric handling and GPU availability — 2026-10-28

The ratio-residual/edge correlation may be undefined for an individual sample. The identified Phase-A2, joint-vs-cascade, and formal-summary consumers now preserve that state and report coverage instead of coercing null values to floats. The joint-vs-cascade model audit requires CUDA. The ordinary restricted shell still has no reachable NVIDIA driver or importable PyTorch, but the approved elevated AISAR profile exposed one RTX 3050 Laptop GPU and passed a CUDA tensor preflight on 2026-10-28. This resolves execution access only for that profile/session; it does not unblock B2/B3 or establish a model result. Recheck CUDA before each future model-forward run. See D-2026-10-28-001 and D-2026-10-28-003.

## Local source-group provenance remains unresolved — 2026-10-28

The official MediaTUM item JSON now confirms its CC BY 4.0 license field, despite the OAI-PMH record's `restrictedAccess` rights tag. The public record offers a checksum index and archive route, but guest child/descendant exports return no per-file list. A no-transfer rsync root listing verifies the four season directories and checksum filename; a prior audit compared all 564,768 official image-file hashes against 3,600 fixed train/validation local files and found no byte-identical matches. This still leaves re-encoded/pixel-equivalent lineage open. Bounded public code searches found no local crosswalk, and third-party derivatives remain inadmissible as source identity evidence. The author-maintained QXS-SAROPT README likewise exposes a questionnaire link but no versioned per-file map. A newly advertised Google Drive search function is still unusable: three focused metadata-only queries fail with backend `Unknown tool`; this is not evidence of file absence. The local numeric 2k files remain unmapped. Preserve the model-selection pause until an authorized subset-generation record or explicit per-file path/group crosswalk is available. See D-2026-10-28-002, D-2026-10-28-005, D-2026-10-28-008/010, D-2026-10-28-025, and D-2026-10-28-028.

## Joint-SAR diffusion lead remains technically and rights-unverified — 2026-10-28

Crossref confirms bibliographic metadata and IOP resource URLs, but IOP HTML/PDF requests redirect to a bot-manager challenge and no author manuscript or repository copy surfaced. OpenAlex metadata lists the IOP PDF and a CC BY-NC-ND tag; Crossref's associated license URI resolves to generic IOP copyright/permissions guidance rather than an article-specific license. Neither source provides article text here, so method, protocol, results, and exact reuse terms remain unverified. Keep the title as a bibliographic locator only, exclude secondary abstract claims from the matrix, and do not redistribute the PDF. See D-2026-10-28-014/015/016 and the [route audit](../../experiments/literature_audits/frequency_enhanced_joint_sar_diffusion_lead_20261026_v1/report.md).

## Ratio-residual edge-correlation numerical validity (2026-10-27)

The generic evaluator's prior Pearson-correlation denominator added epsilon, so small float32 rounding variation could yield a finite-looking ratio-residual/edge coefficient even when one vector had no resolvable variation. The evaluator now returns null plus status below input precision, and summaries report coverage. No historical result files were inspected or regenerated; whether any prior output is affected is unresolved. Preserve their original lineage and compare only version-bound outputs generated from admissible non-test inputs. This evaluator is separate from the active MMCANetV2/B1 metric policy.

## Cross-device agreement is diagnostic-specific (2026-10-27)

The v2 CPU and v3 CUDA direct-fusion scalar outputs agree closely in absolute terms on the same frozen inputs/checkpoints, but are not bitwise identical and no tolerance was declared. This evidence applies only to this zero-training diagnostic; it does not establish deterministic equivalence for training, other models, or other GPU profiles. The historical v2 CPU run remains provenance, while future model-forward execution must use a fresh approved CUDA preflight and explicit CUDA selection. See D-2026-10-27-047 and the [comparison audit](../../experiments/diagnostics/b1_v2_cpu_cuda_output_reproducibility_20261027_v1/report.md).

## SharpSAR protocol remains inaccessible through current publisher interfaces (2026-10-27)

SharpSAR is relevant single-image SAR SR prior art, but only publisher abstract/indexed-table evidence is presently reviewable. A SciOpen page displays a 2.6 MB PDF control without exposing an actionable link or PDF body in the available reader; the linked journal HTML route returns `Cache miss`. Bounded author/institution/code searches surfaced no alternate public manuscript. Dataset identity, split independence, degradation, training, metric definitions, and table-to-code lineage therefore remain unresolved. Do not infer these details or use its reported aggregate/table values as local evidence. Reopen when the PDF/body itself becomes accessible. See D-2026-10-27-018 and the [route audit](../../experiments/literature_audits/sharpsar_fulltext_route_20261026_v1/report.md).

## Original related-work inventory is absent from current Git objects (2026-10-27)

The related-work CSV is untracked, has no reachable Git path revisions, and none of the four unreachable blob objects matches its 12-column header and row shape. Dated inclusion decisions now confirm GCOANet, Gaya et al.’s IGARSS 2024 paper, and the program-level IGARSS 2025 Physics-Inspired SAR-diffusion record; the matrix has 77 historically confirmed rows and 26 additions with unknown membership. The 119-row audit predates six additions in D-2026-10-25-46, so the known pre-corruption count is at least 125, not exactly 119. At least 22 original rows are absent from the 103-row current inventory; the actual gap may be larger. This closes only the current Git-object recovery route; it does not rule out an external/editor backup. The Google Drive search tool reappeared in the 2026-10-27 catalog, but three metadata-only queries failed with backend `Unknown tool` and returned no files. Do not retry until the backend changes. Resume exact-inventory recovery only from a user-provided original or a materially new authoritative source; do not infer membership from identifier candidates or repeat unavailable routes without changed state. See D-2026-10-27-016 and D-2026-10-27-017 and the [recovery audit](../../experiments/data_audits/related_work_matrix_recovery_20261026_v1/report.md).

## Historical test-subset metric text surfaced in a manuscript search (2026-10-26)

A capped terminology search of the current internal pilot manuscript returned whole matched lines containing historical metrics for its test subset. Those values are excluded from current evidence and were not used, but this task's test-set access flag is now true while its use flag remains false. Do not perform further selection or tuning on the pilot's 100 identities. No test image or metric file was opened; the recorded B1 v2 gate is unchanged, and no source-overlap claim with the pilot subset is made. See D-2026-10-26-138 and the [exposure audit](../../experiments/data_audits/research_text_read_exposure_20261026_v1/report.md).

## Published tiling fingerprints cannot identify local source (2026-10-26)

The local 204–205-pixel patch spacing differs from SEN1-2's reported stride-128 grid if its original tiling was preserved, and its approximately 20% shared strip is compatible with the ratio reported for QXS-SAROPT. The latter paper's “stride 52” wording is ambiguous, and local retiling is possible. The SEN1-2 author manuscript provides collection-level σ⁰ dB, orthorectification, and no-speckle-filtering details, but does not establish that the local PNGs retain that representation or workflow. Its co-registration and scene/season split statements are not local residual measurements or source-group evidence; the paper also describes S2 L1C/TOA, which cannot be assumed for the project's PNGs. None of these facts proves dataset identity or local fine registration. Continue to treat the local data as a project-labelled subset until an upstream file/scene/acquisition mapping is recovered. See the [source crosswalk](../../experiments/data_audits/dataset_lineage_source_paper_crosswalk_20261026_v1/report.md).

## Local PNG containers contain no source lineage metadata (2026-10-26)

The 2,000-pair project-labelled SAR/optical subset has no text or ancillary metadata in its PNG containers. The matching numeric basenames and 256×256 geometry therefore do not establish the source release, acquisition relationship, or fine registration. The pinned SEN12MS author overview utility derives region coordinates from GeoTIFF transforms at runtime but supplies no cross-release or local filename mapping; an unresolved community issue also reports discrepant region locations. This does not close the provenance gap, and the generated plot is not independent geospatial truth. Preserve the source/product identity as unresolved until direct external manifests or acquisition records are recovered. See the [metadata audit](../../experiments/data_audits/png_header_lineage_20261026_v1/report.md), the [SEN12MS utility-route audit](../../experiments/literature_audits/sen12ms_geospatial_utility_route_20261026_v1/report.md), and [issue #5](https://github.com/schmitt-muc/SEN12MS/issues/5).

## Correct-pair optical utility remains unsupported by this screen (2026-10-26)

Matched and cross-source-group permuted optical produced near-zero PSNR/SSIM differences on the current B1 v2 candidate. A direct output-norm follow-up found a small but nonzero 0.0105% mean relative RMS difference for matched versus permuted optical, compared with about 0.129% for matched versus missing/SAR-only. This supports weak pairing-specific output sensitivity on this cohort; it does not show that optical has no value or establish safe fallback. The diagnostics cover one fall ROI-season and three fixed training seeds, and use normalized representation-domain outputs. Fine co-registration and upstream source lineage remain unresolved. Keep B1 `not_promoted`; do not enter B2/B3. See D-2026-10-26-130, D-2026-10-26-134, the [pairing report](../../experiments/diagnostics/b1_v2_optical_pairing_sensitivity_20261026_v1/report.md), and the [norm report](../../experiments/diagnostics/b1_v2_prediction_difference_norms_20261026_v1/report.md).

## Bound verification-record digest mismatch (2026-10-26)

The retained validation `verification.json` SHA-256 differs from its recorded digest in `input_binding.json`. Its summary binds to the run-bound `files.csv` and fixed manifest, and all 1,400 verification hashes and rebuilt payload hashes match that CSV; the reason for the whole-file digest mismatch remains unknown. The diagnostic records both digests and validates payloads against `files.csv`. Preserve this as an audit limitation; do not rewrite the input binding or imply the mismatch is resolved.

## No usable CUDA runtime in the current session (2026-10-26)

The current shell cannot communicate with the NVIDIA driver. CUDA is unavailable in the installed `AISAR` and `pytorch-img2img` environments; `ldm` has a PyTorch shared-library import failure, and base Python has no PyTorch. This blocks GPU training in this session, not CPU-only literature/data audits or future sessions. Recheck driver/device visibility and the selected environment before training. No run or dataset was opened; B1 remains `not_promoted` and B2/B3 remain gated. See [D-2026-10-26-073](DECISION_LOG.md#d-2026-10-26-073--record-unavailable-cuda-runtime-in-current-session).


## SEN12TP Zenodo record page is reachable, but rights and split mapping remain unresolved (2026-10-26)

The official v1 record page is now reachable. Its dataset Rights/License field is blank; its description says roughly 90/10 train/test and four train archives, while the visible file table lists five train archives. The publisher paper describes a spatial 80/10/10 train/validation/test split. The record describes a scene-metadata file, but does not document a train-only index or filter; its contents were not opened under the test-identity boundary. The article’s CC BY license is not evidence of archive rights. Do not adopt or download the large archive until dataset rights and a versioned train/validation mapping are confirmed; keep test identities and payloads unopened. See the [route audit](../../experiments/data_audits/source_lineage_routes_recheck_20261026_v1/report.md).

## WMoE-Net repository candidate (2026-10-26)

A public GitHub repository with a matching WMoE-Net title exposes a README, AGPL-3.0 code-license label, script/config names, and Zenodo/Baidu dataset links. The reviewed publisher abstract does not link this repository, the GitHub owner profile and script files were not retrievable through the current reader, and no release is pinned. Do not treat the repository as verified author code. The code license does not establish the linked dataset's license, source groups, or equivalence to the publisher-described dataset. No code or data was downloaded or executed. See [D-2026-10-26-044](DECISION_LOG.md#d-2026-10-26-044--keep-the-wmoe-net-repository-at-candidate-code-status).

## Related-work matrix is incomplete during recovery (2026-10-26)

### Current status after the Muzeau addition (2026-10-26)

**Identifier-locator risk (2026-10-26):** Two current rows have no verified DOI. Their `DOI_or_ID` cells now explicitly carry a VDE catalog record locator and a GRETSI official-PDF filename locator, respectively. These values must not be presented as DOI verification or evidence of historical matrix membership. The MD-Glow DOI candidate remains unverified because the official IEEE/DOI route was not accessible in this check. See [D-2026-10-26-144](DECISION_LOG.md#d-2026-10-26-144--record-two-source-locators-without-inventing-dois).

The matrix has 97 data rows and 12 columns: 74 with direct pre-corruption membership evidence and 23 current-evidence additions with unresolved historical membership. Against the 119-row inventory, 22–45 original rows remain unaccounted for. Keep the matrix marked incomplete; preserve its 46-row prefix, and infer neither historical membership nor completeness from DOI candidates. The local Zotero API, connected Drive search, and official TUM SEN1-2 record/PDF routes did not recover the original inventory or a local-file crosswalk; directory-name scans do not rule out differently named data. See [D-2026-10-26-135](DECISION_LOG.md#d-2026-10-26-135--record-unavailable-original-matrix-and-data-lineage-routes) and the [route audit](../../experiments/data_audits/original_matrix_and_source_routes_20261026_v1/report.md). The Muzeau row records SAR-only noisy-LR-to-MERLIN-denoised-HR supervision, not a cascade-order comparison or independent scene validation. R-DDPM’s manuscript describes additive Gaussian synthetic perturbations and leaves split/reference construction unclear; do not treat it as a Gamma-speckle or clean-reference benchmark. Its regional parameter statement is also internally inconsistent. See [D-2026-10-26-110](DECISION_LOG.md#d-2026-10-26-110--add-muzeau-et-al-as-current-sar-restoration-prior-art) and the [current recovery report](../../experiments/data_audits/related_work_matrix_recovery_20261026_v1/report.md).

A pre-corruption record confirms 119 data rows and 12 columns; the current partial file has 46 rows, so at least 73 are missing. Seventeen rows with documented pre-corruption membership have been reconstructed in a separate sidecar; at least 56 further rows remain unresolved. Do not cite the current matrix as complete or infer its missing tail. Restore the original if available; otherwise reconstruct from source audits and preserve unknown fields/gaps explicitly. See [D-2026-10-26-026](DECISION_LOG.md#d-2026-10-26-026--record-related-work-matrix-row-loss-and-recovery-path).

### 2026-10-26 recovery update

The 17 confirmed rows and seven current evidence rows have now been appended to the current CSV. It has 70 data rows and 12 columns: 63 with pre-corruption membership evidence and seven current prior-art rows (MD-Glow, WMoE-Net, GCOANet, Optical-Driven Nonlocal, Guided patchwise nonlocal, Gaya et al. 2024, and Meraoumia et al. 2023) whose original membership is unknown. The 46 rows present immediately before the append remain preserved byte-for-byte as the matrix prefix; the separate historical snapshot and reconstruction sidecar remain available as provenance records. Depending on whether zero to seven current evidence rows were original members, 49–56 entries remain unaccounted for against the last confirmed 119-row count; the DOI candidate index does not establish original membership. Keep the matrix marked incomplete until the missing records and their metadata are supported by the original row-level source or authoritative audits. See [D-2026-10-26-041](DECISION_LOG.md#d-2026-10-26-041--append-confirmed-reconstructions-while-keeping-the-matrix-incomplete), [D-2026-10-26-042](DECISION_LOG.md#d-2026-10-26-042--add-md-glow-as-current-prior-art-without-asserting-original-membership), [D-2026-10-26-043](DECISION_LOG.md#d-2026-10-26-043--add-wmoe-net-as-abstract-level-adjacent-prior-art), and [D-2026-10-26-045](DECISION_LOG.md#d-2026-10-26-045--add-gcoanet-as-abstract-level-optical-assisted-despeckling-prior-art). See [D-2026-10-26-046](DECISION_LOG.md#d-2026-10-26-046--add-three-optical-guided-sar-despeckling-records-with-unresolved-historical-membership). See [D-2026-10-26-047](DECISION_LOG.md#d-2026-10-26-047--record-multitemporal-sar-despeckling-without-binding-it-to-sen12ts).

## Source-folder bootstrap is conditional on a reused single ROI-batch/season root (2026-10-26)

The 15-folder bootstrap averages three fixed seeds and resamples source-scene folders within the `ROIs1970_fall` random ROI-sampling-batch/season root; it does not quantify new-seed variation or independent acquisition/region variation. The positive PSNR mean is tiny and SSIM is negative. Treat it as development uncertainty context, not generalization evidence, a promotion result, or a basis for future model selection. See [D-2026-10-26-015](DECISION_LOG.md#d-2026-10-26-015--record-conditional-source-folder-bootstrap-uncertainty), [D-2026-10-26-016](DECISION_LOG.md#d-2026-10-26-016--clarify-sen1-2-root-and-scene-folder-units), and the [diagnostic](../../experiments/diagnostics/sen12_scene_dev1800_b1_group_bootstrap_20261026_v1/report.md).

## Legacy manuscript directories can be mistaken for current submission sources (2026-10-25)

The formal 2k preview and July pilot contain historical fixed-set/held-out evidence and do not constitute a current evidence-backed manuscript. The root README now labels both directories as archives and excludes their old results from current selection, promotion, and submission claims. Preserve the archives for provenance; create a current manuscript only from admissible prospective evidence. See [D-2026-10-25-167](DECISION_LOG.md#d-2026-10-25-167--classify-both-paper-directories-as-historical-archives) and the [audit](../../experiments/data_audits/paper_directory_scope_20261025_v1/report.md).

## The July engineering-pilot draft contains ineligible held-out results (2026-10-25)

`paper/MMCANet/mmcanet_jdsr_draft.tex` is explicitly internal and uses a historical held-out mini cohort with no validation set; it includes test-result prose and inputs generated result fragments. Preserve it as historical, keep its results out of model selection and submission claims, and avoid routine full-draft builds. See [D-2026-10-25-166](DECISION_LOG.md#d-2026-10-25-166--retain-the-july-pilot-draft-as-historical-only) and the [scope audit](../../experiments/data_audits/paper_legacy_pilot_scope_20261025_v1/report.md).

## SOTANet-named checkout cannot establish local source lineage (2026-10-25)

The local clone's tracked README identifies CycleGAN/pix2pix, while the bounded public GitHub snapshot is stale and exposes no pinned remote revision. Its helper/history do not provide an authoritative SAR–optical archive, patch mapping, acquisition groups, rights, or split semantics. Do not treat this checkout as a source record; local numeric 2k lineage remains unresolved. See [D-2026-10-25-165](DECISION_LOG.md#d-2026-10-25-165--close-the-sotanetwork-named-checkout-as-a-data-provenance-route) and the [audit](../../experiments/data_audits/sotanetwork_repo_identity_recheck_20261025_v1/report.md).

## Lan et al. registration errors are not local thresholds (2026-10-25)

The HT paper's 1.33-pixel average RMSE is reported for manually annotated control points, but the article does not document their independence from the preceding registration/refinement or reference uncertainty. Its 16-pair synthetic affine stress spans scale and rotation settings rather than measuring naturally occurring residuals. The dataset is commercially licensed and not public. Do not transfer these values to the local SEN1-2 subset, restoration, or a B2 perturbation. Require exact product/baseline lineage and spatially separate checkpoints against an accuracy-documented common reference. See [D-2026-10-25-158](DECISION_LOG.md#d-2026-10-25-158--classify-lan-et-al-as-registration-only-prior-art).

## SAR-DDPM public code is not a paper-bound reproduction (2026-10-25)

The linked repository's main branch is mutable and no commit SHA or run manifest binds its current source and checkpoint to the published tables. Static review also found a mismatch between the README's class-conditioned command and a loader that disables class labels, plus a model path that retrieves the SAR condition but does not visibly concatenate or otherwise use it in the custom base forward. This is a source snapshot observation, not a reproduced runtime failure and not evidence that the published method is invalid. Do not use this repository as a local baseline without a pinned revision and an executable, paper-linked protocol. See the [audit](../../experiments/literature_audits/sar_ddpm_fulltext_code_audit_20261025_v1/report.md).

## So2Sat city labels do not yet certify source-disjoint groups (2026-10-25)

Train-only metadata found no cross-city footprint overlap within shared EPSG codes, but the common-CRS screen found one buffered envelope candidate among 835 different-EPSG city pairs. Exact patch overlap remains unresolved: the convex clipper was invalid for 9,986 non-convex transformed boundaries, and its provisional output was removed. City labels therefore do not certify spatial independence. The classification patches also lack a clean restoration reference, exact per-patch product/date lineage, or measured S1/S2 registration residual; the card-level CC-BY-4.0 notice does not settle all upstream product terms. Keep the route conditional and out of model selection. The testing-file LFS pointer hash/size was incidentally visible on the earlier pinned commit page, but no test identity or payload was accessed or used. See [D-2026-10-25-154](DECISION_LOG.md#d-2026-10-25-154--keep-so2sat-city-labels-out-of-disjoint-splits) and the [audit](../../experiments/data_audits/so2sat_lcz42_cross_epsg_envelope_screen_20261025_v1/report.md).

## Proxy-target and latent-SAR optical gains have no known ordering (2026-10-25)

For `T=X+E`, the squared-error population Bayes gains from adding optical input differ by `E||δ_E||²+2E⟨δ_X,δ_E⟩`, where the increments are conditional-mean changes given `(Y,O)` versus `Y`. The local LR is generated from the same preprocessed noisy target, and no residual-independence or zero-increment assumption is established. Therefore neither the sign nor size of proxy-target gain identifies clean-SAR utility; finite-network metrics add further model/optimization error. No local correction factor follows. See [D-2026-10-25-152](DECISION_LOG.md#d-2026-10-25-152--record-the-exact-noisy-pseudo-target-bayes-risk-decomposition) and the [derivation](optical_information_analysis.md#exact-bayes-risk-decomposition-for-a-noisy-pseudo-target-2026-10-25).

Noise2Noise states its indexed clean-target condition in Eq. 6; in population notation, noisy-target and clean-target squared-loss estimators align when E[Z|X]=E[S|X], where target noise has zero conditional mean given S and is independent of X given S. The local shared-source pipeline has not been shown to meet that condition. Keep this as a target-validity risk, not evidence for or against optical utility; see D-2026-10-25-178 and D-2026-10-25-177.

## OGSFlow paper and source version remain unverified (2026-10-25)

A root-page snapshot crawled yesterday lists `assets/paper` and four commits; a separate README snapshot crawled five days ago says the public paper link and final citation are forthcoming. No commit SHA binds the snapshots, and no paper filename or manuscript was retrievable through the frozen GitHub page/API routes or the restricted shell. Repository ownership by the paper authors is also unverified. This is a repository-level signal, not proof of a paper release or a technical result. Keep the method at README-level prior-art status and reopen only with a readable paper/citation or pinned source listing. No data, sample, checkpoint, metric, local test asset, code, or experiment was accessed. See [D-2026-10-25-151](DECISION_LOG.md#d-2026-10-25-151--keep-the-new-ogsflow-repository-signal-unverified) and the [audit](../../experiments/literature_audits/ogsflow_author_repository_versioned_review_20261025_v1/report.md).

## Broad result-text search can expose test metrics (2026-10-25)

A repository-wide `rg` search over Markdown, JSON, and CSV text under `experiments/` produced output too large to review and was truncated. Since CSVs may contain test metrics, record conservative access flags (`test_set_accessed=true`, `test_set_used=false`), exclude the output from evidence, and do not repeat this search pattern. Use path-limited metadata-only inventory for artifact cleanup. See [D-2026-10-25-146](DECISION_LOG.md#d-2026-10-25-146--record-artifact-cleanup-and-truncated-search-disclosure).

## Global CDSE AOI screen does not meet the independent-group threshold (2026-10-25)

The frozen 8-AOI screen found three qualifying independent groups among seven complete AOIs; the one paginated AOI could raise the maximum only to four, below the six-group threshold. This closes the screened CDSE route without establishing that all CDSE areas or periods are unsuitable. Do not repeat the screen or use these points as a training/development split. Reopen only with materially new source/group or target-protocol evidence. See [D-2026-10-25-147](DECISION_LOG.md#d-2026-10-25-147--stop-the-global-cdse-route-at-metadata-screening) and the [audit](../../experiments/data_audits/cdse_global_aoi_metadata_screen_20261025_v1/report.md).

## SEN12MS mediaTUM candidate node identity remains unverified (2026-10-25)

The candidate `/1474000` landing page returns HTTP 200 through the direct reader, but the page title is generic and the SEN12MS/share-token strings were only found as unscoped page text. One exact search on the official domain returned no results, so neither route binds the numeric node to the standard SEN12MS record. Do not request its record export or children until new authoritative TUM search or structured record metadata binds the ID. See [D-2026-10-25-148](DECISION_LOG.md#d-2026-10-25-148--keep-mediatum-node-identity-unverified-after-direct-page-check) and the [route audit](../../experiments/literature_audits/sen12ms_mediatum_direct_record_recheck_20261025_v1/report.md).

## PolSAR/SinSAR diffusion SR remains an unverified lead (updated 2026-10-28)

The 2026-10-25 IEEE request returned HTTP 202. A 2026-10-28 follow-up found the direct Xplore page still JavaScript/robot-gated and the DOI route inaccessible; an ORCID search-index result labeled the record Crossref-sourced, but the ORCID page itself was not readable. Aggregator method and performance text remains excluded. Do not add the item to formal related work or support method/novelty claims until an official record or author manuscript is directly readable. See D-2026-10-25-149, D-2026-10-28-053, and the [route audit](../../experiments/literature_audits/polsar_sinsar_diffusion_ieee_direct_check_20261025_v1/report.md).

## Standard SEN12MS train-only geospatial metadata remains unavailable (2026-10-25)

The author training-list metadata identifies provisional ROI/scene filename groups but does not establish geographic non-overlap. The SEN12MS paper confirms shared random ROI roots with SEN1-2 but does not define a stable cross-release per-scene `s1_i` mapping; SEN12MS retained 252 scenes while SEN1-2 reports 258. Treat matching folder tokens as an unverified naming hypothesis, not a source-group crosswalk. See [D-2026-10-26-018](DECISION_LOG.md#d-2026-10-26-018--keep-sen12ms-scene-index-crosswalk-unverified). The FDL mirror is still only evidenced by an indexed bulk-sync excerpt; one exact direct README request returned HTTP 404 without a body. The separate TUM node remains unverified. Do not form a spatial split or adopt the candidate until an authorized train-only crosswalk or selective geospatial metadata route is directly available. See [D-2026-10-25-150](DECISION_LOG.md#d-2026-10-25-150--leave-the-fdl-sen12ms-mirror-route-unresolved-after-404) and the [route audit](../../experiments/literature_audits/sen12ms_fdl_readme_direct_route_20261025_v1/report.md).

## Temporal-mean pseudo-reference requires stability and decorrelation (2026-10-25)

RABASAR's full TGRS paper states that the temporal intensity mean estimates reflectivity under both temporal radiometric stability and sufficiently decorrelated speckle, and requires calibrated, accurately registered, same-orbit/similar-incidence inputs. These assumptions are independent: registration does not prove unchanged backscatter, and unchanged backscatter does not prove independent speckle. Change-aware date/pixel selection can reduce bias but leaves fewer effective looks; temporal correlation also varies spatially. Keep the local SEN12TS average classified as a noisy pseudo-reference and do not restart sampling on the existing evidence. Do not transfer the paper's physical-domain assumptions to normalized PNGs. See the [audit](../../experiments/literature_audits/rabasar_temporal_superimage_assumptions_20261025_v1/report.md).

## Temporal geometric-mean assumptions remain unverified (2026-10-25)

The author and institutional repository records identify a 2021 paper and associated MATLAB implementation, but the paper body and repository files were unavailable in the bounded source review. No claim about the geometric mean's bias, temporal-stability requirement, speckle decorrelation, or representation domain is currently supported. Keep it distinct from RABASAR's arithmetic-mean assumptions until the primary text/code can be inspected. See the [route audit](../../experiments/literature_audits/temporal_geometric_mean_primary_route_20261025_v1/report.md).

## CDSE product-sidecar access requires account credentials (2026-10-25)

The selected STAC assets are `s3://eodata` URIs. CDSE's official S3 and OData routes require registered-account credentials, which are absent from the current process; no XML sidecar was fetched. Do not retry unauthenticated item/asset requests or treat the catalog's sidecar listing as evidence of calibration contents. Keep the deterministic five-item sample frozen and resume only through a secure authorized credential source. This blocks product-specific calibration and target checks but does not block independent literature/protocol work. See [D-2026-10-25-105](DECISION_LOG.md#d-2026-10-25-105--pause-cdse-sidecar-fetch-until-authenticated-access-is-configured).

## CDSE metadata route does not yet establish calibrated or independent reference data (2026-10-25)

The 80-item catalog inventory exposes S1 calibration/noise sidecars and S2 scaling/cloud-mask metadata, but no product XML, measurement COG, or SCL pixels have been read. Raw S1 measurements cannot be treated as calibrated SAR values; S2 tile cloud percentages do not provide an AOI-local mask. A metadata-only repeat screen finds 3+ same-orbit datatakes at all 12 AOIs over 47–59 days, but this does not establish temporal stability, independent speckle, or a clean reference. Mixed `IW_GRDH_1S`/`IW_GRDH_1S_C` strings need harmonization review. Do not create a split or start training until sidecar semantics, target protocol, source groups, and spatial separation are verified. See [D-2026-10-25-104](DECISION_LOG.md#d-2026-10-25-104--bound-cdse-asset-metadata-and-repeat-stack-evidence) and the [audit](../../experiments/data_audits/cdse_candidate_asset_inventory_20261025_v1/report.md).

## Local 2k source remains unresolved after QXS issue refresh (2026-10-25)

The official QXS-SAROPT issue asking for a Google Drive/Hugging Face mirror is still open with no maintainer response. It provides no archive version, patch-to-source mapping, or source-group IDs. A new metadata-only screen of the fixed dev2k packs likewise found per-file paths and hashes but no parent-scene/acquisition/source-group fields; the split's pair-identity hashes and `group_leakage_limit` do not establish group membership. Keep the local source label unverified, do not treat cache/split membership as scene groups, and keep model selection paused until an authoritative source route and prospective group-disjoint split are available. A 2026-10-26 container-level scan of all 3,600 project-local train/development SAR/optical PNGs found only `IHDR`, `IDAT`, and `IEND` chunks; no embedded source metadata was present, and `IDAT` was skipped without decoding. This closes the local PNG-header route only; upstream identity and source groups remain unresolved. See the [source-lineage addendum](../../experiments/data_audits/local_2k_source_lineage_candidate_20261025_v1/report.md#addendum--2026-10-26-jdsr-traindev-png-container-metadata). See [D-2026-10-25-93](DECISION_LOG.md#d-2026-10-25-93--keep-local-source-unresolved-after-qxs-issue-status-refresh), [D-2026-10-25-186](DECISION_LOG.md#d-2026-10-25-186--fixed-dev2k-manifests-do-not-provide-source-groups), the [issue refresh](../../experiments/data_audits/qxs_author_issue_status_refresh_20261025_v1/report.md), and the [fixed-input schema audit](../../experiments/data_audits/fixed_dev2k_source_group_schema_20261025_v1/report.md).

## Truncated sibling-repository page response is unusable (2026-10-25)

The combined response for three sibling SOTANet GitHub pages was truncated, so its surfaced scope is unknown and none of its text should support provenance, licensing, or split claims. No local test payload was opened in that event; cumulative session exposure remains recorded as `test_set_accessed=true`, `test_set_used=false`. See [D-2026-10-25-94](DECISION_LOG.md#d-2026-10-25-94--disclose-truncated-sibling-repository-page-read) and the [access audit](../../experiments/data_audits/sotanetwork_page_truncation_20261025_v1/report.md).

## SEN12TS Sumatra target and source-group validity (2026-10-25)

The frozen 2,000-pair candidate has verified S1/S2 grids and a minimum conservative footprint-clearance lower bound of 1,225.281 m. Official documentation now supplies the band map, and 81 train/development tiles passed the bounded decode, value-domain, mask, schema, and coverage checks. However, header descriptions remain empty and filename-derived linkage components are not verified parent-scene/product IDs. The temporal audit reports positive residual correlations and heterogeneous component-paired changes, so independent pseudo-target validity remains unproven. Do not train/select a model from this cohort. Keep the source conditional and B1/B2/B3 unchanged; see D-2026-10-25-95/96/98 and the [audit reports](../../experiments/data_audits/sen12ts_temporal_reference_supplement_20261025_v1/).

## SEN12TS temporal pseudo-reference dependence (2026-10-25)

The pilot and second-tile supplement found median 5×5 local-mean changes of about 0.90–0.96 dB and positive normalized-residual correlations at all three prior dates. Paired component differences span both signs; one t−2 and one t−3 coarse shift estimate hit the ±4-pixel search boundary. These are descriptive checks on deterministic train/development tiles, not an estimate of independent-speckle probability or a test of source-scene independence. The four RTC dates still span 36 days, and the supplied coherence layers are too coarse to certify 10 m pixelwise stationarity. Retain the temporal average as a noisy pseudo-reference and stop further sampling for this question unless materially new source/product/group evidence appears. See D-2026-10-25-75/98 and the [paired audit](../../experiments/data_audits/sen12ts_temporal_reference_supplement_20261025_v1/report.md).

## Fuse-MERLIN visual evidence does not validate mismatch-safe restoration (2026-10-25)

The official GRETSI 2023 paper reports qualitative improvement on one co-registered TerraSAR-X/Pléiades Neo scene and a preliminary two-pixel registration test, but explicitly states that quantitative validation was not performed. This is optical-guided despeckling prior art, not joint SR or evidence of a safe optical fallback across spatial/content errors. Keep the 2024 same-author paper's version relationship unresolved. Do not transfer these observations to MMCANetV2 or its failed B1 gate; see D-2026-10-25-66 and the [audit](../../experiments/literature_audits/gaya_fuse_merlin_gretsi2023_fulltext_20261025_v1/report.md).

## MHFNet mutable-source input-order and protocol risk (2026-10-25)

Static inspection of the publisher-linked mutable ZIP shows the RGBT loader emits RGB channels followed by a grayscale infrared channel, while the inspected four-channel detection YAML labels the first channel SAR and the remaining three RGB. This is an apparent interface mismatch only when those specific code paths are combined; the actual paper invocation, dataset semantics, and source revision are not pinned, so do not call it a confirmed defect. Dataset versions/groups, controlled mismatch setup, and paper-to-run lineage remain unresolved. Keep MHFNet as detection prior art, not a SAR restoration baseline. See D-2026-10-25-62 and the [audit](../../experiments/literature_audits/mhfnet_author_repository_20261025_v1/report.md).

Updated: 2026-10-25

## Input and pseudo-target share one SAR observation (2026-10-25)

The fixed-input preparation path preprocesses one SAR tensor, passes that same tensor to the LR degradation operator, and saves it as the HR target. This establishes source-observation dependence by construction, but does not identify the original SAR signal/noise decomposition or quantify the target/input noise covariance. Keep target-based metrics described as agreement with a noisy pseudo-target; do not interpret them as clean-SAR recovery or an independent measure of speckle removal. Revisit residual independence only with authorized provenance and a valid prospective protocol; see D-2026-10-25-55.

## Gamma sampler notation and physical interpretation (2026-10-25)

The pilot formula previously wrote `Gamma(L,L)` without identifying shape/rate versus shape/scale. The implementation uses `torch.distributions.Gamma(concentration=L, rate=L)`, a unit-mean multiplier with variance `1/L`; synthetic moment tests cover intensity, representation (`L=2`), and amplitude-square multipliers. The paper gives the convention explicitly. Focused canonical, normalization, FFT, Gamma, and optional-blur characterization tests pass 13/13; these verify code contracts and synthetic behavior only. Because speckle is applied to a normalized 8-bit representation after spatial degradation of an already noisy pseudo-target, these code/tests do not establish calibrated physical speckle or validate the assumed noise statistics on local SAR data. The optional anisotropic blur uses zero padding in image x/y coordinates; synthetic tests confirm center-kernel normalization, axis rotation, and edge attenuation, but do not determine a suitable physical border rule or map image axes to range/azimuth. See [D-2026-10-25-169](DECISION_LOG.md#d-2026-10-25-169--characterize-optional-blur-with-synthetic-tests), [D-2026-10-25-168](DECISION_LOG.md#d-2026-10-25-168--bound-the-canonical-degradation-to-representation-domain-evidence), and D-2026-10-25-56.

## Broad historical text searches can surface held-out pilot text (2026-10-25)

Targeted recursive text searches that include the TeX draft have surfaced numeric result text even when the query concerns citations or baseline code. Each exposure is separately disclosed; the surfaced cohort is ineligible for future selection, tuning, checkpoint choice, promotion, or quantitative manuscript claims. Keep source queries bounded to code and research records; when manuscript review is necessary, isolate the intended section before reading it. See the [SFT matrix-sync disclosure](../../experiments/data_audits/sft_matrix_sync_manuscript_text_exposure_20261025_v1/report.md) and D-2026-10-25-42.

A separate broad query of historical decision-log text returned a truncated response and is conservatively disclosed as `test_set_accessed=true`, `test_set_used=false`; no payload or metric file was opened and no value was used. Keep searches scoped to the specific source and decision entry; see D-2026-10-25-67 and the [access audit](../../experiments/data_audits/run_interface_approval_decision_log_text_exposure_20261025_v1/report.md).

A later `rg` intended to verify the SEN12TP documentation contained backticks in a shell double-quoted pattern. Bash attempted command substitution, widening the search across seven research records; the 9,181-token output was truncated. Conservatively disclose possible result-text exposure as `test_set_accessed=true`, `test_set_used=false`. No test payload or metric file was opened and no value was used; see D-2026-10-25-71 and the [access audit](../../experiments/data_audits/sen12tp_doc_search_exposure_20261025_v1/report.md). Do not inspect the truncated output; future patterns containing shell metacharacters must be quoted safely and kept narrow.

## mediaTUM metadata API is documented but not verified for SEN12MS (2026-10-25)

Official mediaTUM documentation describes node and child metadata export, but the candidate SEN12MS record endpoint could not be opened through the available reader, and the share token was not confirmed as the export-node ID. Record contents, train-only geospatial fields, per-object rights, and a selective crosswalk remain unknown. Do not treat the API documentation as data provenance or license evidence; no archive or split-list content was accessed. See the [route audit](../../experiments/literature_audits/sen12ms_mediatum_metadata_api_route_20261025_v1/report.md).

## Do not equate auxiliary SAR multi-task training with validated joint SR (2026-10-25)

MD-Glow's shared multi-task model reports despeckling metrics; its SR example is qualitative, and its real-image ENL values come from four ROIs without clean references. Its optical imagery is used to synthesize training targets, not as an inference-time guidance modality. Do not transfer its gains as evidence for optical utility, calibrated SAR detail, or quantitative joint-SR performance. The CVF direct full text was blocked; see the [partial indexed-text audit](../../experiments/literature_audits/md_glow_indexed_fulltext_screen_20261025_v1/report.md).

## InSAR phase/coherence prior art does not validate intensity-SAR restoration (2026-10-25)

The 2026 MuChaPro-based article reports spatially regularized InSAR phase/coherence estimation, but the accessible abstract does not establish single-channel intensity despeckling/SR, optical guidance, or local forward-model validity. Do not transfer its reported author-level improvement to the project's noisy PNG pseudo-targets or B1 gate. Detailed regularizer and numerical results remain unknown. See the [abstract-level audit](../../experiments/literature_audits/muchapro_insar_regularized_inversion_abstract_20261025_v1/report.md).

## Pseudo-target and clean-signal risk ordering is not universal (2026-10-25)

The B1 v2 LR is derived from the same normalized SAR tensor used as its HR pseudo-target, but the local residual relative to any latent clean signal is unidentified. A scalar Gaussian mode attenuates optical Bayes-risk reduction against that target; a two-dimensional linear counterexample shows amplification when the degradation and residual-covariance directions mix. Both are restricted models, and neither sets the direction or magnitude of local metric bias under the nonlinear representation-domain pipeline. Treat B1 metrics as pseudo-target consistency, do not apply the scalar ratio as a correction, and require an independently justified reference or explicit residual assumptions before making clean-SAR utility claims. See [D-2026-10-25-35](DECISION_LOG.md#d-2026-10-25-35--bound-multivariate-pseudo-target-risk-ordering) and the [derivation](optical_information_analysis.md#a-multivariate-counterexample-to-one-mode-target-risk-ordering-2026-10-25).

## Pilot manuscript citation coverage is incomplete (2026-10-25)

The pilot draft now cites direct optical-guided SAR SR (OMA-SSR), optical-guided joint SR/denoising (HSFMamba), and the original SFT formulation used by a baseline. This removes the immediate citation omission, but the section remains short and the claim-to-source map is incomplete. Keep the draft an engineering pilot and do not infer novelty or method effectiveness from citation coverage. See the [integration audit](../../experiments/literature_audits/related_work_integration_20261025_v1/report.md).

| Risk | Evidence / current boundary | Consequence for research |
|---|---|---|
| SARptical does not yet have a verified reuse basis or restoration-ready source manifest | The primary paper describes TerraSAR-X and UltraCAM patches over Berlin, with 3D center-point correspondence and first-approximation patch alignment; it does not provide per-pair residuals or a reviewed patch-to-source acquisition manifest. The author repository links an archive but no dataset-specific license. DLR's current TerraSAR-X page states that scientific use is application-dependent and handled through proposals. See the [candidate audit](../../experiments/literature_audits/sarptical_dataset_provenance_screen_20261025_v1/report.md). | Keep it unadopted. Do not download/use either modality until SAR and optical reuse terms, versioned source groups, optical acquisition/view lineage, and restoration task fit are established. |
| MultiResSAR's registration labels, partial public release, and rights do not support a restoration cohort | The author paper reports 10,850 registration pairs and sparse manually selected control points; the author repository says 1,100 are public but gives no subset composition/source-group map or visible dataset license. The optical source is listed as Google Earth. No clean/noisy SAR restoration target is described. See the [candidate audit](../../experiments/literature_audits/multiresar_dataset_provenance_screen_20261025_v1/report.md). | Keep it unadopted for SAR restoration. Do not download the archive or use the stated one-pixel control-point error as dense alignment evidence; revisit only with permitted source metadata, split boundaries, and a task-specific restoration target. |
| EarthMiss is not currently cleared for derived restoration experiments | The WHU project page restricts the dataset to academic use, prohibits commercial use, and prohibits secondary development; the linked Zenodo record's visible license field is blank. The described task is semantic land-cover mapping, not SAR restoration, and no noisy/clean SAR target protocol is given. The page says 3,353 pairs while the publisher search excerpt reports 3,355. See the [candidate screen](../../experiments/data_audits/earthmiss_research_candidate_screen_20261024_v1/report.md). | Do not download or create synthetic restoration pairs until authors clarify whether model training/degradation derivation is allowed and version/count, split-group, and SAR target semantics are verifiable. |
| Figshare's QXS-derived deposit does not by itself authorize or map upstream imagery | The current Figshare v2 page displays CC BY 4.0 but states that upstream image access/reuse/redistribution remains subject to upstream terms. The page identifies QXS-SAROPT and filename-stem pairing, but provides no local file mapping or patch-to-parent/source-group crosswalk; its archive/docs were not accessed. See the [route audit](../../experiments/data_audits/figshare_qxs_semantic_masks_route_20261024_v1/report.md). | Do not infer that the local numeric-2k files came from this deposit or adopt its imagery based on the deposit-level license. Reconsider only with explicit upstream reuse rights and a verifiable source-group map. |
| Historical MMCANetV2 validation outputs do not gain provenance retroactively from the evaluator repair | The old evaluator trusted `test_set_used=false`, wrote `test_set_accessed=false` unconditionally, and did not compare checkpoint validation split/manifest hashes with the evaluated fixed inputs. The current evaluator checks both flags and both hashes before model construction; eight synthetic tests pass. | Treat existing outputs according to their own retained checkpoint/run manifests and source lineage; do not infer that old output manifests alone prove checkpoint/input binding. Preserve the historical B1 source hashes and gate. |
| ProSR's discrete SAR-SR evidence is not a matched optical-guided joint-restoration benchmark | The Umbra protocol is single-modality ×4 SLC-derived SR with per-scene normalized/clipped/uint8 amplitude, train/validation only, and no released model code. Its dataset card labels the curated release CC BY-NC 4.0 while Umbra's source imagery page states CC BY 4.0. See the [full-text audit](../../experiments/literature_audits/prosr_fulltext_audit_20261024_v1/report.md). | Use ProSR to bound discrete SAR-SR and scatterer-preservation prior-art claims only. Do not transfer its scores or “physical consistency” wording to local optical utility, joint despeckling, or fallback; resolve code and both reuse terms before considering the dataset. |
| ReFlowSET train-list basename matches are not a source crosswalk | 1,310/1,600 local train and 157/200 local validation basenames occur in the current, unpinned ReFlowSET QXS-SAROPT train list. This is a downstream model split; no local pixel identity, dataset version, parent scene, or source-group mapping is established. The 333 unmatched development names are unclassified because no other ReFlowSET split was read. See the [audit](../../experiments/data_audits/reflowset_numeric2k_train_membership_20261024_v1/report.md). | Treat this as a possible provenance/split-risk clue only. Do not infer QXS identity or leakage; do not derive source groups or select models from the contaminated local validation. Keep provenance open until an authorized crosswalk is available. |
| Legacy pilot held-out aggregate results were exposed in manuscript search output | On 2026-10-23, a targeted search of TeX/Bib sources returned aggregate held-out result text from the legacy pilot draft and generated tables. No PDF, test image, tensor, prediction, per-image metric file, raw metric file, test manifest, or test directory was opened; the text was not used for decisions. See the [disclosure report](../../experiments/data_audits/paper_tex_result_text_exposure_20261023_v1/report.md) and [access manifest](../../experiments/data_audits/paper_tex_result_text_exposure_20261023_v1/access_manifest.json). | Exclude that legacy pilot sample set from further model selection or tuning. Preserve prior run flags and results as historical records; do not interpret this event as access to the current B1 v2 test set. |
| SEN12MS-CR-TS is not yet a justified SAR restoration dataset | The primary paper describes a cloud-removal corpus with 53 ROI groups (40 train / 13 holdout), 30 paired S1/S2 dates per ROI, and up to 14 days between modalities. It provides no clean SAR restoration target. Temporal SAR averaging could mix acquisition changes; input-to-reference membership and a task-specific target protocol are not established. The TUM record returned HTTP 429. The author-group download helper exposes region/modality archives, not a standalone train-only metadata crosswalk in the reviewed sections; the author repository root listing has no LICENSE file. The official paper copy licenses the article under CC BY 4.0 and points to the dataset website but gives no separate dataset license. | Keep it conditional. Do not retrieve data or start a model run until rights and train-side metadata access are established, and a noisy-pseudo-target protocol specifies input exclusion, temporal change, radiometric domain, and registration checks. Keep all 13 holdout ROIs unopened. See the [candidate audit](../../experiments/literature_audits/sen12ms_crts_candidate_20261023_v1/report.md), [route audit](../../experiments/literature_audits/sen12ms_crts_download_route_20261023_v1/report.md), and [access manifest](../../experiments/literature_audits/sen12ms_crts_download_route_20261023_v1/access_manifest.json). |
| SEN12TP package rights, archive/split mapping, and target fit remain unresolved | The primary paper reports spatial 80/10/10 ROI splits and per-scene timestamps/ROI IDs; Zenodo describes ~90/10 train/test, but exact archive membership was not mapped. The Zenodo record's rendered license field is blank, while OpenAIRE's merged entry displays a version-unspecified `CC BY` label. Zenodo's generic developer docs say dataset defaults are `cc-zero`; its Help page says the default is CC BY 4.0. These generic/aggregated descriptions do not resolve the license selected for this 2023 record. Official Sentinel, WorldCover, and AW3D30 terms suggest component-level reuse routes with attribution, but do not establish rights for the compiled archive or curated metadata. The metadata API/export route was inaccessible and the metadata JSON preview failed; no metadata contents or archives were accessed. A static read of the mutable, unpinned author loader found train TIFF windows expose bbox/CRS/affine metadata, so a train-only spatial-overlap audit may be possible without the all-scenes JSON if rights and archive membership resolve. Default windows are 256 pixels at stride 249 (7-pixel overlap); repeated dates must be grouped by parent `roi_id`, which the loader does not enforce. S1 is on a 10 m grid but has stated ~20 × 22 m effective resolution, and no clean SAR target is supplied. The archive description says four train parts while the file listing shows five. The version-of-record article links dataset availability to Zenodo 7342059, while the current v1 dataset page identifies 7342060; the former returned HTTP 429, so do not assume the identifiers resolve to the same record or license. A paper-level aggregate test-metric text surfaced in earlier search output and was not used; see the access manifest. | Keep as a conditional provenance/timing source only. Do not download the compiled archive or train before confirming package/curation rights, mapping train-side metadata, and defining representation-domain noisy-pseudo-target limits. If authorized, pin the loader and audit only permitted training TIFF georeferencing, grouping all dates by parent `roi_id`; leave the all-scenes metadata JSON and released test unopened. If assembling from provider feeds, bind exact product IDs, processing versions, and credits. See the [audit](../../experiments/literature_audits/sen12tp_candidate_20261023_v1/report.md) and [access manifest](../../experiments/literature_audits/sen12tp_candidate_20261023_v1/access_manifest.json). |
| Named-cache official provenance is verified for selected cohorts; native cache partitions still cross groups | Both frozen 1,800-pair cohorts match official TUM SEN1-2 pixels. The preferred v2 uses 15/15 disjoint source folders and passes exact/declared ±128-grid checks. The cache native train/val labels still contain all 30 groups on both sides; neither cohort authenticates the full cache or the local numeric 2k lineage. | Use only protocol v2 for a new development comparison after input/metric/resource review. Do not use native cache partitions, transfer provenance to local 2k files, or infer acquisition/geographic independence. See the [v2 audit](../../experiments/data_audits/sen12_scene_dev1800_v2_auth_20261021_v1/report.md). |
| Prospective validation has 15 fall-only source folders within one top-level ROI-season distribution | V2 has 15 validation source folders disjoint from 15 training folders, but every validation folder is under `ROIs1970_fall`. The audit checks exact and declared 128-grid overlaps, not arbitrary warp, parent-ROI independence, or acquisition independence. | Use source-folder-aware uncertainty and state that evidence is fall-only within one ROI-season distribution. Do not claim geographic, acquisition, or cross-season generalization; reserve any final test from untouched official folders outside all 30 inspected groups. |
| V2 source authentication does not establish fine SAR/optical registration | Xu et al.'s 2023 SOPatch paper describes original SEN1-2 pairs as geographically aligned with limited accuracy, then reconstructs large images and applies RIFT/CFOG registration. Its reprocessed SEN1-2 subset uses spring and winter only; it provides no fall residual-error distribution or direct reference for the v2 fall validation folders. A third-party SIFT list has 219 positive points with identical integer coordinates, but its README/code route does not document independent surveying or label generation. | The v1 run addendum now limits interpretation to source-matched nominal georegistration, and the sealer/aggregator bind and report it. Do not call the raw v2 source pairs pixel-aligned, treat the SIFT labels as residual ground truth, or infer residual-shift robustness. A future claim about fine registration requires a traceable fall reference or separate permitted alignment evidence. Keep the model gate and test boundary unchanged. |
| SEN1-2 pairwise acquisition timing is unresolved for the v2 cohort | The 2018 paper selects S1 IW/VV and low-cloud S2 data within the same 2017 season, then mosaics each collection per ROI. It reports no per-pair product IDs, timestamp pairing rule, maximum time gap, or per-pixel mosaic provenance. The official TUM supporting document gives source-scene folders but no dates. The record page returned HTTP 429 during the 2026-10-23 review. | Describe the inputs as same-season mosaic pairs, not simultaneous captures. Do not infer actual date separation or temporal stability from folder names or model metrics; require product-level metadata before timing or seasonal-change claims. See the [source audit](../../experiments/literature_audits/sen12_pair_timing_registration_20261023_v1/report.md). |
| GUSO is a request-gated registration dataset with different task, scale, and terms | The 2026 publisher preview describes 0.16–0.98 m SAR–optical registration pairs and reports matching RMSE, not restoration quality. The author repository requires a download-form submission and states academic-only use, no commercial use, and prior written consent for derivative development; GitHub's MIT label is separate code licensing. The listed urban-train archive alone is 186.66 GB. Split membership/source groups and source-provider terms were not audited. | Keep GUSO as registration-only prior art. Do not request, download, or adopt it as a restoration benchmark without a specific approved purpose, verified access terms, and source-group review. Its scale and lack of restored-SAR targets do not validate the local Sentinel-1/2 restoration protocol or fallback behavior. |
| Frozen B1 v1 evaluator aborts on an undefined ancillary median-TBR denominator | The authorized SAR-only seed-0 run completed 800 training batches, then stopped in first validation: target-background median is zero for 2/200 identities, while target-background means are nonzero for all 200. No validation table/checkpoint/gate result exists; the other five runs were not started. A separate v2 policy now keeps mean TBR required and records undefined median TBR with status and coverage. | Preserve the v1 failure and gate unchanged. Use the new v2 protocol for any rerun; focused synthetic tests cover zero median denominators, gate-score invariance, sealing, and aggregation. No real run has exercised v2. |
| B1 runs must bind the correct validation manifest | A seed-1 calibration invocation omitted `--validation-dir` and reached the unrelated legacy manifest default, failing closed before gradient computation. The calibration CLI/API and both B1 trainers now require an explicit validation directory; non-B1 legacy trainer calls retain the `fixed_val_dev2k` default. | Keep the B1 path mandatory and treat validation only as lineage metadata during train-only calibration. No B1 trainer should silently bind the legacy split. |
| A named SEN1-2-style sibling cache does not map to the local subset by exact pixels | The completed audit excluded 100 legacy mini test identities, then found zero SAR, optical, or paired matches for 1,700 local development pairs against 14,400 `sar2opt` train/val composites; all candidate contracts parsed successfully. | The cache's scene-like names cannot supply source groups for local numeric IDs. Keep it distinct from the QXS-named cache and require official source verification before considering it as another corpus. See the [audit](../../experiments/data_audits/sen1_2_sotanet_named_cache_crosswalk_20261019_v1/report.md). |
| Legacy mini test-subset payloads were read for duplicate verification | On 2026-10-21, byte comparison read 100 SAR and 100 optical mini PNGs and 200 same-name source PNGs. No targets, predictions, metrics, or measurements were read; no model selection occurred. Follow-up membership metadata places all 100 in fixed train and none in validation; the fixed-test manifest was not read. | Disclose this cleanup event as test payload access and exclude the 100 identities from future selection. Do not rewrite historical run flags; see the [cleanup audit](ARTIFACT_CLEANUP_20261021.md). |
| Rebuildable fixed-input and experiment arrays were pruned while result records remain | The cleanup removed writable fixed-input tensors, 4,600 `.npy`/`.npz` arrays under `experiments/dev2k_formal/`, 2,800 legacy fixed validation/test `.npy` arrays, and generated caches/builds. On 2026-10-22 the legacy pilot snapshot's `.npy`/`.png` payloads and four checkpoints from a run marked `invalidated_train_test_overlap` were also removed. Configs, manifests, per-image metrics, logs, figures, standalone paper PDFs, current experiment checkpoints, and the pilot's original pre-prune manifest remain; the manifest no longer matches the reduced snapshot. Array deletion used path/suffix and filesystem metadata only; payload contents were not read. | Regenerate fixed inputs from retained protocols before any future run. Do not describe deleted arrays as available, treat the old pilot manifest as a current-tree verification, or edit historical metrics/gates. See the [cleanup audit](ARTIFACT_CLEANUP_20261021.md). |
| New-cohort B1 fixed-input payloads are pruned after an exact rebuild | A CPU rebuild completed for 1,600 train and 200 validation samples. All LR/target/optical/four-mask per-file contracts passed; frozen `files.csv`, split, and source-protocol hashes matched exactly. Generated source panels and fixed tensors were then removed; compact metadata remains in the [rebuild audit](../../experiments/data_audits/sen12_scene_dev1800_v2_b1_input_rebuild_20261021_v1/). | Rebuild payloads from the retained commands before training. The aggregator is implemented and checks stable file-list hashes plus cross-run regenerated-manifest consistency. No B1 model run has occurred and no historical gate changes. See the [aggregation contract](../../protocols/sen12_scene_dev1800_v2/b1_aggregation_contract_v1.md). |
| OSdataset is a possible alternative, not yet a source-group-valid SAR restoration benchmark | The author repository describes 20 GF-3/Google Earth scene pairs and 2,673 registered 512×512 plus 10,692 256×256 crops, and declares CC-BY-NC. Its stored SAR is 8-bit amplitude normalized to 0–255 and processed with `imadjust`. The README/repository exposes no crop-to-parent-scene map, acquisition dates, or grouped split. Google's [Geo Guidelines](https://about.google/brand-resource-center/products-and-services/geo-guidelines/) allow attributed research/education use, while its [Maps/Earth Additional Terms](https://www.google.com/intl/en-US/help/terms_maps/) restrict redistribution, copying, and bulk download, subject to stated exceptions. The author README does not document how those terms apply to the dataset archive or identify the exact optical providers/capture method. The IEEE article page required JavaScript verification, so only the author data README was reviewed. | Do not download or adopt the archive until an authoritative rights path is established. Do not use it for calibrated radiometric, clean-reference, or source-group-independent claims. If rights are established, verify archive/version, recover crop-to-scene mapping, audit patch overlap and registration residuals, and define a group-disjoint split; at most treat it as a representation-domain controlled-degradation candidate. See [literature review](literature_review.md#osdataset-alternative-sar-optical-source-candidate-2020). |
| STRATA-S12 is a provenance/geometry candidate, not a restoration benchmark | The public D_lite v1.0.0 record (Zenodo version DOI `22646277`, concept DOI `22646276`) is open CC BY 4.0; the full-corpus DOI pair is `22699047`/`22699046`. The DOI differences are concept/version identifiers, but the NLM count of 740,847 versus 740,746 in the paper/card remains unexplained. The 20,916-row manifest has no split and reuses tile/S1/S2 source IDs, so pair-randomized splits risk leakage. Three bundled samples share nominal grids and pass sidecar byte checks, but cross-modal evidence is too weak to measure residual registration. Sample S2 raster dtype/nodata conflicts with sidecars, and exact scaling/harmonization is unresolved. The current Hub card reports the 740,746-pair full corpus upload complete and Hub-integrity-verified at 2.91 TB, but no archive was fetched or independently hashed; the card states CC BY 4.0 with per-file sidecar terms, and the official Sentinel notice requires attribution for modified data. The author-linked evaluation harness covers transfer to reBEN classification only, not SAR restoration. | Keep STRATA-S12 as a metadata/geometry candidate only. Before any geometry use, resolve raster/sidecar semantics, use broader samples with independent tie points, and split by source groups plus spatial overlap. Treat current archive-integrity status as author-reported. Do not infer restoration quality or registration accuracy from pairing metadata. See [D_lite audit](strata_s12_dlite_audit.md). |
| Generic quality-aware optical–SAR fusion is adjacent prior art | QDFNet (2025 arXiv preprint) uses learned feature-quality scores and reliability-weighted optical–SAR fusion for object detection under whole-modality dropout, with synthetic optical fog on one dataset. The reviewed manuscript reports neither controlled geometric shifts nor SAR-image reconstruction metrics. | Do not claim generic quality-aware fusion or gating as novel. Any narrower contribution must be supported on SAR-output restoration, measured/controlled geometric error, and an SAR-only fallback comparison. |
| Near-real SAR release has unresolved target and split lineage | Guan et al.'s paper describes 270 GLRT/adaptive-multilooking Sentinel-1 SLC-derived 512×512 pairs (250 train, 20 called test); its repository calls the 20 validation and describes a later 936-pair 256×256 release without mapping it to the paper split or source patches. The release page lists a repository GPL-3.0 license but no verified dataset-specific license. | Treat references as near-real algorithmic targets, not clean truth. Do not use the release for held-out claims until target-stack membership, scene grouping, registration, representation, crop mapping, and redistribution terms are verified. It does not address optical guidance or SR. |
| Historical formal paper is not independent confirmation of the active MMCANetV2 thesis | `paper/MMCANet_formal/main.tex` maps to legacy `TwoStreamFrequencyGuidedUNet`; its README labels the expanded fixed-test comparison `adaptive_development_test`, not an untouched holdout. The earlier `paper/MMCANet/` source is an engineering pilot. | Preserve the papers and PDFs as historical artifacts. Do not present their results as evidence for active V2 or as an independent holdout result; complete claim-to-table/run mapping before reuse. |
| Historical optimized optical-stress table is not covered by its old audit pass | The historical source/log include `generated/optimized_optical_stress.tex`, but its existing `paper_tables_manifest.json` predates lineage binding. The updated aggregator now records table/source hashes and generator fingerprint, and the auditor fails closed when the included file lacks those entries. | Preserve the historical PDF and do not treat its old audit pass as verifying the table. On a future rebuild, run the updated aggregator after the main table generator and retain the resulting manifest. |
| Ma et al. flood-mapping work is adjacent and has a test-boundary/data-availability caveat | The full arXiv paper describes ±2-pixel shift-invariant training for S1 flood masks against S2-derived labels and a separate SAR-only CVAE. It says S2 patching/stride was chosen after held-out test benchmarking. The S1 split groups spatial/temporal clusters, including shared datatakes. The public GitHub README documents an S2+PRISM Zenodo download, while the S1/CVAE release and dataset terms were not verified; the code repository's MIT license is software licensing only. Nested code files and the Zenodo record were inaccessible in the review route. | Treat the study as downstream label-alignment and SAR despeckling prior art, not optical-guided SAR restoration. Do not present the S2 patch-selection results as untouched test evidence, infer dataset licensing from the code license, or transfer its clusters to local PNGs. No local project test data or metrics were accessed. |
| SARGANet's reported SAR-SR comparison has unresolved target, split, and selection details | The 2026 paper reports 10 Sentinel-1 scenes and an 80/10/10 split of 728 VH and 725 VV tiles, but does not specify scene-grouped assignment. It describes 10 m inputs and simulated 5 m targets without fully reconciling target construction. A loss-weight sensitivity study uses a subset of test data to select weights. The abstract's dual-encoder description conflicts with body text describing separate VV/VH models; ENL/SSI/CV reporting conflicts with the later PSNR/SSIM-only limitation/future-work wording, and two sections report 40.5 versus 40.8 dB. | Keep it as adjacent SAR-only SR prior art. Do not treat the split as scene-independent, the scores as untouched test confirmation, the simulated 5 m target as native HR SAR, or the metrics as a reproducible SAR-radiometry protocol. It is not a matching optical-guided joint-restoration baseline. No code link was identified in the article; the linked dataset's terms were not separately checked. |
| Capella SAR-SR paper uses real source imagery but synthetic LR generation | The peer-reviewed 2025 paper uses Capella imagery reported at 0.5 m GSD as HR, bicubically downsamples it 2×, extracts patches, and then applies an 80:20 train/test split. The source-scene grouping, image product/polarization, and Capella data terms are not stated in the paper. | Treat the result as real-source imagery under synthetic degradation, not measured real LR/HR generalization. Do not assume a scene-independent split or infer a dataset license from the article's CC BY 4.0 license. It is SAR-only SR, without optical guidance or a joint despeckling/fallback comparison. |
| Representation is not calibrated SAR | Local SAR is normalized 8-bit PNG. Absolute radiometry and amplitude/intensity/power domain are not established. | Describe controlled representation-domain degradation only; do not make physical-radiometry claims. |
| Legacy fixed ×2 input degradation has a narrower cutoff; source-aligned B1 v2 binds the prospective 129-bin cutoff | The legacy 256→128 fixed inputs request a 64-bin FFT window; conjugate-symmetry handling makes it 63 bins (`k=−31…31`), rejecting source-grid bin 40 although the 2× LR Nyquist limit is bin 64. A synthetic regression confirms request 64 retains bin 31 and suppresses bins 32/64, while request 129 retains bin 64 and rejects the first outside bin 65. The actual bilinear `align_corners=false` resampler adds passband attenuation: for a source-grid complex tone below the boundary, its per-axis magnitude is `cos(πk/256)`; a real bin-63 tone measured an amplitude ratio of 0.71573 after the mask-plus-resampler chain. At exact bin 64 the output lies at LR Nyquist, where real-tone peak response is phase-sensitive. These tests cover the synthetic mask/resampler only, not acquisition behavior. The looks-2 multiplier is applied in the representation domain with output clamping disabled; retained legacy train/validation metadata show `lr_max>1`. Separately, the frozen B1 v2 protocol and the exact run-bound 2026-10-22 train/validation configs specify 129 bins (`±64`); their config/manifest/files hashes match `input_binding.json`, and all six child manifests bind to the same inputs. The 2026-10-21 preparation archive has the same configs and file lists but different full manifests, so it is not interchangeable. | Keep historical artifacts unchanged and interpret the 63-bin finding as legacy-only. The preparer CLI default remains 64 for replay compatibility; future v2 inputs must pass 129 explicitly. Describe the resulting passband as the combined mask and bilinear-resampler response; this is not a sensor point-spread model. The degradation remains representation-domain composite noise, and source/target provenance still gates new experiments. See the [cutoff regression](../../experiments/data_audits/frequency_cutoff_regression_20261025_v1/report.md), the [resampler response audit](../../experiments/data_audits/frequency_resampler_response_20261025_v1/report.md), the [cross-check audit](../../experiments/data_audits/sen12_v2_degradation_contract_crosscheck_20261024_v1/report.md), and D-2026-10-18-35. |
| Reference is noisy pseudo-target and the LR derives from it | Fixed target is not clean calibrated SAR ground truth. For `T=X+ε`, squared error to `T` differs from error to latent `X` by the unmeasured cross-term `−2 E⟨prediction−X, ε⟩`, which can change method rankings. Hash-bound B1 v2 configs and `prepare_fixed_degradation.py` confirm that LR is generated from the same normalized SAR tensor saved as `T`, then receives a looks-2 representation-domain Gamma multiplier. A bounded one-mode Gaussian derivation shows that target-risk and clean-risk gains from optical can differ when target residual is present in the observed mode; it does not quantify the local covariance or imply a fixed direction. | Couple proxy-target metrics with structure/edge/scatterer diagnostics, but do not treat them as clean-SAR truth. For clean-risk claims, use an independently justified reference or state and defend assumptions controlling the target residual and its dependence on LR. See [the derivation](optical_information_analysis.md#shared-pseudo-target-and-lr-input-a-one-mode-gaussian-reference-2026-10-25). |
| Source-group B1 SSIM decline may be overinterpreted as physical structure harm | In the current prospective matrix, all 45 seed×source-group mean ΔSSIM values were negative, while source-group ΔPSNR means were mixed. This shows the gate's SSIM decline is broad across the observed folders, but the comparison target is a normalized PNG-derived noisy pseudo-target and the result does not identify a mechanism. | Report it only as a protocol-bounded proxy-target observation. Do not infer physical scatterer/structure harm or clean-SAR utility without an independent, justified reference and measured registration evidence. |
| C2 training loss and promotion metrics may be misaligned | The sealed C2 config gives nonzero weight only to Charbonnier reconstruction and high-frequency residual losses; direct SSIM, edge, and guard losses are zero. All three seeds select epoch 1, while by epoch 10 validation loss is lower but SSIM and the strict selection score are lower and residual-contribution RMS is higher. This is consistent with an objective/metric tension, but not proof that the loss design caused the gate failure. | Do not retune the sealed cohort. After source/target provenance is resolved, any new model study must preregister loss terms against the full metric gate and use a new justified protocol; retain the current run as a negative result. |
| External multitemporal target may include its noisy input | The 2024 Toronto precursor's author code averages ten registered images including the 24 August acquisition that its cropping script uses as the paired noisy input. This establishes input/target dependence for that release, not for the 2026 global extension. Under an idealized static-reflectivity model with independent unit-mean intensity speckle of variance `1/L`, including the input in an `N`-image mean gives conditional noise-residual covariance `ρ²/(NL)` and correlation `1/√N`; excluding it gives zero covariance under the same assumptions. This is a derivation, not an observed value for either release. The 2026 paper describes a five-character scene/target-area identifier, chronological acquisition indices, and a metadata CSV with coordinates/GEE IDs, but does not list the acquisitions contributing to each `GT_x` or link generation code. The public Mendeley OAI-PMH `GetRecord` returns record metadata but no file inventory; the official page still has no `Files` entries, and the PMC JATS export has no supplementary-material element. The separate file-list endpoint requires OAuth2; no file-level access was obtained. | Inspect the release metadata and file mapping before adoption. The schema may enable area-grouped splits and acquisition tracing, but it does not itself verify stack independence. Keep the two dataset versions' evidence separate; do not describe the 2026 references as input-independent until stack membership is verified. |
| 2026 external ENL outlier cannot be adjudicated without its ROI | The 2026 dataset paper reports sample 7Ah2Q ENL values from 656,001.02 to 23,640.80 and back to 79,981.33 across reference stack sizes but does not specify the corresponding masks/ROIs or calculation domain. A cited 2024 assessment paper computes ENL on two 20x20 homogeneous ROIs, illustrating strong locality. | Treat the row as an audit flag, not proof of an incorrect metric. Require the 2026 ROI definitions and calculation domain before using the benchmark; assess reference structure and radiometry alongside ENL. |
| Fixed development splits contain exact spatial/target overlap; original scene grouping remains unknown | An exhaustive scan of the 1,600 fixed-train and 200 fixed-validation source images found the same 580 exact cross-split neighbor pairs in SAR and all RGB optical channels. Each shares a 51×256 or 52×256 strip; all 580 corresponding fixed-target strips are exactly equal. All validation identities and 510 train identities participate. The exact-overlap graph has three train/validation-mixed components, but these are not recovered scene or acquisition IDs. The B1F 1,440/160 fit/inner-dev split has 440 exact target-overlap geometries affecting 159/160 inner-dev identities. The earlier 128-pixel edge/corner check remains valid only for those offsets. Local IDs still lack upstream scene/tile/original-patch mapping. The adjacent SOTANet preparation helper is ignored and absent from commit history, so its hard-coded SEN1-2 path does not authenticate the local subset or QXS-named cache. The versioned `sar2opt` occurrence is only a visualization example path whose PNG is absent from current HEAD; it supplies no source crosswalk. See `experiments/data_audits/sotanetwork_helper_lineage_check_20261025_v1/`. | The current fixed validation and B1F inner-dev partitions are not independent of fit targets and cannot support independent generalization or future model selection/promotion. Historical measurements and gates remain immutable, but their interpretation is conditional on contaminated development partitions; this audit does not estimate metric impact. Do not infer scene IDs from overlap components or numeric basenames. Recover source-group provenance and verify a new prospective group-disjoint split before further model experiments. Any new B1 screen must retrain both matched methods on its fit groups, retain the registered promotion thresholds, and use source-group-aware uncertainty; old checkpoints cannot validate the new split. See [exact overlap audit](sen1_2_train_val_spatial_overlap_audit.md) and the [prospective decision path](MASTER_RESEARCH_PLAN.md#immediate-decision-path). |
| Local data match a QXS-named cache, but upstream provenance and groups remain unverified | Project materials label the local 2k subset SEN1-2 and describe ~20k pairs. A neighboring, Git-ignored `SOTANet/datasets/sar2opt-QXS` cache has 20,000 composite PNG entries (16k/2k/2k). Exact decoded-pixel crosswalks match 1,626/1,800 current fixed train/validation pairs to same-name cache train/val files; another 174 names occur only under the cache `test/` directory, by filename only. That cache is a local user-repo artifact without a dataset source/version manifest or dataset-specific license. The official SEN1-2 upstream byte-hash comparison found zero exact matches; that does not rule out re-encoding or a derivative. Acquisition times, product level, parent scenes, and residual registration remain unknown. See the [cache crosswalk](../../experiments/data_audits/sar2opt_qxs_cache_crosswalk_20261019_v1/report.md), [SEN1-2 record](https://mediatum.ub.tum.de/1436631), and [upstream audit](../../experiments/data_audits/sen1_2_upstream_hash_crosswalk_20261019_v1/summary.json). | Describe the local data as project-labeled SEN1-2 with an exact relationship to a local QXS-named cache for 1,626 train/validation pairs. The QXS paper declares CC BY for the official release, but do not transfer that license or claim official QXS attribution/source-scene grouping for the local cache until its upstream version and mapping are verified. Treat the 174 filename-only cache-test matches as a split-semantics risk, not verified official-test leakage. Preserve current splits/results and do not select models until authoritative lineage and source groups are recovered and a prospective split is independently audited. Do not read test payloads. The 2026-10-25 follow-up found no new source route; see [the route audit](../../experiments/literature_audits/qxs_sotanet_cache_route_followup_20261025_v1/report.md). Do not repeat the same public search absent new access evidence. |
| Exact pixel matches and overlap geometry point to a QXS-like source, but not an authoritative release | The local exact-overlap audit found 51/52-pixel shared strips at 204/205-pixel translations for 256×256 images. These are consistent with the QXS paper's stated 20% overlap only if its “stride 52” refers to overlap width or another nonstandard quantity; a conventional 52-pixel step implies 79.7% overlap. The paper also does not publish patch-to-city labels: the maintainer said they had not made that mapping (issue #3), and says the original SAR scenes cannot be shared without source-center consent (issue #4). A 2026-10-24 refresh found no GitHub releases and no answer on issue #13; the official repository still exposes only its README and project image. The exact local cache crosswalk covers 1,626 fixed train/validation pairs, but does not recover upstream identity or parent groups. | Treat the exact cache match as strong local-cache relationship evidence, not proof of official QXS origin. Do not use overlap geometry, guessed city labels, numeric IDs, or cache folder membership as source groups. A prospective split requires an authorized archive/version plus a verified patch/group crosswalk; if unavailable, choose a different documented source rather than claim group-disjointness. Preserve the test-data boundary. See the [crosswalk report](../../experiments/data_audits/sar2opt_qxs_cache_crosswalk_20261019_v1/report.md), [overlap report](sen1_2_train_val_spatial_overlap_audit.md), [QXS paper](https://arxiv.org/html/2103.08259), [official repository](https://github.com/yaoxu008/QXS-SAROPT), and [author issues #3/#4/#13](https://github.com/yaoxu008/QXS-SAROPT/issues/3).
| Development validation reused and spatially contaminated | `fixed_val_dev2k` has been repeatedly used across screens and shares exact target strips with fixed-train identities. B1F inner-dev likewise overlaps fit targets. | Bootstrap intervals are conditional on these partitions/checkpoints and cannot support independent generalization or promotion. Preserve old values as historical; use a verified source-group-disjoint development split prospectively. |
| Diagnostic checkpoint was selected after failure | B1F seed0 `best.pth` came from failed inner-dev gate; pairing diagnostic is one seed. | Its matched-vs-permuted response is diagnostic, not a promotion test or broad effect estimate. |
| Sibling cache PNG metadata does not identify source groups | A container-only scan of 16,000 top-level train and 2,000 validation PNGs found only `IHDR`/`IDAT`/`IEND`; no text, EXIF, ancillary, geospatial, or nonstandard chunks were present. IDAT pixels were not decoded. | Embedded PNG metadata cannot support source-group recovery for these files. Continue requiring an authorized archive/version or patch-to-scene mapping before prospective splitting; do not infer groups from local numeric IDs or folder labels. See the [metadata scan](../../experiments/data_audits/sar2opt_qxs_png_metadata_20261019_v1/report.md). |
| Sibling cache filenames contain no verified group labels | All top-level train/validation filenames are decimal numeric PNG IDs, with no non-PNG sidecars or shared basenames; the neighboring SOTANet repository history/path names contain no QXS preparation reference. Numeric assignment order is unknown. | Treat these as sample IDs only. Do not derive source groups from ID ranges or local folder membership; obtain an authorized upstream mapping before prospective splitting. See the [supplemented audit](../../experiments/data_audits/sar2opt_qxs_png_metadata_20261019_v1/report.md). |
| Metric trade-offs and unsupported global entropy cue | Pairing diagnostic improves proxy PSNR but lowers SSIM/edge strength and bright-region ratios, and increases TBR/bright-region error. A no-training follow-up on the same 200 validation images found matcher-entropy confidence correlations of `ρ=+0.156` with PSNR gain, `+0.016` with TBR error reduction, and `−0.094` with both bright-energy ratio proximity and bright-region MAE reduction; the fixed all-eight-positive rule failed. | No single metric establishes optical benefit, and this matcher entropy is not supported as a global utility/rejection signal on this failed-screen checkpoint. Inspect metric definitions, avoid aggregate cherry-picking, and do not generalize this result to every possible cue. |
| Bright/TBR ROI is target-derived and tie-expanded | Recomputed all 200 validation mask sets: stored arrays and hashes match. The nominal 99.5th-percentile target mask covers median 3.1555% and range 0.5005%–21.846%; threshold is 1.0 in 192/200 normalized targets, all with maximum 1.0. This follows ceiling-value ties. | Describe these as target-defined high-value/ceiling-region consistency measures, not sparse or independent physical-scatterer evidence. Preserve historical masks, results, and gates. A separate input-conditioned high-return proxy region is specified for future source-valid comparisons; because the LR input is derived from the target, it is also target-correlated and remains proxy-target agreement only. See [protocol](bright_return_roi_protocol.md). |
| Paired aggregation does not account for source-group dependence | `scripts/paired_metric_comparison.py` sorts and matches exact image identities but bootstraps individual images independently. It does not check expected split/input/mask lineage itself or accept source-group IDs; the matrix producers carry some of this lineage. | Do not use its image-iid intervals as group-independent uncertainty for future source-valid promotion. Before a new comparison, bind the expected input/target/mask manifests, pair seeds, and add bootstrap over authoritative source groups. See [evaluation audit](evaluation_audit.md#paired-multi-method-aggregation-source-review-2026-10-19). |
| Historical B1 evaluator lineage is incomplete | Six B1 validation output sets (three seeds × v1/v2) have 200 rows/predictions each, no exact prediction-target matches, no non-finite PSNR, and no missing/shape-mismatched outputs. Manifests omit evaluator-source and explicit crop/mask hashes; the enclosing run was dirty. Current code gives full 256×256, range 1.0, fixed-mask behavior, but does not prove the historical source revision. | Treat the B1 output audit as validation-only and partial lineage evidence. Extend checks to selected validation-only reports; do not claim all historical evaluator versions are verified or reopen test measurements. |
| Phase-1 R/S exact-match and evaluator-source audit is incomplete | Six R1/S-R1b manifests bind to the fixed validation manifest/split and record `test_set_used=false`, but not `test_set_accessed`. They record evaluator hash `7ec47daa…e5b491`; current and `HEAD` evaluator hashes differ, and no historical source copy is present. Each run has 10 finite aggregate PSNR rows, but its `validation_per_image/` directory is empty. | Report intended validation/crop/mask lineage as verified, but exact per-image-match counts and exact evaluator behavior as unverified. Do not infer per-image equality from finite aggregates or regenerate historical evidence with another evaluator. |
| Local fixed-test artifacts accessed | Three full-suite pytest runs constructed the fixed-test dataset in a split-metadata test, loading `lr_sar`, `target`, and `optical` arrays for the first test identity (`8107.npy`). A later broad text search traversed `fixed_test_dev2k/files.csv` and historical report HTML; the output was truncated and included a report excerpt, so exact fixed-test text exposure is unknown. No test arrays were loaded by that search, no new inference/evaluation was run, and no values informed a design or selection decision. On 2026-10-19, the legacy manuscript audit read existing aggregate test-summary tables and the OGSRN paired-comparison summary to reconcile historical prose; it opened no image arrays or per-image CSVs, recalculated no metric, and excluded those values from current method/checkpoint selection. The split test now reads metadata only and guards `np.load` on fixed-test paths. | Disclose the earlier array access/text search and the 2026-10-19 read-only aggregate-summary access; keep historical experiment flags unchanged. Do not claim zero test-data access or use these historical values for current method/checkpoint selection. Restrict future repository searches to train/validation paths or explicitly exclude fixed-test manifests and historical report artifacts. |
| Non-finite aggregate metrics | Exact-match PSNR is `+∞`; the old summary filtered it and reduced `n`. This session changed aggregation to fail closed and added a regression test. | Recheck historical manifests/CSVs for exact-match PSNR without regenerating or altering old results. |
| Existing prior art overlaps task | DSRKD, ISSMSAR, Amieva et al., Muzeau et al., and Ka-SAR provide SAR-only joint or integrated restoration prior art; Ka-SAR uses external optical imagery in hybrid training-data construction, not same-scene inference guidance; OGSRN, MLOG, OMA-SSR, and HSFMamba cover optical-guided SAR SR or joint SR/denoising. MLOG's full text describes paired optical during training and SAR-derived pseudo-optical input at inference, but uses BM3D-prefiltered SAR and does not test joint despeckling or residual registration errors. DSRKD's dataset/training source remains disputed between abstract-level synthetic/SAR wording and HSFMamba's natural-image description; the full article remained inaccessible after a 2026-10-23 direct IEEE recheck; the current author homepage still links only to IEEE Xplore and adds no manuscript/data details, and exact-title/lead-author GitHub searches surfaced no official code. The new route audit is at `experiments/literature_audits/dsrkd_access_route_recheck_20261023_v1/`. A 2026-10-25 Tsinghua faculty-profile route also yielded no DSRKD text or code; the academic-papers subpage timed out, which does not establish absence elsewhere (see `experiments/literature_audits/dsrkd_tsinghua_profile_route_20261025_v1/`). An indexed p.1399 excerpt from Amieva et al.'s institutional PDF places whole-image-set percentile normalization before image-level splitting, and an indexed Table 3 excerpt gives 5/2/3 train/validation/test images. Direct retrieval remains blocked; exact input/reference statistic pooling, detailed methods, and code remain unverified. | No “first joint SAR despeckling+SR” claim. State task and inference-time modality precisely; do not transfer MLOG protocol to the unresolved 2025 JARS record or DSRKD's disputed protocol. Novelty needs an exact distinction and full literature check. |
| Amieva prior art uses held-out image distribution in preprocessing | Official institutional search-index text from the published-version PDF says per-band 0.1th/99.9th percentile values for both IW input and SM reference are computed across the entire image set before image-level train/validation/test assignment; Table 3 lists 5/2/3 images, with three full-image test scenes. This implies held-out input/reference value distributions contribute to preprocessing. The exact pooling/separation of the two streams is not specified in the accessible excerpts. The same text describes Lee-filtered SM references and 1–12 day IW/SM acquisition gaps. The direct PDF still times out, so no visual review or independent source-group crosswalk was possible. | Describe this narrowly as preprocessing-level held-out distribution use, not training on test labels or test-metric selection. Disclose the three-image test and normalization protocol when citing the paper. Do not compare its author-reported metrics directly against local fixed-input/noisy-pseudo-target results. See [audit](../../experiments/literature_audits/amieva_indexed_fulltext_update_20261024_v1/report.md) and [D-2026-10-24-10](DECISION_LOG.md#d-2026-10-24-10--update-amieva-evidence-to-indexed-method-and-results-text).
| Optical-guided inference has additional direct predecessors | OMA-SSR reports HR-optical-guided ×2/×4/×8 SR on SEN1-2 and QXS after BM3D filtering; OS_SR is an optical-feature-fusion preprint; OGRN is training-guided SR. HSFMamba directly studies optics-guided joint SR/denoising. | Treat optical guidance and joint optical-guided restoration as prior art. Any gap must specify task, input/target, baseline, metrics, and robustness question. |
| Registration is active adjacent prior art; SOMA's published run-to-table lineage is unresolved | GDWF, OSR-Net, and SOMA (AAAI 2026) report optical-SAR registration methods. SOMA's paper states main transforms of translation ≤32 px, scale variation 0.2, and rotation ±5°, then expands translation/rotation to 50 px/±20° for ablations. In the reachable six-commit public history, `1003432` first adds the code with ±50 px/±20° and scale 1.0; later commits change only the README. No earlier matching loader/config exists in that history. The paper and tracked repository expose no run-specific config, checkpoint, or manifest linking source revision and transform/RNG settings to each table. | Do not claim registration itself as new or use the public loader as a reproducible main-comparison implementation. Keep exact paper run-to-table provenance open. Distinguish alignment estimation from restoration behavior after residual error; SOMA does not test downstream SAR reconstruction or an optical fallback mechanism. |
| Optical-guided SAR despeckling, self-supervised cooperation, local rejection, and diffusion-derived guidance are prior art | The 2015 optical-driven nonlocal filter gates optical predictor weighting by a SAR activity classifier. 2019 GNLM uses a statistically calibrated Neyman–Pearson threshold on normalized SAR patch log-ratio distance to reject unreliable predictors before averaging SAR values; its single stale-guide example is qualitative temporal/content mismatch (a demolished building), not a controlled geometric shift. Gaya et al.'s IGARSS 2024 institutional abstract identifies self-supervised optical/multimodal cooperation for SAR despeckling, but its data, target, inference path, registration, metrics, and results remain unavailable. The 2025 GCOANet indexed publisher abstract reports non-local filtering, conditional-diffusion cross-domain reference generation during training and test, interval downsampling, and a multiscale blind-spot SAR despeckling pipeline with all-directional gradient loss. It reports real and simulated experiments and data availability on request, but leaves generator conditioning inputs and detailed data, metrics, code, and geometry protocol unresolved. A non-author community catalog's 30,000-patch GF-3/Google Earth/S1/S2 listing is uncorroborated and must not be treated as the paper's verified dataset. | Do not claim first optical-guided SAR despeckling or first SAR-domain local rejection. Treat GNLM's predictor rejection and temporal mismatch example as established classical prior art, Gaya as abstract-level self-supervised prior art, and GCOANet as diffusion/reference-generation prior art. Do not equate any with measured shift robustness or learned whole-image fallback. The available records do not establish controlled-shift robustness or joint SAR SR fallback; keep those questions separate and evidence-gated. See the [Gaya source screen](../../experiments/literature_audits/gaya_multimodal_sar_despeckling_2024_screen_20261025_v1/report.md). |
| Neighboring alignment-aware reconstruction/SR work narrows the scope | SAG-CR (2025) uses supervised alignment and tests injected 1/3/5/7-pixel SAR shifts while reconstructing optical imagery; publisher-indexed text says performance declines with larger shifts, and its linked author repository is currently empty. CGD-Net (2026) reports mask, registration, temporal-mismatch, SAR-speckle, and other robustness tests for multi-temporal SAR-guided optical reconstruction. Its architecture note identifies a cloud-mask/prior reliability gate, not an optical-utility gate for SAR output or an SAR-only fallback; split identities and stress magnitudes remain unavailable. SASRF (2026) evaluates natural residual geometry in Gaofen-6 optical SR using 500 landmarks. VGSRF-Net, SAMDFuse, WEMFusion, and SORF add SAR-feature fusion, discrepancy-aware gating, or joint registration/fusion in image-fusion settings. | Do not claim alignment-aware multimodal reconstruction, discrepancy-aware fusion, or cross-sensor SR robustness as novel in general. None of these sources establishes joint SAR SR output fidelity under residual spatial mismatch or safe SAR-only restoration fallback. SAG-CR and CGD-Net reconstruct optical imagery; VGSRF-Net reports fused-image quality; SASRF uses optical-only cross-sensor SR. Exact CGD-Net stress magnitudes and SAG-CR table-to-code lineage remain unverified. See the [CGD-Net source follow-up](../../experiments/literature_audits/cgdnet_architecture_source_followup_20261024_v1/report.md) and [SAMDFuse author-source audit](../../experiments/literature_audits/samdfuse_author_source_followup_20261025_v1/report.md). |
| Alignment datasets are not validated SAR-restoration replacements | The 2025 3MOS version of record reports 113k pairs, 50%-overlap 256-pixel crops, and a random 6:2:2 split after cropping; source-scene-disjoint membership is not established. Its repository says split filename lists are organized by satellite and scene, but list membership was not inspected and group separation is therefore unverified. The repository labels the dataset CC BY-NC-ND 4.0 and source imagery has separate provider terms. The 2026 SOMA-1M preprint uses a 100k subset, but its public repository currently contains only a README and test-set links while stating other releases are in progress. Neither dataset supplies a documented SAR-denoising/SR target or evaluates SAR-output fidelity/fallback. | Treat both as alignment/generalization prior art, not evidence that the local cache is identifiable or that a source-valid restoration split is available. Do not access listed test data or adopt either dataset until training data, source groups, target semantics, and applicable rights are independently verified. Keep the local B1 failure and B2 gate unchanged. |
| OMA-SSR's written protocol uses the test set in training | Section 2.4 assigns the whole test set to the loss for overall training, while Section 3.1 separately defines train/test splits. If implemented as written, the test targets are not held out from optimization. Actual code behavior and possible wording/translation error remain unknown; SAR is BM3D-filtered before bicubic SR. | Treat reported test metrics as non-independent unless a primary correction, author clarification, or versioned implementation resolves the discrepancy. Do not assert actual implementation leakage or intent. This remains BM3D-conditioned SAR SR, not raw noisy-LR joint restoration; see [protocol audit](../../experiments/literature_audits/oma_ssr_test_loss_protocol_recheck_20261028_v1/report.md). |
| Prior-work noise/target domains differ | HSFMamba's full author manuscript confirms BM3D-derived SAR references and bicubic LR with Gaussian/Gamma-distributed noise. Gamma uses `L` severity labels, but its equation/domain/multiplicative convention remain unspecified. OMA-SSR also BM3D-filters SAR before SR. | Do not equate reported results with physical Gamma speckle or local pseudo-target restoration. Keep data domains explicit in comparisons and manuscript claims. HSFMamba's separate full-text audit also records that its haze example is qualitative, with no measured residual-registration stress or documented SAR-only fallback; see [audit](../../experiments/literature_audits/hsfmamba_fulltext_audit_20261024_v1/report.md). |
| Full literature audit incomplete | First structured review uses publisher/institutional primary pages and selectively accessible full texts. Some methods’ full bodies/official code remain unchecked. A September 2026 secondary patent-index entry for CN122694669A describes edge-gated, wavelet-based optical guidance for SAR SR, but its official CNIPA publication and complete claims were not verified. A 2026 DA-PhysDiff lead appears in two secondary indexes with DOI `10.1109/LGRS.2026.3652373`, but the official record and complete author metadata remain unverified. | Gaps are candidate questions, not established novelty. Verify primary records before citation or claim comparison; keep secondary-only patent and DA-PhysDiff metadata out of evidence-backed claims. Recheck only if a new official or author route appears. |
| GPU visibility and capacity remain constrained | An authorized 2026-10-19 profile exposed an RTX 3050 Laptop GPU with 4 GiB to `AISAR` and produced a synthetic batch-2 optimizer profile plus a compute-only three-seed estimate. A fresh 2026-10-22 check reports `torch.cuda.is_available()==false`, device count 0, and `nvidia-smi -L` exit 9 because the driver cannot be reached. Full-run duration, validation overhead, and real training peak memory remain unmeasured. | Treat the 2.1-GPU-hour figure as a planning estimate only. Recheck accelerator access before training; no new training has started. See [resource audit](model_resource_audit.md), the [prospective cohort audit](../../experiments/data_audits/sen12_scene_dev1800_v2_auth_20261021_v1/report.md), and the [B1 preparation protocol](../../protocols/sen12_scene_dev1800_v2/b1_revalidation_v1.md). |
| Existing worktree is user-owned | At baseline the branch was dirty with many pre-existing user edits and untracked assets. | Preserve all existing modifications and outputs; use unique new paths; do not stage/clean/commit. |
| Historical manuscript contains prior evaluations | Formal paper/report artifacts contain earlier frozen evaluation results. | Treat these as historical; do not reopen or use test metrics to make new design choices. |
| Formal manuscript and active research track are different method versions | `paper/MMCANet_formal/main.tex` describes the legacy dual-stream U-Net. `MMCANet/src/train_attention_sr_common.py` contains `TwoStreamFrequencyGuidedUNet`; the seed-0 training manifest records `base_channels=16`, full fusion, ×2, and sigmoid output, and the freeze manifest links the selected checkpoint and manifests. Active B1-family experiments use the separate SwinIRJoint-based `MMCANetV2` implementation. | Treat the formal draft as a prior MMCANet version. The record-level table/figure mapping is documented in `manuscript_lineage_audit.md`; recover the frozen weights and resolve its remaining field-level source gaps before any rerun or reuse. Do not present its historical results as evidence for the active V2 track. |
| Frozen formal checkpoints and training-manifest bytes are unavailable in the current checkout | The freeze manifest names 10 selected learned checkpoints. Their paths are absent, and no matching SHA-256 was found among 115 `.pth`/`.pt` files under `experiments/dev2k_formal/` and `outputs/`. Current training-manifest hashes match 0/10 freeze hashes; all 10 selection-manifest hashes and all 10 formal main-suite inference-manifest checkpoint hashes still match. Seed-0 run metadata records a dirty commit without a source patch snapshot. | Keep the historical result chain as recorded but mark it non-rerunnable from the present checkout. Do not substitute current `best.pth` weights, alter historical tables, or use adaptive-test results for current method selection. Recover exact artifacts only from an authorized archive; otherwise retain the limitation. |
| MOCEM simulation-to-real evidence is limited | De Paepe et al. (CAID 2025; full author text reviewed) use MOCEM tuples with simulated reflectivity as an effective, non-measurable target. Scattering is modeled more faithfully for inserted CAD objects than for contextual background maps. Real Umbra/Capella evidence reports ENL and qualitative results, without a quantitative sidelobe metric. | Treat the study as SAR-only simulation-driven joint restoration prior art. Do not use it as optical/SR evidence or as proof of real-data fidelity; verify an authorized code/data release and exact real-data protocol before considering reproduction. |
| SARLO-80 release version and optical pairing are not reproducibly pinned | The paper reports 119,566 samples and pass-disjoint train/validation/test splits. The current ONERA Hub card and dataset.yaml expose only train and state optical PNGs are absent; an older pinned card reports 76,448 samples and lists optical PNGs. Optical is reconstructed on demand from Google Satellite TMS using a crop-corner affine fit; exact tile dates and quantitative registration residuals are not reported. The current card states CC-BY-SA-4.0 for the dataset, while the paper identifies separate Umbra and third-party optical sources. | Do not adopt it as a restoration benchmark or use it to support a pixel-alignment claim. Before geometry diagnostics, pin/reconcile split and schema history, verify provider terms, and measure residual alignment on permitted samples. |
| Public C-DiffSET code-to-table lineage is unresolved | The paper describes an 80/20 QXS train/test split and reports experiment seed 2025. The reachable public splitter uses seed 2024 and random per-file assignment without source grouping; its training entrypoint evaluates and selects the best checkpoint through a loader named test. The exact relationship between these scripts and published tables is unknown. | Treat this as a public-implementation reproducibility/test-boundary caveat only; do not infer that the published tables used this code or split. Do not use its random split as a source-group map or its variance head as a SAR restoration utility gate. No identities, imagery, or local test data were inspected. See [literature review](literature_review.md#c-diffset-reverse-sar-to-eo-diffusion-and-confidence-caveat). |

| CRDRS public training-evaluation and paper lineage are unresolved | The official abstract describes reverse SAR-to-optical generation. The public trainer evaluates up to 64 examples from `TestDataset` and reports FID/PSNR/SSIM/LPIPS every 200 steps by default; its README mentions a train/validation/test split file, but the mapping file and dataset were not inspected. No best-by-metric selection was visible in the reviewed loop, and code-to-paper table linkage is unknown. | Treat this as a reproducibility/test-boundary question, not proof of leakage. Do not transfer CRDRS's optical-residual target or target-variance claim to SAR-output fidelity or fallback. No local data or test artifacts were accessed. |


## Registration benchmark scope update (2026-10-22)

SpaceNet 9 now adds a full-text-reviewed tie-point benchmark for high-resolution optical–SAR displacement fields. It reinforces that residual registration can vary spatially and should be measured separately from source-pair identity. Its WorldView-2/Umbra earthquake scenes do not establish residual registration for the prospective SEN1-2 fall cohort, restoration fidelity, or safe optical fallback. Keep the run condition at source-matched nominal georegistration; do not transfer SpaceNet 9 meter errors or results to the local protocol.

## Historical manuscript and test-output exposure (2026-10-22)

`paper/MMCANet_formal/` contains a previous 2k manuscript and fixed-set tables. The later train/validation overlap audit and unresolved local source/registration provenance prevent those materials from serving as current independent-generalization or promotion evidence. The directory is retained as a historical record and its README is marked accordingly. A focused manuscript text search surfaced a previously generated test-labelled table; no images or arrays were opened and its values were not used. The access is disclosed with `test_set_accessed=true`; do not use that fixed set for future tuning or promotion.

## Historical B1 source snapshot cannot be reproduced from this checkout (2026-10-22)

The fail-closed B1 artifact test was rerun and still fails because the current bytes of four untracked source files differ from the historical `source_hashes.json`. The recorded commit equals current HEAD, but those paths are absent from its tree and have no path-specific history in local reachable refs. A read-only GitHub API check found only the same `main` commit and no commits for those paths. Preserve the failure and original artifacts; do not refresh the old hash manifest. Unreachable objects were not scanned because they may contain experiment payloads. The result record remains unauthenticated against the current source tree until an authorized exact source archive is recovered. This targeted check did not read test images or measurements.

## Potential fixed-test text exposure during cleanup search (2026-10-22)

A broad `rg` search intended to find references to legacy visualization outputs included text files under historical `formal_test` and manuscript paths; the terminal output was truncated. It printed cascade validation CSV rows, but whether historical test-labelled metric text was also matched cannot be established. No test images/arrays were opened, and no test metrics were reviewed, recomputed, compared, or used for method/checkpoint selection. Conservatively treat the historical fixed-test text artifacts as accessed (`test_set_accessed=true`, `test_set_used=false`); do not use that fixed set for any future tuning or promotion. The prospective v2 candidate test directory was not enumerated. See the [access disclosure](manuscript_text_search_access_disclosure_20261022.json) and [cleanup audit](ARTIFACT_CLEANUP_20261021.md).

## B1 v2 execution update (2026-10-22)

- The only current real v2 run is SAR-only seed 0. Its selected epoch is a validation-only checkpoint choice and cannot establish optical benefit or pass the three-seed paired gate.
- The initial step-only compute estimate excludes the substantial per-epoch 200-sample validation and I/O; observed end-to-end training time is higher. Keep the registered batch/epoch/seed budget fixed and report actual wall time and peak memory.
- The authorized GPU is exposed only in the approved elevated profile; the ordinary shell still reports no device. Recheck this profile before each new run and preserve CUDA environment details.
- A broad text search may have surfaced historical fixed-test metric text; the session disclosure is conservative, those values were not used, and the candidate-test cache was outside the search roots. Do not use the historical fixed set for further tuning or promotion.
- The seed-0 candidate loader repair excludes only a runtime input-size guard from config equality; all model parameters and fixed-shape computations remain the same. The explicit test, source hashes, and successful calibration are linked in the run's `interface_repair_audit.json`. Candidate seed 0 alone cannot support promotion; finish the paired seed-1/2 runs and retain the unchanged B1 gate.


- The first prospective v2 `sar_only_seed1` process exited after 19/25 epochs with unknown cause; absence of OOM-kill evidence is not proof of the cause. The partial attempt is archived and replayable outputs were pruned, so restart from scratch and preserve the new run's command, environment, logs, and seal. The retry later completed 25/25 epochs with exit code 0 and was sealed; its selected validation checkpoint does not constitute a B1 promotion result. The regenerated train/validation payloads now match frozen manifest bytes and pass formal/source verification; no test data were accessed during recovery.


## Observed v2 seed-1 training runtime (2026-10-22)

The completed seed-1 SAR-only run took 5,793.67 seconds (1.609 hours) end to end for 25 epochs on the approved RTX 3050 Laptop GPU. This materially exceeds a proportional reading of the original six-run 2.1 GPU-hour step estimate; validation and I/O make the estimate unsuitable as a wall-time forecast. Keep the frozen budget but monitor available compute and record actual runtime for each remaining run. This single-run runtime does not establish all-six feasibility or model quality.


## Calibration CLI default-path failure and remediation (2026-10-22 to 2026-10-23)

The first B1 residual-calibration invocation omitted `--validation-dir` and used the legacy `fixed_val_dev2k` default, then failed checkpoint-manifest matching before gradient calibration. Only that manifest hash was read, not its validation payload or metrics. The corrected invocation bound the frozen v2 validation directory and succeeded using only the first train batch. On 2026-10-23, the CLI and Python API were changed to require an explicit validation directory, preventing recurrence; `commands.md` preserves the frozen path for seed 2. The interface fix does not change model selection, gate, or test boundary.


The seed-1 C2 candidate took 1,619.95 seconds (0.450 hours) for ten epochs on the approved RTX 3050 profile. Combined with the seed-1 SAR-only 25-epoch runtime of 1.609 hours, this confirms validation/I/O cost is a material part of the six-run wall-clock schedule. These are two seed-1 runtime observations, not a full-screen feasibility result; keep recording actual duration for seed 2.


## CUDA device disappearance during prospective B1 v2 seed-2 training (2026-10-22)

The RTX device nodes disappeared during the seed-2 SAR-only baseline after 19/25 epochs, and `nvidia-smi` could not contact the driver. The exit cause is unknown; do not label it an OOM or a model failure. One prior seed-1 attempt also ended after epoch 19, but there is not enough evidence to conclude the causes match. The seed-2 attempt is incomplete and excluded from paired/gate results. Resume the six-run screen only after CUDA preflight succeeds; keep the frozen cohort and registered budget unchanged, and record actual runtime again.


Follow-up check on 2026-10-23 still reports that `nvidia-smi` cannot communicate with the NVIDIA driver and no device nodes are available. Keep the registered B1 v2 screen paused; do not substitute CPU training or change the run budget.


As of 2026-10-23, the v2 screen's temporary train/validation payloads are pruned while CUDA is unavailable. This adds a restaging step before the pending seed-2 pair. The retained configs, manifests, source hashes, file lists, split lists, commands, and verification records support exact reconstruction; do not train until restored payloads pass source/hash verification and a fresh GPU preflight.

The B1 trainers now have a strict epoch-boundary resume path, but no real run has yet exercised the new checkpoint format. The already archived seed-2 partial checkpoint was pruned and cannot be recovered through this interface. Start seed-2 from scratch after CUDA preflight and fixed-input verification; treat resume behavior on real runs as unverified until a future interruption exercises it.

| MEOW registration evidence may be over-transferred to restoration | Bertrand et al.'s 2025 paper reports SAR–optical navigation matching under blur/speckle with correct-matching-rate metrics; it does not reconstruct SAR or test SAR fidelity/fallback. Its geographic split direction is internally inconsistent and its temporal split reuses geography. The pinned wrapper applies Gamma(shape=L, rate=L) via `20 log10(sample)` to SAR, but its physical interpretation and paper-table lineage are unverified. No local fall-cohort residual distribution is reported. | Cite it as registration-only prior art. Do not transfer its registration scores, implementation, split direction, or co-registration description to the local cohort; keep B2/B3 gated and the B1 v2 condition unchanged. |
| Local helper metadata do not bind the QXS-named cache to an upstream release | The tracked SOTANet splitter randomizes files without a recorded seed or source-group logic. The ignored SEN1-2 preparation script writes to a separate `sar2opt` path, and the ignored training options only name `sar2opt-QXS`; no invocation or data hash connects either helper to cache creation. | Keep the cache's upstream identity, license, partition semantics, and parent scenes unresolved. Do not infer source groups or license from helper scripts, folder labels, or the official QXS paper. See the [local generator/config audit](../../experiments/data_audits/sar2opt_qxs_local_generator_audit_20261023_v1/report.md). |
| MONTI's two-stage SAR-SR result could be over-transferred to joint despeckling/SR | The indexed manuscript reports structure restoration followed by diffusion speckle synthesis, with real-input distributional FWD and separate synthetic paired PSNR/SSIM results. It does not show a reversed order or matched joint-restoration control; direct PDF access remains blocked. | Cite it as ordered structure-to-speckle SAR-SR prior art. Do not infer that a cascade beats joint restoration, or that it validates optical use or mismatch handling. Keep H8 prospective and data/compute gated; see the [indexed-text audit](../../experiments/literature_audits/monti_two_stage_sar_sr_20261023_v1/report.md). |


## Configured source-root availability risk (2026-10-23)

The preparation helper's configured original-data root is not present in this execution environment. The checked local mount points expose no alternate source archive, so the 2k upstream/version and target lineage cannot be recovered from this checkout. This is an environment-availability observation only; unmounted or external copies may exist. See the [path probe](../../experiments/data_audits/dev2k_configured_source_root_probe_20261023_v1/report.md).

## Current B1 v2 execution risks (2026-10-23)

- The available RTX 3050 has 4 GiB memory. Preflight showed 3,387 MiB free; the prior v2 seed2 stop still has no traceback or OOM evidence. The current-source six-run matrix completed under that profile and retained stdout/stderr; strict same-run epoch-boundary resume is available if a future authorized run is interrupted.
- Four current code hashes differ from the previous v2 root. Its sealed runs are preserved but are excluded from the new six-run aggregate; only the new root's captured source snapshot may supply the gate.
- The 15/15 source-folder split supports grouping at the documented source-folder level only. It does not establish independent geographic scenes, acquisition dates, source archive/version, or fine pixel registration.
- The per-image audit found positive three-seed mean PSNR deltas on 129/200 identities, but SSIM worsened on 192/200 and edge-strength ratio error worsened on all 200 in every seed. This suggests metric tradeoff across the cohort, not an isolated-outlier explanation or a known mechanism. Treat as proxy-target descriptive evidence only; preserve the failed gate.
- A fresh local preflight on 2026-10-23 found that nvidia-smi -L could not communicate with the NVIDIA driver. Do not schedule GPU training until a new device/driver preflight succeeds; this does not change the existing B1 gate or authorize a repeat screen.
- The normalized PNG-derived target remains noisy pseudo-reference data. Any metric gain is representation-domain target consistency, not clean or radiometrically calibrated SAR recovery.
- Test data remain outside this run: all new run flags are false, and the aggregator is validation-only.
- The completed C2 matrix returned `not_promoted`: mean ΔPSNR `+0.001617 dB` and mean ΔSSIM `−0.000892` miss their frozen thresholds. This rejects the tested configuration under this protocol only; it does not show that optical information is intrinsically useless. Do not enter B2/B3 without a future B1 gate pass under an authorized unchanged protocol.

## C2 objective/selection and source-version risks (2026-10-23)

- C2 optimizes noisy pseudo-target reconstruction plus a train-calibrated high-frequency residual term, while the promotion score and guardrails include structure and ratio measures not directly optimized by this run. The validation loss/SSIM/selection-score divergence is an observed objective-metric tension, not a proven cause or evidence that adding a metric loss would improve the gate.
- The SAR backbone is frozen in every C2 epoch; the optical correction grows across training. The gate is not reliability-calibrated because its target loss is disabled. Do not describe its sigmoid output as calibrated confidence or infer safe fallback from this run.
- D-2026-10-23-46 changed the current model/trainer source after the B1 matrix was sealed. Exactly those two hashes differ from the run-bound 26-file set; `losses.py` remains byte-identical. Preserve run hashes and manifests as sealed, and use the dedicated post-run audit when describing current implementation behavior. No run was rerun as part of that maintenance.
- These findings do not authorize retuning the failed cohort, changing the historical gate, or entering B2/B3. Any later model selection remains contingent on provenance resolution and a valid prospective split.
- A read-only synthesis of the gate, per-image, and objective audits found no isolated causal explanation for C2's result. Keep objective/selection tension, optical geometry/timing, target/degradation, and frozen-backbone capacity as competing hypotheses; do not elevate one to a root cause. See the [synthesis audit](../../experiments/diagnostics/b1_v2_c2_root_cause_synthesis_20261023_v1/report.md).

## Local dev2k PNG provenance surface (2026-10-23)

The 1,800 local train/validation identities have no embedded PNG ancillary metadata: all 3,600 SAR/optical files contain only structural/image-data chunks. There are also no local sidecars in the data tree. This removes one possible route to source IDs or acquisition fields but does not establish upstream provenance or physical units. Keep the source/target and registration risks open; see the [audit](../../experiments/data_audits/dev2k_png_metadata_20261023_v1/report.md).

## B1 v2 bootstrap scope (2026-10-23)

The retained source-group intervals are computationally reproducible, but cover only 15 validation groups from one fall ROI-season conditional on three fixed training seeds. They do not quantify seed, seasonal, regional, or broad-population uncertainty. Keep the B1 result exploratory and cohort-bounded; the unchanged gate remains `not_promoted` and does not authorize B2/B3.

## Current execution runtime (2026-10-23)

`AISAR` has PyTorch 2.8.0+cu128 but currently exposes no CUDA device; the default system Python has no PyTorch. This prevents GPU training in the present runtime. Runtime availability is only one constraint: B2/B3 remain stopped by the failed B1 gate, and source/target provenance remains unresolved.

## SAR400 candidate provenance and domain risk (2026-10-23)

The author page labels SAR400 variables `gt`/`noi` and lists four noise variants, but the reviewed sources do not identify image-source lineage, physical domain, exact corruption generator, sample grouping/split, or dataset-specific reuse terms. Treating it as real-SAR clean-reference evidence could overstate target quality and transfer to actual SAR. Keep the archive unadopted; if these fields are later verified, define it as a separate SAR-only denoising stress test and do not use it to support optical guidance, joint SR, or the failed B1 gate.

## SOMA registration-code reproduction risk (2026-10-23)

SOMA's accessible arXiv v1 reports one nominal synthetic-transform range, while the unpinned public `main` loader uses ±20°/±50 px, fixed unit scale, and random transforms in validation and test. The reviewed scripts do not seed the NumPy transform sampler, so evaluation inputs vary across passes. The paper also gives two unreconciled full-model SEN1-2 CMR@1px values in different tables. Do not treat the current repository as a verified reproduction or its registration scores as SAR-restoration evidence; a separate pinned code/data audit would be required before any downstream use.

## ISSMSAR prior-art protocol boundary (2026-10-23)

ISSMSAR is two-temporal-SAR joint-restoration prior art. Its publisher-indexed text identifies GaoFen-1 optical-derived grayscale pseudo-SAR training targets, but does not establish the train/validation/test grouping, exact noise domain/parameters and end-to-end scale, acquisition timing/registration, or real-scene reference behind reported metrics. It is not optical-guided evidence or a matched baseline. Keep broad joint-task novelty claims out and cite only author-reported results within their protocol limits; see the [audit](../../experiments/literature_audits/issmsar_fulltext_audit_20261023_v1/report.md).

## Evidence classification index (2026-10-23)

[PROJECT_FACTS.md](PROJECT_FACTS.md) now indexes existing facts, bounded observations, hypotheses, unknowns, and unsupported claims. It adds no new evidence or risk conclusion; the active provenance, overlap, target-domain, test-access, and B1 gate limits remain those recorded above and in [CURRENT_STATE.md](CURRENT_STATE.md).


## SDS-SAR reproducibility and domain risk (2026-10-23)

The publisher abstract reports a self-supervised intensity-only SAR despeckling method, but the accessible publisher article page returned HTTP 403 and the inspected author-repository test path calls a 3×3 median-filter placeholder that does not load its checkpoint. The algorithm and author-reported results are not reproducible from the current public code view. Repository data/weight links, archive contents, source provenance, and reuse terms remain unaudited. Its intensity-image scope is not transferable to this project's normalized 8-bit PNGs without source and domain evidence; it also lacks SR and optical guidance. Do not treat it as a local baseline or use its placeholder output as an SDS-SAR result. See the [audit](../../experiments/literature_audits/sds_sar_primary_source_20261023_v1/report.md).


## Lattari et al. temporal-average pseudo-reference risk (2026-10-23)

The 2019 Lattari et al. pipeline fine-tunes on synthetic multiplicative noise over temporal-average Sentinel-1 references, not independent clean SAR acquisitions. The reviewed excerpts do not bind stack dates/products to training and validation patches or provide source-group membership; direct publisher/institutional opens were blocked. Real evaluation is no-reference ENL/visual assessment. Do not treat its targets as clean truth or reuse the paper's reported outputs as a matched baseline. See the [audit](../../experiments/literature_audits/lattari_sar_despeckling_2019_primary_20261023_v1/report.md).

## SAR2SAR scope and implementation-lineage risk (2026-10-23)

The full paper's real-data method depends on accurately co-registered multitemporal Sentinel-1 series and change compensation; the local project has no verified temporal stack or source-group provenance. The paper's real-data evidence is no-reference ENL/visual inspection and explicitly acknowledges ENL's over-smoothing bias. A related inference package accepts a single amplitude-formatted input but its mutable branch and bundled checkpoint are not mapped to a reproducible paper-training run; its package-source license does not establish the separate checkpoint/data terms. Do not present this as a matched local baseline or transfer its evidence to local normalized PNGs. See the [audit](../../experiments/literature_audits/sar2sar_primary_fulltext_20261023_v1/report.md).


## Artifact retention boundary (2026-10-24)

Detailed epoch CSV/log outputs were removed only for runs already recorded as failed or interrupted; their failure causes and run provenance remain in manifests and interruption audits. This reduces the retained detail available for replaying those failed trajectories, but does not alter any registered result or gate. The cleanup record identifies every removed path.

## Corley matcher benchmark transfer and code-binding risk (2026-10-24)

The Corley et al. SpaceNet9 matcher results use three labeled training scenes and normalization selected on those same scenes; they are descriptive registration results, not held-out generalization or SAR restoration evidence. The public repository's current README reproduction command invokes a mutable-main script whose max-side, matcher, and normalization defaults differ from the paper's §5.2 grid. Do not cite those defaults as a confirmed reproduction of the reported sweep. If a later mismatch study is authorized, freeze the registration protocol and report alignment error separately from restoration metrics. This literature finding does not change B1 `not_promoted` or authorize B2/B3. See the [audit](../../experiments/literature_audits/corley_pretrained_matcher_fulltext_20261024_v1/report.md).

## GCOANet paper-to-patent and QXS-source binding risk (2026-10-24)

A secondary patent index for CN120450996A describes an SAR-plus-optical prediction path and a 20,000-pair QXSLAB_SAROPT 9:1:1 split, but the official patent document and its relationship to GCOANet are unverified. An official CNIPA route recheck on 2026-10-28 again returned no item-level record (portal timeout/HTTP 412). The local QXS-named cache's recorded 16k/2k/2k split is not sufficient to establish identity or lineage. Do not use secondary patent text to claim the paper's inference inputs or to identify local data. See D-2026-10-28-019 and the [route audit](../../experiments/literature_audits/gcoanet_related_patent_route_20261024_v1/report.md).

The assessed same-acronym GitHub repository describes a gene/CpG/miRNA cross-omics model and is not evidence of the SAR paper's code. This rules out only that candidate; official code availability, article protocol details, and patent-to-paper binding remain unresolved.

## OGSFlow repository/paper and dataset-binding risk (2026-10-24)

The mutable OGSFlow README describes RGF and optical-conditioned flow matching for UAV-SAR SR, and says the Stage-2 source-noise scale is calibrated on `val` after S1 selection. It also frames that scale as a perception–distortion control and names HR-trained semantic downstream evaluations. The root page now maps stages/fusion to named model files and advertises a CPU synthetic-data smoke command, but neither source contents nor the smoke implementation were reviewed or run. The estimator code and linked method/protocol files remain unavailable, so the calibration statistic and whether its `val` identities are separate from later checkpoint selection/reporting remain unknown. This is a split-separation risk question, not a leakage finding. The repository has not supplied its paper citation. Its OGSRL CC BY-NC 4.0 statement is not an inspected archive license, and OGSSR is a separate named setting with unresolved terms. Do not infer joint despeckling/SR, SAR-output fidelity from semantic metrics, mismatch robustness, fallback, exact noise physics, or dataset lineage from the README; do not use the archive until source, split, target, and rights are verified. See the [source audit](../../experiments/literature_audits/ogsflow_public_repo_screen_20261024_v1/report.md).

## Onat paper/repository completeness and reuse-rights risk (2026-10-24)

The publisher's abstract for Onat's 2026 paper describes quality-scored fusion among SAR despeckling outputs, while the linked PLFSID README says its visible `main.m` is only a demo and the algorithm scripts are withheld. The README's future academic-use-license wording remains after the publisher's June 2026 publication date; no effective license or data terms were verified. Do not claim the method is reproducible, optical-guided at inference, mismatch-robust, or a joint-SR fallback. Revisit only if the full paper, actual implementation, and effective terms become directly reviewable. See the [source-route audit](../../experiments/literature_audits/onat_quality_fusion_route_update_20261024_v1/report.md).

## WMoE-Net and QXS-SAROPT-SHIP lineage risk (2026-10-24)

The official publisher record now verifies a WMoE-Net article and abstract for alignment/quality-gated oriented ship detection, correcting the earlier bounded search that did not surface a paper. Full text and online-publication date remain inaccessible; abstract-level gains are author-reported and do not provide SAR pixel-restoration evidence. Separately, the WMoE-Net README links a QXS-SAROPT-SHIP Zenodo ZIP whose record has no visible dataset license, source crosswalk, or split manifest. The original QXS-SAROPT README does not link it. Do not infer that this archive is an official QXS version, maps to the local numeric 2k subset, or is licensed by the original release; do not download or adopt it until lineage and rights are explicit. See the [updated screen report](../../experiments/literature_audits/wmoenet_qxs_ship_source_screen_20261024_v1/report.md).

## Figshare QXS-derived package lineage and rights risk (2026-10-24)

The Figshare v2 record names QXS-SAROPT as upstream and resembles the local SAR/optical directory layout, but the accessible page has no item-level archive inventory or source-group crosswalk. It explicitly says filename-stem pairing does not establish alignment and that upstream terms govern imagery reuse despite the Figshare record's CC BY 4.0 notice. A secondary NLM index still reports v1; API/Kaggle access failed, the linked author profile returned 403, and targeted notebook/GitHub searches surfaced no code route. Do not infer exact identity with the local 2k/cache, split semantics, parent scenes, or authorization. Keep B1/model selection state unchanged; see the [screen audit](../../experiments/data_audits/figshare_qxs_semantic_repackage_source_screen_20261024_v1/report.md).

## Fixed-test metric text exposure (2026-10-24)

A recursive search for cleanup totals unintentionally surfaced stored `fixed_test_dev2k` metric rows in command output. The values were not analyzed or used, and no image/array payload was opened. Treat those measurements as accessed and unavailable for future tuning or selection. This session-level exposure happened after the sealed B1 v2 runs and does not change their run-time access flags or gate; see the [disclosure audit](../../experiments/data_audits/legacy_test_metric_text_exposure_20261024_v1/report.md).


## C2 actual-residual usefulness and deployment risk (2026-10-24)

The three-seed residual diagnostic shows a small mean PSNR gain from the learned residual but negative SSIM and no strict-score improvement from the tested global alpha sweep. A target-assisted oracle improves the noisy pseudo-target metrics more, but uses the target at inference and cannot support a deployable reliability gate. Seed-level alpha behavior is heterogeneous; do not promote alpha 1.2, infer safe fallback, or treat the oracle gap as evidence of clean-SAR recovery. The diagnostic is conditional on repeated development validation and the same source-folder cohort; keep B1 `not_promoted`, B2/B3 gated, and provenance/grouping risk open. See the [report](../../experiments/diagnostics/b1_v2_c2_actual_residual_diagnostic_20261024_v1/report.md).

## C2 gate activation versus per-image composite score (2026-10-24)

Mean gate activation strongly ranked per-image strict-score deltas on the same 200 development-validation identities (mean of three fixed-seed Spearman rho values +0.8549; 15-folder cluster-bootstrap 95% interval [+0.7259,+0.9107]). Per-seed associations with ΔPSNR and ΔSSIM were weak and changed direction. The strict score also contains edge-ratio and TBR penalties, so the composite association does not identify which component is ranked. Checkpoints were selected on this repeatedly used cohort, and source folders are not verified parent scenes. Treat the gate only as a candidate rank cue for prospective study; do not fit thresholds or claim reliability, all-metric safety, clean-SAR benefit, or generalization from these rows. The B1 gate remains not_promoted; B2/B3 stay gated. See the [protocol and report](../../experiments/diagnostics/b1_v2_c2_gate_utility_alignment_20261024_v1/).

## MLOG patent/preprint/journal lineage risk (2026-10-24)

CN114359043B names MLOG and gives a protocol with an added zero-mean Gaussian noise term whose variance is unstated; the 2022 Research Square preprint and 2025 JARS record remain separate, and the latter has no readable primary full text in this environment. Do not merge or transfer these protocols/results. Keep MLOG classified as SAR-SR with training-time optical guidance and a SAR-derived test input, not optical-at-inference or joint despeckling/SR evidence. See the [patent audit](../../experiments/literature_audits/mlog_related_patent_cn114359043b_20261024_v1/report.md).

## Unmounted local source-volume access (2026-10-24)

The host reports two unmounted NTFS partitions labeled `Data` and `新加卷`, but the sandbox cannot see their device nodes or mount them. The configured SEN1-2 root remains absent; the attempted read-only mount failed before any directory or file access. Partition labels do not establish that these volumes contain the local source archive. Keep numeric-2k provenance and parent-scene/source-group mapping unresolved until an authorized read-only mount or verified crosswalk is available; do not use the contaminated local split for model selection. See the [availability audit](../../experiments/data_audits/dev2k_unmounted_ntfs_partition_probe_20261024_v1/report.md).

## ECDM target construction and transfer risk (2026-10-24)

Publisher-indexed ECDM text describes optical reflectance as the synthetic “clean” target and a ten-date SAR average as the real fine-tuning reference. The indexed text does not resolve scene-group disjointness, whether the input date is part of that average, or the GRD-to-SLC transfer used between fine-tuning and real evaluation. These are limits on reproducing and transferring the published setup, not evidence that its reported results are invalid. Do not treat its optical target or temporal average as clean SAR truth, map its findings to local normalized PNG pseudo-targets, or claim its synthetic optical imagery is inference-time guidance. The direct publisher HTML/PDF/XML were unavailable in this review. See the [audit](../../experiments/literature_audits/ecdm_sar_despeckling_fulltext_audit_20261024_v1/report.md).

## DualCDM task, split, and release risk (2026-10-24)

DualCDM generates optical targets from SAR input; its metrics cannot support SAR restoration claims. The publisher describes random patch-level train/test selection on the SEN1-2 spring subset and a 15-image S1S2 patch pool without source-group separation; the dataset article text leaves 650 of 7,150 patches unallocated and does not state a separate validation split. Do not call this confirmed leakage; independence is simply unestablished. Its within-image region split is limited to one source pair. The paper-linked code/data repositories are visible, but source revision-to-table lineage and dataset-specific reuse terms are unresolved. Do not adopt or download the S1S2 release from file-share links without terms and split/source metadata. See the [audit](../../experiments/literature_audits/dualcdm_sar_to_optical_audit_20261024_v1/report.md).

## Attention OffsetNet residual transfer risk (2026-10-24)

The institution-hosted abstract reports patch-level offset RMSE and a separate full-scene residual after RANSAC aggregation, but does not expose scene splits, registration labels, or per-scene residual distributions. The full-scene subpixel values cannot establish patch-level alignment or be transferred to the local fall-pair cohort. The method estimates registration offsets and gives no SAR reconstruction or fallback evidence. See the [audit](../../experiments/literature_audits/attention_offsetnet_author_page_screen_20261024_v1/report.md).

## Formal-test entry and qualitative display leakage risk (2026-10-24)

Before the interface repair, formal test runners and freeze creation could accept validation-selected models without a B1 promotion record, and the qualitative workflow selected identities/regions using test target/input statistics. New formal entrypoints fail closed unless the B1 run, aggregate, and summary all record a promoted decision with false B1 test-access flags; test input preparation and later evaluation are tracked separately. Identity selection and crop/profile coordinates now use filename hashes, and the renderer verifies the pre-test selection manifest before loading test arrays. The current B1 decision is `not_promoted`, so no new formal test use is authorized. Existing generated figures/reports remain preserved as historical artifacts; previous target-selected previews must not be used as current formal evidence. See D-2026-10-24-30.

## Historical test-result text exposure in manuscript search (2026-10-24)

A broad claim-text search surfaced embedded historical pilot test measurements from the manuscript source. The values were not analyzed or used, but must now be treated as accessed and excluded from any future tuning, selection, promotion, or new claim. Do not infer the exact test cohort from the draft. The result-bearing manuscript review is deferred; see the [access disclosure](../../experiments/data_audits/manuscript_test_result_text_exposure_20261024_v1/report.md).

## Inference runner test-path and missing-modality semantics (2026-10-24)

The MMCANetV2 inference runner requires an explicit fixed-set path and now selects dataset payloads by mode: it reads LR only for `zero`/`missing`, and LR plus optical for `normal`; the target is not loaded. Synthetic temporary fixtures verify these access paths. No real inference was run, and the runner remains test-only until the frozen final-evaluation gate permits execution. See [D-2026-10-24-26](DECISION_LOG.md#d-2026-10-24-26--make-mmcanetv2-inference-split-and-input-metadata-explicit) and [D-2026-10-24-27](DECISION_LOG.md#d-2026-10-24-27--load-only-modalities-used-by-mmcanetv2-inference).

The separate MMCANet-v4 fixed-input runner previously loaded the fixed target merely to check output shape and opened optical before its `missing` branch. Its source-free `zero`/`missing` contract now needs only fixed LR plus split metadata, and output shape comes from LR×upscale. A temporary synthetic CPU end-to-end run covered both modes without optical or target payloads; no real data was used. Keep test-only evaluations closed until their gate authorizes them; see D-2026-10-24-29.
## Lower-level formal test CLI bypass (2026-10-24)

**Status: addressed at the inference/evaluation interface.** Direct fixed-test inference/evaluation now checks the verified freeze, frozen model identity/artifacts, and fixed-input lineage before split/payload access; the evaluator also checks prediction-manifest lineage. Formal main/stress/sensitivity runners pass these arguments through. A no-freeze invocation reads only the fixed manifest to identify test-marked inputs and fails before split lists or payload files. The sensitivity exception reads allowed speckle-look values from the predeclared config hash-bound by the freeze. Fifty synthetic tests cover the gate and interface behavior, including rejection of an unlisted look. Source changes invalidate older freeze code hashes, so any future formal test work must create a new freeze after B1 promotion. This repair adds no experiment evidence and leaves B1 `not_promoted` and B2/B3 gated; see D-2026-10-24-31.

## Reverse-direction flow-matching result interpretation (2026-10-24)

The Ryu et al. IEEE early-access record concerns SAR-to-optical generation. Search-indexed workshop-manuscript values are version-bounded; its proposed method has lower PSNR than the latent-diffusion comparator despite prose claiming gains on every metric. The IEEE/workshop relationship and full journal text are not verified. Do not use these values as journal-version results or as evidence for SAR-output fidelity, optical utility, or mismatch fallback. See the [audit](../../experiments/literature_audits/sar_conditioned_flow_matching_s2o_20261024_v1/report.md).


## Legacy metric-audit path metadata exposure (2026-10-24)

The authorized cleanup inventory surfaced numeric sample IDs and metric-ranking labels in filenames under the legacy `outputs/metric_audit` tree. No image, array, metric row, or metric value was read. Treat the associated cohort as metadata-exposed and exclude it from future tuning, selection, promotion, and claim selection; historical run flags remain unchanged. The low-value generated panels and detailed result tables were removed, while the path-level disclosure remains in the [audit](../../experiments/data_audits/legacy_output_path_metadata_exposure_20261024_v1/report.md). B1 remains `not_promoted`; B2/B3 remain gated.

## Camera-pipeline task-order evidence boundary (2026-10-24)

Qian et al. (ICCP 2022) show that execution order can matter in Bayer RAW denoising/demosaicing/SR pipelines, while Xing and Egiazarian (CVPR 2021) compare sequential and joint task groupings under a fixed order. This makes broad claims of novelty for restoration-order studies unsafe. The transfer to SAR despeckling/SR is unknown because demosaicing, sensor noise, targets, and radiometric constraints differ. Any H8 work must be framed and evaluated as a SAR-specific comparison; the existing data-provenance and independent-split blockers still prevent a new local run. See the [audit](../../experiments/literature_audits/restoration_order_camera_pipeline_20261024_v1/report.md).

## SEN1-2 public archive metadata remains inaccessible (2026-10-24)

The current TUM catalogue confirms the published 282,384-pair release but links the paper rather than a sample manifest. The expected mediaTUM archive record returned HTTP 429 via the available read-only route. This leaves the local numeric 2k subset's source/version, license, parent scenes, and group IDs unresolved; no count/name match can substitute for the archive crosswalk. See the [route audit](../../experiments/data_audits/tum_sen1_2_record_metadata_route_20261024_v1/report.md).

## FAF-CD transfer boundary (2026-10-24)

FAF-CD's feature rectification, deformable fusion, and adaptive frequency branches are prior art in EO–SAR change detection. Its BRIGHT validation stress tests cover optical appearance and SAR speckle/radiometric/resolution changes, not controlled residual geometry. Treating these results as evidence for restored-SAR quality, optical utility, or fallback would cross task and metric boundaries. The [audit](../../experiments/literature_audits/faf_cd_imperfect_multimodal_stress_20261024_v1/report.md) records the scope.

## Pair-compatibility score is not registration evidence (2026-10-24)

SEORation's RSLIP score and QXS-SAROPT evaluation concern scene-level SAR–EO compatibility for bidirectional retrieval. They do not measure pixel-level registration error or provide a source-scene map for the local numeric 2k cohort. Keep pair retrieval quality, geometric alignment, and restoration utility as separate evidence types. See the [audit](../../experiments/literature_audits/seoration_opensep_pair_curation_20261024_v1/report.md).
## Gaya et al. full-text and protocol remain unavailable (2026-10-25)

The institutional abstract establishes optical-assisted self-supervised SAR despeckling as prior art, but the reviewed official/author routes did not expose the full methods or results. Do not infer its data, inference-time optical use, registration quality, robustness, or fallback from the title/abstract. Keep the novelty boundary at abstract-level and revisit details only if a full-text route becomes accessible. See the [screen audit](../../experiments/literature_audits/gaya_multimodal_sar_despeckling_2024_screen_20261025_v1/report.md).

## Current GPU availability remains absent (2026-10-25)

The current `AISAR` environment has PyTorch with a CUDA build but exposes zero CUDA devices, and the NVIDIA driver cannot be reached. This blocks GPU training in this sandbox. The failed B1 gate and unresolved source/target provenance are independent blockers, so restoring the GPU alone would not justify B2/B3 or model selection. See [D-2026-10-25-05](DECISION_LOG.md#d-2026-10-25-05--defer-model-runs-under-current-gpu-and-research-gate-constraints).

## SpeckleDiff-2D training-source versus inference-input boundary (2026-10-25)

The publisher abstract says SpeckleDiff-2D trains on synthetic speckled images generated from an optical dataset, but the reviewed sources do not state its inference-time inputs or disclose the detailed representation, target, or validation protocol. Treat it as SAR despeckling diffusion and optical-derived synthetic-supervision prior art; do not cite it as evidence that same-scene optical guides SAR restoration at inference, supports joint SAR SR, or handles misregistration. See the [abstract-level audit](../../experiments/literature_audits/specklediff2d_abstract_screen_20261025_v1/report.md).

## Gaya thesis listing is not full-text evidence (2026-10-25)

Official Télécom Paris pages list Victor Gaya's 2025 SAR-enhancement/multimodal-fusion thesis, but no direct document link or thesis text was obtained. Keep the associated IGARSS 2024 paper at abstract-level evidence until an accessible manuscript or thesis is reviewed. See the [route update](../../experiments/literature_audits/gaya_multimodal_sar_despeckling_2024_screen_20261025_v1/report.md).

## Log-normalized Gamma composition is not physical intensity speckle (2026-10-25)

The prospective B1 v2 protocol multiplies the post-filter, post-resize log-normalized representation by unit-mean Gamma noise. This has simple conditional moments in representation space, but it is not equivalent to multiplying intensity before the log transform. If the unclipped inverse log map is later applied, its expectation is infinite for pre-speckle representation values `q ≥ 2/ln(21) ≈ 0.657` at `looks=2`, and its second moment is infinite for `q ≥ 1/ln(21) ≈ 0.328`. These thresholds are conditional algebra, not observed input statistics; the current pipeline does not invert the values for its B1 evaluation. Do not describe the current condition as calibrated speckle or use it as a physical likelihood. See the [derivation audit](representation_domain_gamma_composition_20261025.md) and D-2026-10-25-12.

## Parent-ROI concentration in the authenticated v2 cohort (2026-10-25)

Although its 15 train and 15 validation source folders do not overlap, the v2 cohort is concentrated in one ROI-season: validation is 200 fall pairs, while train is 1,494 fall pairs plus 106 summer pairs from one folder. The parent ROI-season is therefore shared across train/validation; the single summer folder cannot provide a multi-group holdout, and using fall as validation leaves only that one small folder for training. Keep the B1 result limited to its declared fall-cohort scope and do not use the spent validation for further selection. A fresh, authorized cohort with multiple ROI-season groups is needed for a broader generalization claim. See the [split feasibility audit](../../experiments/data_audits/sen12_scene_dev1800_parent_roi_feasibility_20261025_v1/report.md) and D-2026-10-25-13.

## Standard SEN12MS route: provisional groups and unresolved release terms (2026-10-25)

The author training list yields 226 provisional ROI/scene keys, but no geospatial bounds or cross-season overlap were checked. Since patches overlap by 50%, a patch-level split would leak spatial content. The source pairs dual-pol Sentinel-1 dB with cloud-adaptive Sentinel-2 mosaics and have no verified clean SAR reference or pairwise residual-registration record; the route cannot inherit the local PNG/B1 task definition. The article's CC-BY statement and repository's research-only, non-commercial data license have not been reconciled, and the official dataset endpoint returned HTTP 429. Keep the route conditional; before model use, confirm terms, inspect authorized train-side spatial/source metadata, and freeze a task-specific group-disjoint split. Do not inspect holdout/test-list contents. See the [audit](../../experiments/literature_audits/sen12ms_standard_train_metadata_20261025_v1/report.md).

## SEN12MS branch-qualified numeric IDs do not establish spatial groups (2026-10-25)

The train-list numeric token repeats across season branches (78 of 119 values occur in multiple branches), so the bare token cannot key rows globally. Retaining the branch yields 226 provisional keys but supplies no coordinates or cross-group geometry. Treat both repeated and distinct tokens as unknown with respect to geographic overlap until authorized train-only spatial metadata is available. See the [namespace audit](../../experiments/literature_audits/sen12ms_train_id_namespace_20261025_v1/report.md).

The public author repository's reviewed tree/README exposes no train-only geospatial crosswalk or validation list; its ROI overview notebook covers the whole dataset and was not opened because that could expose holdout coordinates. The official TUM metadata route returned HTTP 429 on the earlier attempt; the current share page renders only a JavaScript shell to the available reader. The visible GovData record has no usable resource/license field. FDL and TorchGeo expose bulk archive workflows, not a selective train-only bounds/crosswalk endpoint; the available web tool could not fetch the FDL bucket listing, which does not establish underlying permissions. Do not treat the 226 file keys as a valid spatial split or download a full archive before release terms and a selective train-side metadata route are resolved. See the [mirror-route audit](../../experiments/literature_audits/sen12ms_gcs_mirror_metadata_route_20261025_v1/report.md) and [TorchGeo/TUM route audit](../../experiments/literature_audits/sen12ms_torchgeo_tum_route_20261025_v1/report.md).



## Amieva SM subaperture paper: noisy reference and preprocessing boundary (2026-10-25)

The distinct CVPRW 2026 study reports SAR-only same-grid enhancement from Doppler subapertures, but compares against a same-acquisition full-aperture target that still contains speckle. PSNR/SSIM therefore measure consistency, not clean-reference fidelity; manually selected homogeneous ENL ROIs can reward smoothing and do not replace structural checks. The manuscript says clipping percentiles are computed over the entire dataset before its 5/3/2 acquisition split; unless implementation used train-only statistics (not stated), held-out scene distributions inform preprocessing. This is not test-label training or metric-based selection, but it limits a strict untouched-test interpretation. Only two full-scene test acquisitions are reported, and quantitative operational full-aperture evaluation is absent. Keep this separate from the same authors' IW→SM journal study and do not transfer its results to the local representation-domain task. See the [audit](../../experiments/literature_audits/amieva_s1_sm_subaperture_enhancement_20261025_v1/report.md) and D-2026-10-25-17.


## Dong et al. complex-valued SAR SR: abstract-only protocol risk (2026-10-25)

The accessible abstract and a primary citing manuscript establish subaperture-based complex SAR SR as prior-art context, but the publisher article was not accessible. The exact data, output scale, phase/amplitude metric definitions, comparator, split, speckle objective, code, and run lineage are unknown. The abstract's 3.78%/4.62% improvements must remain author-reported and cannot support a quantitative comparison or a claim about joint despeckling. Keep broad subaperture-fusion novelty narrow, and verify the version of record before using protocol details in the manuscript. See the [audit](../../experiments/literature_audits/dong_complex_sar_sr_subaperture_abstract_20261025_v1/report.md).


## MMCANetV2 absent-input path is not geometric mismatch robustness (2026-10-25)

The source implements an explicit model-level optical-absence path that returns the sigmoid-bounded SAR base. Its optional alignment module is a bounded dense offset field with no direct offset target or explicit smoothness term in the inspected loss/trainer path. The optional gate target measures target/optical edge-direction consistency, not whether optical residuals improve restoration quality. These mechanisms do not establish detection/rejection of geometric or semantic mismatch, loader-level file omission, calibrated reliability, or robust performance. B2 remains gated. See the [source audit](../../experiments/diagnostics/mmcanet_v2_architecture_source_audit_20261025_v1/report.md).

## Broad architecture-search text exposure (2026-10-25)

A wide search across research documentation and diagnostic records returned a truncated response; exact matches cannot be enumerated, and historical test-associated text may have appeared. Conservatively treat test-associated measurements as accessed and unused. Exclude any potentially surfaced values from future selection/tuning; do not change historical run flags. See the [disclosure](../../experiments/data_audits/architecture_search_text_exposure_20261025_v1/report.md).

## Fixed-linear monotonicity cannot substitute for a SAR severity experiment (2026-10-25)

A one-frequency LMMSE derivation predicts nondecreasing optical MSE benefit as independent additive SAR-noise power increases, but only when the SAR transfer, optical relation/noise, and shift coherence are fixed. Transferring that monotonicity to multiplicative Gamma looks, changing SR scales, or a trained network would overstate the analysis. Keep those conditions separate in any future predeclared severity study, use fixed LR observations and matched SAR-only controls, and wait for authorized source metadata plus a prospective group-disjoint development split before model selection.

## Truncated action-search output may include test-associated text (2026-10-25)

A broad search of unchecked research actions returned a truncated response; the unseen portion cannot be checked for historical result-bearing text. Treat this as possible text exposure, not as test-payload access or evidence. Do not use any potentially surfaced numbers for selection, tuning, or claims; preserve historical flags and keep the affected cohort excluded. Continue only with source-independent analysis and eligible non-test evidence. See the [disclosure](../../experiments/data_audits/next_actions_search_text_exposure_20261025_v1/report.md).

## SIFT positive-point coincidence is not independent registration truth (2026-10-25)

The author-maintained SEN1-2 patch repository describes a separate 64×64 SIFT cross-spectral patch-matching benchmark whose training rows name source folders, patch files, keypoint coordinates, and labels. It provides no exact crosswalk to the local numeric restoration IDs and is not a restoration source manifest. Exact integer coordinate coincidence among selected positive labels may reflect the label rule itself; it cannot establish measured fine co-registration. Do not use the list as local source grouping or registration ground truth without a verified crosswalk and independent annotation provenance. See [D-2026-10-26-024](DECISION_LOG.md#d-2026-10-26-024--close-the-patch-matching-train-list-route-for-local-source-grouping) and the [annotation route audit](../../experiments/literature_audits/filnet_annotation_method_route_20261025_v1/report.md).


## Current-state search text exposure (2026-10-25)

A targeted documentation query surfaced a historical held-out aggregate summary. Treat the cohort as accessed and exclude it from future model selection, tuning, promotion, and manuscript claims. No payload or metric file was opened; the summary was not used. See the [disclosure audit](../../experiments/data_audits/current_state_search_text_exposure_20261025_v1/report.md). This does not change the current source-metadata/split-integrity blocker or B1/B2/B3 gate.


## Gamma-look interpretation boundary (2026-10-25)

A unit-mean Gamma multiplier on latent physical intensity yields a monotone scalar LMMSE reference under fixed cross-modal reliability, but the local `degrade_speckle_looks` multiplier acts on a post-log normalized representation. Treating the local setting as physical ENL or transferring the derivation to learned-network SR results would exceed the evidence. Keep domain and group provenance unresolved until authorized source metadata is available; see D-2026-10-25-32.


## Unpinned SIFT train-list route (2026-10-25)

The public patch-matching repository exposes a large train list on mutable `master`, but its current rendered page does not expose rows or a commit identifier. Without a versioned list and a local source-name mapping, it cannot establish source groups or registration truth. Keep it out of local split/model-selection evidence; see D-2026-10-25-33.

## Predeclared degradation-sensitivity config targets sealed test (2026-10-25)

`configs/dev2k_formal/degradation_sensitivity.json` points to `splits/dev2k_test.txt` and `fixed_test_dev2k`, while declaring a post-freeze representation-domain sensitivity evaluation and `test_set_used_for_selection=false`. The runner requires a completed freeze, promoted B1 gate, and matching frozen config hash before it reads split identities; the current B1 gate is `not_promoted`. It is a final-evaluation protocol record, not a current development screen or completed experiment. Do not bypass the runner or open its split/data for model, severity, or claim selection. Revisit only after a method is frozen and final evaluation is authorized; see D-2026-10-25-47.

## Candidate implementation paths are not validation evidence (2026-10-25)

The C1–C9 claim map now links candidate code and retained audit records, including optional alignment, B1R/B1F fusion candidates, task-adapted Phase-A2 models, and a final-only sensitivity runner. Several mapped paths lack eligible experiments, and historical development results have split/selection limits. Do not infer mismatch robustness, stale-content rejection, diffusion utility, physical fidelity, task-specific optical gain, or general joint-over-cascade superiority from implementation presence or code-level smoke behavior. Keep the corresponding claims unsupported until eligible source-group-valid runs, analysis, and figure lineage exist; see D-2026-10-25-48.

## Phase-A2 cascade tables remain contaminated-development reference (2026-10-25)

The Phase-A2 artifact directory contains a protocol record, baseline inventory, aggregate comparison tables, a per-image table, and screen/confirmation manifests. This path inventory did not inspect values or checkpoint payloads. The shared development validation has known source/target overlap, so these records cannot establish independent generalization or support future selection/promotion. Preserve them as a protocol-specific historical comparison only; see D-2026-10-25-49.

## Absent-optical CPU test does not establish mismatch robustness (2026-10-25)

One existing synthetic CPU unit test confirms that the model returns its SAR backbone output for `optical_hr=None` and an explicitly absent zero tensor. It does not exercise a trained checkpoint, loader-level missing-file behavior, shifted guidance, or incorrect optical texture. Keep geometric rejection and performance claims unsupported; B2 remains gated on the B1 decision and an eligible source-group split. See D-2026-10-25-51.

## MambaR-ESRGAN is task prior art, not a local baseline (2026-10-25)

The IEEE-accepted author manuscript describes a SAR-only joint SR/despeckling model using Mamba-enhanced Real-ESRGAN and synthetic degradation with already-speckled SAR references. Its dataset identity, source-group split, scale, and degradation details are unresolved in the reviewed text, so its reported setup cannot be treated as a task-matched baseline. A 2026-10-28 check of the official Waterloo project portal, publication listing, and accepted author PDF found no versioned author-controlled code link; this does not establish that an implementation is absent elsewhere. It does not address optical guidance or mismatch/fallback. See D-2026-10-25-52, D-2026-10-28-044, and the [full-text/route audit](../../experiments/literature_audits/mambar_esrgan_fulltext_audit_20261025_v1/report.md).

## SAR-only joint-restoration prior-art coverage remains non-exhaustive (2026-10-25)

The pilot draft now cites DSRKD, ISSMSAR, MD-Glow, and MambaR-ESRGAN as SAR-only joint-restoration prior art. Their input modalities, references, and degradation/evaluation protocols differ from one another and from the local noisy-LR/pseudo-target protocol; several source, split, or final-publication details remain unresolved. This supports a bounded prior-art statement, not a matched-baseline, clean-recovery, optical-utility, or novelty-by-absence claim. Broader literature coverage remains open; see D-2026-10-25-53.


## Optical-guided despeckling prior art does not establish local joint-restoration fallback (2026-10-25)

The pilot draft now cites the 2015 Optical-Driven Nonlocal method, GNLM, and GCOANet. The first two support specific despeckling mechanisms (local-ENL blending and SAR-domain predictor rejection), while GNLM's stale-guide observation is qualitative and GCOANet remains abstract-only with unknown test-time generator inputs. These sources do not establish controlled geometric-shift performance, joint SAR SR, or a task-matched local baseline. See D-2026-10-25-54.

## MHFNet public-code reproducibility boundary (2026-10-25)

The publisher-linked author repository offers only a high-level README plus a code ZIP and external data link at the reviewed route. The ZIP is not inspectable through the available reader; mutable branch state, dataset version/provenance, source-group splits, mismatch protocol, and paper-to-code lineage remain unresolved. Two open user issues raise questions/allegations about dual-branch loading and paper/code divergence, but provide no visible maintainer response or independently verifiable evidence. Do not call the method fully reproducible from repository presence alone or transfer ship-detection behavior to restoration/fallback claims. See D-2026-10-25-58.

## RQ-Net publisher-index boundary (2026-10-25)

RQ-Net is direct optical–SAR registration prior art, but the current evidence is limited to publisher-indexed text. Exact experiment datasets/splits, controlled residual-shift or warp tests, and paper-to-code lineage remain unresolved. Registration feature matching does not show SAR-output restoration fidelity or an inference-time rule for rejecting misleading optical structure. Use only this task-bounded description; do not infer robustness or novelty by absence. See D-2026-10-25-63 and the [source audit](../../experiments/literature_audits/rqnet_registration_indexed_primary_source_20261025_v1/report.md).

## Historical pilot abstract text exposure (2026-10-25)

The internal pilot abstract's held-out-result text was surfaced during build setup. This is text-only exposure; no test payload or result file was opened or used. Preserve the cohort exclusion and original run flags, and do not select or tune from the surfaced text. See D-2026-10-25-64 and the [access audit](../../experiments/data_audits/draft_abstract_text_exposure_20261025_v1/report.md).

## HSFMamba linked-code availability boundary (2026-10-25)

The paper-linked public repository index lists an OGSSR dataset share but no algorithm/code entry for HSFMamba. This is evidence only about the inspected author-linked route, not proof that implementation code is unavailable elsewhere or by request. The share and archive were not opened; keep HSFMamba as paper-level prior art rather than a reproduced baseline. See D-2026-10-25-69 and the [audit](../../experiments/literature_audits/hsfmamba_fulltext_audit_20261024_v1/report.md).

## SEN12TS target, split, and footprint limits (2026-10-25)

The earlier source/task-fit screen noted the lack of a general restoration split and independent clean target. Later work established a 2,000-pair Sumatra candidate and bounded 81 train/development tiles, resolving manageable access and basic footprint/header checks for that candidate. It did not recover release-level parent-scene IDs or validate temporal independence: residual correlations remain positive, and one coarse shift estimate at t−2 and t−3 reached the search boundary. Keep the dataset conditional; do not use temporal averages as clean ground truth or continue sampling for this question without materially new provenance/reference evidence. See D-2026-10-25-73/95/96/98 and the [paired audit](../../experiments/data_audits/sen12ts_temporal_reference_supplement_20261025_v1/report.md).

## 2026-10-25 — Truncated continuity-document output

**Risk:** Broad combined reads of state/action records can be truncated after exposing historical result-bearing prose, creating avoidable test-text exposure.

**Current handling:** This session is conservatively recorded as `test_set_accessed=true`, `test_set_used=false`. No test image, metric file, array, prediction, or checkpoint payload was opened, and no surfaced value was used. Keep future continuity reads narrow and avoid aggregating long result-bearing records. Historical run flags and cohort exclusions remain unchanged; see D-2026-10-25-83.

## 2026-10-25 — CDSE candidate anchors share acquisition groups

**Risk:** Direct STAC queries returned close-date, low-cloud candidates at four point anchors, but the frozen product-level acquisition/footprint graph merges all 29 candidate items into one component. A split by city or tile name could leak shared acquisitions and overlapping product footprints; this candidate pool cannot provide two independent groups under the frozen rule. Product footprints are larger than future crops and may conservatively merge distinct AOIs, so the result is not a general rejection of CDSE. Point intersection and product-level cloud cover do not prove a usable patch or clear AOI. The winter city-anchor screen is not representative. No target independence, radiometric calibration, pixel alignment, or cross-platform harmonization is established.

**Current handling:** Reject this four-anchor candidate pool for group-disjoint model development. Continue source discovery using a new, authorized route or a newly frozen CDSE AOI design; do not repeat the same German winter point screen. Before any download, separately review product-specific terms and define calibration, AOI cloud-mask, and representation-domain pseudo-target procedures. Do not use S1 GRD as clean truth or change B1/B2/B3. See D-2026-10-25-100/101/102 and the [graph audit](../../experiments/data_audits/cdse_acquisition_footprint_graph_20261025_v1/report.md).

## 2026-10-25 — Sampler correctness does not prove physical degradation

**Risk:** A Gamma sampler can have the intended moments while being applied to an uncalibrated representation or an already-speckled pseudo-target. Correct Gamma(L,L) moments do not make L a physical ENL for normalized PNGs.

**Current handling:** Keep the representation domain explicit and use controlled-synthetic terminology. Require source radiometry and a target/noise model before physical intensity/amplitude claims. The nine-condition software audit is recorded in D-2026-10-25-85; it does not authorize new physical degradation experiments.


## 2026-10-25 — Truncated continuity and inventory output

A recursive manifest extraction and oversized continuity excerpt exposed test-oriented path metadata and historical result-bearing prose. No test payload or metric file was opened and no surfaced value was used. Keep this session at `test_set_accessed=true`, `test_set_used=false`; do not reuse the surfaced text for model selection. See the [access audit](../../experiments/data_audits/workspace_cleanup_access_exposure_20261025_v1/report.md).


## 2026-10-25 — Fixed target representation and source semantics

The fixed-development SAR target is produced by log-compressing an 8-bit grayscale PNG and is not an independent clean reference. Its source radiometric meaning is unknown; downstream Gamma noise is applied in the representation domain. Do not interpret this setup as calibrated amplitude/intensity/power, physical speckle, or physical ENL. See the [representation-contract audit](../../experiments/data_audits/fixed_val_sar_representation_contract_20261025_v1/report.md).


## 2026-10-25 — Local source lineage remains unverified

The local 2k geometry is compatible with the QXS-SAROPT paper's stated 20% overlap under one interpretation of its ambiguous “stride 52” phrase, but there is no source-group crosswalk. Canonical SEN1-2 uses a different original tiling geometry, yet repackaging cannot be ruled out. Keep dataset name, location, sensor, and independent source groups unresolved. See the [lineage audit](../../experiments/data_audits/local_2k_source_lineage_candidate_20261025_v1/report.md).


## 2026-10-25 — Zero exact hash matches do not resolve source lineage

A stored TUM-index SHA-512 audit found no byte-identical file among the checked train/validation sources; current split/source-map metadata still binds to that audit, but image payload bytes were not revalidated in this follow-up. Re-encoded or re-tiled SEN1-2 derivatives and other datasets remain possible. Do not convert this negative exact-match result into a positive alternative-source claim. See the [lineage audit](../../experiments/data_audits/local_2k_source_lineage_candidate_20261025_v1/report.md).


## 2026-10-25 — Report-template text exposure

A bounded source search surfaced result-bearing template prose containing placeholders. No numeric local test values appeared or were used, and no test payload was opened. Maintain cumulative session flags `test_set_accessed=true`, `test_set_used=false`; do not reuse the excerpt. See the [access audit](../../experiments/data_audits/workspace_cleanup_access_exposure_20261025_v1/report.md).


## 2026-10-25 — Historical generated reports may retain provisional source wording

Active generators now mark the local 2k source as unverified. Existing generated reports/manifests were preserved and not rewritten; treat their source label as the project’s historical label, not verified lineage. Update any derivative deliverable only through its documented regeneration path after source evidence is available. See D-2026-10-25-91.


## 2026-10-25 — QXS-named ignored cache lacks provenance

The pixel crosswalk shows a strong relationship to a sibling Git-ignored cache named `sar2opt-QXS`, but its official source, version, license, scene groups, and partition semantics are unverified. Do not promote the cache directory name to a dataset attribution or use its partition names as source independence. See the [lineage audit](../../experiments/data_audits/local_2k_source_lineage_candidate_20261025_v1/report.md).

## 2026-10-25 — CDSE AOI route remains conditional

CDSE 元数据筛查保留了十个活跃 AOI 候选，但 catalog footprint 与时间相近并不能证明产品权利、SAR 辐射语义、云掩膜适配、像素配准或可信目标存在。AOI 图只用于淘汰共享 datatake/空间相交的路由候选；它不是 scene-level split 证明。完成这些证据审查前，不下载、划分或训练。见 [audit report](../../experiments/data_audits/cdse_global_aoi_group_feasibility_20261025_v1/report.md)。

## Novelty risk: general misalignment-aware reconstruction is established (2026-10-25)

Misalignment-robust cross-modal joint filtering and joint reconstruction-registration predate this project. A broad novelty claim around misregistration-aware multimodal restoration would be unsupported. Keep any future contribution narrow: SAR-output speckle/scatterer behavior, optical negative-transfer control, and a measured SAR-only fallback must be distinguished from general registration-aware fusion. These are still hypotheses, not evidence-backed contributions; B1 has not passed and B2 remains gated. See the [primary-source audit](../../experiments/literature_audits/misalignment_robust_reconstruction_prior_art_20261025_v1/report.md).
## OSdataset Google Earth-derived patch rights unresolved (2026-10-25)

The author repository's CC-BY-NC label does not establish the license for upstream imagery. Current Google Earth terms prohibit copying, bulk download, and redistribution except where an exception applies; the Geo Guidelines permit some attributed research and education uses but do not establish rights to redistribute a patch dataset. These 2025 pages do not determine the historical 2020 terms or any separate provider permission. Keep OSdataset unadopted; obtain source/provider-specific authorization before any download or adoption. See [D-2026-10-25-118](DECISION_LOG.md#d-2026-10-25-118--keep-osdataset-rights-unresolved-under-current-google-earth-terms) and the [audit](../../experiments/literature_audits/osdataset_google_earth_terms_20261025_v1/report.md).


## OPERA RTC-S1 / Sentinel-2 route risk update (2026-10-25)

The frozen 12-AOI, two-month metadata panel produced no four-date SAR/low-cloud optical paired stack. This is a route-availability result only; it does not validate temporal targets or disprove the product family. Keep the route unadopted, do not tune the window after this screen, and require product-term review before any asset download. See [D-2026-10-25-121](DECISION_LOG.md#d-2026-10-25-121--stop-the-frozen-operasentinel-2-aoi-screen).


## B1 v2 source-group result remains narrow (2026-10-25)

The separate SEN1-2 v2 cohort satisfies source-folder separation and its declared exact/stride-grid checks, but validation includes only fall source folders in one ROI-season. Fine pixel co-registration and acquisition independence are unverified, and SAR targets are normalized 8-bit noisy pseudo-targets. The frozen B1 gate failed on mean PSNR and SSIM; 10/15 source folders had positive mean ΔPSNR while all 15 had negative mean ΔSSIM. Do not interpret this as clean-SAR recovery, geographic generalization, or a general failure of optical guidance. Keep the numeric-2k and B1F overlap restriction, stop at B1, and resolve registration/reference limits before another method screen. See [D-2026-10-25-123](DECISION_LOG.md#d-2026-10-25-123--keep-the-source-group-b1-screen-at-stop-at-b1).

## TUM source-product timestamp route remains unresolved (2026-10-25)

The candidate mediaTUM OAI-PMH endpoint did not yield the single-record metadata needed to bind source-scene folders to product IDs and acquisition times. `Identify` returned HTTP 429 and `GetRecord` was inaccessible through the available reader. Treat this as an access block, not as evidence that the fields or an authoritative crosswalk do not exist. Do not infer dates from folder order or reuse B1 metrics for registration estimates. Reopen only with a materially new authorized metadata route. See [D-2026-10-25-124](DECISION_LOG.md#d-2026-10-25-124--close-the-blocked-tum-producttimestamp-metadata-route).

## Product-level geolocation does not establish local S1–S2 registration (2026-10-25)

Official S2 absolute geolocation and within-S2 registration values are tied to specific product baselines, references, and confidence definitions; they are not cross-sensor residual measurements. The SEN1-2 mosaic product IDs, processing baselines, and independent fall tie points remain unknown. Keep fine alignment unverified, and do not convert these published product metrics into a local shift estimate or B2 condition. See [D-2026-10-25-126](DECISION_LOG.md#d-2026-10-25-126--keep-product-geolocation-specifications-separate-from-local-s1s2-registration).

## Independent-checkpoint methods do not substitute for SEN1-2 reference points (2026-10-25)

Liao et al. 2025 report distributed manual checkpoints held independent of registration control points, but their GF-03/GF-07/ZY-3 study does not provide local Sentinel-1/2 evidence. Reference-map positional accuracy and checkpoint annotation uncertainty were not confirmed in the partial source review. Treat it as a design precedent only; do not import its claimed sub-pixel performance or infer SEN1-2 error. See [D-2026-10-25-127](DECISION_LOG.md#d-2026-10-25-127--treat-independent-saroptical-checkpoints-as-a-validation-template-only).

The official SEN1-2 paper documents a collection-level GEE selection/mosaic workflow and visual artifact screening, but no exact fall product IDs, independent check points, or pairwise residuals. Keep the local fall registration unverified; reopen only with a product crosswalk plus an accuracy-documented reference and disjoint check points. See [D-2026-10-25-128](DECISION_LOG.md#d-2026-10-25-128--keep-sen1-2-paper-evidence-at-collection-level).

Schubert et al.'s S1A commissioning study adds DGPS-controlled absolute-geolocation evidence for 2014–2015 StripMap SLC/GRDF products, but its main quantitative results are not for IW and it reports no S1–S2 pair residual. The local SEN1-2 scenes are described as 2017 IW/GRD products, with exact product IDs and processing baselines still unavailable. Do not transfer the calibration standard deviations to these scenes or treat them as a registration tolerance. See [D-2026-10-25-129](DECISION_LOG.md#d-2026-10-25-129--keep-sentinel-1a-absolute-geolocation-calibration-separate-from-local-s1s2-residuals).

The 2017 S1A/B calibration study narrows the absolute-geolocation uncertainty context by reporting IW SLC and GRDH ALE time series, including subswath-dependent azimuth offsets. It still does not provide a pairwise S1–S2 residual or identify the local SEN1-2 products and baselines. Do not transfer its ALE table values into local pixels or a B2 shift. See [D-2026-10-25-130](DECISION_LOG.md#d-2026-10-25-130--record-quantified-iw-absolute-geolocation-without-transferring-it-to-local-s1s2-registration).

Yang et al.'s 2026 GLCNet narrows broad no-clean-reference SAR despeckling novelty, but is SAR-only and does not test SR or optical-guided joint restoration. The author repository's visible config uses a different iteration count from the article, and its configured 20-image validation dataset is annotated as test data while the validator only writes outputs. This creates unresolved reproducibility/protocol questions but does not prove test leakage or invalidate the paper. Do not adopt it as a matched baseline without a pinned paper-run config and verified data/reference lineage. See the [audit](../../experiments/literature_audits/glcnet_self_supervised_sar_denoising_20261025_v1/report.md).

## Sentinel-1/2 pairwise registration evidence is not locally transferable (2026-10-25)

Ye et al. report terrain-dependent checkpoint residuals on six Sentinel-1 IW GRD/Sentinel-2 L1C pairs, but the held-out points are their own image correspondences and the products are not the local SEN1-2 mosaics. This supports a distributed control/checkpoint protocol; it does not resolve the local residual, check-point truth uncertainty, or a B2 shift. Require exact local product/baseline mapping and an accuracy-documented common reference before measuring or stress-testing local geometry. See [D-2026-10-25-133](DECISION_LOG.md#d-2026-10-25-133--use-sentinel12-registration-checkpoints-as-a-method-template-only) and the [audit](../../experiments/literature_audits/sentinel12_measured_registration_checkpoints_20261025_v1/report.md).

## SpaceNet 6 is not an independent restoration cohort (2026-10-25)

The expanded SpaceNet 6 release combines overlapping airborne X-band SAR strips over one Rotterdam AOI with one optical acquisition 7–27 days later. The official page and its linked release article agree on 202 strips (the article specifies unique strips), while the earlier author manuscript says 204; the source-to-release row mapping is undocumented. The SAR is multilooked/log-scaled, the paper's subpixel registration result is SAR-polarization-only, and no clean SAR reference or pairwise SAR–optical residual is reported. The challenge split is tile-based; optical data are withheld over the final test area. Keep the source conditional for auxiliary geometry/structure work, not as a primary restoration benchmark or local S1/S2 alignment proxy. A future use needs an authorized train/development-only strip/spatial overlap graph, independently referenced checkpoints, and an explicit noisy-target protocol. See [D-2026-10-25-138](DECISION_LOG.md#d-2026-10-25-138--distinguish-spacenet-6-release-count-from-manuscript-count) and the [audit](../../experiments/literature_audits/spacenet6_expanded_candidate_screen_20261025_v1/report.md).

## SpaceNet 9 dataset rights do not create a held-out validation route (2026-10-25)

The official SpaceNet challenge page assigns CC BY-SA 4.0 to the dataset; its winning-solutions repository's Apache-2.0 license applies to code. The public README lists three labeled development triples, while public-test labels and the separate-AOI final files are hidden. This supports a clear dataset-level attribution/share-alike route but leaves only training-scene labels accessible, with no independent evaluation set. Do not access hidden challenge tests or describe a training-scene run as held-out validation. The task has no SAR restoration target and does not resolve local Sentinel-1/2 alignment. See [D-2026-10-25-135](DECISION_LOG.md#d-2026-10-25-135--keep-spacenet-9-as-registration-prior-art-not-held-out-validation) and the [audit](../../experiments/literature_audits/spacenet9_rights_split_screen_20261025_v1/report.md).



## Do not transfer complex PolSAR scattering metrics to the local PNG cohort (2026-10-25)

DP-SAR's abstract uses complex-domain, point-target, impulse-response main-lobe, and Pauli-domain criteria for fully polarimetric SAR. The local project cohort is normalized single-channel 8-bit PNG and lacks those measurement products; adopting the abstract's metrics or physical interpretation would exceed available evidence. Treat the paper as adjacent prior art only until author metadata and full protocol are verified. See the [audit](../../experiments/literature_audits/dp_sar_pol_sar_sr_abstract_screen_20261025_v1/report.md).


## Secondary-only SAR fusion diffusion leads are not evidence (2026-10-25)

A search surfaced a potentially adjacent PolSAR/SinSAR diffusion SR item only through secondary aggregators; the corresponding IEEE page and PDF were not readable in the available route. Do not transfer secondary-listed title, authors, inputs, methods, or performance into the literature review or project claims. Reopen only with publisher or author-controlled content. See the [source-route audit](../../experiments/literature_audits/polsar_hr_sinsar_diffusion_source_route_20261025_v1/report.md).


## Historical high-frequency metric definition (2026-10-25)

The evaluator's auxiliary high-frequency radius mask was half a frequency bin off-center for even dimensions before D-2026-10-25-139. Retained pre-fix outputs therefore use a different implementation and are not directly comparable on that diagnostic with future outputs. Do not regenerate or overwrite historical runs; any future use must identify the corrected evaluator/code version and remain within an otherwise valid prospective protocol. The frozen B1 gate is unchanged and does not use this correction to advance a model.


## Registration-paper split and reference uncertainty (2026-10-25)

Zhang and Wang's 2026 registration paper uses a random pair-level Data-R split without reporting parent-scene membership or split-before-crop/augmentation provenance. This does not prove leakage, but independent scene generalization cannot be inferred. Its 200 random SEN1-2 pairs lack disclosed identities and an independent surveyed reference, so their reported aggregate performance cannot define the local fall-pair residual distribution or a B2 perturbation. The publisher HTML's embedded figure prompts and conflicting release/on-request statements are additional source-reproducibility flags; do not rely on the article as a reproducible baseline until the PDF, code, and data provenance are checked.

## SEN1-2 catalog route remains metadata-only (2026-10-25)

The TUM SIPEO index and official GovData catalog did not expose exact fall product IDs or an independent geospatial reference. The advertised metadata export could not be read through the available route. Treat this as an access limitation, not proof that the data are absent. Do not estimate registration from catalog metadata or B1 validation results; reopen only with an authorized product crosswalk and documented independent checkpoints. See [D-2026-10-25-141](DECISION_LOG.md#d-2026-10-25-141--keep-the-official-sen1-2-catalog-route-at-metadata-only-status).
## Registration sensitivity evidence is task-specific (2026-10-25)

The Wu et al. simulated-shift paper evaluates land-cover classification and pixel-level fusion, not SAR restoration. Its GCP RMSE values are fit-point residuals, and it does not report a separate checkpoint set in the reviewed protocol. Do not transfer its 1–15 px perturbation range or its feature-level-fusion ranking to MMCANet restoration, or use them to define a local B2 shift. Exact local products and independent reference points remain required. See the [audit](../../experiments/literature_audits/sar_optical_registration_error_sensitivity_fulltext_20261025_v1/report.md).

## SEN12MS-CR candidate release and split lineage remain unresolved (2026-10-25)

The 2020 JPRS DSen2-CR paper reports 169 ROIs / 157,521 triplets and a 149/10/10 train/validation/test split. The later 2020 TGRS paper reports 169 ROIs and 114,325 train + 7,893 holdout patches (122,218 total); the current author page and TUM catalogue report 175 ROIs / 122,218 triplets. The TGRS paper calls its artifact-filtered collection the final cleaned-up version but does not explicitly reconcile the earlier patch count or current ROI count. The older JPRS article specifies S1 GRD IW σ⁰ in dB; the reviewed TGRS data section does not specify the S1 radiometric domain, so that property cannot be transferred without a release crosswalk. The exact train-only ROI manifest, selected archive/version, precise pair dates, and residual S1–S2 registration remain unresolved. Do not adopt the candidate, form a split from filename assumptions, or use any holdout/test material until a version-pinned train-only manifest and selected-release evidence are available. See [D-2026-10-25-173](DECISION_LOG.md#d-2026-10-25-173--record-sen12ms-cr-publication-version-statistics-without-merging-them) and the [lineage audit](../../experiments/literature_audits/sen12ms_cr_release_lineage_followup_20261025_v1/report.md).

## Known-noise self-supervision does not identify local SAR source noise (2026-10-25)

Noisier2Noise's correction depends on a known, sampleable source-noise law and a matching synthetic augmentation; the paper's multiplicative case is Bernoulli masking. The local representation-domain Gamma multiplier is a controlled LR operation on an already noisy pseudo-target, while the source PNG noise law and latent signal remain unknown. Do not use this as a clean-SAR correction or as a reason to train; reopen only with a validated source-noise model in the exact representation domain. See [D-2026-10-25-179](DECISION_LOG.md#d-2026-10-25-179--bound-noisier2noise-to-known-source-noise-models).

## Mamba-SCR's third-party split does not establish an independent SEN12MS-CR cohort (2026-10-25)

Mamba-SCR reports 49 summer ROIs split 40/4/5 and cites a Zenodo record for its indices and scripts, but no source crosswalk shows whether those groups overlap the original TGRS holdout or match the current catalogue release. The Zenodo record metadata and contents remain unverified after the available DOI/API route failed. The accessible publisher-full-text copy describes wavelet-based SAR feature enhancement and feature-level optical–SAR fusion for optical cloud removal; its reviewed robustness axes are cloud-cover level and land-cover category, with no explicit geometric-shift/registration stress or SAR-only fallback located. Do not use it as SAR-output mismatch-robustness evidence or reuse its split for local train/development construction. Retain release, source groups, SAR domain, dates, and registration as unresolved. See [D-2026-10-25-174](DECISION_LOG.md#d-2026-10-25-174--treat-mamba-scr-split-metadata-as-non-authoritative), [D-2026-10-25-175](DECISION_LOG.md#d-2026-10-25-175--keep-the-mamba-scr-zenodo-record-unverified-after-inaccessible-metadata-routes), and [D-2026-10-25-176](DECISION_LOG.md#d-2026-10-25-176--classify-mamba-scr-as-optical-output-fusion-without-explicit-geometric-stress-evidence).
## OGRN is training-time optical guidance, not inference-time optical evidence (2026-10-25)

The publisher abstract says OGRN trains with optical-derived translated features and performs SAR-only inference. OGSRN is another training-time optical-space supervision precedent with SAR-only inference; its SciOpen abstract is accessible, but no PDF body/link was exposed, and ScienceDirect returns HTTP 403. An exact-title/DOI search found a community OGSRN GitHub repository, but its owner is not a listed paper author and no publisher/author link was found. Full protocols and author-linked code for both methods remain unverified; do not conflate training supervision with local inference-time optical utility or use community code/abstract-level setup descriptions as matched baselines. Reopen only with a primary full-text or author-linked versioned implementation route; see [D-2026-10-25-181](DECISION_LOG.md#d-2026-10-25-181--classify-ogrn-as-training-time-optical-guidance), [D-2026-10-25-183](DECISION_LOG.md#d-2026-10-25-183--keep-ogsrn-at-the-publisher-abstract-boundary), and [D-2026-10-25-184](DECISION_LOG.md#d-2026-10-25-184--classify-the-ogsrn-github-repository-as-unverified-community-code).

## SEN12TS temporal linkage proxies do not establish independent acquisitions (2026-10-26)

The repeated-date listing at frozen Sumatra centers is metadata evidence only. The strict tile-plus-acquisition-proxy grouping still produces only four connected components. Official SEN12TS documentation supports a geographic tile-center group; the separate tile-only split has zero tile crossover and a prior minimum footprint clearance of 1,225.281 m, but 79 current S1 and 53 S2-date proxies cross partitions. The stack-window audit derives 10,864 epoch slots, 465 repeated within-tile date slots, 213 overlapping same-tile row pairs, and 209 shared global date/track/lookpass proxies. Dates are not exact product IDs; no result establishes independent speckle, stationary scattering, or pseudo-reference validity. The prior 43-tile pilot and 38-tile supplement found persistent positive residual correlations and local-mean differences, classified the temporal mean only as a noisy pseudo-reference, and stopped further sampling under [D-2026-10-25-98](DECISION_LOG.md#d-2026-10-25-98--stop-sen12ts-temporal-reference-sampling-after-the-paired-audit). The new metadata screens do not reopen that route. The header-tag request was blocked before any bytes arrived. Restrict any future use to a predeclared exploratory tile-held-out analysis, not local SEN1-2 selection; keep B1/B2/B3 unchanged. See [D-2026-10-25-189](DECISION_LOG.md#d-2026-10-25-189--keep-the-sen12ts-temporal-route-blocked-after-metadata-only-screens), [D-2026-10-26-001](DECISION_LOG.md#d-2026-10-26-001--accept-the-documented-sen12ts-tile-group-for-exploratory-splitting), [D-2026-10-26-002](DECISION_LOG.md#d-2026-10-26-002--treat-sen12ts-stack-windows-as-overlapping-acquisition-proxies), and the [stack audit](../../experiments/data_audits/sen12ts_stack_window_overlap_20261026_v1/report.md).

## SEN12MS-CR season archives do not establish train-only access (2026-10-26)

A `PatrickTUM` author-code downloader exposes seasonal TUM S1/S2 bundles, but the reviewed route does not establish a version-pinned train-only ROI manifest. Do not fetch season bundles or inspect holdout content until selective train-only access is documented. The local 2k source remains unresolved; this candidate does not unblock B1 selection or B2/B3. See D-2026-10-26-010 and the [route audit](../../experiments/literature_audits/sen12mscr_author_archive_route_20261026_v1/report.md).

## Similar OGSRN/OGRN names and patent linkage can be conflated (2026-10-26)

The 2022 CJA OGSRN article and Shenzhen University patent CN113421190B share an author roster and closely related optical-guided SAR-SR descriptions, but the inspected sources do not explicitly state that the patent is the article implementation. The 2022 JARS residual-learning OGRN record has a different fourth author and is a distinct publication. Keep the records separate and label the article-patent connection as an inference until an explicit cross-reference or author-confirmed version map is available. The patent's SAR-derived optical-branch test input is one related embodiment, not a measured robustness result. See D-2026-10-26-022 and the [OGSRN audit](../../experiments/literature_audits/ogsrn_publisher_abstract_boundary_20261025_v1/report.md).



## SEN12MS-CR source and local-provenance boundary (2026-10-26)

The author page and TUM record verify the dataset-paper identity and current statistics, but not a release-pinned train-only ROI list. The TGRS article’s 169 ROI count and current author page’s 175 remain unreconciled. No evidence links these assets to the repository’s local numeric 2k PNGs. Keep this dataset conditional and out of model selection until version, split, SAR representation, and source linkage are independently established.


## Related-work inventory completeness (2026-10-26)

Seven more entries now have direct pre-corruption matrix-membership evidence, bringing the confirmed total to 74 of 80 current rows. MONTI was already present in the 46-row prefix; it was not duplicated. The six current evidence additions still have unknown historical membership. The original 119-row title/DOI inventory remains unlocated, tracked Git history is empty, and the available temporary snapshot contains only the 46-row prefix. Depending on whether zero to six unresolved additions belonged to the original, 39–45 entries remain unaccounted for. Keep the matrix marked incomplete and continue only from explicit pre-corruption records or an original row-level source; see D-2026-10-26-051.


### Prefix integrity rechecked (2026-10-26)

The first 46 matrix rows still match the preserved partial snapshot exactly. The current matrix has 80 rows (74 historically confirmed and six with unresolved historical membership), leaving 39–45 original rows unaccounted for. Continue appending sourced recovery rows after the prefix and do not infer membership from DOI candidates. See D-2026-10-26-051.


## Matrix recovery update (2026-10-26)

The related-work matrix now has 81 rows: 74 with direct pre-corruption membership evidence and seven additions whose historical membership remains unknown. Seven historical entries were recovered from dated inclusion decisions; MONTI was already present in the 46-row prefix. A bounded explicit-phrase sweep through D-2026-10-25-45 found no further absent row but does not establish completeness. One current-evidence row now records independent checkpoint validation for SAR–optical registration; it is not a local residual measurement. The original 119-row title/DOI inventory remains unavailable, leaving 38–45 rows unaccounted for. Keep the matrix incomplete and do not infer membership from candidates. Source/product/target lineage and local fine registration remain unresolved, so B2/B3 stay gated. See D-2026-10-26-051, D-2026-10-26-052, and D-2026-10-26-053 and the [recovery report](../../experiments/data_audits/related_work_matrix_recovery_20261026_v1/report.md).

## Current related-work inventory and registration-evidence boundary (2026-10-26)

The matrix has 92 rows: 74 with confirmed historical membership and 18 current additions with unresolved membership. The original 119-row list remains unavailable, leaving 27–45 entries unaccounted for. Ye et al. (2021) provides primary Sentinel-1/2 co-registration and held-out correspondence-checkpoint evidence, but its points are not surveyed ground truth and its products do not establish local cohort alignment. Keep local registration tolerance, source-group independence, and B2 eligibility unresolved until project-specific source mapping and a valid prospective protocol exist. See D-2026-10-26-087.

## Matrix and Gaya Fuse-MERLIN evidence update (2026-10-26)

The official GRETSI 2023 full paper is direct prior art for early/intermediate optical fusion in self-supervised complex-SAR despeckling, based on one scene and qualitative evidence. It explicitly lacks quantitative validation and does not study joint SR. Keep it separate from the 2024 IGARSS paper until their version relationship is sourced. The matrix now has 97 rows (74 historical membership confirmed; 23 unresolved additions), leaving 22–45 original rows unaccounted for. The 46-row preserved prefix and confirmed reconstruction ledger are unchanged. Do not infer original membership or transfer paper results to local data. See D-2026-10-26-116.

## B1 v2 cross-metric trade-off diagnosis (2026-10-26)

The source-group follow-up found consistent EPI-correlation gains alongside consistent edge-strength and bright-peak ratio-error increases; TBR error rose in every group mean. Treat this as a reason to retain multiple structural/radiometric guardrails. It does not establish whether registration, optimization, pseudo-target characteristics, or metric-domain effects caused the pattern. The source set remains one fall ROI-season and fine co-registration is unverified; keep B2/B3 gated. See D-2026-10-26-123.

## QXS-named neighboring cache: identity and rights remain unresolved (2026-10-26)

The public author repository provides no file-level source map or archive version. The owner's statement that raw GF-3 SAR is third-party copyrighted and only authorized processed/cropped samples were released does not establish permission or provenance for the local cache. Exact pixel matches to the neighboring cache do not resolve upstream identity. Require an authorized acquisition record and a versioned crosswalk before assigning source groups or reusing the cohort for model selection. See [D-2026-10-26-126](DECISION_LOG.md#d-2026-10-26-126--recheck-official-qxs-saropt-author-source-routes).

## Source-aligned B1 verifier-output hashes do not bind retained verifier bytes (2026-10-26)

The run binding's `verification_output_sha256` differs from both retained train and validation `verification.json` files, even though the bound config, `files.csv`, manifest, and split digests match. A separate input-verification record claims frozen metadata byte identity without defining whether the verifier outputs are included. The run commands state that full per-file verifier outputs were temporary and deleted after their hashes were recorded, which is the leading explanation, but the original bytes are unavailable. Validation payload-level integrity remains supported by the 1,400 hash matches; this does not restore raw verifier-record provenance. Preserve the historical files and do not claim byte-for-byte verifier reproducibility. See the [digest audit](../../experiments/data_audits/b1_v2_verification_record_hash_recheck_20261026_v1/report.md).

## Low paired-output sensitivity does not identify the optical-use mechanism (2026-10-26)

The three historical C2 EMA checkpoints have small final residual-head projections after zero initialization, consistent with the small matched-versus-permuted output difference. The architecture still routes optical features through cross-attention and the fused residual head, and the reliability gate depends on input activations. Static parameter magnitudes cannot establish that the model ignores optical, that the gate rejects it, or that a different optical representation would help. Any mechanism claim needs predeclared activation or counterfactual analysis, remains diagnostic on the overlapping fixed validation cohort, and cannot promote B1 or open B2/B3. See the [checkpoint parameter audit](../../experiments/diagnostics/b1_v2_optical_candidate_head_parameter_audit_20261026_v1/report.md).

## Sentinel-1 SLC metadata feasibility does not validate rights or target protocol (2026-10-26)

The public STAC screen found 50 candidate IW SLC VV+VH datatake pairs across 10 metadata-defined AOI components. This meets only the frozen route-screen floor. Datatake IDs and AOI separation do not prove source-ground-truth independence, correct optical pairing, valid calibration, fine registration, or independent target noise. SLC is a complex slant-range/azimuth product; real/imaginary or sub-aperture learning targets remain hypotheses. Asset-sidecar credentials and rights/calibration evidence are unavailable. Keep the follow-up asset-free, do not make a split or start a model run, and keep B1 not promoted with B2/B3 gated. See D-2026-10-26-146 and the [metadata audit](../../experiments/data_audits/cdse_slc_iw_aoi_group_feasibility_20261026_v1/report.md).

- **Sentinel-1 IW SLC self-supervision risk (2026-10-26):** Raw I/Q independence is not established for TOPSAR/IW. MERLIN requires deramping and identifies further decorrelation preprocessing as unresolved; processing also depends on product annotations, orbit, calibrated L1 data, ETAD, burst handling, and declared calibration/geometry domains. Metadata time/cloud filters do not establish S1/S2 registration or an independent target. Keep asset access, split creation, and training gated until these conditions are specified and checked. See D-2026-10-26-147 and the [protocol review](../../experiments/data_audits/cdse_slc_iw_aoi_group_feasibility_20261026_v1/protocol_review.md).

- **Full-suite environment gap (2026-10-26):** No existing conda environment combines PyTorch and rasterio. The base environment has rasterio but no PyTorch; the PyTorch environments lack rasterio. The driver is unavailable, so GPU experiments cannot run. Do not install dependencies for the isolated evaluator correction; retain the full-suite item as pending. See D-2026-10-26-148.

## Optical gate activation remains cohort-specific evidence (2026-10-26)

The interpretation-only B1 v2 activation audit measured a nonzero reliability gate and a small effective high-pass residual contribution under matched and cross-group-permuted optical. These internal activations do not define calibrated confidence or registration quality, and the cohort is the same repeatedly used one-ROI-season development validation set. Do not treat this as optical utility, robust rejection, or safe fallback evidence; do not use it for selection or B1 promotion. The whole-file verifier digest mismatch remains unresolved even though all 1,400 validation payload hashes matched run-bound `files.csv`. See D-2026-10-26-154 and the [activation report](../../experiments/diagnostics/b1_v2_optical_gate_activation_20261026_v1/report.md).

## Cross-attention mechanism diagnostic remains unresolved (2026-10-27)

The first v1 launch ended before writing results; the versioned v2 diagnostic later completed. Its folder-equal prediction-change RMS was 1.896e-05 matched and 1.900e-05 permuted (relative RMS 2.461e-05 and 2.467e-05), while the internal LR/HR attention-update RMS remained nonzero. This indicates very small fixed-checkpoint prediction sensitivity to bypassing these updates, with little difference between pairing conditions. Direct optical fusion remained active, and bypassing trained modules is an out-of-training-distribution intervention. The result does not show optical is ignored or useless, does not quantify image-quality benefit, and does not establish mismatch robustness or generalization. The repeated development cohort cannot support model selection or promotion. The run also retained an unresolved whole-file verification-record digest mismatch despite the recorded payload-hash checks. Keep B1 `not_promoted`; B2/B3 remain gated. See D-2026-10-27-002.

## Direct fusion-input bypass remains out-of-distribution sensitivity (2026-10-27)

Zeroing the direct optical-HR/context groups entering the trained fusion stem changed final fixed-checkpoint predictions by about 0.0243% relative RMS, nearly identically for matched and permuted optical. The intervened fusion features changed more, while the SAR base stayed fixed. This is consistent with a small downstream output correction on these checkpoints; it does not identify whether learned training, the noisy pseudo-target, high-pass residual constraints, or other factors explain the small response. The one-ROI-season development cohort cannot support selection. Do not turn the relative scale versus a separate attention bypass into a causal ranking because the two interventions are out of distribution and non-additive. Keep B1 not promoted and B2/B3 gated. See D-2026-10-27-004.

## Compute preference for future model-forward work (2026-10-27)

The user directed that future model-forward diagnostics and training use GPU. The completed cross-attention and direct-fusion v2 diagnostics were explicitly frozen to CPU in their protocols/runners; this was not an automatic fallback. The ordinary restricted AISAR shell also lacked an accessible driver. A separately versioned direct-fusion v3 later completed under the approved elevated profile on `cuda:0`. Reusable MMCANet/MMCANetV2 train/infer CLIs now fail closed unless CUDA is available, including eight legacy standalone MMCANet entrypoints corrected under D-2026-10-27-052. For future model-forward tasks, perform a fresh CUDA preflight and defer the run if unavailable. Metadata and literature work can continue without GPU.

## Learned registration evidence does not set a restoration threshold (2026-10-27)

Zhang and Wang's dual-channel SAR–optical registration study uses a random pair-level split and synthetic geometric stress; its parent-scene grouping and transfer-sample identities/reference points are unspecified in the reviewed record. It does not test how residual error affects SAR restoration or fallback. Do not transfer its registration evidence into a local B2 shift threshold.


## SAG-CR / CGD-Net matrix classification (2026-10-27)

Both sources are now indexed as reverse-task current evidence. SAG-CR tests alignment-aware fusion while reconstructing optical imagery; CGD-Net's gate concerns cloud-mask/prior reliability in optical-reflectance reconstruction. Keep broad alignment/reliability novelty claims narrow. Their evidence does not answer SAR-output fidelity under residual mismatch or establish SAR-only fallback. Exact implementation lineage and detailed CGD-Net stress magnitudes remain open. See the [source audit](../../experiments/literature_audits/related_work_matrix_sagcr_cgdnet_completion_20261027_v1/report.md).


## Native cache partition and source-group interpretation (2026-10-27)

The sibling SOTANet cache's native train/val directory labels place all 30 filename-prefix groups in both partitions, so they are patch-level labels rather than a scene/source-group holdout. The frozen v2 cohort reassigns groups 15/15 and its selected pairs have an existing official-source pixel audit, but this only establishes the declared source-folder split and checks; it does not establish acquisition/geographic independence or arbitrary residual-registration tolerance. The separate numeric-name 2k subset remains unmapped. See the [metadata audit](../../experiments/data_audits/sen12_native_partition_group_overlap_20261027_v1/report.md).

## Reverse-task transfer and code-route risk (2026-10-27)

SAG-CR and CGD-Net can be overgeneralized because they use SAR–optical fusion and discuss alignment/reliability, while both predict optical imagery. Their results do not validate SAR scattering fidelity or optical utility for SAR output. Keep task direction explicit in novelty claims. SAG-CR's linked code repository currently displays empty; CGD-Net's public repository did not expose a license file in its root listing, so implementation reuse terms remain unresolved. See the [source audit](../../experiments/literature_audits/reverse_task_cloud_removal_alignment_review_20261027_v1/report.md).


## 2026-10-27 — Runtime device availability

The ordinary restricted AISAR shell has a CUDA-enabled PyTorch build but cannot reach the NVIDIA driver. An approved elevated profile exposed an RTX 3050 Laptop GPU with 4 GiB and completed the bounded v3 direct-fusion inference repeat on 2026-10-27. This does not establish full training feasibility or future-session availability; rerun the CUDA preflight before each model-forward task. The v3 command and analyzer still fail closed without CUDA. B1 remains `not_promoted`; B2/B3 remain gated.


## 2026-10-27 — OGSSR resource terms and implementation availability

The author-linked repository has a research-only/noncommercial license statement and an OGSSR download route, but the archive contents, component-level rights, upstream imagery terms, and HSFMamba implementation are not exposed in the reviewed catalog. Do not download or use the archive in a new experiment until its manifest and usage rights can be checked. This does not resolve provenance or rights for the local numeric-name subset. See the [resource screen](../../experiments/literature_audits/hsfmamba_resource_license_code_screen_20261027_v1/report.md).


## Verifier-output digest lineage follow-up — 2026-10-27

The binding's expected verifier-output hash points to a raw validation verification output that the recorded cleanup pruned. The retained `fixed_val/verification.json` has a different whole-file hash, but its primary summary and all per-identity artifact hashes agree with the run-bound metadata; the v3 diagnostic independently checked 1,400 validation payload hashes against the actual fixed inputs. This narrows the issue to missing raw verifier-record bytes, not a known input-payload mismatch. The exact source bytes cannot be recovered from the retained compact summary; preserve the mismatch and require future runs to retain the exact bound verifier output. Do not rewrite historical manifests. See the [lineage audit note](../../experiments/data_audits/sen12_scene_dev1800_v2_b1_revalidation_inputs_20261021_v1/README.md#verifier-output-digest-lineage-follow-up--2026-10-27).

## Source-scene folders do not provide geospatial separation (2026-10-27)

The official source defines `s1_i` / `s2_i` as source-scene folders, and the frozen assignment is disjoint across 15 train and 15 validation folders. The primary paper describes 78 globally distributed scenes in the fall seed-1970 distribution, of which the validation folders belong to the fall distribution. The retained cohort has no per-folder coordinates, footprint geometry, acquisition/product IDs, or dates. Source-scene-folder disjointness is verified; geographic separation and acquisition independence remain unresolved. Obtain an authoritative scene-to-coordinate/product crosswalk before making those claims. The separate numeric-name 2,000-pair subset remains unmapped. See D-2026-10-27-027 and the [scene taxonomy audit](../../experiments/data_audits/sen1_2_scene_folder_taxonomy_20261027_v1/report.md).

## CPU fallback in protocol-specific launchers (2026-10-28)

Reusable training/inference entrypoints for Cascade/SFT, JointJDSR, OGSRN, SwinIR-Joint, and B1F now require explicit CUDA and fail closed before run/output staging. Some legacy evaluation, benchmark, calibration, and matrix CLIs remain protocol-specific and may still expose `cpu`/`auto`; inspect and invoke those only with an explicit CUDA selection in the approved GPU profile when the protocol authorizes model-forward work. Their behavior was not changed here. A fresh preflight is required for each authorized run because GPU availability in the restricted shell is not reliable. B1 remains `not_promoted`; B2/B3 remain gated. See D-2026-10-28-024 and D-2026-10-28-050.


## Optical-derived synthetic references do not establish SAR-domain or inference-time utility — 2026-10-28

MONet constructs synthetic training pairs from grayscale optical imagery and fully developed single-look speckle, but its inference input is SAR only. The paper states that its synthetic process does not simulate extremely heterogeneous dominant-scatterer/geometry cases. Do not treat these optical-derived references as measured SAR ground truth, same-scene inference guidance, or evidence of local joint-restoration utility. The follow-up compares training-data approaches, but its full protocol was not accessible. See D-2026-10-28-049 and the [audit](../../experiments/literature_audits/monet_optical_training_reference_20261028_v1/report.md).

## GNLM implementation reuse terms and paper-to-code lineage — 2026-10-28

The GitHub search index identifies a public author-group GNLM repository and exposes MATLAB entry points; its README summarizes use as informational/nonprofit. Direct retrieval of the repository and full `LICENSE.txt` failed, and no commit is bound to the paper's reported experiments. Treat the code route as confirmed but its full reuse terms and result lineage as unresolved. Do not present repository existence as an exact reproduction or reuse the implementation until the full license and applicable commit are reviewed. See the [repository status audit](../../experiments/literature_audits/gnlm_author_repository_status_recheck_20261028_v1/report.md).

## OMA-SSR test-loss/data-flow eligibility — 2026-10-28

The publisher text describes use of the whole test set in the training loss; whether the implementation actually did so is unverified. The bounded exact DOI/GitHub/Wiley route recheck found no linked implementation or separate correction, and the Crossmark route remains inaccessible. Treat the paper as optical-guided SAR SR prior art only; exclude its reported test metrics from independent comparisons until a primary correction or versioned implementation resolves the data flow. Do not contact authors without authorization. See D-2026-10-28-017/051 and the [protocol audit](../../experiments/literature_audits/oma_ssr_test_loss_protocol_recheck_20261028_v1/report.md).

## 2026-10-30：物理约束生成证据边界

- **跨域迁移风险：** PDE 残差、谱空间正则或约束采样的 PDE 结果不能直接支持 8-bit SAR 表示域、乘性散斑、亮回波保持或 optical 错配鲁棒性。
- **后验测度风险：** CoCoS 预印本指出特定精确硬约束下需关注 co-area 因子；其正式发表状态未核实，不能将其预印本结论作为所有软约束或有噪似然的通用结论。
- **主张边界：** 物理残差降低不等于后验校准、数据一致性、辐射真实性或结构恢复质量改善。若未来采用约束生成，需按本项目经核验的表示域与观测模型单独推导并验证。

## 2026-10-30：直接先例与新颖性风险补充

- SAR 联合去斑/超分、光学引导 SAR 联合恢复及自然图像参考自适应扩散均有先例；“首次联合”“通用光学门控”“单步生成”不能单独作为贡献。
- Ada-RefSR 和通用少步求解器的输入/任务与 SAR—光学 JDSR 不同；跨域迁移属于待验证假设，不能作为直接性能基线。
- 2026 区域专用扩散 SAR JDSR 的 DOI 线索尚无已核实出版社正文；若不完成该项一手来源审查，生成式 JDSR 新颖性结论仍不完整。
- OGSFlow 目前依据作者 README，缺固定版本源码、论文引用和可复现协议；不得把仓库说明提升为同行评审结论。


## C1 v2 来源与空间独立性风险更新 — 2026-10-30

- **窄条重叠未排除：** 当前零匹配只针对 128×128、步长 64 的精确块扫描；不能排除较窄共同区域或其他位移。
- **来源组语义不充分：** train/dev 的 `source_group_id` 互斥不证明地理位置或采集事件独立；来源清单缺少可核验交叉表。
- **载荷不可复核：** 冻结清单未下载影像，临时副本未保留，当前不能复跑精细像素扫描。
- **旧审计错配风险：** 旧表示审计协议号及输入哈希不对应 C1 v2，不得移作其影像验收。
- **处置：** 在完成仅 train/dev 的哈希核验、精细扫描及来源交叉表前，不将该划分用于模型选择/晋级或独立泛化主张。见[审计报告](../../experiments/data_audits/mmcanet_phase_c1_train_dev_metadata_boundary_20261030_v1/report.md)。


## 总纲 v1.6 采纳后的执行风险 — 2026-10-30

- **路线误读风险：** v1.6 的 C1–C6 是正式研究路线，不表示任何阶段已经通过；当前阶段以 `CURRENT_STATE.md` 和各阶段冻结协议为准。
- **题目物理表述风险：** “物理一致性”只在 8-bit 表示、退化链及 SAR 观测模型经核验后保留；不支持时改用“观测一致性/表示域”。
- **阶段越级风险：** B1 历史状态未晋级，C1 精细数据审计和 C2 runner 验收未完成；总纲采纳不解除这些门槛。

## C2 首轮代码验收后的剩余执行风险 — 2026-10-30

- **结果记录尚未闭环：** 掩膜记录 helper 已能生成 condition ID、阈值、像素数和覆盖率，但尚无正式 paired screen/result writer 消费并落盘该结构。
- **输入公平性尚未验收：** 四条件 identity、source、target 和 optical 哈希 parity helper 已实现并通过合成清单测试，但尚未在正式固定输入上运行；冻结协议/source 绑定本身不能代替该数据验收。
- **训练/选模链不完整：** 公共初始化、seeded DataLoader、group-balanced PSNR、epoch 训练/评价 helper 已有 CPU 合成验证；八次 run 编排、checkpoint 持久化/恢复和 paired screen 仍未实现。
- **正式实验不可启动：** C1 v2 固定影像载荷未保留，AISAR 环境 CUDA 初始化失败且可见 GPU 为 0；不得用合成测试代替八次训练或模型效果证据。
- **阶段越级：** B1 仍为 `not_promoted / stop_at_b1`；C2 代码测试不解锁确认集、测试集、B2 或 B3。

## 2026-10-31 新增：本地 2k 与 C1 v2 身份未对齐

**风险：** 把仓库数字文件名按位置套入 C1 v2，会把训练、开发或确认角色错配；本地旧测试样本也已被一次误启动训练污染。

**证据：** 本地文件名为 8000–9999；C1 v2 使用官方场景目录和 patch 身份；既有 1,800 个本地训练/开发条目对官方校验表无逐字节匹配，仓库内 3,600 个冻结训练/开发路径找到数为 0；全量运行在 307/2000 时中断，其中 13 个旧 `test_100` 样本已进入优化。

**控制：** 不猜测映射，不在旧测试名单上做评价/选模；等待可信身份交叉表或经官方校验的 C1 v2 训练/开发载荷。C1 v2 确认载荷保持封存。


## 通用 flow 后验新颖性风险更新 — 2026-11-07

FlowSGS、FMPS 及既有 FlowDPS、PnP-Flow、MS-Flow 等工作使“首次把 flow 用于逆问题/后验采样/数据一致性”不可作为本项目的宽泛主张。此风险仅限制新颖性表述，不等于任务相同或本地方法无效；若主张增量贡献，必须具体落在可验证的 SAR 表示域、配对 optical 增益、散射结构保真或失配回退，并由阶段合格实验支撑。

## 2026-11-07：固定尺寸 CPU 通过不代表 GPU 资源验证

C3-A 的 256×256、batch=4 合成 CPU 软件链已通过，但峰值 CUDA 显存、GPU 运行时间及真实训练结果仍未验证。恢复训练时须依冻结协议重新预检资源；不得把本次 CPU 核验解释为模型质量或正式训练就绪证据。记录见[诊断报告](../../experiments/diagnostics/c3a_full_resolution_cpu_smoke_20261107_v1/report.md)。


## 2026-11-07 新增：对数正态 SDE 向 Gamma 表示域退化迁移风险

乘性噪声扩散文献采用均值保持的对数正态过程；本项目 C2 固定输入使用 normalized PNG 表示域的 `Gamma(shape=L, rate=L)`。在 `L=8` 的纯合成均值/方差匹配对照中，高阶矩与分位数仍明显不同。因此直接把该文 SDE 当作本地精确似然或 SAR 物理模型没有依据。该风险限定方法迁移与物理表述，不是对模型效果的判断。见[审查报告](../../experiments/literature_audits/multiplicative_noise_sde_fulltext_20261107_v1/report.md)及[CPU 对照](../../experiments/diagnostics/multiplicative_noise_distribution_cpu_20261107_v1/report.md)。

## 2026-11-07：固定步数 Heun 的解析流离散误差依赖方差比

在解析一维条件高斯流中，8 步 Heun 的归一化端点 RMSE 随目标/源标准差比呈不同量级，增加到 16、32、64 步时三种设置的误差均下降。该观察提示数值误差依赖速度场的变化形态，但实验未包含图像、学习到的速度场或 SAR 观测算子；不能据此估算 C3-A 的端到端误差、决定部署步数或作 SAR 质量主张。冻结步数和 gate 保持不变。详见[实验记录](../../experiments/synthetic_cpu/c3a_gaussian_conditional_flow_solver_20261107_v1/report.md)。

## 2026-11-07：等调用预算的求解器排序不具备跨场迁移保证

解析条件高斯流的等速度场调用数对照中，目标/源标准差比为 0.25 时中点法误差最低，而比值 1 与 2 时 RK4 最低；Euler 三种情况下均最高。此结果只针对固定解析场，不保证学习所得向量场、批量 GPU 吞吐或图像重建具有相同排序。它支持将求解误差视为待测项，但不能单独支持更换 C3-A 冻结的求解器。见[实验报告](../../experiments/synthetic_cpu/c3a_gaussian_flow_solver_nfe_comparison_20261107_v1/report.md)。

## 2026-11-07：C1 ROI 坐标候选入口仍缺少可核验正文

作者仓库 README 提到 ROI 世界地图概览 notebook，但当前无法读取 notebook 正文；原始文件入口未返回内容。SEN12MS 有地理参考及共享 ROI 选择的论文描述，仍不足以建立 C1 的来源组坐标/patch footprint 交叉表。不得把候选关系升级成独立性证据；在取得可核验的一手元数据前，C1 地理/采集独立性保持未知。详见[C1 路线复核](../../experiments/data_audits/c1_geospatial_crosswalk_route_20261107_v1/report.md)。


## 指标已知样例的补充边界（2026-11-07）

纯合成核验发现：EPI 作为梯度幅值相关，对统一正比例缩放仍可返回 1；因此 EPI 不能单独约束辐射/幅值保真，必须联合边缘强度、亮回波/TBR 和表示域误差解释。ratio 指标的 `epsilon` 产生了符合其分母公式的微小偏差，不构成实现错误。该检查不验证 ROI 的物理语义或真实数据上的指标有效性。证据见[CPU 核验报告](../../experiments/diagnostics/metric_known_case_cpu_20261107_v1/report.md)。


## 有界输出裁剪的指标解释风险（2026-11-07）

纯标量合成发现，区间投影可在真值处于 `[0,1]` 时降低 MSE 并提升 PSNR，但在表示边界产生向区间内部的均值偏差。若只看裁剪后的 PSNR，可能忽略边界辐射偏差；报告应同时给出裁剪比例和强度/亮回波指标。此诊断不代表真实 SAR 噪声或 C3-A 实际输出。见[实验报告](../../experiments/synthetic_cpu/clip_boundary_bias_cpu_20261107_v1/report.md)。


## RSDM/LSIR 来源等级风险更新（2026-11-07）

作者稿既有审阅已显示直接 SAR-only 联合扩散先例，因此“无此类方法”的新颖性主张不成立。IEEE DOI/正式版本与已审作者稿的对应关系仍待一手核验；arXiv 有界搜索未命中不能证明不存在预印本。主张应以作者稿证据等级表述，并避免把无参考分数当作高分辨率保真证据。见[来源复核](../../experiments/literature_audits/region_specific_sar_jdsr_source_recheck_20261107_v1/report.md)。


## SAR 扩散超分会议论文的摘要级证据边界（2026-11-07）

ICSP 2024 官方摘要提及 MSTAR/SARBake 和下游分割，但全文不可读；在未核实划分、退化、预算和分割协议前，不能把其报告性能作为公平比较或普遍扩散优势的证据。它是单模态超分先例，不回答联合去斑或 optical 作用。见[审计报告](../../experiments/literature_audits/icsp_sar_diffusion_sr_abstract_pdf_route_20261107_v1/report.md)。


## SSIM 错误提示的语言一致性（2026-11-07）

指标代码原先在小于 `11×11` 的输入上向调用端抛出英文 `ValueError`；现已改为中文提示，并以已知样例和评价器合成用例验证。该修复只涉及文案，不改变数值/协议风险。见[报告](../../experiments/diagnostics/metric_known_case_cpu_20261107_v1/report.md)。


## Heun 低步数在多峰条件流上的离散误差（2026-11-07）

解析双峰条件流的 CPU 压力测试中，均匀 Heun8 对强分离模式的中央谷赋予过多样本；在贴近 `[0,1]` 和 `noise_sigma=0.1` 的标量尺度类比中也有偏差。该结果可用于提示低 NFE 求解器需要分布形态压力测试，但不含图像、神经速度场误差或 SAR 物理/数据证据。有限手工非均匀网格未改善强分离解析场；不能由此指定生产求解器。C3-A Heun8、输出裁剪、protocol 和 gate 仍冻结。见[主诊断](../../experiments/synthetic_cpu/c3a_bimodal_flow_solver_spike_20261107_v1/report.md)、[分离度扫描](../../experiments/synthetic_cpu/c3a_bimodal_separation_sweep_cpu_20261107_v1/report.md)、[网格扫描](../../experiments/synthetic_cpu/c3a_bimodal_time_grid_cpu_20261107_v1/report.md)和[表示尺度核验](../../experiments/synthetic_cpu/c3a_representation_scale_bimodal_cpu_20261107_v1/report.md)。


## 派生 C3-A 输入来源已有 hash-bound 连接，原始数字文件名尚未映射（2026-11-07）

train/development 的冻结 C1 原始相对路径与派生 x2_light 输入在 group/patch 和 SAR/optical 来源 SHA-512 上一致，支持派生输入的清单级来源追溯。该证据不连接本地 `data/sar`、`data/opt` 的 8000–9999 数字文件名，也不确认这些文件的发布版本或传感器属性。不得仅凭名称或旧下游训练名单交集补写来源；建立原始文件映射 需要不涉及未知角色的独立元数据。见[C1 来源审计](../../experiments/data_audits/c1_v2_train_development_source_crosswalk_20261107_v1/report.md)。

## 2026-11-23 C3-A 实测风险更新

- **结论范围：** C1 v2 development 曾重复用于训练选择；所有 Flow/C2 差异只支撑来源组隔离开发集上的探索性观察，不是独立泛化。来源组间地理、采集和精细 footprint 独立性仍未知。
- **方法结果：** 当前像素域 SAR-only Flow 的 PSNR/SSIM/EPI 均落后于固定 SAR-only 确定性基线，且 4-draw 推理约慢 99.6 倍。按冻结规则不继续第二 seed。不能把一个实现/预算的失败泛化为所有 Flow/Diffusion 的失败。
- **表示域与亮值：** 目标为 normalized 8-bit noisy pseudo-target。高值代理、边缘强度和裁剪比例不能解释为定标散射体保持或辐射物理一致性；EPI 与边缘幅值需联合看。
- **分布解释：** 每身份四个 draw 的标准差和 Energy/Variogram 分数未相对于已知 SAR 后验或真实分布校准；不得写成不确定性校准或分布真实性证明。
- **资源记录：** 本轮用户显式豁免并行进程与 3 GiB 预检，实际显存峰值约 189 MB 分配且无 OOM。它是本次执行特例，不应自动推广为所有 GPU 任务默认规则。
- **后续数据风险：** 当前 C1 v2 的来源组均已分配，confirmation 已访问，数字编号 2,000 对未核实映射。C3-B 需新且来源可核验的 development cohort；若不能取得，必须继续暂停正式 optical 增量验证。


## 2026-12-02 Phase H 风险更新

- **候选复现：** H1 L4 seed/group 区间下界仅略低于零但按冻结规则失败；不能事后用 group-only 区间替代。L1 SSIM 和两项亮点护栏实质失败，强噪声能力未建立。
- **机制与基线：** H2/H3 未运行；没有容量/计算相配的强 EDSR 或 SwinIR 独立对照，M3 结构归因和强基线优越性仍未知。
- **成本：** H1 完整 CUDA 矩阵约 152.8 分钟。H4 正在额外使用 GPU；其最终结果未知，不以训练完成推断鲁棒性。
- **指标边界：** +0.01 的亮点偏差阈值是本轮表示域探索容忍线，不是 SAR 辐射精度标准；合成 L 不是实测 ENL。
- **数据桥接：** Amieva IW/SM 源资格及参考残噪、许可/预处理数据包和 footprint groups 未建立；SLC/GRD/8-bit PNG 表示混淆风险仍高。当前不启动真实 pilot。


## 2026-12-02 Phase H 终态风险

- **H1 gate：** M3 L4 平均差为正但 seed/group CI 下界不大于零；L1 SSIM 与两项亮点护栏失败，不能按平均 PSNR 晋级。
- **噪声适应：** H4 C/D 的 L1 PSNR 改善伴随 edge-strength 与亮点误差；mixed 模型在 L4 明显退化。专项 noise training 不是结构保真证明。
- **机制和强基线：** H2/H3 未运行，没有强容量匹配对照、跨生成器、机制消融或因果归因。
- **计算权衡：** H1 M3 对 EDSR 参数量约 2.75×、GPU 训练时间约 8.70×；没有 H1 可比 GPU 推理时延。
- **真实数据：** 当前没有本地、许可可核验且按 acquisition/footprint group 隔离的 SAR 来源和可信参考；Amieva 的 Lee 参考仍含噪且跨模式/跨时相。
- **结论边界：** H1/H4 均是受控 normalized synthetic intensity；合成 L 不代表真实 ENL，PSNR 对 noisy pseudo-target 的提升不等价于真实去斑质量。
- **执行协议与审计完整性：** 独立审查发现 H1/H4 runner 接受保留 ID 的协议内容变更，且 H1 审计未检查逐 look manifest 和 run 记录的文件 hash。现已用 canonical protocol SHA、运行时哈希比对与 H1 v2/H4 v3 独立审计修复；关键 pre-fix runner 源码作为明确标记的运行后快照保存。审计修复没有修改训练/评价结果或门槛。

## 2026-12-02 H1 SwinIR 描述性补充风险

- **强基线解释：** 新增轻量任务适配 SwinIR（80,556 参数、三 seed × 5,000 updates）在同生成机制的新评价组上接受比较。L4 的 PSNR/SSIM 低于三个核心方法；L1 对 M2/M3 的 PSNR/SSIM 更高但 edge-strength 绝对偏差显著更差。它是预算固定的本地描述性 baseline，不是作者权重、全面超参优化或跨生成器证据；不能据此宣称 M3 普遍优于 SwinIR。
- **父 gate 与访问披露：** SwinIR 正式评价组与父 H1 evaluation 完全不重叠，SwinIR 补充 audit v3 的 artifact integrity 通过；post-run 单测重建了 200640/L4，父 H1 audit v3 读取旧 manifests/逐组指标复核 gate，终稿递归搜索可能触及旧 H1 文本，均由 v2 amendment 披露。旧组不再用于模型选择，父 H1 L4/L1 仍 `FAIL`，H2/H3 不运行。
- **成本观察：** 轻量 SwinIR 参数约 80.6k，三 seed 训练合计约 1,583 秒，补充总墙钟 1,605.1 秒；M3 相似参数量的原 H1 训练耗时更长。该比较未统一训练 FLOPs 或 inference latency，不作部署效率排名。
- **数据域：** 所有结论针对 controlled normalized synthetic intensity 和 noisy pseudo-target，不能解释为真实 SAR 去斑或辐射精度。新评价组不应继续用于模型选择或门槛调整。
- **历史 H4 源码复核：** 当前 Phase H 数据模块扩展 evaluation ID 范围后，H4 运行源码 hash 曾无法由工作树当前文件复现；已补存与 H4 runtime hash 一致的 H1 原始字节快照，并由 H4 audit v4 通过独立复核。该补档没有重写 H4 输出或决策。

## 2026-12-03 Phase I6-R 公开 SAR 参考风险

- 单一 `S27E024` tile 的 12 日期样本不能代表跨场景独立性；DEA RTC 是 GRD 派生并重采样的线性后向散射，不是未处理 SLC，也不提供 clean SAR ground truth。
- 参考候选未通过时序稳定门槛：最大趋势比例 3.606；A/B 相关 0.895。全窗口空间 ENL 受土地覆盖混合影响，缺少独立同质 ROI，不能解释为合格的 speckle ENL。
- ANGLE/AREA 已覆盖同一冻结 12 期。v3 非门槛诊断绑定并校验序列清单 SHA、12 期日期顺序和 2/5/5 角色；亮点阈值按共同有效像元计算，3×3 高通残差仍混合地物纹理/speckle。v1 的亮点范围错误、v2 的序列来源绑定缺失均已由 v3 取代并保留。纯 speckle 空间相关、同质 ROI ENL 与 edge width 仍未测；不得把描述性数值当作资格门通过。
- 代码审查发现 raster helper 本身没有在每个 HTTP 响应过程中硬截断累计字节。该次获取的 GDAL Range 字节已逐轮核算，含不确定响应上界的累计值为 157,817,659 字节，低于冻结 1 GiB；因此未见已发生超额。未来重用获取入口前，必须配置能在读取期间计量并中止的外层预算守卫；本次独立复核跟进记录该限制。
- 资格入口现使用唯一 v3 输出目录并先行拒绝覆盖，结果绑定 24 个 VV/MASK 输入 TIFF 与 3 个参考输出 TIFF 哈希。历史 v1/v2 资格 JSON 与稳定掩膜均保留，不作为 v3 权威产物。
- 辅助轮次的时间证据不支持“所有补充工作均在截止前结束”：v1 的 acquisition manifest 在截止前约 1.1 秒写出，但最终 GDAL 日志在截止后约 27 秒落盘，过程结束时间不确定；v2 本地辅助像元摘要在 480 秒 deadline 后约 108 秒生成。网络/磁盘/GPU限额无超额证据，但这些墙钟偏差须与数据结果一起披露。
- 本轮没有运行方法 pilot 或模型；不能从参考均值图的视觉平滑得出去斑有效性结论。
- 首轮 COG 读取一次产生无 Range HTTP 200，实际响应字节无法由日志确定；资源账本按 78,994,593 字节上界保守计入，累计上界仍低于 1 GiB。

- **网络截止/取消：** 读取 body 前现按剩余总 deadline 设置 socket timeout，降低单次阻塞越过 deadline 的风险；`cancel_event` 在阻塞读取期间的即时中断仍未实现或独立验证。后续网络轮次前须解决或明确采用有限 read timeout 的取消边界。


## 2026-12-14 Phase K Gamma NLL 数值风险

K-B4在固定GradScaler 4,096下于step1,768发生可复现的AMP反向梯度溢出，step1,500恢复点精确重放确认同一步失败；预测最小值约`2.98e-8`，接近Gamma NLL epsilon。冻结协议要求fail-closed，因此本轮不通过未登记的损失、epsilon或scaler修改挽救该run。B4记为`FAIL`；B5与鲁棒路线继续。若后续研究此问题，须先制定单独版本化的数值稳定协议，并重新开始独立run。


## 2026-12-15 Phase K 结果风险

- **Route A统计不可评分：** edge_amplitude_mae 在定义域不满足时返回未定义；Screen-A/B共出现24/1536与6/1536个两方法均未定义配对行。冻结paired bootstrap拒绝任何非有限值，Route A主检验为NOT_EVALUABLE；不得把剩余子集当作通过或用插补改门槛。
- **Route A其他护栏：** Screen-A的亮峰相对误差增加点估计0.0332、校正上界0.0771，超过0.05容忍线上界；Route A Screen-A护栏失败。PSNR点差在A/B均低于预登记+0.05 dB，CSD不晋级。
- **Route B适用范围：** noisy-MSE通过Screen-A/B的−0.15 dB非劣与护栏，但Screen-C区间下界−0.1617 dB未过同一非劣界；只因该路线的冻结Screen-C规则使用−0.5 dB点差底线，整体gate才通过。应把Screen-C差异保留在摘要、报告和后续问题中。
- **含噪目标假设：** MSE机制结论依赖E[N₂|X,Y]=1；训练目标相关/局部变化的压力只覆盖单seed有限条件。rho=0.3训练条件在三个Screen cohort均出现明显低分，只能描述该受控条件。
- **恢复记录：** Screen writer输出曾包含658,944行，其中39,936个唯一身份键；恢复只剔除完整字段一致的同键重复。官方分析入口因缺失边缘值fail-closed，报告使用冻结函数完成Route B并把Route A记为NOT_EVALUABLE。不得把该流程写成原始official analyze-screen通过。
- **数据与claim：** 所有算法数字来自受控normalized synthetic intensity，Gamma speckle与PSF为预设合成设置；无真实SAR clean-reference、sensor calibration、真实泛化或投稿准备证据。
- **审查：** 当前由主代理完成第二遍源码/协议审计；没有可用的独立审查服务或获准委派 reviewer。本阶段独立外部审查尚待ChatGPT按请求文件完成，故审查项状态为PARTIAL。
# 2026-12-21 Phase L运行风险更新

- L4四臂组合训练仍在进行，当前单GPU串行fixed臂至9,100/20,000步；训练日志当前行有限。尚未完成训练或逐臂审计，不提前执行evaluation_l4。20项L4/L5 runner相关CPU测试通过；测试时隐藏CUDA。
- 根分区约20 GB可用（96%已用）；L4与L5输出预计远小于余量，但L6多seed预测/逐组CSV尚待做明确空间估算。未确认可安全清理项，历史数据、checkpoint、失败证据均保留。
- L5真实RTC试验为12个已读取地理组上的探索性noisy-pseudo-target一致性分析，不能支撑clean-SAR恢复或独立泛化主张。L5 v1z软件测试通过不代表GPU运行结果。
- L6 evaluation 512组及stress 4,096组仍封存；要先冻结候选、seed、完整paired统计及训练/评价代码，再开启一次性访问。
- L6 v1现已冻结；7方法×3seed共21个checkpoint，按当前L4吞吐推算会占用较长单卡训练时间且保存多组resume状态。分区余量约20 GB，训练前/后需要复核；不得设GPU小时硬上限或压低协议更新数，真实OOM则按失败证据处理。

## 2026-12-21 11:35 CST L6软件合同补充

- L4 fixed arm最新日志为13,600/20,000步，训练值有限；其余三臂、逐臂审计及evaluation_l4仍待执行。
- L6 runner/analyzer新增8项测试通过，覆盖protocol结构、balanced stress assignment、selection target隔离、baseline选择和paired bootstrap。完整矩阵、全量预测、GPU peak memory与一次性sealed evaluator尚未实际执行。
- 当前L6 evaluator对sealed cohort中途故障的resume尚未完备；必须在首次evaluation/stress像元访问前补齐并测试持久化输入、逐run增量结果和安全恢复，避免访问后因软件故障造成无法完成正式一次性分析。

## 2026-12-21 L6 stress协议审计更正

- L6 v1的reference-correlation stress strata经生成器审计确认不会改变推理输入；已在像元访问前由v1a替换为实际输入因素压力。旧v1保留且不用于执行。相关性对训练目标污染的作用仍由L4和研究报告处理，不能写成inference stress。
- evaluator支持固定输入bank与逐run partial结果哈希恢复；CPU合同覆盖NPZ/manifest提交间隙、partial CSV/runtime/sample验证。完整GPU阶段的真实异常恢复仍待正式训练后核验。

## 2026-12-21 L6 CPU集成故障恢复验证

注入评价中断的fake-run在持久cohort输入之后成功续跑，并验证没有第二次调用cohort生成器。此证据只覆盖CPU软件故障合同；正式GPU运行仍需检查峰值显存、每个方法/seed的实际耗时与产物完整性。若训练/评价阶段出现真实异常，保留failure manifest和partial输入，按源、数据、checkpoint hash核对后续跑。

## 2026-12-21 23:06 CST L5完成与L6运行风险更新

- L5 v1z十阶段训练和唯一探索评价完成。评价仅覆盖4个曾读取地理组；目标是三参考含噪pseudo-target，不能给出clean SAR恢复精度、独立泛化或多seed不确定性。
- L5独立完整性审计通过，但图件使用协议冻结的asinh显示映射，低值视觉上接近黑色；CJK caption补充仅修复标题字体，保留原面板像素与色阶。读图需结合可追溯CSV，不能从显示亮度反推指标。
- L6 v1a正式训练已开始。开始时磁盘约20 GB可用，首个run尚处早期更新；后续按阶段复核占用与剩余空间。不要删除历史结果或checkpoint；如遇真实空间不足，保留失败证据并先评估仅当前任务生成、可重建的临时文件。
- 授权执行配置可见RTX 3050 Laptop，启动时约2.7 GiB空闲；训练中nvidia-smi显示GPU利用率100%，L6进程占用约926 MiB、整卡约2,119 MiB。该快照已保存；GPU compute饱和时继续提高batch不能仅凭空闲显存推断会加速，且v1a batch64已冻结。不得因训练时间长缩减更新数或改变seed矩阵。

## 2026-12-22 03:47 CST DN→SR clean stage2中点

- stage2 seed20261223已达5,000/10,000步，loss/gradient norm有限，clean-development selection仍是训练中选择量；run整体与矩阵未完成，evaluation/stress/project test继续封存。

## 2026-12-22 03:59 CST DN→SR clean stage2进度

- stage2已达7,000/10,000步，loss与gradient norm有限；stage内Selection只参与checkpoint选择。第三个run和完整矩阵未完成，evaluation/stress/project test继续封存。

## 2026-12-22 04:28 CST L6源码闭合审计恢复风险

- 原L6 runner的final audit要求stage source hash路径集合完全落在外层矩阵source map中；stage manifest多记录4个当前仍匹配的训练依赖，导致原检查会在全部21-run完成后误拒冻结登记。
- 独立恢复器目前通过合成21-run/27-stage fixture和6项定向测试，包括不完整日志与NaN拒绝；真实矩阵已完成3个run/4个stage的只读部分审计，完整update序列、数值有限性、config和checkpoint/config/manifest SHA通过。剩余18个run尚未审计；任一stage错误时必须fail closed，不能写入`checkpoints_frozen`。
- 为阻止后续evaluation再次触发原误拒，postrun watcher改走兼容审计入口；旧watcher进程已停止且日志保留，新watcher使用独立日志。恢复器只在真实训练进程结束并且完整run数为21时使用。evaluation/stress/test现均未访问，用户测试边界不变。
# 2026-12-22 07:14 CST L6执行风险续记

第5个run训练日志已到15,100步；step15,000 selection不提供独立性能或晋级证据。矩阵仍4/21，全部run的真实闭合审计和冻结尚未发生；保留运行产物，继续封存evaluation512、stress4096与project test。
# 2026-12-22 07:43 CST L6执行风险续记

5/21个run现已完成；独立预审覆盖7个已完成stage，但其余16个run尚未审计。单run预审不是全矩阵freeze。第6个run正在训练，保存全部checkpoint和日志；evaluation512、stress4096、project test继续封存。development selection不可解释为正式性能证据。
# 2026-12-22 08:09 CST L6执行风险续记

第6个run处于训练中，step5,000 selection仅用于过程跟踪；全矩阵状态仍5/21。此前第5个run的单run审计不代表全矩阵freeze。保留所有run证据，sealed cohorts继续关闭。
# 2026-12-22 08:35 CST L6执行风险续记

第6个run处于半程训练，selection只作过程记录；矩阵仍5/21，真实全矩阵freeze审计未发生。保留所有训练证据并继续封存评价角色。

# 2026-12-28 14:57:06 CST L6恢复后训练与存储风险

第六个run已从update 15,500的durable checkpoint恢复，日志观察到15,500/20,000；原日志中未checkpoint的step15100保留为独立副本，未覆盖失败/运行证据。恢复记录中的日志SHA是观察快照，活动训练继续时会变化。此前可见分区余量约5.8 GB；本轮未清理任何无法确认可重建且归本任务的文件。继续监控磁盘；评价角色仍封存，矩阵未freeze。

# 2026-12-28 19:47:10 CST L6恢复run审计与运行空间

第6个run已从update15000恢复并完成20,000步；独立单run审计PASS。当前矩阵8/21，第9个run在训练中。训练进程/工作目录和L6产物位于内置NVMe；外置盘虽不被该run使用，但挂载点仍被其他进程占用，不能在其活动时拔除。内置分区余量在本轮观察约3.8 GB；当前L6目录约36 MB。未清理或移动其他数据，冻结评价前再次核算空间。

# 2026-12-28 20:04:32 CST L6第九run的SIGTERM恢复

第九run保存checkpoint5500，原日志多出step5600、5700、5800；副本和恢复manifest均保留。环境、源码闭合、checkpoint哈希验证通过，续训正在进行。停止来源没有证据，故不归因。矩阵8/21；evaluation、stress和project test继续封存。

# 2026-12-29 10:07:47 CST L6第九run审计完成与空间快照

第9个run恢复训练后独立审计通过。矩阵15/21，第16个run训练中。项目分区可用空间约2.7 GiB；项目训练目录小于该分区总占用增量，未清理其他数据。待全矩阵冻结前再核算evaluation/stress输入bank和输出的空间需求；sealed cohorts尚未读取。

# 2026-12-29 10:46:49 CST L6第十六run 5k检查点与空间

第16个run已到5,000并保存checkpoint；矩阵15/21。项目分区当前余量约8.0 GiB，未清理历史数据或其他项目文件。评价启动前需按冻结cohort输入bank及输出路径再核算空间。

# 2026-12-29 15:11:12 CST L6第十六run审计与队列

第16个run通过独立闭合审计；矩阵17/21，第18个run在训练。项目分区可用空间约6.9 GiB，当前没有安全清理候选。未触碰历史数据和结果。

# 2026-12-29 20:54:19 CST L6第十八run第二次恢复

会话终止时checkpoint9000、日志9100；额外日志副本已保留。恢复前环境、源码和checkpoint hash匹配，训练及新watcher已重启。项目分区余量约5.7 GiB；未清理任何历史/未知文件。旧watcher因连续60分钟日志无变化退出，新的watcher使用独立日志文件。

# 2026-12-29 21:13:57 CST L6第十八run恢复后半程

run18恢复后达到10,000步并保存checkpoint。矩阵17/21；分区余量约5.7 GiB。本阶段没有清理文件；后续按预登记封存顺序执行，不访问test。


# 2026-12-29 21:23:17 CST L6第十八run继续训练

run18训练日志与耐久checkpoint均达到10,500/20,000，最近诊断有限。矩阵17/21；分区余量约5.8 GiB。本阶段未清理文件，evaluation、stress与project test仍封存。


# 2026-12-29 21:30:14 CST L6第十八run继续训练

run18训练日志与耐久checkpoint均达到11,000/20,000，最近诊断有限。矩阵17/21；分区余量约5.8 GiB。本阶段未清理文件，evaluation、stress与project test仍封存。


# 2026-12-29 21:48:59 CST L6第十八run再次恢复

runner会话第二次以code143退出，来源未确认；耐久checkpoint为11,000，日志曾到11,400。未checkpoint日志SHA256副本已写入run目录；活动日志回齐checkpoint后，detached runner通过环境、源码、配置和恢复状态核验并重启。项目分区余量5.7 GiB；未清理文件，sealed cohorts继续关闭。


# 2026-12-29 22:06:02 CST L6第十八run恢复进度

detached runner已达到11,500/20,000，活动日志与durable checkpoint同步；11,100–11,400中断日志留存。恢复启动时有两个D2A Python计算进程同时占用GPU；L6数据bank准备阶段约11分钟后开始写入训练step，GPU共享可能降低吞吐。项目分区余量约5.7 GiB；未清理文件，sealed cohorts继续关闭。


# 2026-12-29 22:14:51 CST L6第十八run继续训练

run18活动日志到12,700，耐久checkpoint到12,500；checkpoint哈希闭合，最近训练诊断有限。恢复阶段曾观察到同机D2A GPU负载，可能影响吞吐。项目分区余量约5.7 GiB；未清理文件，sealed cohorts继续关闭。


# 2026-12-29 22:17:45 CST L6第十八run继续训练

run18活动日志到13,100，durable checkpoint到13,000；checkpoint SHA闭合，最近loss与gradient norm有限。11,100–11,400未checkpoint日志已归档。项目分区余量约5.7 GiB；未清理文件，sealed cohorts继续关闭。


# 2026-12-29 22:21:08 CST L6第十八run继续训练

run18活动日志到13,600，durable checkpoint到13,500；checkpoint SHA闭合，最近loss与gradient norm有限。11,100–11,400未checkpoint日志已归档。项目分区余量约5.7 GiB；未清理文件，sealed cohorts继续关闭。


# 2026-12-29 22:24:18 CST L6第十八run继续训练

run18活动日志到14,100，durable checkpoint到14,000；checkpoint SHA闭合，最近loss与gradient norm有限。11,100–11,400未checkpoint日志已归档。项目分区余量约5.7 GiB；未清理文件，sealed cohorts继续关闭。


# 2026-12-29 22:27:52 CST L6第十八run继续训练

run18活动日志到14,600，durable checkpoint到14,500；checkpoint SHA闭合，最近loss与gradient norm有限。11,100–11,400未checkpoint日志已归档。项目分区余量约5.7 GiB；未清理文件，sealed cohorts继续关闭。


# 2026-12-29 22:31:01 CST L6第十八run继续训练

run18活动日志到15,100，durable checkpoint到15,000；checkpoint SHA闭合，最近loss与gradient norm有限。11,100–11,400未checkpoint日志已归档。项目分区余量约5.7 GiB；未清理文件，sealed cohorts继续关闭。


# 2026-12-29 22:33:18 CST L6第十八run继续训练

run18活动日志与durable checkpoint均到15,500；checkpoint SHA闭合，最近loss与gradient norm有限。11,100–11,400未checkpoint日志已归档。项目分区余量约5.7 GiB；未清理文件，sealed cohorts继续关闭。


# 2026-12-29 22:36:30 CST L6第十八run继续训练

run18活动日志与durable checkpoint均到16,000；checkpoint SHA闭合，最近loss与gradient norm有限。11,100–11,400未checkpoint日志已归档。项目分区余量约5.7 GiB；未清理文件，sealed cohorts继续关闭。


# 2026-12-29 22:40:00 CST L6第十八run继续训练

run18活动日志到16,600，durable checkpoint到16,500；checkpoint SHA闭合，最近loss与gradient norm有限。11,100–11,400未checkpoint日志已归档。项目分区余量约5.7 GiB；未清理文件，sealed cohorts继续关闭。

# 2026-12-29 22:43:03 CST L6第十八run继续训练

run18活动日志到17,100，durable checkpoint到17,000；checkpoint SHA闭合，最近loss与gradient norm有限。11,100–11,400未checkpoint日志已归档。项目分区余量约5.7 GiB；未清理文件，sealed cohorts继续关闭。

# 2026-12-29 22:52:02 CST L6第十八run继续训练

run18活动日志到18,600，durable checkpoint到18,500；checkpoint SHA闭合，最近loss与gradient norm有限。11,100–11,400未checkpoint日志已归档。项目分区余量约5.7 GiB；未清理文件，sealed cohorts继续关闭。

# 2026-12-29 22:55:15 CST L6第十八run接近完成

run18训练日志与durable checkpoint均到19,000/20,000；checkpoint SHA闭合，最近loss与gradient norm有限。此前11,100–11,400未checkpoint日志已归档。项目分区余量约5.7 GiB；未清理文件，sealed cohorts继续关闭。

# 2026-12-29 22:59:11 CST L6第十八run接近完成

run18训练日志与durable checkpoint均到19,500/20,000；checkpoint SHA闭合，最近loss与gradient norm有限。此前11,100–11,400未checkpoint日志已归档。项目分区余量约5.7 GiB；未清理文件，sealed cohorts继续关闭。


# 2026-12-29 23:11:48 CST L6运行与空间风险快照

run18已完成并通过单run独立checkpoint闭合审计；run19仍活动，矩阵18/21。此前两次code143停止来源未确认，因此继续保留未checkpoint日志备份并依赖耐久checkpoint恢复。项目分区余量约5.6 GiB；本轮未清理任何实验、数据或缓存。evaluation、stress和project test保持关闭，避免训练中误读。


# 2026-12-29 23:22:55 CST L6第十九run进度与空间快照

run19活动日志到1500步（manifest 1500步），最新loss/gradient norm有限；run18独立审计已PASS。项目分区可用空间约5.6 GiB，本轮未清理任何实验、数据或缓存。旧code143停止来源仍未确认，相关日志副本保留。


# 2026-12-30 02:12:00 CST L6第二十run进程可见性与资源快照

普通沙箱未能查看主机runner，提权核验确认PID 921667仍活动；run20日志到4000、durable checkpoint到4000步。额外日志快照SHA256 `413390f61f255ecf228b10d28dc37a3f417b6bead07c3a2576677a698ebb7b92`为活动日志精确前缀，仅作过程证据，未用于恢复。CUDA仍可见；02:05:50 CST快照为RTX 3050 Laptop、利用率100%、可用显存约1.8 GiB，L6进程占用约950 MiB；项目分区余量约5.6 GiB。没有清理文件。旧code143停止来源仍未确认；evaluation/stress/test继续封存。

# 2026-12-30 07:18 CST L6 evaluation/stress资源快照

全矩阵通过独立审计并冻结后，唯一evaluation/stress watcher正在顺序处理42个method/seed/cohort bundle。项目分区余量约4.8 GiB；sealed输入数组约200 MiB已生成，当前评价CSV约4.1 MiB，尚未发现可安全清理且属于本任务的临时文件。RTX 3050 Laptop仍与另一个项目进程共享显存；不干预其他项目，不并行启动评价。project test flags保持false。
