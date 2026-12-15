# Phase K 模型与学习机制设计

日期：2026-12-11
父提交：`d9b62e32679b795f10e2e0cbbd816c569abd9429`
隔离分支：`codex/phase-k-decomposed-joint-restoration`
状态：Phase K v5 已冻结；v4 的 A0 初筛在4081步因动态 FP16 scale 造成的单个输出 bias 非有限梯度而 fail-closed 停止。v5 固定 scaler 后七候选 CUDA batch64 梯度预检全通过，A0 已从新根目录 step 1 启动；Screen 尚未访问。

## v5 AMP 数值修订

v4 训练前协议及 A0 失败 run 保留。A0 在 step4000 保存完整 checkpoint；默认 GradScaler 状态的 scale 已增长至262,144。相同 checkpoint 与 RNG 重放到 step4081 后，只有最终输出卷积 bias 梯度非有限。把失败 run 复制到临时目录并把 scaler 固定为4096，同一步的梯度范数为0.6050705、bias 梯度为−0.2519531，均有限。故障与 scale 相关，不能解释成已验证的模型收敛失败。

协议 v5 SHA256 为 `453ed78dbadc7a28c97006115e1deccf9911c04defd4ee68fcf48d2af5886da4`。所有训练固定 FP16 GradScaler 初始 scale=4096、growth interval=1,000,000，任何非有限 loss/梯度仍按既有合同失败并保留证据。v4 checkpoint 不续接；v5 从独立新根目录 `experiments/phase_k_synthetic_20261211_v5/` 重新开始，训练方法、数据角色、batch、学习率、更新数、Selection 规则、Screen gate 和历史边界不变。52项定向测试通过，七个候选的 CUDA batch64 固定 scale 预检全 PASS。

## v4 训练前修订

v1–v3 协议原件保留。v4 SHA256 为 `7621e241936cedc026bbf173a3ef136eca8d78dd5b71cfb09a554fcdf0899513`，在正式训练和新 Screen 前完成以下冻结：正式 A/B 三个 paired seed 改为 `2026121101–2026121103`，与初筛 seed `2026121001` 分离；checkpoint freeze 必须覆盖正式 A、B1/B3 主比较、B2/B4/B5 探索及三项 B3 鲁棒训练；评价前拒绝重复/缺失的 method-seed-condition 和 group 配对。Route A 的 CSD 对 A1、Route B 的 B3 对 B1，在 Screen-A/B 分别执行同一套13项 Bonferroni 单侧护栏：PSNR/SSIM、RMSE/MAE、绝对平均强度偏差、平坦区残差方差/输出 ENL、边缘幅值误差、亮点像素/峰值/局部积分误差、虚假亮结构率及高频残差能量。每个护栏至少覆盖50组且不少于该 cohort 的10%，不足时按失败处理。Screen-C 保持独立，只执行预登记的 −0.5 dB catastrophic point floor。GPU 小时不设硬上限，54–62小时只作矩阵耗时估计。

## 1. 研究边界

Phase K 在独立受控合成强度域中研究两条互相独立的路线：A 为粗尺度强度与子像元空间结构解耦的 x2 联合恢复；B 为仅用独立含噪伪目标监督的学习机制。它们不替代真实 SAR 数据验证，不改变研究总纲 v1.9、JR6 TE1、历史 confirmation/test 或既有 gate。不得将合成 Gamma 噪声结果解释为真实传感器辐射结论。

路线 A 观测为 `Y = D(H(X)) * N`，`N ~ Gamma(L, rate=L)`，`D` 是 2×2 面积平均；HR 分解同样只针对面积平均：每个 2×2 块 `C=mean(X)`、`P=X/sum(X)`、`X=4*C*P`。训练退化中的 Gaussian PSF 在 `D` 之前，因此 `C` 不是对完整模糊观测的逆解，也不要求预测 `C=Y`。总强度小于冻结阈值 `tau_P` 的块不施加 `P` 辅助损失；零块重建为零，比例 oracle 仅用于有效块。

路线 B 的核心统计条件是 `E[N2 | X,Y]=1`。在此条件下，平方损失的条件风险最小值与 clean-target MSE 一致；绝对损失优化条件中位数，通常不与 clean L1/均值一致。对乘性 Gamma 目标，给定 `L_R` 的 Gamma NLL 对条件均值保持 Fisher 一致性。含噪监督实验只把 noisy target 交给训练损失；clean latent `X` 只由生成器和独立评价器使用。

## 2. 架构

输入 `[B,1,64,64]`，输出 `[B,1,128,128]`。首轮使用 3×3 卷积、32 通道、8 个残差块、残差缩放 0.1 和共享全局跳跃连接；不引入 Transformer/Mamba/扩散作为新机制。

- K-A0：仓库 vendored BasicSR 的标准 EDSR 任务适配实现，32 特征、8 块。它是公开 EDSR 主干的任务适配基线，不等同于 Phase I 的自研 `SSDCNet`。
- K-A1：相同共享主干，4 通道直接输出 2×2 子像元，经 PixelShuffle(2) 重建；与 K-A2 的实测参数量差异需 ≤5%，必要时只调整通道宽度并记录。
- K-A2：共享主干后接粗尺度残差/正值强度头 `C_hat=Softplus(head)+eps`，以及含一次轻量特征交互的四通道结构头 `P_hat=Softmax(logits, dim=channel)`；`X_hat=PixelShuffle(4*C_hat*P_hat)`。顺序固定为 TL、TR、BL、BR。零块输出为零；`C_hat` 不从 Y 硬拷贝。
- K-A3：K-A2 加 `L_C` 与有效块上的 `L_P` 辅助监督；与 K-A2 的像素损失和初始化相同。预设 `C0=(0,0)`、`C1=(0.25,0.02)`、`C2=(0.50,0.05)`，只在 Selection 选权重。
- K-A4：轻量 SAR 单通道 SwinIR-Joint，沿用本地经核验实现/依赖。实测 80,556 参数、单图 AMP 中位延迟约 6.91 ms；batch128 AMP OOM，batch64 通过，按共同 batch64 正式训练。
- K-A5：`SAR noisy LR -> DN -> SR` 两阶段普通 EDSR 级联，输入/目标/退化与 Joint 一致；训练两阶段均只用 train 数据。实测 352,642 参数、单图 AMP 中位延迟约 7.34 ms，batch64 通过。

基础像素损失为 L1。A0/A1/A2 共享同一数据、采样顺序、优化器、更新数及 seed；A1/A2 只允许结构输出方式不同。A3 仅增加预登记辅助项。记录各项未加权/加权损失与梯度范数。

## 3. Route B 监督矩阵

六种方法共享同一普通单通道恢复网络、数据生成条件和优化更新数：B0 clean L1、B1 clean MSE、B2 独立 noisy L1、B3 独立 noisy MSE、B4 noisy Gamma NLL、B5 四份独立 noisy HR 的算术均值配 MSE。B0 与容量匹配的 direct-HR K-A1 只有在架构、seed、数据、训练合同完全相同且 manifest 核验一致时才可复用，否则单独运行。

Gamma NLL 在 FP32 计算 `L_R*(log(X_hat+eps)+R/(X_hat+eps))`，训练/验证冻结 `L_R=4`，并记录预测下限、非有限值和极端损失。无噪声的 latent X 不得用于含噪监督方法的 checkpoint 选择；其部署式选择仅用预先生成的独立 noisy validation 规则，clean Selection 作为分开的 oracle 诊断。

## 4. 合成队列与退化

每个角色使用新命名空间和独立 scene/noise seeds，禁止复用历史 JR6 ID：Train 8192 组、Selection 512 组、Screen-A/B/C 各 512 组。每个队列按八种场景类型均衡抽样：均匀背景、连续纹理、多强度台阶、细线、几何结构、稀疏亮结构、纹理加亮结构、多尺度非平稳背景。每组同时记录类型、动态范围、`L`、源 seed 和生成器版本。

Train 的标准退化冻结为 HR sigma=0.8 的 Gaussian PSF + 2×2 面积平均 + `L∈{1,2,4,8}` 独立单位均值 Gamma 散斑。Screen-A 用同生成器的新场景/噪声；Screen-B 用独立生成器实现的新场景；Screen-C 是预先固定的复合压力集，覆盖 sigma 0.5/1.2、LR 空间相关噪声尺度 0.5/1.0、强度动态范围和结构尺度变化。筛查完成前冻结配置、实现、seed 清单和 manifest；Screen payload 仅在所有 checkpoint 冻结后一次读取。

## 5. 训练及选择规则

先实测 batch 32/64/128、AMP 稳定性、在线生成吞吐、optimizer updates/s、GPU 峰值显存、checkpoint 时间和磁盘余量。v4 A0 在动态 scaler scale 增至262,144后触发单 bias 梯度非有限；固定 scale=4096、growth interval=1,000,000 的同步骤重放有限。v5 七个候选均在正式学习率 `3e-4`、batch64、固定 FP16 scale 下完成 CUDA 梯度/显存预检；SwinIR 在 batch128 的旧预检 OOM，因此所有方法仍统一使用 batch64。初筛 A0/A1/A2/A3-C1/C2/A4/A5 每种 10,000 updates，每 1,000 updates 在固定 Selection 评价；若任一初筛候选在 8k→9k 与 9k→10k 都提升至少 0.05 dB，则所有七个模型统一延长至 20,000。A3 的 C1/C2 权重只用 Selection 选择。正式三 seed 比较包含 A0、A1、Selection-best CSD、A4、A5，使用 `2026121101–2026121103` 三个独立于初筛的 seed；更新数固定 20,000。协议入口为[Phase K v5](../../protocols/phase_k/phase_k_protocol_v5.json)，SHA256：`453ed78dbadc7a28c97006115e1deccf9911c04defd4ee68fcf48d2af5886da4`。

恢复 checkpoint 必须覆盖 model、optimizer、scheduler、AMP scaler、step、配置、最佳 Selection 状态、Python/NumPy/Torch CPU/CUDA RNG、DataLoader/sampler 状态；恢复后与连续运行的小型确定性轨迹做逐项等价核验。训练/验证/Screen 队列固定；缺失、重复或不一致输入 fail-closed。

## 6. Route B 机制与鲁棒性设计

先以已知真值 Monte Carlo 验证 MSE 条件梯度期望、含噪梯度方差、L1 条件中位数差异、Gamma NLL 最优强度和多 noisy target 平均的方差变化。默认独立噪声；压力模拟分别改变输入/参考相关性 `rho∈{0,0.1,0.3,0.6}`、参考强度变化 `delta∈{0,5%,10%,20%}`、全局辐射偏差、局部场景变化、0.25/0.5/1 像元错配和空间相关噪声。统计偏差诊断与固定模型推理退化分开报告；仅对有限、预登记的相关/变化条件训练，避免全因子膨胀。独立 noisy validation 负责部署式选择，clean validation 只用于 oracle。

## 7. 评价及决策

所有方法在相同 clean synthetic Screen 上评价，按 Screen-A/B/C、`L`、场景类型和 seed 分层。至少报告 PSNR、SSIM、RMSE、MAE、平均强度偏差、平坦区残差方差/ENL、残差相关、频带能量、边缘幅值/位置/宽度、细线保持、高频结构、亮点 MAE/峰值/局部积分/虚假结构率。CSD 另报 `E_C`、有效块 `E_P`、HR 误差和真实 C/预测 P、预测 C/真实 P 两种仅诊断 oracle。

CSD Screen 前冻结两条可选成功路径并采用 Holm 控制：相对容量匹配 A1 的 PSNR 提升 ≥0.05 dB，或预登记主要结构误差降低 ≥5%；两条路径均须在 Screen-A/B 分别支持，且满足 v5 的13项 Bonferroni 单侧恢复/结构/辐射/噪声/亮点护栏。Screen-C 独立报告，候选相对基线平均 PSNR 不得低于 −0.5 dB。Route B 核心 noisy-MSE 对同损失 clean-MSE 的 PSNR 非劣界为 −0.15 dB，A/B 均需通过，且满足相同13项护栏和 Screen-C stress floor。Screen 结果不得用于改阈值或挑指标。

## 8. 状态与风险

以上是训练前冻结的执行协议，不代表方法成功。阶段报告将记录实际更新数、各 seed、Screen cohort 和未执行项。没有合格真实 SAR 训练数据时，K1–K7 合成研究仍继续；K8 只报告来源、代码与许可核验，不启动无资格真实训练。

## 9. 独立构建审查后的冻结裁决

- Route B 的单份 HR 参考严格生成 `R=X*N_R`，`N_R~Gamma(L_R, rate=L_R)`，首轮统一 `L_R=4`；其随机流与输入 LR 噪声独立。B5 使用四个独立 `N_R` 的逐像素算术平均。rho 压力由 `N_R=alpha*N_input+(1-alpha)*N_independent` 构造，`alpha=rho/(rho+sqrt(1-rho^2))`，使同方差独立 Gamma 分量组合的理论 Pearson 相关为指定 rho；同时实测相关并标记混合噪声不再是 Gamma 分布。
- A 生成器用固定 seed namespace 的 NumPy/SciPy 空间场，B 生成器使用独立 seed namespace、二维 Fourier 频带场与解析几何栅格化，不共享纹理或几何绘制 helper；两者共用 128×128 网格、场景类别及 `[0,1]` 强度域合同。八类分别为均匀缓变背景、连续纹理、多级阶跃、0.5–2 HR 像素细线、圆/椭圆/矩形几何、稀疏高斯亮点、纹理叠加亮点、多尺度非平稳场。幅度由预登记的固定全局变换和 `[0,1]` clip 控制，禁止逐图 min–max；保留真实生成的零值/暗区。Screen-B 的独立性来自不同生成算法与新场景/噪声 seed，不宣称代表真实传感器域。
- 结构比例有效掩膜固定为 `sum(block)>tau_P`，`tau_P=1e-4`（单位为 `[0,1]` 强度块总和）。`L_C` 是所有 coarse block 的平均绝对误差；`L_P` 是所有有效 block 的四类交叉熵总和除以有效 block 数，空 mask 时定义为 0 并报告有效率。概率对数计算使用 FP32 与下限 `1e-8`。
- CSD 主要结构误差选 `edge_amplitude_mae`：固定 Scharr 梯度，参考与预测各自在 interior 边缘幅值的第 90 百分位取边缘像素，以最近邻匹配处梯度模长绝对误差求均值；实现固定为 Phase I 已审查诊断定义的 Phase K 本地等价实现。失效/无边缘返回不可判定，不能作为改善证据。
- A 路线 Screen-A 与 Screen-B 分别作独立结论，Screen-C 是压力护栏。每个 A/B/C 均按独立 scene group 配对；A/B 主统计使用预登记的两层 paired bootstrap（先重采样 3 个配对 seed，再重采样 group，10,000 次），对 PSNR/结构两条路径及 A/B 两 cohort 的 4 个主检验使用单侧 Holm 校正 p 值控制族错误率 0.05，并要求对应单侧 95% 配对区间下界高于 0。PSNR 路径要求点估计 `ΔPSNR>=0.05 dB` 且调整后 95% CI 下界大于 0；结构路径要求 `edge_amplitude_mae` 相对下降点估计 `>=5%` 且调整后区间支持改善。两条路径以外的 PSNR 非劣界为 `-0.15 dB`；Screen-B 点估计不得低于 `-0.50 dB`，Screen-C 只作独立压力护栏并披露，不合并到 A/B。缺失指标不能通过 gate。
- Route B 的主比较固定为 noisy-MSE B3 对 clean-MSE B1，至少三个全新配对 seed。clean synthetic Screen 上按 group/seed 两层 paired bootstrap 10,000 次，PSNR 非劣界 `-0.15 dB`，要求单侧 95% 区间下界高于该界；报告 point estimate、区间及其他护栏。B2/B4/B5 与同损失/相应 clean comparator 的分析明确为次要机制比较，不替代主检验。
- K-A2 特征交互固定为：coarse branch 3×3 `32→16` + ReLU，再用 1×1 `16→1` 输出 `C_hat`；structure branch 将 32 通道共享特征与 16 通道 coarse feature 拼接，经 1×1 `48→32` + ReLU、3×3 `32→4` 输出 logits。最终概率与重建均在 FP32 计算后按网络 dtype 返回。只允许通过 A1 宽度搜索满足参数量 ≤5% 差异，不改变深度或输出损失。

路线 B 六个监督臂统一使用 K-A1 `direct_hr` 正值直接重建网络（同一初始化架构、Softplus 输出、相同参数量）；因此 B0 只在 seed、数据、步数、batch、优化器、选择协议均匹配时可复用 A1。按 noisy target 与输入的目标相关系数构造 HR 参考散斑前，将 LR 输入散斑最近邻扩展到 HR；再与独立 HR Gamma 样本作非负线性混合，混合权重按两分量实测方差求解，使目标 Pearson rho 可控。相关分支按每 draw 单独记录经验 rho；rho>0 的 mixture 不视为 Gamma 分布。
