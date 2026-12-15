# Phase K 独立含噪目标监督报告

日期：2026-12-11
状态：标量理论模拟已完成；图像网络训练、Screen 和适用边界判定待完成。

## 1. 问题与假设

模型只接收含噪低分辨率 SAR 输入 `Y`，训练目标可为独立 noisy HR 参考 `R=X×N₂`。核心假设是 `E[N₂|X,Y]=1`；对 Gamma(shape=`L_R`, rate=`L_R`) 参考噪声，其条件方差为 `1/L_R`。若该条件均值假设成立，MSE 的条件最优预测仍是 `X`：

`E[(f−R)²|X,Y] = (f−X)² + X²/L_R`。

这只证明总体风险的最优解和梯度期望，不保证有限数据、有限更新、有限网络容量或模型失配条件下性能等同。L1 优化条件中位数，通常不等于 clean intensity 的条件均值。对 Gamma 目标，协议固定的 NLL 是 `L_R × [log(f+ε)+R/(f+ε)]`，其真值处 score 的理论期望为零。

## 2. 已完成的 Monte Carlo

v5 以 `X=0.4`、预测 `f=0.5`，每个 `L_R∈{1,2,4,8}` 抽样250,000次。实测 MSE 梯度均值接近干净目标梯度0.2；单 noisy target 的梯度方差接近 `4X²/L_R`；四份独立 noisy target 取均值后的方差约为单目标的四分之一。noisy L1 梯度均值依次为0.425384、0.424016、0.474344、0.556200，不等于干净 L1 梯度1。Gamma NLL 真值处梯度均值接近0，但方差较大。

完整独立统计记录：[v5 noisy-target Monte Carlo JSON](../../experiments/phase_k_synthetic_20261211_v5/diagnostics/noisy_target_theory_mc.json)；公式、逐 `L_R` 表和相关/偏差数值见[理论报告](PHASE_K_RESTORATION_THEORY.md)。该证据仅适用于标量模拟。

## 3. 冻结的模型矩阵

| 方法 | 监督目标 | 损失 | 状态 |
|---|---|---|---|
| K-B0 | clean HR | L1 | 若训练合同一致，复用 K-A1 |
| K-B1 | clean HR | MSE | 主比较；三配对 seed |
| K-B2 | 独立 noisy HR | L1 | 单 seed 机制探索 |
| K-B3 | 独立 noisy HR | MSE | 主比较；三配对 seed |
| K-B4 | 独立 noisy HR | Gamma NLL，`L_R=4` | 单 seed 机制探索，敏感项用 FP32 |
| K-B5 | 四个独立 noisy HR 的算术均值 | MSE | 单 seed 机制探索 |

六种方法共用 K-A1 direct-HR 网络。B1/B3 使用正式 seed `2026121101–2026121103` 和共同20,000 updates；B2/B4/B5 使用初筛 seed `2026121001` 和10,000 updates。含噪方法的部署式 checkpoint 选择只读取独立 noisy-validation loss；clean Selection 不用于这些方法的部署 checkpoint 选择。

## 4. 适用条件压力与当前状态

v5 的标量模拟已覆盖请求参考噪声相关性 `rho∈{0,0.1,0.3,0.6}`、全局参考强度变化 `delta∈{0,5%,10%,20%}`、10% 像元局部1.2倍变化。相关噪声在边际均值接近真值时，按输入噪声分位计算的条件均值仍可出现显著变化；全局偏差和局部变化也会引入监督偏差。统计数字和边界见[理论报告](PHASE_K_RESTORATION_THEORY.md)。

冻结的网络级鲁棒子集包含：`rho_0p3`、24×24局部目标1.1倍变化、HR 像元水平平移0.5。它们只代表有限机制验证，不是所有压力项的全因子矩阵。固定模型在 Screen-C 的噪声/PSF/强度条件下推理压力，与训练 target 本身被扰动的鲁棒训练，必须分开报告。

目前 Route B 的主比较、探索模型和鲁棒模型尚未完成，Screen 未访问。不能据当前 Monte Carlo 宣称 noisy-target 模型可替代干净监督，也不能外推为真实多时相 SAR 的适用性。算法研究仅限受控 synthetic intensity。


## 5. 2026-12-14 训练补充

K-B2 `noisy_l1` 已完成10,000步，noisy-validation Selection loss 0.1050602328。K-B4 `gamma_nll` 在step1,768固定GradScaler 4,096下梯度溢出；step1,500完整恢复点重放复现step1,768失败。原因是接近损失epsilon的正预测在AMP缩放反向传播中造成非有限梯度。按冻结协议记为`FAIL`，保留原loss/scale，不从部分训练日志推断性能。失败记录：[B4复现诊断](../../experiments/phase_k_synthetic_20261211_v5/diagnostics/k_b4_s2026121001_nonfinite_gradient_20261214/failure_record.json)。后续继续B5与有限鲁棒训练。


K-B5 `multi_noisy_mse` seed `2026121001` 已到step1,000/10,000，noisy-validation Selection loss为0.0082143836，训练继续。此为训练中观察，不能替代共同Screen评价。


K-B5 step2,000 noisy-validation Selection loss为0.0077801149，低于step1,000的0.0082143836；仅作为训练中 checkpoint 选择，不代表Screen表现。


K-B5 step3,000 noisy-validation Selection loss为0.0076611568，优于step2,000的0.0077801149，当前best step为3,000。


K-B5 step4,000 noisy-validation Selection loss为0.0075810800，优于step3,000的0.0076611568，当前best step为4,000。


K-B5 step5,000 noisy-validation Selection loss为0.0075370756，优于step4,000的0.0075810800，当前best step为5,000。


K-B5 step6,000 noisy-validation Selection loss为0.0075053701，当前best仍是step5,000的0.0075370756。


K-B5 step7,000 noisy-validation Selection loss为0.0074866952，当前best仍是step5,000的0.0075370756。


K-B5 `multi_noisy_mse` seed `2026121001` 完成10,000步；noisy-validation best loss为0.0074695756（step10,000），耗时4,929.5秒，峰值allocated/reserved 387.6/446.7 MiB，吞吐2.029 updates/s。checkpoint、日志、源码指纹和test隔离均通过核验。该Selection结果尚不能代替独立Screen比较。


## 2026-12-15 Route B Screen 结论

主比较为 K-B3 noisy-MSE 对 K-B1 clean-MSE，三配对 seed、每 cohort 512 groups。Screen-A 的 PSNR 点差 −0.0171 dB、95% 两层 paired bootstrap CI [−0.0465,+0.0126]；Screen-B 为 +0.0001 dB、CI [−0.0077,+0.0075]。两者均满足冻结 −0.15 dB 非劣界，A/B 的13项护栏均通过。

Screen-C 点差 −0.0604 dB、CI [−0.1617,+0.0386]；因此它没有通过 −0.15 dB 非劣界。冻结的 Route B 只在该 cohort 使用 −0.5 dB catastrophic point floor，点估计高于该线，故总体 gate 按原规则 PASS。应同时报告 Screen-C 的非劣差距，不把总体 PASS 简化成所有 cohort 都通过非劣界。

K-B2 noisy-L1 和 K-B5 四份 noisy-target 均值是单 seed、10,000 updates 的探索比较；不能替代主检验。K-B4 Gamma NLL 在 step 1,768 非有限梯度并按协议 FAIL。Route B 裁决为 CONTINUE_NOISY_SUPERVISION，范围仅限合成 noisy pseudo-target。
