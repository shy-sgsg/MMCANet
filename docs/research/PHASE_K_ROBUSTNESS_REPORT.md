# Phase K 噪声相关与目标变化鲁棒性报告

日期：2026-12-11
状态：标量偏差模拟已完成；训练目标扰动模型和固定模型 Screen 压力测试待完成。

## 1. 两种不同的鲁棒性问题

Phase K 分开检验两件事：

1. **训练目标鲁棒性：** 独立含噪 HR target 与输入噪声相关、发生强度变化、局部变化或空间错配时，监督信号偏差如何改变训练。
2. **推理退化鲁棒性：** 固定训练出的 checkpoint 面对不同 PSF、输入空间相关噪声、强度尺度和结构尺度时性能如何变化。

二者使用不同数据和统计条目，不可把固定模型的 Screen-C 推理压力解释为模型曾在该压力下训练，也不可把 noisy target 的统计无偏条件等同为真实数据稳定。

## 2. 统计模拟证据

v5 的标量模拟固定 `X=0.4`、参考 looks=4，每条件250,000次。独立噪声、无变化时，参考均值/真值约为1.0012，按输入噪声十分位分组的条件目标均值比跨度为0.0052。请求噪声相关系数0.1、0.3、0.6时，实测相关约0.100、0.298、0.599；条件均值比跨度约0.164、0.406、0.736。边际均值接近无偏并不足以保证 `E[R|X,Y]=X`。

独立参考加入全局强度偏差+5%、+10%、+20%时，目标均值比约为1.0495、1.1018、1.1998。10%像素被改为1.2倍的局部变化条件下，均值比约为1.0186，条件均值比跨度约0.0085。这些值只属于当前合成设定，不能直接用作真实 SAR 的门槛或允许误差。

逐条件结果见[v5 Monte Carlo 记录](../../experiments/phase_k_synthetic_20261211_v5/diagnostics/noisy_target_theory_mc.json)及[恢复理论报告](PHASE_K_RESTORATION_THEORY.md)。

## 3. 冻结的有限网络训练子集

固定 K-A1 direct-HR 网络，采用 noisy-MSE K-B3、初筛 seed `2026121001`、每条件10,000 updates：

| 条件 | 训练 target 改动 | 状态 |
|---|---|---|
| `rho_0p3` | 参考散斑与 LR 输入噪声相关，目标相关约0.3 | 排队 |
| `local_10pct` | 24×24局部 tile 的参考强度乘1.1 | 排队 |
| `shift_0p5` | 参考图水平平移0.5个HR像元 | 排队 |

这些运行是有限机制研究，不构成 `rho×delta×shift×spatial-correlation` 全因子。训练 seed、共同目标生成器和选择规则固定见[协议 v5](../../protocols/phase_k/phase_k_protocol_v5.json)。

## 4. 固定模型推理压力条件

Screen-A 为同生成器新场景；Screen-B 使用独立 Fourier/解析场景生成器；Screen-C 单独交替组合 PSF sigma 0.5/1.2、输入相关噪声尺度0.5/1.0、强度尺度0.6/1.4及结构尺度0.75/1.25。Screen-A/B/C 不合并成单一平均数；Screen-C 只用于冻结的 catastrophic point guardrail。

所有训练及鲁棒 checkpoint 冻结、source/evaluator hash 记录、方法/seed/group 覆盖完整核验后，Screen-A/B/C 只打开一次。当前 Screen payload 未读取；所有模型压力结果仍未运行。未通过护栏或缺覆盖时按协议 fail-closed，不再打开第二次。

## 5. 当前结论边界

当前只有已知真值标量偏差模拟，未得到含噪目标网络在干净 Screen 上的性能差，也未验证相关/变化训练是否提升真实 SAR 适用性。没有依据作真实 SAR 稳健、时间序列稳定或辐射不变主张。阶段后续若缺真实数据权限，仍只能给出合成机制边界。


## 2026-12-15 训练扰动与固定模型 Screen

完成三个预登记的单 seed noisy-MSE 目标扰动 run：参考噪声与 LR 输入相关 rho=0.3、局部10% tile 强度改变、HR 参考水平错位0.5像素；每条10,000 updates，Selection 仅用 noisy-validation。共同 Screen 描述均值依次为：

| 条件 | Screen-A PSNR | Screen-B PSNR | Screen-C PSNR |
|---|---:|---:|---:|
| rho=0.3 | 26.0224 | 25.2618 | 26.5172 |
| 局部10%变化 | 29.2365 | 27.1233 | 28.6141 |
| 0.5 px错位 | 29.1618 | 27.0936 | 28.5649 |

rho=0.3 条件出现明显低分。其余两项亦低于 K-B3 三 seed 主矩阵的 Screen-A/B均值，但训练 seed 数、更新数与目标改变不同；表格是机制诊断，不是配对多 seed 因果结论，也不能外推真实时序 SAR。

固定恢复模型在 Screen-C 的推理压力与上述训练 target 扰动分开。noisy-MSE 主路线在 Screen-C 的 PSNR 非劣区间下界未达到 −0.15 dB，但按冻结 −0.5 dB catastrophic point floor 通过。新的 Screen 只能在新版本协议下另行开展，不能重开本阶段评价。
