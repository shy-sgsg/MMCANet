# Phase K 粗强度与子像元结构分解分析

日期：2026-12-11
状态：恒等式、实现和已知答案测试已完成；模型效果与误差归因待 A 路线 Screen。

## 1. 研究对象

对每个 HR 2×2 子块 `X₁…X₄`，粗尺度强度定义为 `C = (ΣₖXₖ)/4`。若 `ΣₖXₖ>0`，子像元比例 `Pₖ=Xₖ/ΣⱼXⱼ`；于是 `Xₖ=4CPₖ`。CSD-JDSR 使用正值 coarse head 与四类 softmax structure head 产生 `C_hat` 和 `P_hat`，再按固定 TL、TR、BL、BR 顺序重建 HR 输出。

该分解只对 HR 图像的 2×2 面积平均定义成立。输入退化还包括 Gaussian PSF，因此 `C` 不是完整观测逆算，也不施加 `C_hat=Y`。当块总强度不超过 `1e-4` 时，从比例辅助监督中排除；重建始终使用有限值。

## 2. 实现与已知答案证据

- 实现：[phase_k_theory.py](../../scripts/phase_k_theory.py)、[phase_k_models.py](../../scripts/phase_k_models.py)、[phase_k_losses.py](../../scripts/phase_k_losses.py)、[phase_k_metrics.py](../../scripts/phase_k_metrics.py)。
- 测试：[test_phase_k_theory.py](../../tests/test_phase_k_theory.py)、[test_phase_k_models.py](../../tests/test_phase_k_models.py)、[test_phase_k_losses.py](../../tests/test_phase_k_losses.py)、[test_phase_k_metrics.py)。总计52项 Phase K 定向测试通过。
- 已检查：均匀块、单亮点、多亮点、边缘、全零/近零、强度动态范围、子像元排列、面积守恒、反向传播及混合精度相关数值路径。
- 参数量：K-A1 direct-HR 为158,692；K-A2 CSD-JDSR 为164,901；二者相对差3.77%，满足冻结的5%匹配门槛。K-A0 vendored EDSR 适配为194,817。K-A4 为80,556，K-A5 为352,642。以当前模型代码的 CPU 参数计数为准；正式报告还需附 GPU profile 产物。

## 3. 冻结训练比较

| 方法 | 输出/监督 | 目的 | 状态 |
|---|---|---|---|
| K-A1 | 直接预测四个 HR 子像元，L1 | 容量匹配对照 | 初筛运行中 |
| K-A2 | C/P 分解，像素 L1，辅助权重为零 | 隔离输出参数化 | 排队 |
| K-A3-C1 | C/P 分解，`lambda_C=0.25`、`lambda_P=0.02` | 检验粗尺度/结构辅助监督 | 排队 |
| K-A3-C2 | C/P 分解，`lambda_C=0.50`、`lambda_P=0.05` | 检验较强辅助监督 | 排队 |

初筛每候选10,000步、每1,000步读取固定 Selection。若任一候选在8k→9k和9k→10k连续两段各提升至少0.05 dB，则全体统一延长到20,000步。最多一个 CSD 候选进入正式 A 比较。正式阶段需要三配对 seed，并在所有模型冻结后对新 Screen 做一次评价。

## 4. 误差分解诊断与当前结论边界

Screen 中对 CSD 方法报告 coarse MAE/RMSE、有效块比例、structure proportion MAE/交叉熵、HR PSNR，并计算两种仅用于归因的 oracle：真实 C + 预测 P、预测 C + 真实 P。oracle 不作为部署方法排序。

v5 K-A0 已完成初筛10,000步，Selection PSNR 30.8394 dB；该 EDSR 单 seed 数值只用于候选训练选择和收敛判断。K-A1 当前运行，CSD 三个候选尚未训练完。当前没有证据表明 CSD 参数化或辅助项优于直接 HR 预测；也没有独立 Screen 误差归因、结构/亮点护栏或跨生成器结论。

全部固定配置见[Phase K v5 协议](../../protocols/phase_k/phase_k_protocol_v5.json)。算法结果的适用范围限定为受控 `[0,1]` synthetic intensity；不得外推为真实 SAR 物理一致性。


## 2026-12-15 Screen 结论

K-A3-C2 对容量匹配 K-A1 的 Screen-A/B PSNR 平均点差分别为 +0.0382/+0.0495 dB，均未满足预登记 +0.05 dB 点估计条件。三 seed 差值并非同向。Screen-A 有 24/1536、Screen-B 有 6/1536 个 paired seed-group 样本两方法的 edge_amplitude_mae 都按定义返回未定义；冻结 bootstrap fail-closed，primary gate 标记 NOT_EVALUABLE。没有将有限子集或平均 edge 值替代主检验。

Screen-A 的亮峰相对误差护栏失败，Screen-B 护栏通过。Screen-C CSD 相对直接 HR 点差为 −0.0492 dB，高于 −0.5 dB point floor。CSD 不晋级；这不证明面积平均参数化无效，也不支持其有稳定增益。

Screen 全模型按 cohort/场景的均值、CSD coarse/proportion 诊断、oracle 和逐 seed 指标保存在[screen_analysis.json](../../experiments/phase_k_synthetic_20261211_v5/screen_analysis.json)和[逐组 CSV](../../experiments/phase_k_synthetic_20261211_v5/screen_per_group_metrics.csv.gz)。A0/A1/CSD/SwinIR/cascade 的完整比较及参数/延迟见[Phase K 最终报告](PHASE_K_FINAL_RESEARCH_REPORT.md)。
