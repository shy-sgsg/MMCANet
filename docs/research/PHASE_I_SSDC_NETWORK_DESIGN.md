# Phase I SSDC-Net 结构设计与筛查结论

## 研究定位

SSDC-Net（Structure–Speckle Decoupled Collaborative Network）在本阶段是待检验的结构候选，不是已验证的“解耦”机制。设计依据是 I0 观察到的边缘幅值降低、高频结构相关较低与亮结构幅值衰减；I2 的损失结果尚未通过独立复核，因此结构筛查使用普通 L1，未把未经确认的损失模块并入网络。

## 已实现候选

模型实现在 [`phase_i_models.py`](../../experiments/phase_i_structure_speckle_20261202_code/phase_i_models.py)。主体计算保留在 LR 特征域，输出使用 ×2 PixelShuffle 和全局插值残差。小规模筛查固定 32 通道、8 个残差块、7,000 updates、单 seed `20261206`；四种方法在相同 512 组 Screen 和三份固定噪声上评价。

| 候选 | 实际实现 | 参数量 | PSNR L1 / L4（dB） |
|---|---|---:|---:|
| C0 | 普通 EDSR 残差容量基线 | 194,817 | 29.134 / 32.492 |
| C1 | 多尺度深度可分离卷积及膨胀卷积分支 | 195,034 | 28.312 / 31.599 |
| C2 | 多尺度结构分支、局部均值/方差/CV 特征的散斑分支及可学习融合 | 192,934 | 25.896 / 29.512 |
| C3 | C2 结构加 oracle `log L` 条件调制 | 193,231 | 26.185 / 29.014 |

代码中 C3 是使用已知合成 looks 的 oracle 屏幕条件，不是部署可用的盲条件模型。可推理的 N4 估计器后来接入 N3 并完成同一 Screen 的描述性评价，结果见[噪声条件报告](PHASE_I_NOISE_CONDITIONED_RESTORATION.md)；这不追溯改变 C3 定义，也不构成独立确认。

## 屏幕结果

相对 C0，C1 的 PSNR 在 L1/L4 分别低 0.822/0.894 dB；C2 低 3.238/2.980 dB；C3 低 2.950/3.478 dB。C1、C2、C3 的边缘和亮点指标也没有形成一致改善。每模型一个训练 seed、7,000 updates，Screen 参与筛选；配对 bootstrap 只反映 512 个已用场景组，不能给出 seed 层不确定性或架构因果结论。部分候选可能仍受短训练影响。

这些观察不支持当前多尺度/双分支/条件结构优于简单残差基线，故不晋级完整 SSDC 候选，也不训练 C4。双分支设计可被后续新协议重新检验，但不能仅凭本轮单 seed 差值宣告该机制普遍无效。

## 未实现或未主张的设计

- 未训练 10–50 万参数范围内的多档网络规模；只保留一个约 19 万参数筛查点。
- 未实现 C4，因为 I2/I3 的候选没有通过独立晋级条件。
- 未执行 Gamma 观测似然训练；没有将显示域 PNG 结果称为观测物理一致性。
- 未访问 test 或历史受保护图像、checkpoint、张量载荷；本会话 Phase H 文本搜索披露见[访问记录](PHASE_I_ACCESS_DISCLOSURE.md)。

## 复现证据

训练配置位于 `configs/phase_i/i4_v1/`，评价协议位于 `protocols/mmcanet_phase_i/phase_i_i4_*`，组级结果与 bootstrap 位于 [`i4_screen_analysis_v1`](../../experiments/phase_i_structure_speckle_20261202_run02/runs/i4_screen_analysis_v1/)。完整基线比较见[Phase I 基线与消融结果](PHASE_I_BASELINE_AND_ABLATION_RESULTS.md)。权重保留在本地唯一 run 目录，未提交 Git。
