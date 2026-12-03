# Phase I 结构与辐射保真损失研究

## 问题与设计

I2 以 8,192 组在线 Gamma 散斑训练的 EDSR 为骨干，检验结构、亮点与辐射损失单独及组合能否改善像素 L1 目标。训练使用 seed `20261204`、每个候选 5,000 updates；所有候选在 256 组 Selection 上按 PSNR 选 checkpoint。统计以基础场景组配对，10,000 次 bootstrap；由于只有一个训练 seed 且 Selection 参与 checkpoint/权重选择，以下均是探索性结果。

训练协议 SHA-256：`533d3b0867e2273f0a5c27fe1fa7c42cea7a27c97773b847139e4f4a99117301`。T4 组合协议 SHA-256：`24247746893b63b96acf1c0de16dea189bbfe524d17459c5ffec7e327f7403eb`。Selection 评价协议 SHA-256：`de31a9a7227e0e7fb73aca29c0371d0c373c58511a53bfe8377d9ebd11d41d5f`。分析结果：[`analysis_v4`](../../experiments/phase_i_structure_speckle_20261202_run02/runs/i2_selection_eval_v2/analysis_v4/)。

九个单因素候选包括 edge 权重 0.05/0.1/0.2、bright 权重 0.1/0.2/0.4、radiometric 权重 0.05/0.1/0.2；此外有 T0 像素基线及 edge 0.05 + bright 0.2 组合 T4。比较场景为 L=1/2/4/8，组内先对 look 平均。I2 使用 C1 v2 Selection 组；未访问 Final/test 或 Phase G/H 评价载荷。

## 主要观察

| 候选 | PSNR 相对 T0 | 结构/亮点变化 | 解释 |
|---|---:|---|---|
| TE1：edge=0.05 | +0.2253 dB [0.1617, 0.2957] | edge amplitude MAE −0.00469 [−0.00642, −0.00309]；bright point pixel MAE −0.00571；false-bright 区间跨 0；flat residual −8.73×10⁻⁷ | 该单 seed/Selection 下多个均值指标共同改善；未独立复核，也未完整证明所有护栏通过 |
| TB2：bright=0.20 | +0.00768 dB [0.00098, 0.01438] | bright point pixel MAE −0.000692 [−0.000852, −0.000546]；bright peak error −0.001244；false-bright 区间跨 0；flat residual −1.60×10⁻⁷ | 亮点均值误差小幅改善，PSNR 差值很小；仍仅属 Selection 观察 |
| T4：edge=0.05 + bright=0.20 | −0.01691 dB [−0.02529, −0.00884] | edge amplitude MAE +0.000200；edge width error +0.03023；bright peak error +0.000204；false-bright rate +0.0001105 且区间支持恶化；flat residual −6.19×10⁻⁷ | 组合没有保留 TE1/TB2 的优势，应停止该组合路线 |

候选数较多且共享 Selection，不能从 TE1/TB2 的区间把数据重解释为独立确认，也不能忽略多重比较。其余单因素权重并未提供足以覆盖独立 cohort、seed 与全部结构护栏的证据。T4 的负结果保留，不用手工改动指标或门槛。

## 对 I4 的约束

1. I4 使用普通 L1 训练目标；不把 TE1 或 TB2 包装为“已验证有效损失”，也不构造未经确认的完整 SSDC-Loss C4。
2. 后续若复核 TE1/TB2，须使用新冻结 cohort、至少三个新训练 seed，并预先限定主要假设及结构护栏。
3. I2 使用归一化 8-bit 表示域的合成参考和人工 Gamma 噪声；不支持真实 SAR 辐射保真主张。
4. PSNR/SSIM 与结构指标仅衡量当前已知合成参考下的一致性，不等于真实 SAR clean-reference 恢复。
