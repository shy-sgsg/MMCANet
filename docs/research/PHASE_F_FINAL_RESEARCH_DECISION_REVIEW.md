# F 阶段最终研究决策审查

**日期：** 2026-11-30  
**总纲：** v1.8（未修改）  
**数据边界：** 本轮仅使用 AllClear 官方 train/validation 中按 F2 冻结的 train 与 development 角色；未访问 AllClear confirmation/test、C1 v2 confirmation/test 或 Optical confirmation/test。项目历史 C1 confirmation 曾被访问这一累计事实保持不变。  
**结论用途：** 当前阶段决策与下一方案约束；不构成论文投稿结论。

## 总体决定

F0–F8 工作包均完成。AllClear 通过本轮受控表示域 ×2 screen 的数据合同，确定性 M0/M1/M2 训练与 160 组 F5 评价已实际完成。匹配 Optical 相对 SAR-only 的 PSNR 增益未达到预冻结门槛，故本轮不支持进一步宣称 Optical 效用，不晋级 C3-B；C2 v2 仍为 `UNJUDGED`。

当前 Flow/DDIM 配置停止。F1 已提供强数值失稳机制证据，但没有验证有效修复；结合 C3-A、Phase D、Phase E 多项配置级负结果，现阶段不追加生成模型训练。AllClear 与历史 C1 的地理 footprint crosswalk 仍未知；AllClear 目标是 noisy SAR pseudo-target，不是 clean SAR 真值。

## F5/F6 实现复核

复核指出原 F5/F6 evaluator 对 checkpoint 选择和输入配对的拒绝检查不足。现已补充F5 `best.pt`/`epoch==best_epoch`校验、F6输入清单SHA-256及逐组 `sample_id` 对齐检查，并为两份结果加入Git基线、dirty状态和执行脚本SHA-256。相同输入、权重和冻结协议下，F5复核run04的1,280个条件-样本对、11项数值指标与run03完全一致，最大绝对差为0；F6复核run05的160组相关结果和残差统计与run04一致。门槛及阶段决定不变。测试覆盖新增拒绝条件；GPU复核无OOM。详细运行指纹及摘要见[实验登记](EXPERIMENT_REGISTRY.md)和F5/F6协议记录。

## 跨阶段证据账本

| 证据类别 | 结论 | 可支持的范围 |
|---|---|---|
| **事实** | F2 冻结清单为 1,000 train 对/250 ROI 组、200 development 对/200 ROI 组；其中 40 组作 checkpoint selection、160 组作 screen。F3 全量载荷与固定输入合同通过；F4 M0/M1/M2 各训练 30 epoch | AllClear 的本轮固定样本、配置、seed 与合同 |
| **观察** | F5 Matched−M1 ΔPSNR +0.03069 dB，95% CI [+0.02506,+0.03560]；未达到预冻结 +0.05 dB 门槛，其他 12 项通过 | 单数据来源、单 seed、160 个 development screen 组 |
| **观察** | Matched−Permuted ΔPSNR 均值 +0.05353 dB、95% CI [+0.03799,+0.07128]，但中位数 +0.00066 dB、正向组约 59.4% | 仅本轮错配对照；不支持跨数据集泛化或总体 gate 晋级 |
| **观察** | F6 中 M1 PSNR 与 M2−M1 ΔPSNR 相关 `ρ=−0.393`；M1 残差绝对值 `ρ=+0.421`；残差高频能量比例 `ρ=+0.354`；云影元数据覆盖率 `ρ=−0.216`；实际 Optical 有效率 `ρ=+0.202` | 160 组探索性相关；变量间关联不能证明原因、可预测性或处理效应异质性 |
| **观察** | M2 相对 M1 的残差 MAE 比均值约 0.9983、MSE 比约 0.9930；像素绝对误差改善比例约 49.9%。M2 亮回波区域残差 MAE 均值高于 M1，尽管 F5 预登记 top-1% 均值保持护栏仍通过 | noisy pseudo-target 上的有限表示域评价，须连同正负变化一起报告 |
| **事实/强机制证据** | F1 当前公式复核的 11 项检查通过；小残差尺度与单位噪声不匹配，高噪声时间步误差放大及似然引导后硬裁剪饱和可复核 | 当前 checkpoint/公式的数值机制；不能唯一归因历史 run，因为归档脚本 SHA 不同 |
| **历史观察** | C3-A Flow ΔPSNR −3.0724 dB；SARptical Flow Bridge −2.6412 dB；GT25 DDIM/似然引导分别 −19.2125/−17.4368 dB | 各自冻结配置、数据、seed 和 development；不等价于所有生成方法无效 |
| **开放问题** | AllClear 与历史 C1 footprint 是否重叠；SAR 物理量、辐射定标及跨传感器外推；不同 seed/数据来源下的效用；生成分布价值 | 本轮没有证据回答 |
| **无支持主张** | “Optical 已稳定提升 SAR 恢复”“跨区域泛化成立”“F5 验证了 clean SAR 去斑”“Flow/Diffusion 普遍无效”“本方法达到物理一致性” | 禁止作为事实、贡献或论文结论 |

## 12 个研究问题审查

1. **匹配 Optical 是否通过本轮 SAR-only 增量门槛？** 否。均值 +0.03069 dB 未达 +0.05 dB 阈值；总体状态 `OPTICAL_UTILITY_NOT_SUPPORTED`。
2. **Matched 是否优于同一 M2 checkpoint 的组置换？** 均值与区间为正，但组中位数近零、仅约 59.4% 组为正。只能记作本轮有限的配对特异性观察，不能代替总体效用门槛。
3. **Optical 缺失是否影响模型输出？** 是；matched 相对 missing 的平均 PSNR 差约 +3.475 dB。由于 M2 在 Optical 条件下训练，缺失输入属压力条件，不能解释为 Optical 相对 M1 的稳健收益。
4. **固定 ±4 HR 像素错位下会怎样？** matched 相对水平/垂直错位的平均 PSNR 差约 +0.0529/+0.0601 dB。结果只适用于本轮固定平移压力，不建立可靠错配检测或回退能力。
5. **主要结构护栏是否通过？** F5 的 SSIM、EPI correlation 与边缘强度规则均通过；平均结构增量较小。Bicubic 与 SwinIR M0 均低于本轮 EDSR M1，但此处仍是单 seed screen。
6. **亮回波是否保持？** F5 top-1% 均值保持率约 0.9613（M1 约 0.9659），通过冻结阈值但略低；F6 M2 亮区残差 MAE 高于 M1，须保留为限制。
7. **SAR 观测一致性或物理一致性是否验证？** 否。这里用固定 AvgPool2 构造 LR 和 noisy HR pseudo-target，在归一化 8-bit 表示域评价；不代表已核验的辐射观测模型。
8. **F6 是否发现可迁移的 Optical 机制？** 未发现可作此结论的证据。改进与 Optical 边缘相关的区间跨零；其余相关均为同一屏幕内的探索性共变。
9. **F6 的 Spearman `ρ=1` 是否支持解释假设？** 否。M2 MSE 降低率是 ΔPSNR 的严格单调变换，属于重复表达，不是独立解释变量。
10. **当前 Flow/DDIM 是否值得继续训练？** 否。多个冻结配置为负，F1 的机制诊断还没有通过任何修复实验证明改进；停止当前生成配置。
11. **C2 v2 或 C3-B 是否晋级？** 否。F5 使用另一数据集与新探索 screen，不改 C2 v2 原 gate；C3-B 正式训练不在本次授权范围，且本轮效用 gate 未通过。
12. **下一项可执行工作是什么？** 先建立来源、footprint、配对、目标和许可均可核验的新 development 数据协议，再冻结 SAR-only 基线和评估门槛。任何 C3-B 训练计划须另行审查和授权；生成训练须另有新证据与预算依据。

## 资源、数据和验证

- GPU：NVIDIA GeForce RTX 3050 Laptop GPU，4 GiB；F4 三模型均完成训练且无 OOM。F5 八条件、160 组推理耗时 115.73 秒，峰值分配 232,423,424 字节、峰值保留 438,304,768 字节。
- 外置卷：F3 选定影像、固定输入、checkpoint、训练日志、F5 预测与 F6 图表仍保留；最新可用空间约 74 GiB。`/tmp` 约 5.8 GiB。
- F5 最终 manifest SHA-256：`9657bce89ddd9e7d8a2f08f2abe4ff661fb9354fd4fa581e100eae522f06ea76`。
- F6 最终摘要 SHA-256：`1e61116f556fbed1a5129ab4af488f5a4354ab463855405cee666cdcd893bd1e`；中文字体修复后的 VV/VH 图已逐张查看。
- F5/F6 核心单元测试均通过；全部 Phase F Python 入口完成 `py_compile`；F3–F6 run manifest 记录确认/test flags 为 false。适用测试清单与输出详见[实验登记](EXPERIMENT_REGISTRY.md)。
- F3 载荷、F4 checkpoint、F5/F6 预测与运行数据均在外置持久卷，不纳入 Git；工作树内仅提交代码与轻量研究记录。

## 计划状态与下一步

- F0–F8：本轮目标均完成；F5 按冻结 gate 停止，而非成功晋级。
- C2 v2：`UNJUDGED`；历史 C1 confirmation 既往访问状态不变。
- C3-A：保留当前配置已停止的结论；不修改历史 split/gate。
- C3-B：继续关闭；无 Optical confirmation/test 访问或正式 C3-B 训练。
- 生成路线：停止当前 Flow/DDIM；待新数据协议与明确分布级/点估计价值假设后再提案。

## 独立复核提示词

请独立审查本复核及其链接的协议、manifest 和结果，逐项核对：F5 冻结门槛是否按 160 个固定来源组正确计算；Matched−Permuted 与 Matched−M1 是否被区分；F6 的相关性是否被限制为探索观察；`M2 MSE 降低率` 与 ΔPSNR 的代数依赖是否排除在机制论证之外；AllClear noisy SAR pseudo-target 是否被误写成 clean/物理真值；confirmation/test 隔离、C2/C3 gate 和生成训练停止决定是否准确。请指出证据不支持的表述和最小必要修正，不补造结果、不打开受保护载荷，也不建议通过修改阈值挽救本轮结果。
