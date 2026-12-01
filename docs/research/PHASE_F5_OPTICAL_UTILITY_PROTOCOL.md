# F5 Optical 效用筛查协议

**冻结日期：** 2026-11-30  
**协议状态：** 已冻结并完成 run03；审查后按相同协议复核 run04，逐图数值一致。决策仍为 `OPTICAL_UTILITY_NOT_SUPPORTED`，原因是 Matched−M1 ΔPSNR +0.03069 dB 未达到 +0.05 dB 均值门槛
**前置条件：** F3 全量数据合同通过；F4 M1/M2 训练与 40 组 checkpoint 选择完成

## 评价对象

F5 只使用 F2 冻结的 160 个 `final_screen_evaluation` development 来源组，每组一个固定 SAR–Optical 配对。40 个 `checkpoint_selection` 组在本阶段只能用于 F4 权重选择，不能进入 F5 主统计。confirmation/test 和历史受保护载荷均不访问。

**实现映射记录（2026-11-30，推理前）：** 首次 F5 启动因 evaluator 把 F2 的角色值误写成 `screen_evaluation` 而未通过角色计数；实际冻结值是 `final_screen_evaluation`。该检查发生在载入预测前，未生成预测、逐图指标或评价结果。代码现直接使用冻结 CSV 中的正式标签；不更改样本、角色、阈值或决策门槛。

**执行记录（2026-11-30）：** `run02` 的检查点路径参数误指向不存在的位置，加载前即以 `FileNotFoundError` 退出；未运行推理。该失败及终端记录保留在外置实验目录。随后使用已核实的 F4 checkpoint 在唯一新目录 `f5_optical_utility_run03` 完成正式 F5 推理与评价。

**复核与代码绑定（2026-11-30）：** 代码审查指出原 evaluator 未强制 checkpoint 文件名为 `best.pt`，也未验证其 `epoch` 等于 `best_epoch`。现已加入拒绝检查和回归测试；原 run03 使用的 M0/M1/M2 均为 `best.pt`，记录的 `epoch/best_epoch` 分别为29/29、24/24、29/29。F5 run04 使用相同固定输入（SHA-256 `23d82320a8f4b58d37fb1768fc7e0152580d1932ab0324644fcbde9ea2252d0c`）、checkpoint 和8条件，1,280个条件-样本对的11项数值指标与run03逐项完全一致。run04 manifest SHA-256 `c3ca7f9bb8810d8cb6612cc81d5626834567d5e675d11c433547700c2fa0f1ea`，逐图指标 SHA-256 `b2e29ca1e11d135513d08c354049db46ed8585007c97964283f628e83e9c15d2`，来源组配对差值 SHA-256 `4300ffe2b19f296bccc0e6c9096ffd6b8725a2f29cc053ac9541a55eba96412e`。运行代码记录基线提交 `71dcaadd2418ff683142bbc9fd29e30ab5cae061`、dirty状态及 evaluator SHA-256 `c8a93613a4c4f27350ed508f352e1fd8ec19853ec4ced72de0f80858a748a497`；AllClear confirmation/test 与 C1 v2 受保护载荷 flags 仍为 false。

主指标为每个 2-channel 输出与 noisy HR SAR pseudo-target 的全有效像素 PSNR（data range=1）。同时逐图报告 RMSE/MAE、SSIM、Sobel EPI/edge-strength ratio、top-1% SAR 高回波均值保持与绝对误差、背景误差、输出饱和率，以及 `AvgPool2d(2)` 投影到固定 LR 后的 MAE。逐样本的两极化结果也分别保存；主 PSNR 以两通道联合 MSE 计算。SAR target 是 noisy pseudo-target，指标不解释为 clean SAR 去斑质量。

所有方法共享 SAR 输入、目标、F3 optical-valid评价 mask、文件集合、文件顺序和 evaluator。PSNR 计算不修复尺寸、不拉伸预测。Optical 输入只在 cloud/shadow 无效区置零并携带有效率通道；target 与 SAR 输入保持不变。

同时运行无参数 `Bicubic` 参考：固定LR使用PyTorch双三次插值 `mode="bicubic", align_corners=False` 放大×2，并投影到声明的 `[0,1]` 表示域。其结果用于描述性基线，不进入Optical效用主门槛。

## 同一 M2 checkpoint 下的 Optical 条件

1. **Matched：** 正确配对 RGB 与其有效率通道。
2. **Permuted：** 将 160 个来源组按 `SHA256("20261130" + source_group_id)` 固定排序后循环右移 1 位；图像与供体有效率通道共同置换。该映射是无固定点的来源组置换，不看 target 或预测。
3. **Missing：** RGB 与有效率通道全零。
4. **Misaligned-Horizontal：** RGB 与有效率图在 HR 网格水平向右平移 4 像素（40 m），越界填零并将越界有效率置零；之后才按 F4 固定方式映射到 LR。
5. **Misaligned-Vertical：** 同样向下平移 4 HR 像素（40 m）。

SAR-only M1 与 M0 只需推理一次。上述 Optical 条件均复用同一个 `M2-best` checkpoint。

M0 是辅助架构参照，不进入 Optical 增量效用主门槛。若依照 F4 资源策略记录为 OOM/未完成，F5 仍须运行 Bicubic、M1 和同一个 M2 checkpoint 的五种条件；此时只省略 M0 输出及 M0–M1 描述性比较，不改变160组主效用门槛。报告必须标明 M0 未完成。

## 统计单位与门槛

统计单位为独立 ROI/source group。每组内先聚合样本（本协议每组1个样本），再对 group-level 配对差异做 10,000 次 bootstrap，seed `20261201`，报告均值、中位数、标准差、95% percentile CI、正向组比例及分位数。

将 `ΔSAR = Matched − M1`、`ΔPair = Matched − Permuted`、`ΔMissing = Matched − Missing`、`ΔShift = Matched − Misaligned` 预先定义。探索性继续门槛为：

- `ΔSAR` 组等权 PSNR ≥ +0.05 dB，且 95% CI 下界 > 0；
- `ΔPair` 组等权 PSNR > 0，且 95% CI 下界 > 0；
- 至少 50% 来源组的 `ΔSAR` 为正；任何单一组不贡献全部正向组差值总和的 25% 以上；
- SSIM 相对 M1 的组等权差 ≥ −0.002，且 95% CI 下界 > −0.005；
- EPI correlation 差 ≥ −0.02，edge-strength ratio 相对 M1 下降不超过 5%；
- top-1% 高回波均值保持率相对 M1 至少 0.95；
- LR 投影 MAE 相对 M1 恶化不超过 0.005（归一化域绝对 MAE）；
- 输出范围外像素为零；按评价器记录的近端点饱和比例相对 M1 增加不高于 1 个百分点。

全部阈值在查看 F5 结果前冻结。任一主门槛未通过，不得降低阈值或改选样本。若正向整体门槛未通过但预登记的场景分层显示可复核收益，只能报告为探索观察，不自动触发路线晋级。

## 预登记分层与决策

仅对以下分层作预登记描述：AllClear land-cover metadata 类别（如果冻结 F2/载荷有可核验同一 ROI 标签）、F3 质量筛查中的 cloud+shadow 覆盖率三分位、F1 退化条件（本轮只含 ×2 AvgPool）。如果分层标签未随获准角色清单提供，则该分层记为 unavailable，不访问其他角色或外部影像补齐。

- 所有主门槛通过：`OPTICAL_UTILITY_SCREEN_PASS`，建议下一阶段新协议进行至少三个独立 seed 的确认。
- Matched 优于 M1 但不优于 Permuted：`OPTICAL_PAIR_SPECIFICITY_NOT_SUPPORTED`，停止将结果解释为正确配对增益。
- 未满足主门槛：`OPTICAL_UTILITY_NOT_SUPPORTED` 或按不确定性标为 `INCONCLUSIVE`；不堆叠跨模态模块。
- 数据、训练或运行合同失败：`BLOCKED_BY_CONTRACT`，保存失败证据，只能先修复数据/实现合同。

F5 单 seed、单数据集角色 screen 不能作为多 seed 稳健性、独立 test 或跨地理泛化结论。

## 事后核验勘误（2026-12-01）

原冻结文字把该指标写为“精确落在 Sigmoid 两端”。复核 F5 调用的 F4 `metrics_for_prediction` 实现（`experiments/phase_f4_train_allclear_model.py`）后确认，实际计算的是有效像素中 `prediction <= 1e-5` 或 `prediction >= 1 - 1e-5` 的比例。因此 run03/run04 的指标和对应 1 个百分点护栏应解释为**近端点饱和率**，不是严格相等于 0 或 1 的精确端点率。逐图 CSV 仅保存已计算的比例，精确端点率没有单独计算或保存；本勘误不读取预测数组，也不推定精确端点率。F5 主门槛仍因 ΔPSNR 未达 +0.05 dB 而未通过，历史状态不变。
