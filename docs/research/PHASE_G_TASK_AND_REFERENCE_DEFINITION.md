# Phase G 任务、参考与数据资格

**版本：** v1.0  
**冻结日期：** 2026-12-01  
**阶段状态：** Task A 受控合成；Task B 新增 run 未解锁；Task C 参考资格开放。

## 研究任务

### Task A：已知参考受控合成强度恢复

- 参考 `x` 是程序生成且可逐像素获得的 HR 归一化反射率样本；不来自 SAR 传感器数据。
- 退化顺序固定为：反射率 `x` → 固定 5×5 可分离 Gaussian PSF（`σ=0.65`，核归一化）并采用 `reflect` 边界 → 2×2 area mean 下采样得到 `z` → 乘性强度扰动 `y=z*n`。
- `n ~ Gamma(shape=L, rate=L)`，均值 1、方差 `1/L`。主条件 `L=4`，压力条件 `L=1`。噪声作用于非负强度表示。`y` 不截到 `[0,1]`，避免改变声明的噪声统计；每种方法须接受同一输入 tensor。
- `x` 保持 `[0.02,0.98]`，`z` 非负。所有图像尺寸 64×64 HR、32×32 LR，倍率 ×2；评价不做输出 resize、逐样本拉伸或方法专属后处理。
- 该任务是已知参考下的受控合成强度模型。它不代表复数 SLC、真实 SAR 脉冲压缩/成像算子、定标幅度/功率或传感器真实视数；`L` 是设计参数，不是由数据估计的 ENL。

## 固定场景组

按 `splitmix64("phase-g-task-a-v1" || group_id)` 派生的确定性场景种子生成场景；内容类型循环均衡，不按模型结果更换种子。

| 角色 | 独立场景组 | 允许用途 |
|---|---:|---|
| train | 512 | 参数拟合；仅包含预登记的训练退化实现 |
| selection | 64 | 以组等权 PSNR 选择 checkpoint；同一组的条件结果不作最终筛选统计 |
| diagnostic | 64 | 冻结基线后定位误差；可用于提出一个 M3，不可进入其晋级区间 |
| screen | 128 | 候选冻结后一次性打开；只支持单 seed 探索性观察 |

四个角色按 group_id 完全互斥。每组固定一个 HR `x` 和每个噪声等级的一个 `y` realization；所有方法共享这份输入。manifest 记录组 seed、场景类型、`x/z/y` 数组的 SHA-256 和退化版本。

## 参考派生 ROI 与评价

- 推理只接收 SAR LR `y`；reference mask 不馈入模型。
- mask 在 HR reference 上生成：亮点为组内前 1% 强度；背景为低于 reference 中位数；边缘为固定 Scharr 梯度超过 reference 非零梯度第 75 百分位；平坦区域为 7×7 局部方差低于全图第 25 百分位且避开 2 像素边界。具体实现、阈值和 known-case 测试在评价器中冻结。
- 主指标：全图 PSNR（data range 1）。辅指标：RMSE、MAE、局部 SSIM、边缘相关/强度比、平坦区误差、亮点均值偏差、背景 MAE。所有方法使用同一 masks、边界与实现。
- 统计单位是独立场景组。报告逐组配对差、均值/中位数/标准差、10,000 次 percentile bootstrap 95% CI、每组分布和 L=1 护栏。图像数不冒充独立样本数。

## Task B 资格审计

- AllClear Phase F 已将 250 train 组、40 checkpoint-selection 组和 160 F5 screen 组全部分配并实际用于对应角色；160 screen 不能重新作为选模集。AllClear 的 SAR HR 是 noisy pseudo-target，AllClear Optical utility 结论还受 C2 gate 约束。
- SARptical Phase D pilot 的训练/开发已用于历史选择，development 仅 8 个来源组，不能作为新独立 confirmation。不得读取其 confirmation/test 载荷。
- 因此本阶段不启动新增 Task B 训练或评价；只引用已报告、已核验且明确限定的历史观察。若未来出现未使用的合格来源组，须先提交新的来源/许可/配准/任务清单，并独立冻结协议。

## Task C 资格审计

当前仓库没有本阶段可用的、独立噪声假设与分辨率均经核验的低散斑 SAR 参考。多时相均值、平滑图和 noisy pseudo-target 均不能自动称作 clean reference。保持开放问题；不为解除该状态而读取受保护数据或扩大下载范围。

## 保护条件

所有 Phase G 新 manifest 必须设置 `test_set_accessed=false`、`test_set_used=false`；confirmation/test 载荷与指标不可读取。C2 v2 仍为 `UNJUDGED`，C3-B 仍关闭；本 Task A screen 不解锁光学条件训练。历史 gate、B1 系列及 Phase F 结果状态保持原样。
