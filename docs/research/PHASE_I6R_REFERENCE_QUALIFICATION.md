# Phase I6-R 统计参考资格报告

## 定义与方法

使用冻结的 2/5/5 角色，在 DE Africa 线性 VV 域分别对五期作 float64 算术均值，再保存 float32 A/B 参考。只保留 12 期共同 `MASK==1` 且 VV 有限的像素。A/B 与变化阈值只应用一次；A/B 是统计参考候选，不是 clean ground truth。指标操作定义见冻结文件 [`reference_metric_definition_freeze.json`](../../experiments/phase_i6r_deafrica_20261203/reference_metric_definition_freeze.json)。没有修改协议阈值、角色、窗口或数据选择。

## 观测结果

- 每期有效比例 1.0，共同有效比例 1.0（65,536 像素）；有效区域 VV 零值比例均为 0。
- A/B 均值分别 0.10381、0.10529，均值相对差 0.0142；中位数相对差 0.00199。
- A/B 空间相关 0.89471，低于 0.90 门槛。
- A/B 变化掩膜后稳定像素比例 0.98895，通过 0.70 门槛；对称 Sobel 边位置 p95 为 1 px，通过 2 px 门槛。
- 相对 input index 0 的最大相位相关平移 0.0346 px，通过 0.5 px 门槛。报告的逆 peak-to-sidelobe ratio 是启发式不确定度，不是校准置信区间。
- 线性域全时段趋势比例中位数 0.3598、p95 1.0836、最大 3.6062；最大值超过 0.1 门槛，失败。
- 全窗口空间 ENL 诊断的参考/输入比为 1.1208，但该窗口没有独立确认的同质 ROI；因此该值不能验证 ENL 门槛，也不能证明低斑。
- 未计算空间/时间残差相关、亮结构 peak 与 local-integral 误差、edge width 与 gradient 差异；这些 R3/R4 项仍为未测，不能按未失败解读。

## 决定

状态 `NOT_QUALIFIED_FOR_CPU_PILOT`。失败项为时间趋势和 A/B 相关；ENL 门槛因缺少独立同质 ROI 而未测定。CPU pilot 未运行，GPU 为 0 秒。不得依该时序构造任何 clean target 或算法晋级结论。

资格脚本的可复现入口已改为 `scripts/phase_i6r_reference_qualification.py`，并拒绝覆盖既有报告/TIFF。由同一固定 VV/MASK 输入重新运行的规范数值报告为 [`reference_qualification_v3.json`](../../experiments/phase_i6r_deafrica_20261203/reference_qualification_v3.json)，其中包含 24 个输入 TIFF 哈希、A/B 与 stable-mask 三个生成 TIFF 的 SHA-256、大小、shape、dtype 与 NoData 元数据。生成的 v3 文件在独立 `qualification_outputs_v3/` 目录，不覆盖历史 v1/v2。首版 `stable_mask_A_B.tif` 将类别 0 与 nodata tag 混用，文件保留作审计记录；v2 也保留，v3 为新的带哈希产物。
