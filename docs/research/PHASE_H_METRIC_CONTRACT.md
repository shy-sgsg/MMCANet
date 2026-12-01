# Phase H 亮点指标与评价合同

**版本：** phase_h_metric_contract_v1<br>
**冻结日期：** 2026-12-02<br>
**适用范围：** Phase H 已知参考合成归一化强度任务<br>
**机器合同：** [phase_h_metric_contract_v1.json](../../protocols/mmcanet_phase_h/phase_h_metric_contract_v1.json)<br>
**实现：** [phase_h_metrics.py](../../experiments/phase_h_sar_jdsr_20261202/phase_h_metrics.py)<br>
**测试：** [test_phase_h_metrics.py](../../tests/test_phase_h_metrics.py)

## 新指标

三项指标均作用于 reference 派生的高强度像素 ROI。主指标先将每个方法的预测以同一规则 clamp 至 [0, 1]，随后计算：

| 指标 | 公式 | 解释 |
|---|---|---|
| bright_point_signed_mean_bias | mean(pred - reference) | 有符号偏差，方向性描述 |
| bright_point_absolute_mean_bias | abs(mean(pred - reference)) | ROI 平均偏差的绝对值；正负误差可能抵消 |
| bright_point_pixel_mae | mean(abs(pred - reference)) | 逐像素绝对误差均值，不会因正负误差抵消 |

新合同中 pred 指共同 clamp 后预测。相同三项另输出 _preclip 版本，并记录全图与 ROI 内越界比例。参考必须是有限二维图像且位于 [0, 1]；预测与参考尺寸必须相同；mask 必须为同尺寸非空布尔数组。无效输入立即失败，不允许静默 resize、mask 交集或逐图拉伸。

H1 gate 使用 bright_point_absolute_mean_bias 与 bright_point_pixel_mae 的 paired M3−EDSR 95% CI 上界，门槛均为 ≤ +0.01 归一化强度。signed mean bias 只报告，不设双向不明的单侧晋级门槛。+0.01 是本轮预先登记的合成探索容忍限度，不代表真实 SAR 辐射精度。

## ROI 与生成器定义亮点

历史 reference top 1% 掩膜继续保留，但术语统一改为**高强度像素 ROI**：按 reference 稳定排序，取 max(1, ceil(N × 0.01)) 个最高强度像素。它是逐图相对强度掩膜，不是程序生成器记录的散射点真值区域，也不会输入模型。

新生成器对稀疏亮点场景保存真实中心、尺度与强度参数。点支撑诊断使用每个点中心半径 2σ 的圆盘并集；同时报告支撑域 signed/absolute mean bias、pixel MAE、真实中心处误差均值/最大值，以及每个中心周围 7×7 局部 RMSE 的均值。窗口触及边界时仅使用图像内有效像素。该诊断仅适用于具备真实生成参数的场景，作为补充描述，不取代覆盖全部场景类型的高强度像素 ROI 护栏。

上述定义在生成 H1 evaluation 组之前冻结。它们描述归一化合成强度，不是实测 SAR 散射体或物理辐射指标。

## 历史决策治理

Phase G 原始 evaluator、CSV、protocol、replication_decision.json 和所有 run 均保持原样。原始多种子 replication_decision.json 的 SHA-256 为 1c263b39…e8bdfb8，其中 replication_pass=true；但权威 phase_g_decision.json（SHA-256 c69cb481…ced50a）将完整 L=4 gate 标为 NOT_ADJUDICATED，且指标勘误（SHA-256 36f350fb…fd1267）指出像素 MAE 未验证。后两项决定历史结果解释并优先于旧自动布尔值。

Phase H gate 状态只允许 PASS、FAIL、NOT_ADJUDICATED、RESOURCE_BLOCKED。缺少必需指标、公式合同 hash 不匹配、输入/评价 manifest 不一致、checkpoint 未冻结或 evaluation 重复打开都会得到 NOT_ADJUDICATED。只有完整 H 协议证据进入 FAIL 或 PASS 数值比较；历史 replication_pass=true 永不作为晋级输入。

## H0 核验

known-answer 覆盖残差正负抵消、均匀正/负偏差、完美重建、空/非法 mask、NaN/Inf、越界预测共同裁剪与裁剪前诊断、尺寸不匹配、reference 越界、高强度 ROI 和生成器定义点诊断。定向命令：

conda run -n AISAR env PYTHONDONTWRITEBYTECODE=1 python -m pytest -p no:cacheprovider tests/test_phase_h_metrics.py tests/test_phase_h_governance.py -q

结果：22 项通过。Phase G 旧结果未重算，未查看其 test/受保护 confirmation 载荷。
