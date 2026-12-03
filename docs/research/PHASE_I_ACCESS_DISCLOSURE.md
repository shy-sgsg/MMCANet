# Phase I 会话访问披露

## 2026-12-03：Phase H SwinIR evidence 搜索

为定位可能可复用的 SwinIR checkpoint，工作会话对以下 Phase H 目录运行了一次递归文本搜索：

`experiments/phase_h_sar_jdsr_20261202/evidence/h1_swinir_descriptive_addendum_20261202_cuda_v1/`

搜索词包括 `SwinIR`、`checkpoint_sha256`、`run_dir` 等。工具输出中可见 run manifest 与训练日志命中；递归搜索也覆盖该目录内其他文本文件，因此不能排除逐组评价 CSV 行被搜索读取。此后不再使用该目录、其评价指标或对应 Phase H 评价组进行任何模型选择、阈值设定或研究结论。

没有打开、解码或评价 Phase H 图像/张量/权重载荷；本轮没有将任何 Phase H 结果数值输入 Phase I 代码或统计分析。由于递归搜索范围较宽，不能保证 Phase H 逐组指标文本从未被底层搜索读取，故项目累计历史评价资料访问披露标记为 `true`。这项披露不改变既有 Phase G/H gate，也不改变其原始实验 manifest。

Phase I 的训练和 Screen 评价使用新生成的 `i1_train_v2`、`i1_selection_v2`、`i1_screen_v2` 数据。它们与本次搜索无数据输入关系；Final cohort 仍未访问。I4/I5 的 Phase I 运行 manifest 中 `historical_phase_g_or_h_evaluation_payload_accessed=false` 表示该 run 的输入链没有读取 Phase H 数据，不能解释为本会话未发生上述文本搜索。对应机器记录见 `experiments/phase_i_structure_speckle_20261202_run02/phase_i_session_access_disclosure_20261203.json`。
