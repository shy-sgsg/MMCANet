# L1分析入口诊断记录（2026-12-18）

本记录保留完整矩阵完成后，收敛分析和曲线生成中遇到的实现缺陷。所有失败均发生在读取配置、manifest、训练日志或development selection日志时；没有读取evaluation、stress或test数据，也没有修改L1 checkpoint、训练日志或历史manifest。

## 收敛检查第一次失败

- **命令：** `python -m scripts.phase_l_convergence --matrix-dir experiments/phase_l_robust_noisy_supervision_20261216/l1_dev_seed20261217_u20000_b64_v1 --output-json experiments/phase_l_robust_noisy_supervision_20261216/l1_dev_seed20261217_u20000_b64_v1/convergence_decision_20261218_v1.json`
- **错误：** `ValueError: stage 输入/目标指纹与 L1 train/development manifest 不匹配`，首次在`L1-A`触发。
- **原因与修复：** L1六臂没有使用条件向量；run manifest将`train_condition_vectors_sha256`记录为`null`，dataset manifest仍记录条件向量数组的来源hash。检查器错误地把数据来源hash当成模型实际消费的训练输入hash。修复后分别核对dataset来源hash，并要求stage训练输入fingerprint的该字段为`null`。

## 收敛检查第二次失败

- **命令：** 与上面相同；之前失败没有写出decision JSON，修复后复用唯一的`convergence_decision_20261218_v1.json`路径。
- **错误：** 首次继续到`L1-E/stage1_denoiser`后，仍报输入/目标指纹不匹配。
- **原因与处理：** 旧runner的stage1 fingerprint继承了共同fingerprint中的clean-HR selection hash；但该stage的源码调用`development["clean_lr"]`作为selection target，角色和selection日志均为`clean_development_lr`。历史manifest没有改写。收敛JSON校验其值对应已知clean-HR继承hash，并按实际stage selection日志计算斜率；同时对E/F两臂明确输出`known_legacy_inherited_clean_hr_hash=true`。

## 曲线生成第一次失败

- **命令：** `python -m scripts.phase_l_training_curves --matrix-dir experiments/phase_l_robust_noisy_supervision_20261216/l1_dev_seed20261217_u20000_b64_v1 --output-dir experiments/phase_l_robust_noisy_supervision_20261216/l1_training_curves_20261218_v1`
- **错误：** `ValueError: completed_results 与冻结六臂顺序不一致`。
- **原因与修复：** L1 runner完成时，`matrix_status.json`只写`completed_arms`和状态；权威逐臂结果写入`matrix_results.json`，不会重复保存在status文件。曲线生成器已改为读取并校验`matrix_results.json`、把该文件加入图件输入哈希；测试夹具同步为实际runner格式。失败发生在创建输出目录之前；随后同一唯一输出路径成功生成PNG/PDF/CSV/manifest。

## 复核证据

- 修改范围为`phase_l_convergence.py`、`phase_l_training_curves.py`及其定向测试；6项定向测试通过，相关Python文件`py_compile`通过。
- 收敛结果：`convergence_decision_20261218_v1.json`。图件：`../l1_training_curves_20261218_v1/`。
- L1原始checkpoint、selection/train日志和历史manifest保持原样；test/evaluation/stress flags均为false。
