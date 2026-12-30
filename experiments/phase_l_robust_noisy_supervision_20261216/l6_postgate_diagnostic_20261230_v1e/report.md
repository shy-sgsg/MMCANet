# L6 post-gate 新 development 诊断报告（v1e）

日期：2026-12-30

用途：解释 L6 已观察到的 noisy-M1 差距及 M8 名义—压力权衡；不重开正式 gate、不选择 checkpoint、不训练模型。

## 协议与数据角色

v1e 在全新程序化 development role `development_l6_postgate` 上复用 L6 已冻结 best checkpoint。cohort 有 256 个合成 group（8 类场景各 32 个，ID `[1010001280, 1010001536)`），每组使用同一 pseudo-target，构造四种输入条件：`nominal`（looks=4、scale=1.0）、`looks_1`（1、1.0）、`scale_0p6`（4、0.6）和 `looks_1_scale_0p6`（1、0.6）。这不是新的真实地理队列，也不代表真实 SAR 采集分布。

矩阵为 7 个 L6 方法 × 3 个配对 seed × 4 条件，共 84 bundles、21,504 条模型逐组记录；bicubic 与 Lee+bicubic baseline 共 2,048 条，逐字节复用 v1c 文件。无训练、无 checkpoint 选择。checkpoint preflight 为 21/21 runs、27/27 stages 完成；全部记录均有冻结的 checkpoint、config、manifest SHA。训练/evaluation 所用的 L6 原始 evaluation 与 stress 在本次诊断中未读取，项目 test 未访问、未使用。新的 post-gate development 像元已访问，因此本 cohort 也不能作为未来 untouched confirmation。

## 统计定义

四项预登记 PSNR 对比为 EDSR noisy-M1−clean-M1、DN→SR noisy-M1−clean-M1、EDSR randomized-M8−fixed-M8、EDSR conditioned-M8−fixed-M8。先对每组内三个 paired seed 的差值取等权均值，再按 256 个 group 有放回 bootstrap 5,000 次；报告点估计及 p05/p95 百分位。它们是探索性描述，不是正式 gate 的置信界；未作多重比较控制，也不用于模型选择。

## 结果

以下差值单位为 dB，方括号内为 bootstrap p05/p95。

| 配对差（method A−method B） | nominal | looks=1 | scale=0.6 | combined |
|---|---:|---:|---:|---:|
| EDSR noisy-M1 − clean-M1 | −1.0619 [−1.1676, −0.9596] | +0.3994 [+0.3717, +0.4270] | +0.0238 [+0.0102, +0.0370] | +0.2174 [+0.2013, +0.2333] |
| DN→SR noisy-M1 − clean-M1 | −0.8605 [−0.9547, −0.7719] | +0.3240 [+0.2760, +0.3726] | +0.0105 [−0.0028, +0.0228] | +0.3936 [+0.3795, +0.4074] |
| EDSR randomized-M8 − fixed-M8 | −4.6591 [−5.1058, −4.2461] | +4.4174 [+4.0696, +4.7600] | +4.5527 [+4.2867, +4.8211] | +5.0658 [+4.7609, +5.3822] |
| EDSR conditioned-M8 − fixed-M8 | −0.9031 [−1.0551, −0.7694] | +6.9153 [+6.4869, +7.3413] | +9.7912 [+9.2880, +10.2977] | +8.8504 [+8.3927, +9.3247] |

在这个固定生成 cohort 上，M1 两项 noisy-vs-clean 差值从 nominal 的负值转为非 nominal 条件下接近零或正值；M8 randomized/conditioned 相对 fixed-M8 的差值也随条件反转。这个结果支持“当前观察到的相对性能与输入退化条件强烈交互”这一受限描述，不能说明哪个方法普遍更鲁棒，也不能据此解释训练机制或推翻 L6 正式门槛。

## 审计与复现

- 独立复核结果行键 `(condition_id, method_id, seed, group_id)` 全部唯一；模型行 21,504、baseline 行 2,048、runtime 行 84；PSNR、SSIM、RMSE、MAE 均为有限值，逐行 test flags 均为 false。
- 独立复算了全部 16 个配对点估计及 p05/p95，数值与冻结 CSV 一致至 `1e-12`。协议、7 项源码、登记的输出文件和图件 SHA 均匹配 manifest；checkpoint preflight SHA256 为 `c11eb0c6cfbce16ff1f12db81fc46e743238185ba0c03f43fe7f058407b5826d`。PNG 与单页 PDF 已视觉检查。
- 适用的软件验证：`/home/shy/anaconda3/envs/AISAR/bin/python -m py_compile scripts/phase_l_postgate_refine_diagnostic_v1.py` 通过；`/home/shy/anaconda3/envs/AISAR/bin/python -m pytest -q tests/test_phase_l_postgate_refine_diagnostic_v1.py` 为 5 passed。测试仅覆盖 post-gate 数据角色、协议和 CSV writer，不读取项目 test 数据或运行模型。
- v1d 的 CSV writer 在第一个 bundle 后失败并留下 1 条部分记录。该文件和技术失败证据保留；v1e 重新运行完整矩阵，未将部分指标用于分析或模型选择。v1e 精确复用的 baseline SHA256 为 `86b00488788116b114c3c225815c82b3540b383d90494826408d48c0886018ed`。
- 执行命令：`/home/shy/anaconda3/envs/AISAR/bin/python -m scripts.phase_l_postgate_refine_diagnostic_v1 --device cuda:0 --batch-size 64`。run manifest 记录 RTX 3050 Laptop 4 GiB、PyTorch `2.8.0+cu128`、CUDA `12.8`。结束后的当前终端 `nvidia-smi` 无法连接 driver；这不改变 manifest 对已完成 CUDA 运行的记录。项目分区目前约有 4.3 GiB 可用；未清理任何历史产物。

关键证据：

- [冻结协议](../../../protocols/phase_l/phase_l_postgate_refine_diagnostic_v1e.json)
- [运行 manifest](run_manifest.json)，per-group SHA256 `9d6da79f32063d3d9bbee72c242579421a67aa75440cb939f4ea85732d2d6898`
- [逐组指标](per_group_metrics.csv)、[paired bootstrap](paired_differences.csv)、[方法/条件汇总](method_condition_summary.csv)
- [checkpoint preflight](checkpoint_preflight.json)、[cohort manifest](cohort_manifest.json)、[图件 manifest](figure_manifest.json)
- [诊断图 PNG](paired_diagnostic.png)、[诊断图 PDF](paired_diagnostic.pdf)

正式 Phase L 裁决仍为 **REFINE**。本诊断不晋级 noisy-M1、randomized-M8 或 conditioned-M8，也不改变 L6 已失败的主门。继续研究前需使用另一份预登记 development cohort 回答一个条件敏感性问题；不得重用本 cohort、已访问的 L6 evaluation/stress 或 project test 作选模。
