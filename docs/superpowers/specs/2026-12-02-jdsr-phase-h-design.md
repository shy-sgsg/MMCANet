# Phase H 科研实施设计

**日期：** 2026-12-02<br>
**基线：** Phase G 固定结果提交 0fb8d3fcb9ab77221010ead38aa91930432fd5e3<br>
**分支：** codex/phase-h-research-20261202

## 研究边界

Phase H 验证 M3 在修正亮点指标后的新场景、新训练 seed 上是否复现；只有 H1 完整 L=4 gate 通过，才进行 H2 跨生成器和 H3 机制研究。H4 按 H1–H3 结果选择有资格的方法，独立记录 L=4/L=1 与训练噪声混合条件。H5 始终并行核验真实 SAR 来源、参考、公开数据和实验资格。合成结果仅支撑指定表示域和生成器内观察。

不更改 Phase G 评价器、指标 CSV、协议、机器决策和历史运行。所有新实现放入 experiments/phase_h_sar_jdsr_20261202/；复用 Phase G 训练原语和模型构造器，但不修改其语义。所有新组采用 H 专属 ID/seed namespace，旧生成器对历史 ID 的输出以 manifest golden hash 回归测试保护。

## 指标与数据决定

- 高强度像素 ROI 保留 Phase G 的 reference top-1% 定义，并改用清晰名字；训练、选择和主 gate 都不把 reference mask 输入模型。
- 亮点三个新指标对共同 clamp 到 [0,1] 的预测计算；同时保存 unclipped 三指标及越界比例作为裁剪前诊断。
- H1 新亮点护栏应用于 top-1% 高强度像素 ROI，保持跨五类场景的统一分母；稀疏亮点场景另报生成器定义的点支撑区域、峰值误差和局部误差，不替代主 gate。
- H1 训练 L=4，使用三个全新 seed 20261211/20261212/20261213；对冻结权重评价 L=4 主条件和 L=1 独立压力条件。
- H1 组 ID 固定为 train 200000–200511、selection 200512–200575、diagnostic 200576–200639、evaluation 200640–200767。H2、H3、H4 使用互不相交的新命名空间。
- 双向 seed/group bootstrap 采用预登记 seed 与 10,000 次 percentile resample；另报组内配对、逐 seed、按场景类别和 leave-one-seed-out 敏感性。

## 代码边界

- phase_h_data.py：H 专属场景 seed、退化样本、生成器定义 ROI、数组与 mask hash 清单。H1 重用 Phase G 场景公式与退化，但不调用受 960 组上限限制的 split API。
- phase_h_metrics.py：明确裁剪域、裁剪前诊断、指标输入 shape/dtype/range/mask 校验，以及生成器定义局部指标。
- phase_h_governance.py：只消费 H 新协议和 H 结果；完整 gate 限定为 PASS、FAIL、NOT_ADJUDICATED、RESOURCE_BLOCKED；历史 Phase G 布尔字段永不授予晋级。
- phase_h_statistics.py：严查样本/seed 完整集合，生成配对及双向 cluster 不确定性和敏感性表。
- run_h1_replication.py：训练前先写冻结协议副本、环境、代码 hash、输入清单和唯一输出目录；以 Phase G 训练原语训练 EDSR/M2/M3；所有 checkpoint 冻结并写 hash 后才首次生成 H1 evaluation 输入。
- 条件 runner：H2/H3/H4 各自使用独立协议、新组、独立 manifest 和唯一目录；未获 gate 时不创建运行目录或打开条件评价组。

## 执行与交付

先写 known-answer 与 governance 测试并确认失败，再实现 H0。冻结 H1 协议和指标后生成 train/selection/diagnostic 数据并校准 CPU；4 小时上限内完成三 seed 核心实验。根据结果显式判定 H2/H3/H4 是否具资格；H5 以一手论文、官方 Sentinel-1 产品/数据目录和本地历史来源登记持续推进。运行数据、checkpoint 和模型输出留在项目同级持久 worktree，不加入 Git；只提交代码、协议、轻量统计/manifest 和研究文档。
