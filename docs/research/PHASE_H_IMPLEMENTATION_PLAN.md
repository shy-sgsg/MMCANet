# Phase H 实施计划

**日期：** 2026-12-02<br>
**固定基线：** 0fb8d3fcb9ab77221010ead38aa91930432fd5e3<br>
**隔离分支：** codex/phase-h-research-20261202<br>
**详细执行清单：** [Phase H implementation plan](../superpowers/plans/2026-12-02-jdsr-phase-h.md)<br>
**设计说明：** [Phase H 科研实施设计](../superpowers/specs/2026-12-02-jdsr-phase-h-design.md)

## 冻结的阶段顺序

1. H0：实现并验证亮点 signed mean bias、absolute mean bias、pixel MAE；新增 fail-closed gate；保持 Phase G 历史文件逐字节不变。
2. H1：保持 Phase G 生成器和退化分布，采用独立 ID namespace、3 个全新训练 seed、512/64/64/128 组；先冻结公式和门槛，再冻结九个 checkpoint，最后仅一次打开独立 evaluation。
2a. 补做原计划中资源允许的轻量 SwinIR-Joint 描述性比较。父 H1 evaluation 已开，因此另冻结 128 个新 group IDs；复用九个父 checkpoint、训练三份 SwinIR checkpoint 后再一次性打开补充 evaluation。结果仅描述，不改变父 H1 gate。
3. H2：仅在 H1 L4 完整 gate 通过时，运行独立生成器零样本迁移与强容量/训练基线。
4. H3：仅在 H1 通过且 H2 有跨生成器价值时，做单因素、容量/计算匹配的机制对照。
5. H4：按 H1–H3 发现冻结 L4/L1、L1-only 和 mixed-noise 的有界条件；失败不会被跨噪声平均抵消。
6. H5：全程并行核验 Sentinel-1 产品与公开目录、Amieva/SAR2SAR/MERLIN 一手方法证据，以及来源、许可、参考、配准、footprint 和资源资格。

## 资源及完成规则

AISAR 的 CUDA 提权环境可见 RTX 3050 Laptop（4 GB），Python 3.13.7、PyTorch 2.8.0+cu128、CUDA 12.8。H1 GPU 正式矩阵耗时约 152.8 分钟；较早的 CPU v1 预检中断证据保留，不作为 GPU 不可用结论。H2/H3 未达到前置 gate，未运行；H4 按单独冻结矩阵执行。checkpoint 与不可重建结果保存在项目同级持久 worktree；checkpoint 目录由 `.gitignore` 排除。凡不满足 gate 或外部数据/许可条件的路线，产出实际状态与阻塞清单，不以计划、冒烟或 Phase G 数值替代。

阶段完成后同步权威状态、实验登记、决策、下一步、风险与文献记录，运行适用测试、统计复核、manifest/hash/链接检查，提供独立审查提示，审查改动范围后提交、推送并验证远端 HEAD。


## Phase H 最终状态

原 H1 主矩阵和 H4 的执行结果、独立审计均保留；post-run 兼容性测试重建父 H1 200640/L4、父 H1 audit v3 重读旧 manifests/逐组指标、终稿递归搜索可能触及旧 H1 文本的访问已由 v2 amendment 披露；后续补充 SwinIR 由三个新 seed 组成，L4 下低于三个核心方法，L1 下 PSNR/SSIM 对 M2/M3 更高但 edge-strength 绝对偏差更差。该补充 run 的 audit v3 artifact integrity `PASS`、总体状态 `PASS_WITH_ACCESS_DISCLOSURE`，确认 12 个 checkpoint、256 条新输入/掩膜记录、3,072 行评价和 72 个配对统计；父 H1 gate 仍 `FAIL`，H2/H3 不解锁。H4 audit v4 使用运行时原始 `phase_h_data.py` 快照复核后 `PASS`，三个决策仍为 `false`。

## 最终验证（2026-12-02）

- 项目 `tests/` 全集：395 passed，1 条既有 `torch.meshgrid` warning；Phase H 定向套件：20 passed。
- 本次修改的 Python 模块 `py_compile` 通过；`git diff --check` 通过。
- Phase H 协议与运行 JSON 共 94 个可解析；H1/H4/SwinIR evidence 下 84 个 CSV 表头及行宽一致。
- 新增/修改行及新 H 报告中的 41 个本地链接均有效。另对 13 份累计研究文档做广域扫描，共见 5,126 个本地链接，其中 3,027 个目标在当前固定基线 worktree 中不存在；这是重复计数的历史引用，不是本次新增链接，未批量补入或改写无关历史材料，不能称累计文档链接全绿。
- 父 H1 audit v3 与 H4 audit v4 记录均为 `PASS`；SwinIR audit v3 为 `PASS_WITH_ACCESS_DISCLOSURE`；父 H1 gate 与 H4 三项科学决策未变化。

详见[补充报告](PHASE_H_SWINIR_DESCRIPTIVE_ADDENDUM.md)和[Phase H 最终报告](PHASE_H_FINAL_RESEARCH_REPORT.md)。
