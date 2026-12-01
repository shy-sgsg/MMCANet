# Phase H 实施计划

**日期：** 2026-12-02<br>
**固定基线：** 0fb8d3fcb9ab77221010ead38aa91930432fd5e3<br>
**隔离分支：** codex/phase-h-research-20261202<br>
**详细执行清单：** [Phase H implementation plan](../superpowers/plans/2026-12-02-jdsr-phase-h.md)<br>
**设计说明：** [Phase H 科研实施设计](../superpowers/specs/2026-12-02-jdsr-phase-h-design.md)

## 冻结的阶段顺序

1. H0：实现并验证亮点 signed mean bias、absolute mean bias、pixel MAE；新增 fail-closed gate；保持 Phase G 历史文件逐字节不变。
2. H1：保持 Phase G 生成器和退化分布，采用独立 ID namespace、3 个全新训练 seed、512/64/64/128 组；先冻结公式和门槛，再冻结九个 checkpoint，最后仅一次打开独立 evaluation。
3. H2：仅在 H1 L4 完整 gate 通过时，运行独立生成器零样本迁移与强容量/训练基线。
4. H3：仅在 H1 通过且 H2 有跨生成器价值时，做单因素、容量/计算匹配的机制对照。
5. H4：按 H1–H3 发现冻结 L4/L1、L1-only 和 mixed-noise 的有界条件；失败不会被跨噪声平均抵消。
6. H5：全程并行核验 Sentinel-1 产品与公开目录、Amieva/SAR2SAR/MERLIN 一手方法证据，以及来源、许可、参考、配准、footprint 和资源资格。

## 资源及完成规则

AISAR 的 CUDA 提权环境可见 RTX 3050 Laptop（4 GB），Python 3.13.7、PyTorch 2.8.0+cu128、CUDA 12.8。H1 GPU 正式矩阵耗时约 152.8 分钟；较早的 CPU v1 预检中断证据保留，不作为 GPU 不可用结论。H2/H3 未达到前置 gate，未运行；H4 按单独冻结矩阵执行。checkpoint 与不可重建结果保存在项目同级持久 worktree；checkpoint 目录由 `.gitignore` 排除。凡不满足 gate 或外部数据/许可条件的路线，产出实际状态与阻塞清单，不以计划、冒烟或 Phase G 数值替代。

阶段完成后同步权威状态、实验登记、决策、下一步、风险与文献记录，运行适用测试、统计复核、manifest/hash/链接检查，提供独立审查提示，审查改动范围后提交、推送并验证远端 HEAD。


## Phase H 最终状态

H0/H1/H4 定向测试共 51 项通过；项目 `tests/` 全集 389 项通过（另一次不带路径过滤的 root pytest 因收集 vendored BasicSR 文件而出现 `basicsr` 导入错误，未作为项目测试集）。相关 Python 模块 `py_compile` 通过；扫描 117 个本地 Markdown 链接，1 条既存 README 诊断报告链接在该基线 worktree 不存在，属于 Phase H 之外的历史引用，未改写。76 个 JSON 有效、73 个 CSV 列宽一致。独立审查后的 H1 audit v2、H4 audit v3 通过；协议 SHA、H1 逐 look manifest、run artifact/source/freeze-lock hash 现均由失败即关闭检查绑定。H1/H4 科学 gate 失败，H2/H3 未判定，H5 未取得新 pilot 资格。最终研究决策和每项问题答案见[PHASE_H_FINAL_RESEARCH_REPORT.md](PHASE_H_FINAL_RESEARCH_REPORT.md)。
