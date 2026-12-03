# Phase I6-R 独立复核请求

请复核本分支 `codex/phase-i6r-open-sar-data` 相对基线 `1c8fb34113a88c7a10f0fd81d8b51919dfc0e8ab` 的 Phase I6-R allowlist 改动，重点检查：

1. 冻结协议、2/5/5 角色和窗口在像元读取前冻结，后续未按结果选择；
2. 匿名来源、ETag、HTTP Range 字节账本、无 Range 的不确定响应上界及无覆盖写入；
3. MASK==1、线性域参考均值、变化掩膜、门槛实现和 ENL 的限制是否忠实；
4. `NOT_QUALIFIED_FOR_CPU_PILOT` 决定是否能由逐图数据与代码复现；
5. test/confirmation 隔离、GPU=0、提交 allowlist、凭据/签名 URL 未泄露。

请只报告可定位的缺陷、证据路径和严重度；不需要执行 GPU 任务、完整模型训练或读取任何测试载荷。当前分支尚待复核，不代表已批准合并。
