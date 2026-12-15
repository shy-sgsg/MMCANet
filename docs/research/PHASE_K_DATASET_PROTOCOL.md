# Phase K 合成数据与退化协议

日期：2026-12-11
权威版本：`protocols/phase_k/phase_k_protocol_v5.json`（SHA256 `453ed78dbadc7a28c97006115e1deccf9911c04defd4ee68fcf48d2af5886da4`）。
生成实现：`scripts/phase_k_data.py`。

## 1. 场景角色与隔离

所有样本均由程序生成，不从项目的真实影像、历史 Screen、confirmation 或 test 载荷取样。每个角色使用固定、不重叠的 group ID 区间；组内图像和随机退化由确定性 seed 生成。

| 角色 | 组数 | group ID 区间（左闭右开） | 用途 |
|---|---:|---|---|
| Train | 8,192 | 700000000–700008192 | 网络参数训练 |
| Selection | 512 | 710000000–710000512 | 训练中 checkpoint 选择 |
| Screen-A | 512 | 720000000–720000512 | 与训练相同场景生成器的新组评价 |
| Screen-B | 512 | 730000000–730000512 | 独立 Fourier 场景生成器评价 |
| Screen-C | 512 | 740000000–740000512 | 复合退化压力评价 |
| Noisy-validation | 512 | 750000000–750000512 | 含噪目标方法的预登记部署选择 |

这些范围在代码中用整数常量表示。每个角色的 group 偏移按 8 种场景类型轮转，因此样本量是 8 的倍数时各类数目相等。Screen 仅可在全部 required checkpoint 冻结、协议与 evaluator 固定、方法/seed/condition 覆盖完整且配对组清单通过核验后一次性访问。Phase K 不设置可用于调参的 test 角色，机器 manifest 中 test flags 必须为 false。

## 2. 场景和数据域

图像为非负、归一化强度表示域的 HR `128×128` 浮点数组；低分辨率输入为 `64×64`。8 类场景为：

1. 均匀背景；
2. 连续纹理；
3. 多级阶跃；
4. 细线；
5. 几何形状；
6. 稀疏亮点；
7. 纹理与亮结构混合；
8. 多尺度非平稳背景。

默认生成器为 `numpy_scipy`。Screen-B 使用单独的 `fourier_analytic` 生成模式，作为分布外场景族检查；它与 Screen-A 同属合成任务，不能称作跨传感器或真实域泛化。

## 3. 输入退化

基础退化按以下唯一实现执行：

1. 对 HR 参考作归一化 5×5 Gaussian 卷积，默认 (sigma=0.8) 个 HR 像元，边界为 reflect；
2. 对不重叠 2×2 区域求平均，得到 LR clean intensity；
3. 乘以均值为 1 的 Gamma 散斑因子，(operatorname{Gamma}(L,mathrm{rate}=L))，(Lin{1,2,4,8})。

组索引平衡分配四个 (L) 水平。Screen-C 将以下组合按固定组序号均衡分配：PSF (sigmain{0.5,1.2})、空间相关尺度 ({0.5,1.0})、场景强度缩放 ({0.6,1.4}) 和结构缩放 ({0.75,1.25})。相关噪声通过独立 Gamma 场与 Gaussian 平滑场的凸组合构造；该变换保留非负性和单位均值，但结果不再是 Gamma 分布。所有参数是受控压力设置，不代表传感器标定。

## 4. 监督目标

- Clean：HR latent intensity (X)。
- Noisy：(X) 乘以独立参考 Gamma 噪声，默认 (L_R=4)，其随机 seed 与输入散斑不同。
- Multi-noisy mean：4 个条件独立的 noisy HR target 的算术平均。
- Robustness：按协议改变输入/参考噪声相关性、全局偏差、局部变化、错位或空间相关；分别标记训练目标鲁棒性和固定权重推理压力，不将二者混为一谈。

模型训练接口只把协议指定的 noisy 或 clean target 交给相应方法。潜在 clean (X) 是生成器/评价器参考，不能进入 noisy 方法的输入、辅助损失或 checkpoint 选择。Noisy-validation 使用独立 group ID 和独立 noisy 目标；clean Selection oracle 仅能作为单独标记的诊断，不能代表可部署的选择规则。

## 5. 可复现与文件策略

scene/noise seed 由带角色唯一 group ID 的字符串经 SHA256 派生。manifest 记录角色、group ID、场景 seed/type、生成器、looks、PSF、强度/结构缩放、噪声相关和数据数组 SHA256。数组按需生成到内存，不将完整重复 HR/LR cohort 保存为磁盘数据文件；checkpoint 与日志留在忽略目录，不纳入 Git。

实现已对组角色范围、确定性、目标模式、输入/参考噪声 seed 分离、退化形状与指标输入编写定向测试。协议 v5 通过 Screen 完整组集合及重复/缺失行的 fail-closed 检查。v5 A0 初筛已启动；Screen cohort 尚未解码或评价。

## 6. 解释边界

本协议只验证 normalized synthetic intensity 上的受控去斑与 2× 超分辨率算法。Gamma 因子是合成统计设置，不能被写作真实 SAR 强度噪声的资格证据。Screen-B 是程序生成器变化，Screen-C 是预设复合退化；两者均不支持真实传感器、真实地理场景、辐射定标、物理一致性或真实成像 PSF 主张。


## 2026-12-15 Screen 执行和结果恢复

在26个冻结 checkpoint、输入清单、统计规则与评价器哈希完成核对后，Screen-A/B/C 只访问一次。固定 cohort manifest 每组512个场景，共3个 cohort。原 CSV writer 的累积写入缺陷造成重复结果行，validator fail-closed。恢复只保留相同方法/seed/cohort/group键下所有字段逐项完全一致的首行，验证后恢复39,936个唯一行；原始 CSV gzip 后解压 SHA 与故障记录一致。

官方 analyze-screen 因主要 edge 指标部分未定义而停止评分；恢复后的报告没有改动协议或补缺指标。Route B 使用冻结函数/阈值完成，Route A 主结构结果标为 NOT_EVALUABLE。Screen、test、confirmation 与 JR6 Screen flags 均为 false。完整失败/恢复证据见Screen完成标记、恢复清单和最终报告。
