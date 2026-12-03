# 计算机网络课程实验报告：CClinguist 识别决策与 DTW 优化

课程名称、组员、学号、分工、指导教师：待小组按实际情况填写。本文为内容初稿，未预设教师的版式要求。

## 一、实验目的与背景

基于 SIGCOMM 2025 论文 CClinguist（DOI: 10.1145/3718958.3750485）及其开源实现，研究如何提高主动探测式拥塞控制算法识别的可靠性和预处理计算效率。实验围绕 CCA 指纹分类后的 PPO 决策与 DTW 判别矩阵展开，不改变拥塞控制协议本身。

目标：（1）避免真实类别在低置信度探测中被永久排除；（2）利用多轮分类概率；（3）减少 DTW 对齐计算开销；（4）通过统一对照和消融检验实际收益。

## 二、原方法与问题分析

CClinguist 将网络配置 Profile 作为主动探测动作，以 CCprint 为分类器输入，生成 CCA 概率，利用 DTW 距离矩阵辅助 PPO 选择后续 Profile。原论文指出，真实类别被错误剪除后无法恢复。项目中还发现不同分支使用的历史 DTW 样本聚合不同（Mean7 与 Median1），导致基线不能直接横向比较。因此先统一协议，再评价算法。

## 三、实现方案

### 3.1 多轮证据融合（MEF）

首轮状态为分类器概率 p_1，后续状态为 q_t=softmax(0.5 log(max(q_{t-1},epsilon))+log(max(p_t,epsilon)))。不进行硬类别剪枝，允许先前低概率类别恢复。最大置信度达到 0.7 或探测 7 次时停止。保留已访问 Profile 的动作掩码，禁止重复探测。

### 3.2 约束窗口 DTW（CBand）

使用 Sakoe-Chiba 窗口，半径为 max(ceil(0.1 max(n,m)),abs(n-m),1)。在相同 DTW 库、局部距离和归一化规则下，按照类别 ID 及训练曲线时长排序配对，平均七对距离。测试矩阵仅按测试 Profile 名称映射训练矩阵。该优化使用已有 DTW 方法，不是新算法。

### 3.3 工程实现

统一分支 experiment/final-integration，从 MEF 15CCs 分支集成 CBand。run.py 管理矩阵、分类器缓存、快速实验、正式实验和历史复用；policy_validation.py 实现 5/2 留出策略验证；diagnostics.py 统计固定路径及正式预测；archive.py 保存并校验结果；supplement.py 实现公共根三树投票及窗口敏感性。

冻结原分类器，将概率缓存复用于全部策略；通过 COMPLETE.json 和 SHA256 检查实验组完整性。曾遇到 SSH 断连和 ActorCritic 的 self.train 布尔属性遮蔽 nn.Module.train() 导致 eval() 报错的问题。使用 nohup 保障断连后任务继续运行，并通过 torch.nn.Module.train(policy,False) 兼容旧模型。修复后成功复用已经完成的训练权重并恢复验证。该记录说明工程可靠性措施，不属于算法创新。

## 四、实验环境与协议

| 项目 | 设置 |
|---|---|
| GPU | 服务器两张 Tesla PG500-216（每张 32768 MiB） |
| 环境 | nanovlm；PyTorch 2.5.1+cu121（归档缓存元数据） |
| 数据 | 12CCs：43/32 训练/测试 Profile，3612/3456 观测；15CCs：16/16 Profile，1680/2400 观测 |
| 训练 | 冻结分类器；PPO 5 epochs；batch 36；PPO update 10 epochs |
| 随机种子 | 3402、3403、3404 |
| 决策参数 | alpha=.5，置信度=.7，最大探测次数 7 |
| 主实验 | 2种 DTW × 2种剪枝 × 2种融合 × 3种子 × 2数据集 = 48 单元 |

以相同训练曲线、初始 Profile 集合和测试样本槽位对齐评价，使用全部初始 Profile 的离线单路径识别。Full 的 24 组历史权重经过矩阵、权重、配置和预测复用审查，CBand 24 组重新训练。历史训练数据原始内容哈希缺失，因此不能宣称所有实验均从头训练或训练数据内容已严格验证相同。

## 五、实验执行过程及归档

| 阶段 | 实际完成 |
|---|---|
| 前置准备 | 双数据集 Full DTW 与历史矩阵一致，三次计时 |
| 快速实验 | 每数据集 8 组，全部 COMPLETE |
| 机制验证 | 每数据集 6 种融合系数；固定路径回放及阈值验证 |
| 主实验 | 每数据集 24 组；全部完成并归档 |
| 补充实验 | 每数据集 3 个新增窗口训练，三树投票复用已有预测 |
| 结果保存 | preflight-v1、formal-v1、supplement-v1 及校验清单 |
| 冻结 | FINAL_FREEZE.md；不再基于测试集调参 |

服务器复现说明：先使用 nanovlm 环境，切换至 experiment/final-integration worktree，确认默认数据与冻结分类器路径可访问。运行 launch.sh preflight 12/15，再运行 launch.sh formal 12/15；使用 archive.py 分别归档。补充阶段运行 supplement.py run --classes 12/15，再 export。正式运行器会检查已有结果，勿覆盖历史目录。严格从头重训应使用新的输出目录并明确禁用历史复用，而非把当前 48 单元误称全部新训练。

## 六、结果及讨论

### 6.1 主实验

| 方法 | 12CCs Accuracy (%) | 15CCs Accuracy (%) |
|---|---:|---:|
| Full Baseline | 60.00±4.45 | 74.79±2.20 |
| Full No Mask | 62.36±0.49 | 77.32±0.80 |
| Full Fusion Mask | 62.02±0.99 | 75.50±4.27 |
| Full MEF | 63.38±0.42 | 75.86±2.95 |
| CBand Baseline | 62.35±0.30 | 80.36±0.32 |
| CBand No Mask | 63.59±0.35 | 77.54±2.31 |
| CBand Fusion Mask | 62.51±0.26 | 80.31±0.40 |
| CBand MEF | 64.42±0.24 | 81.65±0.17 |

联合方法在两组数据上分别提升 4.42/6.86 pp，Macro-F1 从 59.53/73.82 提升到 64.18/81.11。固定首轮低置信度子集准确率从 60.32/66.87 提升到 83.95/81.46。12CCs 平均探测数从 1.3198 降到 1.1965，15CCs 基本不变（1.7550→1.7544）。真实类别硬剪枝率从 3.55/5.57% 降到 0%，是取消硬剪枝的直接结构性结果。

12CCs 的种子 3403 基线较弱，但联合方法相对 CBand 基线也在三个种子中均提高。15CCs Full MEF 不如 Full No Mask，CBand MEF 则高于 CBand No Mask 4.11 pp。差中差交互效应 -1.30/+0.22 pp，不能宣称一致正向协同。

### 6.2 计算效率

| 数据 | Full/CBand 核心耗时 | 核心降幅 | Full/CBand 完整构建 | 完整降幅 |
|---|---|---:|---|---:|
| 12CCs | 91.90/67.53 s | 26.51% | 366.82/347.78 s | 5.19% |
| 15CCs | 32.81/24.09 s | 26.57% | 145.54/136.45 s | 6.24% |

三次测量中位数。数据预处理仍占较大比例，核心加速不能等同于在线识别速度。

### 6.3 机制与参数验证

相同七轮固定探测路径下，No Mask→MEF 的末轮准确率分别为 87.69→98.93% 和 72.29→88.96%。这证明在该诊断设置下积累历史证据有效，但实际 PPO 路径和停止机制会改变其收益。训练留出策略验证支持保留既定 alpha=.5 与阈值=.7；不能将验证数据视为独立分类器测试集。

| DTW 窗口 | 12CCs Accuracy (%) | 15CCs Accuracy (%) |
|---|---:|---:|
| 5% | 57.23 | 81.21 |
| 10% | 64.29 | 81.83 |
| 20% | 62.67 | 82.04 |
| 50% | 63.28 | 78.83 |
| Full | 63.86 | 75.08 |

单种子窗口实验说明过窄的约束可能损害识别，10% 具备较好的权衡；不证明普遍最优。

### 6.4 三树投票与失败案例

公共根由训练留出样本确定，最终测试标签不参与选根。三树投票下，12CCs 从 84.57% 提升至 85.80%，但联合方法低于 Full MEF 与 CBand Fusion Mask 的 86.11%；15CCs 从 75.78% 提升到 86.67%。这不是原论文在线测试床的严格复现。

配对测试记录中，12CCs 修正/引入错误为 601/143，15CCs 为 752/258（重复种子记录）。实际成功案例：12CCs seed3402/index0/root1/slot8，真实 vegas，基线路径 1→4→18 最终 veno 且误剪枝，联合路径 1→26 恢复正确。失败案例：15CCs seed3402/index0/root11/slot3，真实 cubic，基线 11→16 正确，联合 11→15 误为 illinois。两个模块共同变化，不宜将单个案例归因于其中一个机制。类别级结果和完整记录见 FINAL_FREEZE.md。

## 七、总结与局限

完成 CClinguist 的决策与距离计算联合改进，获得统一协议下的多种子收益、消融、固定路径诊断、效率、阈值、窗口及三树投票证据。仍存在离线模拟和样本槽位对齐限制、冻结分类器验证重叠风险、历史训练复用的追溯性限制、三种子统计限制及部分 CCA 性能下降。没有验证新 CCA 发现、自升级或在线延迟，不与原论文真实测试床的报告准确率直接比较。

## 八、提交材料清单

- 小论文初稿：PAPER_DRAFT_ZH.md。
- 实验协议、结论：EXPERIMENT_PROTOCOL.md、PREFLIGHT_FINDINGS.md、FORMAL_FINDINGS.md、FINAL_FREEZE.md。
- 前置、正式、补充实验归档：archives/preflight-v1、archives/formal-v1、archives/supplement-v1。
- 图表：正式归档 analysis 中 accuracy.png、macro_f1.png、mean_steps.png、probing_cdf.png、accuracy_vs_probes.png；补充 CSV 用于窗口和三树图。
- 服务器权重/缓存不直接推入 Git，归档清单记录位置及 SHA256。
- 参考文献：Li J et al. CClinguist: An Expert-Free Framework for Future-Compatible Congestion Control Algorithm Identification, ACM SIGCOMM 2025, DOI 10.1145/3718958.3750485；Schulman et al., PPO, arXiv:1707.06347；Sakoe and Chiba, IEEE TASSP 1978, 26(1):43–49。

教师格式、组员信息、真实分工与署名尚未提供，最终提交需按课程要求补全。本文为课程报告初稿，未宣称已经通过人工审核。
