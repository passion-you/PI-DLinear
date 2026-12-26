# GPU 功率预测相关工作进展综述

原始检索日期 2026-12-17，分析日期 2026-12-26。本次为离线重放，未发起新请求。

查找分钟级 GPU 功率预测、双节点热约束、遥测异常及安全功率上界的相关工作。以 GPU/显存温度异常时 PDU 仍需分配短期功率预算为应用场景，寻找可检验的技术组合。

**检索结果**　10 次查询合计返回 51 条记录，返回数按次累加。经关键词初筛和去重后保留 9 篇候选。二次筛选得到 3 篇直接相关论文、3 篇相邻工作，排除 3 篇。

[研究进展](#研究进展) · [检索过程](#检索过程) · [候选筛选](#候选文献筛选) · [特征对照](#技术特征对照) · [方向筛选](#创新方向筛选) · [重放方法](#重放方法)

## 研究进展

以下内容来自 [人工复核笔记](research_agent/topic.json)，由程序汇总。其中 3 条与检索候选的 DOI 或 arXiv 链接重合，不能重复计数。

**预测误差与风险。** PI-DLinear 把 GPU 和显存的热平衡写进训练损失。后续的区间预测与热引导方法把关注点扩展到预测的不确定性。即使总体区间覆盖较好，同步降功率时的可靠性也可能下降。评价时应把常态误差和急降时段分开。

**从预测到控制。** 传感器故障会让温度读数失真。多观测器与多模型控制已经提供了处理这类问题的方法。课程方案需要进一步说明，当几种偏置解释都能成立时，控制器怎样决定能否增加机架功率，以及增加多少。下表列出各项判断的来源。

| 来源 | 已公开的技术 | 对候选方案的约束 |
| --- | --- | --- |
| [PI-DLinear · KDD 2026](https://doi.org/10.1145/3770855.3818033) | 双节点热平衡、功率变化率和节流约束用于训练短期点预测。 | 把 RC 约束加入 DLinear 已公开，本方案需要处理传感器不可信时的动作选择。 |
| [Minute-Scale Forecasting · arXiv:2612.15332](https://arxiv.org/abs/2612.15332) | 同类遥测的分钟级功率与冷却预测，已有自适应 conformal 区间；同步功率下跌时覆盖变差。 | 单纯增加预测区间不足以区分。 |
| [Thermal-Guided Ensemble Reinforcement Learning · arXiv:2611.26527](https://arxiv.org/abs/2611.26527) | 以 GPU 温度和利用率制约预测修正，使用贝叶斯层给出不确定性并对不同运行状态自适应。 | Agent 检出的近邻论文表明，热引导、运行状态自适应和概率预测的组合也已公开。 |
| [Coordinated Cooling and Compute Management · arXiv:2601.08113](https://arxiv.org/abs/2601.08113) | 辨识 GPU 热–功耗模型并联动冷却和计算控制。 | 热模型与下游控制的组合已有先例。 |
| [Incremental Modeling and Monitoring of Embedded CPU-GPU Chips](https://doi.org/10.3390/pr8060678) | 利用分析冗余、功率/温度残差与增量模型监测 CPU/GPU 的故障和漂移。 | 单纯做残差阈值报警已有重合。 |
| [Data driven fault tolerant thermal management · ICNC 2020](https://www.cas.mcmaster.ca/~downd/ICNC2020.pdf) | 利用多个观测器隔离数据中心冷却温度传感器偏置，再由状态估计恢复控制输入。 | 逐个屏蔽传感器及观测器容错已有先例。 |
| [Multiple-model fault tolerant control · ECC 2016](https://doi.org/10.1109/ECC.2016.7810437) | 以集合成员状态估计判断多个故障模型是否与测量相容，再用极小极大型模型预测控制求动作。 | 多故障假设与鲁棒 MPC 的一般组合已公开。应围绕 GPU 双节点残差的物理分解、独立 PDU 功率信号和新增预算的分配机制比较差异。 |

<details><summary>补充参考 · 人工复核的 4 件专利公开文本</summary>

| 来源 | 已公开的技术 | 对候选方案的约束 |
| --- | --- | --- |
| [CN121881299A · 相位感知共形校准](https://patents.google.com/patent/CN121881299A/en) | 物理残差学习与按炉温阶段分组的共形区间相结合。 | 物理残差加分组区间在相邻应用已经公开。 |
| [US20260141222A1 · Prediction-based Power Reservation Steering](https://patents.google.com/patent/US20260141222A1/en) | 通过预测未来功耗与机房状态来决定功率策略并限制组件耗电。 | 基于预测调功或释放功率预算已公开，需要逐项比较权利要求。 |
| [WO2010045124A2 · Estimating Temperature at a Critical Point](https://patents.google.com/patent/WO2010045124A2/en) | 利用功率、温度测量和热模型估计关键点的瞬态温度。 | 用热模型从有噪声温度推断状态已有先例。 |
| [US20260358868A1 · Predictive Temperature Control](https://patents.google.com/patent/US20260358868A1/en) | 由历史负载、功耗、温度等遥测预测节流风险，并预先调节冷却。 | 节流预警后联动设备已有先例。 |

</details>

## 检索过程

初次查询（draft）覆盖各分支，改进查询（improve）优先补查覆盖较少的分支。出现请求错误时记录恢复过程（debug）。表中“新增”指该次查询首次纳入候选池的记录，不代表最终相关篇数。

| 步骤 | 决策 | 分支 | 工具 | 查询或恢复信息 | 返回 / 新增 |
| --- | --- | --- | --- | --- | --- |
| 1 | draft | 分钟级功率预测 | crossref | GPU data center short term power forecasting physics aware DLinear telemetry | 6 / 1 |
| 2 | draft | 热故障与观测器 | crossref | incremental modeling monitoring embedded CPU GPU chips thermal fault observer temperature sensor | 6 / 0 |
| 3 | draft | 不确定性和功率预算 | crossref | conformal prediction power data center thermal forecasting uncertainty sensor failure | 6 / 0 |
| 4 | improve | 热故障与观测器 | arxiv | (abs:"sensor fault" OR abs:"sensor bias") AND (abs:"data center" OR abs:GPU) | 1 / 1 |
| 5 | improve | 不确定性和功率预算 | arxiv | (abs:"adaptive conformal" OR abs:"prediction interval") AND (abs:GPU OR abs:datacenter) | 6 / 2 |
| 6 | improve | 分钟级功率预测 | arxiv | (ti:"power forecasting" OR ti:"power and cooling") AND abs:GPU | 4 / 1 |
| 7 | improve | 热故障与观测器 | crossref | data center fault tolerant thermal management sensor isolation analytical redundancy | 6 / 0 |
| 8 | improve | 热故障与观测器 | arxiv | abs:"thermal model" AND abs:GPU AND abs:temperature | 4 / 4 |
| 9 | improve | 分钟级功率预测 | crossref | GPU power forecasting MIT Supercloud minute scale adaptive conformal | 6 / 0 |
| 10 | improve | 不确定性和功率预算 | crossref | conformal prediction interval thermal power data center cooling forecasting ramp | 6 / 0 |

## 候选文献筛选

程序先按检索分支的关键词筛选并去重，再要求同一题名或同一摘要句中同时出现 GPU 或数据中心场景，以及功率预测或传感器故障、配电测量、功率限制等任务线索。芯片功耗与热设计研究另列为相邻工作。只在算力或耗时说明里提到 GPU 的工作容易误入第一轮，第二轮旨在减少这类误判。

| 编号 | 文献 | 检索步骤 | 判断 | 程序依据 |
| --- | --- | ---: | --- | --- |
| R01 | [Minute-Scale Forecasting of AI Data-Center Power and Cooling Load Using GPU-Level Telemetry](https://arxiv.org/abs/2612.15332v1) | 5 | 直接相关 | 题名共现 Data-Center、Power、Forecasting |
| R02 | [Physics-Aware World Model and Grouped MPPI Control for Product Firing Quality in a Roller Kiln Physics Twin](https://arxiv.org/abs/2612.21472v2) | 4 | 排除 | 未满足场景与任务共现规则，GPU 可能只用于计算 |
| R03 | [Thermal-Guided Ensemble Reinforcement Learning for Regime-Adaptive Short-Term GPU Power Forecasting in AI Data Centers](https://arxiv.org/abs/2611.26527v1) | 5 | 直接相关 | 题名共现 GPU、Power、Forecasting |
| R04 | [Beyond HBM-on-GPU: Thermal Design Envelope for 3D Volumetric DRAM-on-GPU Integration](https://arxiv.org/abs/2609.24343v1) | 8 | 相邻工作 | 题名指向芯片热或功率研究，未定位目标预测或控制任务 |
| R05 | [A Physics-Aware Framework for Short-Term GPU Power Forecasting of AI Data Centers](https://doi.org/10.1145/3770855.3818033) | 1 | 直接相关 | 题名共现 GPU、Power、Forecasting，无摘要 |
| R06 | [WindSage: An Agentic Sequential Expert Fusion Framework for Wind Power Forecasting under Extreme Weather](https://arxiv.org/abs/2612.16954v2) | 6 | 排除 | 未满足场景与任务共现规则，GPU 可能只用于计算 |
| R07 | [Thermal Safety and Real-Time Predictability on Heterogeneous Embedded SoC Platforms](https://arxiv.org/abs/2012.14790v1) | 8 | 相邻工作 | 题名指向芯片热或功率研究，未定位目标预测或控制任务 |
| R08 | [CPINN-ABPI: Physics-Informed Neural Networks for Accurate Power Estimation in MPSoCs](https://arxiv.org/abs/2505.22469v1) | 8 | 相邻工作 | 题名指向芯片热或功率研究，未定位目标预测或控制任务 |
| R09 | [CoolPath Tool: A Thermal Comfort Path Planning Tool for Urban Mobility](https://arxiv.org/abs/2602.02540v2) | 8 | 排除 | 未满足场景与任务共现规则，GPU 可能只用于计算 |

## 技术特征对照

只核对直接相关候选。命中栏列出首次匹配的原词及位置，待核栏表示未匹配或缺少摘要。题名和摘要无法替代全文，关键词共现也不能证明两种技术具有相同的机制。

| 技术特征 | 题名或摘要命中 | 待核文献 |
| --- | --- | --- |
| 区间预测 | R01 摘要「conformal prediction」、R03 摘要「prediction intervals」 | R05 |
| 热引导 | R03 题名「Thermal-Guided」 | R01、R05 |
| 双热节点 | 未命中 | R01、R03、R05 |
| 传感器故障 | 未命中 | R01、R03、R05 |
| 多假设或集合估计 | 未命中 | R01、R03、R05 |
| 配电测量 | 未命中 | R01、R03、R05 |
| 功率预算或限制 | 未命中 | R01、R03、R05 |
| 共享或恒定增量 | 未命中 | R01、R03、R05 |
| 约束定位 | 未命中 | R01、R03、R05 |

## 创新方向筛选

程序仅在**同一条记录**出现所需全部术语时提示重合。不同论文各自命中一项，不会被合并视作同一方法。

| 待检查的构想 | 共现证据 | 建议 |
| --- | --- | --- |
| 只给 GPU 功率预测增加区间 | R01、R03 | 已有重合线索，不宜单独作为创新点，先核对原文 |
| 只把热引导和区间预测组合 | R03 | 已有重合线索，不宜单独作为创新点，先核对原文 |
| 只用多假设识别温度传感器异常 | 未找到单篇共现 | 资料不足，需查全文与其他来源 |
| 在多种故障解释下计算共享功率增量并定位限制来源 | 未找到单篇共现 | 资料不足，需查全文与其他来源 |

### 建议补查的关键词

以下检索式由当前证据缺口生成，本次未执行。新检索结果可能改变筛选判断。

- 双热节点　`GPU data center "GPU memory" "thermal model" "two-node"`
- 传感器故障　`GPU data center "temperature sensor" "fault isolation"`
- 多假设或集合估计　`GPU data center "sensor bias" "set membership" "fault tolerant control"`
- 配电测量　`GPU data center "power distribution unit" "thermal model" "sensor bias"`
- 功率预算或限制　`GPU data center "power budget" "temperature sensor" "robust control"`
- 共享或恒定增量　`GPU data center "thermal constraints" "power allocation" "common increment"`
- 约束定位　`GPU data center "power budget" "binding constraint" "temperature"`

## 重放方法

在仓库根目录用 Python 3.12 运行，仅需标准库。离线模式从原日志读取候选与事件，并用当前规则重新分析。原日志保留初筛后的候选，无法恢复未保存的检索结果。

```powershell
py -3.12 research_agent/agent.py --offline --as-of 2026-12-26 --report replay.md --analysis replay.json
py -3.12 -m unittest discover -s research_agent -p test_*.py
```

[原始检索日志](evidence/agent-run.json) · [分析结果](evidence/agent-analysis.json) · [筛选规则](research_agent/screening.py) · [检索程序](research_agent/agent.py)

分析文件记录候选编号、首次检索步骤以及命中词在原始题名或摘要中的起止字符位置。字符位置从 0 开始，结束位置不包含在内。新一轮在线检索将按直接相关的新增数调度分支，因此与按初筛入选数调度的旧日志可能不同。

## 迭代后的候选创新

[课程创新原型与实测](innovation.md) · [逐项现有技术对照](research_agent/prior_art.md)

以下为本课程项目的方案与验证计划。程序的术语筛查只用于选择核对重点。当前原型只验证部分环节，完整机架控制效果及专利新颖性仍待核实。

初始构想是在 PI-DLinear 上增加节流区间。检索到分钟级 GPU 功率的自适应区间和热过程的分组校准后，将问题收窄到 **温度遥测存在歧义时的机架功率预算**。

候选方案以预测时刻可见的 GPU/显存温度、实测功率和有效性标记为输入。对无故障、GPU 温度单通道偏置、显存温度单通道偏置建立三组有界假设，短窗内固定经健康数据校准的 RC 参数，以两条能量平衡的残差界判定假设是否可行。单传感器偏置视为缓慢状态，约束其幅值和变化率。保留所有未被数据排除的假设，避免因两种解释都成立而替控制系统选错原因。

完整方案拟使用与 GPU 负载范围对齐的独立配电单元（PDU）测量。MIT1 未提供该信号。两节点残差相加后，节点间热通量相消。二者相减保留热耦合及功率分配信息。这种变换本身不增加观测信息。需在健康窗口分别校准两个方向的容差，检验其能否区分共享冷却扰动和单通道温度偏置。不可辨识时保留多种解释。

课程原型用 PI-DLinear 的 20 步功率预测作为基线。根据决策前已取得全部真值的历史预测，分别估计功率和温度误差余量。在各步叠加同一个新增功率值，求满足全部保留状态、两个热节点和所有预测步上限的最大增量，同时记录限制授权的时间步、节点或功率上限。有效状态为空、预热不足或基线已不可行时，新增量为零。这一动作不能保证原有负载安全。后续可加入执行器爬坡约束，并研究逐步变化的增量轨迹。

### 后续验证计划

时间顺序切分训练、校准与测试。在健康数据拟合残差阈值，测试中再注入单通道阶跃偏置、漂移、卡死或双通道丢失。真实冷却扰动可用受控回放或独立入口温度传感器作为对照。只用预测时刻以前的观测筛选假设。

对照原 PI-DLinear、带自适应区间的点预测、选择单一故障来源的观测器控制、通用多模型鲁棒 MPC，以及固定保守功率预算。消融总能量/差分残差分解与独立功率信号，报告温度越界率、超配功率/时长、可用功率损失、故障恢复时间和每步计算时延。候选方案应在同等越界率下少冻结预算，或在同等功率利用率下降低超配风险。

现有研究已覆盖多个子环节。即使当前候选中没有单篇同时命中全部术语，也不能据此推断技术组合未公开。后续仍需补查相关专利族、非专利文献并验证系统级效果。
