# 相关工作检索 Agent 进展综述

检索记录日期 2026-12-17。模式：在线检索。

## 研究任务

查找分钟级 GPU 功率预测、双节点热约束、遥测异常及安全功率上界的相关工作。以 GPU/显存温度异常时 PDU 仍需分配短期功率预算为应用场景，寻找可检验的技术组合。

## 检索过程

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

## 人工核对的近邻工作

| 来源 | 已公开的技术 | 对候选方案的约束 |
| --- | --- | --- |
| [PI-DLinear · KDD 2026](https://doi.org/10.1145/3770855.3818033) | 双节点热平衡、功率变化率和节流约束用于训练短期点预测。 | 把 RC 约束加入 DLinear 已公开，本方案需要处理传感器不可信时的动作选择。 |
| [Minute-Scale Forecasting · arXiv:2612.15332](https://arxiv.org/abs/2612.15332) | 同类遥测的分钟级功率与冷却预测，已有自适应 conformal 区间；同步功率下跌时覆盖变差。 | 单纯增加预测区间不足以区分。 |
| [Thermal-Guided Ensemble Reinforcement Learning · arXiv:2611.26527](https://arxiv.org/abs/2611.26527) | 以 GPU 温度和利用率制约预测修正，使用贝叶斯层给出不确定性并对不同运行状态自适应。 | Agent 检出的近邻论文表明，热引导、运行状态自适应和概率预测的组合也已公开。 |
| [Coordinated Cooling and Compute Management · arXiv:2601.08113](https://arxiv.org/abs/2601.08113) | 辨识 GPU 热–功耗模型并联动冷却和计算控制。 | 热模型与下游控制的组合已有先例。 |
| [Incremental Modeling and Monitoring of Embedded CPU-GPU Chips](https://doi.org/10.3390/pr8060678) | 利用分析冗余、功率/温度残差与增量模型监测 CPU/GPU 的故障和漂移。 | 单纯做残差阈值报警已有重合。 |
| [Data driven fault tolerant thermal management · ICNC 2020](https://www.cas.mcmaster.ca/~downd/ICNC2020.pdf) | 利用多个观测器隔离数据中心冷却温度传感器偏置，再由状态估计恢复控制输入。 | 逐个屏蔽传感器及观测器容错已有先例。 |
| [Multiple-model fault tolerant control · ECC 2016](https://doi.org/10.1109/ECC.2016.7810437) | 以集合成员状态估计判断多个故障模型是否与测量相容，再用极小极大型模型预测控制求动作。 | 多故障假设与鲁棒 MPC 的一般组合已公开。应围绕 GPU 双节点残差的物理分解、独立 PDU 功率信号和新增预算的分配机制比较差异。 |
| [CN121881299A · 相位感知共形校准](https://patents.google.com/patent/CN121881299A/en) | 物理残差学习与按炉温阶段分组的共形区间相结合。 | 物理残差加分组区间在相邻应用已经公开。 |
| [US20260141222A1 · Prediction-based Power Reservation Steering](https://patents.google.com/patent/US20260141222A1/en) | 通过预测未来功耗与机房状态来决定功率策略并限制组件耗电。 | 基于预测调功或释放功率预算已公开，需要逐项比较权利要求。 |
| [WO2010045124A2 · Estimating Temperature at a Critical Point](https://patents.google.com/patent/WO2010045124A2/en) | 利用功率、温度测量和热模型估计关键点的瞬态温度。 | 用热模型从有噪声温度推断状态已有先例。 |
| [US20260358868A1 · Predictive Temperature Control](https://patents.google.com/patent/US20260358868A1/en) | 由历史负载、功耗、温度等遥测预测节流风险，并预先调节冷却。 | 节流预警后联动设备已有先例。 |

## 在线候选记录

以下结果按分支关键词匹配排序，标题与元数据用于人工筛选。

- [Minute-Scale Forecasting of AI Data-Center Power and Cooling Load Using GPU-Level Telemetry](https://arxiv.org/abs/2612.15332v1)，2026，arXiv，不确定性和功率预算，关键词命中 6。
- [Physics-Aware World Model and Grouped MPPI Control for Product Firing Quality in a Roller Kiln Physics Twin](https://arxiv.org/abs/2612.21472v2)，2026，arXiv，热故障与观测器，关键词命中 4。
- [Thermal-Guided Ensemble Reinforcement Learning for Regime-Adaptive Short-Term GPU Power Forecasting in AI Data Centers](https://arxiv.org/abs/2611.26527v1)，2026，arXiv，不确定性和功率预算，关键词命中 4。
- [Beyond HBM-on-GPU: Thermal Design Envelope for 3D Volumetric DRAM-on-GPU Integration](https://arxiv.org/abs/2609.24343v1)，2026，arXiv，热故障与观测器，关键词命中 4。
- [A Physics-Aware Framework for Short-Term GPU Power Forecasting of AI Data Centers](https://doi.org/10.1145/3770855.3818033)，2026，Crossref，分钟级功率预测，关键词命中 3。
- [WindSage: An Agentic Sequential Expert Fusion Framework for Wind Power Forecasting under Extreme Weather](https://arxiv.org/abs/2612.16954v2)，2026，arXiv，分钟级功率预测，关键词命中 3。
- [Thermal Safety and Real-Time Predictability on Heterogeneous Embedded SoC Platforms](https://arxiv.org/abs/2012.14790v1)，2020，arXiv，热故障与观测器，关键词命中 3。
- [CPINN-ABPI: Physics-Informed Neural Networks for Accurate Power Estimation in MPSoCs](https://arxiv.org/abs/2505.22469v1)，2025，arXiv，热故障与观测器，关键词命中 3。
- [CoolPath Tool: A Thermal Comfort Path Planning Tool for Urban Mobility](https://arxiv.org/abs/2602.02540v2)，2026，arXiv，热故障与观测器，关键词命中 3。

## 迭代后的候选创新

初始构想是在 PI-DLinear 上增加节流区间。检索到分钟级 GPU 功率的自适应区间和热过程的分组校准后，将问题收窄到 **温度遥测存在歧义时的机架功率预算**。
候选方案以预测时刻可见的 GPU/显存温度、实测功率和有效性标记为输入。对无故障、GPU 温度单通道偏置、显存温度单通道偏置建立三组有界假设，短窗内固定经健康数据校准的 RC 参数，以两条能量平衡的残差界判定假设是否可行。单传感器偏置视为缓慢状态，约束其幅值和变化率。保留所有未被数据排除的假设，避免因两种解释都成立而替控制系统选错原因。
采用时间对齐的独立 PDU 功率作为热平衡参考。用两个节点残差之和作为总能量约束，节点间热通量在此相消；用残差之差保留热耦合及功率分配信息。分别用健康窗口校准两个方向的容差，并约束每种温度偏置解释同时通过这两项检验。检验其能否区分共享冷却扰动与单通道温度偏置；不可辨识时进入共享轨迹计算。
每次更新都求一条所有保留假设共享的未来功率轨迹，以双节点温度上限、设备功率上限和执行器爬坡界约束该轨迹。对其首步最大可行功率减去已承诺预算并截断至非负，得到可授予的新增功率。共享轨迹不可行、保留的假设为空或两个温度通道同时失效时，冻结新增预算，直到可观测性恢复。潜在差异是将故障归因歧义显式保留到预算计算及冻结规则，输出可审核的限制来源。

## 验证设计及证据边界

时间顺序切分训练、校准与测试。在健康数据拟合残差阈值，测试中再注入单通道阶跃偏置、漂移、卡死或双通道丢失。真实冷却扰动可用受控回放或独立入口温度传感器作为对照。只用预测时刻以前的观测筛选假设。
对照原 PI-DLinear、带自适应区间的点预测、选择单一故障来源的观测器控制、通用多模型鲁棒 MPC，以及固定保守功率预算。消融总能量/差分残差分解与独立功率信号，报告温度越界率、超配功率/时长、可用功率损失、故障恢复时间和每步计算时延。候选方案应在同等越界率下少冻结预算，或在同等功率利用率下降低超配风险。
当前成果是公开来源查重、技术方案和验证计划。检索范围内尚未核对到同一完整组合，已有相邻先例的重合较大。发明专利的新颖性和创造性结论待独立权利要求逐项对照、补全中国/国际专利族及非专利文献，并用真实或受控实验验证技术效果。
