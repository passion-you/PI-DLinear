# PI-DLinear 课程复现报告

- **选题** · A Physics-Aware Framework for Short-Term GPU Power Forecasting of AI Data Centers
- **作者** · Mohammad AlShaikh Saleh、Sanjay Chawla、Sertac Bayhan、Haitham Abu-Rub、Ali Ghrayeb
- **论文** · KDD 2026，pp. 4115–4126，DOI `10.1145/3770855.3818033`。公式编号采用作者公开的 arXiv v1。 [正式书目](https://elmi.hbku.edu.qa/en/publications/a-physics-aware-framework-for-short-term-gpu-power-forecasting-of-2/) · [作者预印本](https://arxiv.org/html/2605.04074v1)
- **仓库** · [作者源码](https://github.com/mohammad-alshaikh-saleh/PI-DLinear) · [课程项目 Fork](https://github.com/passion-you/PI-DLinear) · [相关工作检索 Agent 进展](agent_progress.md)

## 目录

| 论文与实现 | 实验与证据 | 项目与检索 |
| --- | --- | --- |
| [1　选题资格](#1-选题资格) | [4　环境与数据](#4-运行环境与数据准备) | [项目结构](#项目结构) |
| [2　研究问题与贡献](#2-论文解决的问题) | [5　实验结果](#5-本地运行结果) | [6　检索 Agent 与创新方向](#6-检索-agent-与课程创新方向) |
| [方法流程图](#方法流程与创新位置) | [终端截图与日志](#真实终端截图) | [Agent 进展综述](agent_progress.md) |
| [3　公式与源码行号](#3-论文公式与代码对应) | [复算与绘图](#复算与绘图) | [7　Git 开发记录](#7-git-开发记录) |

**本次复现的主要发现**　在 MIT1 连续一周的切片上，用 240 分钟历史预测未来 20 分钟。DLinear 的平均绝对误差为 674.30 W，PI-DLinear 为 712.78 W。逐分钟比较时，前 5 分钟直接沿用最近一次实测值的误差更低。下面将论文原有结论与本次实验分开说明。

## 项目结构

![PI-DLinear 的数据与模型、实验与图表、检索与报告三组文件](evidence/project-map.svg)

图中路径均相对于仓库根目录。复现实验从 [quick_run.py](course/quick_run.py) 开始，查看物理约束可直接打开 [训练与测试代码](exp/exp_long_term_forecasting.py#L857)。如需核实检索过程，可对照 [Agent 源码](research_agent/agent.py) 和 [在线检索记录](evidence/agent-run.json)。

## 1. 选题资格

| 评分条件 | 证据 |
| --- | --- |
| CCF A 类 | KDD 2026 研究赛道正式会议长文，共 12 页。SIGKDD 属于 CCF 数据库 / 数据挖掘 / 内容检索 A 类。[KDD 论文目录](https://kdd2026.kdd.org/papers/) · [CCF 官方目录](https://www.ccf.org.cn/Academic_Evaluation/DM_CS/) |
| 近 12 个月发布代码 | 上游首提交为 `787cd5e`，提交日期 2026-05-29。公开 `v1.0.0` Release 于 2026-06-02 03:00:31（北京时间）发布。以 2026-12-17 核验日期为准，两个日期都在近 12 个月内。[首提交](https://github.com/mohammad-alshaikh-saleh/PI-DLinear/commit/787cd5e0585b413daf7d28e5f2fda88b3a472dad) · [Release](https://github.com/mohammad-alshaikh-saleh/PI-DLinear/releases/tag/v1.0.0) |
| 本届及历届未被同学选用 | **待课程选题登记表核对。** GitHub 记录可验证代码发布时间和版本，班级查重需依据课程内部记录。 |

最初给出的 DOI `10.1145/3770855.3818924` 对应同届的 *MoE-Pointer*，本文采用上面的正式 DOI。 [原 DOI 元数据](https://api.crossref.org/works/10.1145/3770855.3818924)

## 2. 论文解决的问题

训练任务切换、推理突发和功率节流会让 GPU 集群的功率在几分钟内剧烈变化。只拟合历史曲线的预测器在平稳时段可以有较低误差，遇到急降或恢复过程却可能错判幅度和时点。论文把功率预测定义为从过去 $L$ 个时间点的 GPU 利用率、显存利用率、GPU 温度、显存温度和功率，预测未来 $H$ 分钟的集群 GPU 功率。GPU 功率与 GPU/显存之间的热交换为模型提供了额外约束。

DLinear 将输入分成移动平均趋势和余项，分别沿时间维进行线性投影，再相加并取功率通道。作者建立两个耦合的集总热节点，用 Newton 冷却定律给出 GPU 和显存的能量平衡，再对功率表达式求导以约束功率变化率。训练损失同时包含预测误差、热方程残差和节流约束，并通过在对数空间上升来调节若干损失权重。

### 原文贡献

1. 作者提出 PI-DLinear，把多节点集总热 RC 网络融入轻量 DLinear，面向语言、视觉和图神经网络等工作负载，在 240/360/480/600 分钟历史和 5/10/20/40/80 分钟预测跨度上进行系统评估。
2. 作者推导两个耦合热节点的时间相关 ODE，将 GPU、显存温度和分配功率关联，并把物理关系写成可微训练约束。
3. 作者研究突发负载中的功率节流及节流后的恢复，并报告了多组窗口上的节流预测和检测改进。文中也给出了 5 分钟跨度的例外，检测优势随设置变化。
4. 论文对比了 16 个 Transformer 和非 Transformer 基线。作者报告跨所有窗口平均后，相对各基线的改进范围为 MSE 0.782%–39.08%、MAE 0.993%–51.82%、RMSE 0.370%–22.28%。
5. 作者发布了代码和实验数据入口，以便复现和扩展。 [原文 §1.2、§3 及附录](https://arxiv.org/html/2605.04074v1) · [作者仓库](https://github.com/mohammad-alshaikh-saleh/PI-DLinear)

### 方法流程与创新位置

```mermaid
flowchart LR
    A["MIT1 五变量分钟序列"] --> B["时间切分与训练集标准化"]
    B --> C["历史序列 X"]
    C --> D["趋势与余项分解 · 式 3"]
    D --> E["趋势与余项分别线性投影后相加 · 式 4–6"]
    E --> F["未来功率 P̂ · 推理输出"]
    F --> G["预测误差 MSE"]
    B --> H["训练期未来实测温度、利用率与功率"]
    H --> I["创新 1 · GPU/显存双节点 RC · 式 7–10"]
    F --> I
    H --> J["创新 2 · 利用率/温度节流损失 · 式 11–12"]
    F --> J
    G --> K["创新 3 · 联合训练和自适应加权 · 式 13–14"]
    I --> K
    J --> K
    K -. "反向传播更新线性层" .-> E
    classDef physics fill:#ddf3ed,stroke:#147a68,color:#122e29
    class I,J,K physics
```

发布代码在训练和验证中用预测区间的实测温度、利用率及功率计算辅助损失。实测未来变量在此充当正则化监督信号。DLinear 的预测路径只读取历史窗口，部署时不需要这些未来实测信号。 [训练损失](exp/exp_long_term_forecasting.py#L1048) · [预测模型](models/DLinear.py#L78)

## 3. 论文公式与代码对应

下表的行号指向本课程提交版本。附录的物理推导映射到最终执行公式，并注明发布版本的实现差异。

| 原文公式 | 含义 | 文件与行号、实现说明 |
| --- | --- | --- |
| (1)–(2)、(18)–(20) | 五变量历史矩阵和未来功率目标 | [data_provider/pv_data_loader.py:91](data_provider/pv_data_loader.py#L91) 读取 CSV，[同文件:181](data_provider/pv_data_loader.py#L181) 滑动切窗。预测目标取最后一列功率。 |
| (3) | $X=X_s+X_t$。移动平均是趋势，原序列减趋势得到余项 | [layers/Autoformer_EncDec.py:51](layers/Autoformer_EncDec.py#L51) |
| (4)–(6) | 两个线性层分别映射历史维度，再求和 | [models/DLinear.py:59](models/DLinear.py#L59) · [同文件:73](models/DLinear.py#L73)。发布代码使用 `nn.Linear`，带偏置。 |
| (7)–(8)、(22)、(25)–(30) | GPU、显存分别计算蓄热、对环境散热和相互交换，再构造双节点功率平衡残差 | [exp/exp_long_term_forecasting.py:418](exp/exp_long_term_forecasting.py#L418)。热阻、热容初值在[同文件:215](exp/exp_long_term_forecasting.py#L215)。RLS 辨识值已写入常量，常规训练直接使用。 |
| (9)、(31)–(34) | 对 GPU 节点反解的功率求时间导数，比较预测功率变化率与物理变化率 | [exp/exp_long_term_forecasting.py:533](exp/exp_long_term_forecasting.py#L533)。代码也计算显存节点对应项。温度与功率先做 RBF 平滑，再由自动微分求导。 [平滑求导](exp/exp_long_term_forecasting.py#L157) |
| (10) | $P_g=\alpha P$、$P_m=(1-\alpha)P$，默认固定 $\alpha=0.5085$ | [exp/exp_long_term_forecasting.py:414](exp/exp_long_term_forecasting.py#L414) |
| (11)–(12) | 高利用率下及高温高利用率同时出现时，惩罚预测功率上升 | [exp/exp_long_term_forecasting.py:667](exp/exp_long_term_forecasting.py#L667) · [同文件:707](exp/exp_long_term_forecasting.py#L707) · [同文件:724](exp/exp_long_term_forecasting.py#L724)。发布代码用批数据统计量取阈值，并增加功率–利用率符号一致性与持续高利用率后的下降项。 |
| (13) | 数据、物理、节流损失联合加权 | [exp/exp_long_term_forecasting.py:1064](exp/exp_long_term_forecasting.py#L1064)。代码分别加权热残差、热残差变化和二阶残差，节流项使用配置的固定权重；[同文件:1112](exp/exp_long_term_forecasting.py#L1112) 为其余自适应权重反转梯度后更新和裁剪。 |
| (14) | 用预测与真值之差的平方均值拟合数据，平方热残差约束物理一致性 | [exp/exp_long_term_forecasting.py:1056](exp/exp_long_term_forecasting.py#L1056) · [同文件:441](exp/exp_long_term_forecasting.py#L441)。代码还做尺度归一和可选时间加权。 |
| (15)–(17)、(21)、(23)–(24)、(35) | 通用 PINN 目标、热电类比和附录中的线性权重解释 | PINN 背景落实为联合损失。热支路类比落实为式 (7)–(8)。式 (35) 可用线性层权重解释，发布源码直接调用投影层，未单设附录可视化入口。 |

**复现修正**。作者的 `--physics_dt 60` 参数原本只传给一阶 RC 计算。调用二阶残差时漏传 `dt`，使用函数默认的 1 秒。课程版本将同一采样间隔传给两者，本报告中的 PI-DLinear 结果使用修正后的 60 秒。归一化反变换、阈值与损失形式仍按发布实现。 [一阶调用](exp/exp_long_term_forecasting.py#L857) · [二阶调用](exp/exp_long_term_forecasting.py#L872)

## 4. 运行环境与数据准备

使用 Python 3.12、PyTorch 2.8 CPU、NumPy、pandas、SciPy、scikit-learn 和 Matplotlib。通用入口会导入基线与图模型模块，因此复现环境还需 `torch-geometric`、`PyWavelets` 和 `patool` 等依赖。实际依赖见 [课程复现依赖](course/requirements.txt)。

```powershell
git clone https://github.com/passion-you/PI-DLinear.git
cd PI-DLinear
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.8.0+cpu --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r course/requirements.txt
.venv\Scripts\python.exe course/quick_run.py --output r --epochs 5
.venv\Scripts\python.exe course/analyze_results.py --run r --output figures
```

`r` 应为新目录或空目录。第一条实验命令训练模型并保存预测数组，第二条命令核对数组并生成分析图。若只想检查已发布的实验结果，可直接[使用仓库中的预测文件重绘](#复算与绘图)。

[MIT1.csv](dataset/MIT1/MIT1.csv) 是作者随代码发布的 MIT Supercloud 分钟级 GPU 聚合文件，共 330,508 条。字段顺序为 `minute, utilization_gpu_pct, utilization_memory_pct, temperature_gpu, temperature_memory, power_draw_W`，训练时只将后五列输入模型。完整文件存在少量时间缺口。本次脚本从原表按顺序选择首个连续 10,080 分钟区间，以保持 $\Delta t=60$ s。数据加载器按时间切分 70%/20%/10%，只用训练段拟合 `StandardScaler`。论文 3.1–3.2 节描述的是 Min-Max 归一化。这里按发布代码标准化，并在测试时反变换回 W。 [原始遥测说明](https://github.com/MIT-AI-Accelerator/MIT-Supercloud-Dataset) · [加载器](data_provider/pv_data_loader.py#L75)

### 完整数据单个配置

在仓库根目录运行下列命令可测试完整 MIT1 的 240→20 窗口。Windows 设 `--num_workers 0`。未启用长路径支持时，使用较短的克隆目录与运行目录。硬件有 CUDA 时可选择匹配驱动的 PyTorch 并设 `--gpu_type cuda`。 `--inverse` 让输出指标使用 W；为了按发布代码的默认归一化口径运行，可省略该选项。

```powershell
.venv\Scripts\python.exe -u run.py --task_name long_term_forecast --is_training 1 --model_id pi --model DLinear --data MIT1 --root_path ./dataset/MIT1 --data_path MIT1.csv --features MS --target power_draw_W --freq min --seq_len 240 --label_len 48 --pred_len 20 --enc_in 5 --dec_in 5 --c_out 1 --gpu_type cpu --num_workers 0 --batch_size 64 --use_physics --use_autodiff_physics True --learn_rc False --physics_dt 60 --physics_lambda 0.0025 --init_lambda_r 0.01 --throttle_lambda 0.1 --train_epochs 10 --itr 1 --inverse
```

在 Git Bash 或 Linux 上可用 `bash run_all.sh` 提交全配置网格。脚本结果保存在 `results_2/<setting>/`，包括 `metrics.npy`、`pred.npy`、`true.npy` 和节流样本，默认关闭 WandB。完整 17 模型 × 20 窗口网格属于原论文实验规模，实际检验范围见下一节。 [上游驱动脚本](run_all.sh)

## 5. 本地运行结果

在 Windows CPU 上对 DLinear 和 PI-DLinear 使用相同的 MIT1 切片、随机种子 2021、批大小 64 和最多 5 轮训练。切片从 2021-02-08 17:12 到 2021-02-15 17:11，按时间划分后得到 6,797 个训练窗口、1,757 个验证窗口和 749 个测试窗口。DLinear 完成 5 轮，PI-DLinear 在第 4 轮触发早停。测试使用各自验证损失最低的检查点。

为判断训练模型能否超过最简单的预测规则，另加**持续性预测**。每个窗口只读取历史序列最后一个功率值，把它作为未来 20 分钟每一分钟的预测值。三种方法使用相同的预测起点与实测真值。

| 方法 | MAE（W）↓ | MSE（W²）↓ | RMSE（W）↓ | 绝对误差 P95（W）↓ |
| --- | ---: | ---: | ---: | ---: |
| 持续性预测 | 697.64 | 862,032.47 | 928.46 | **1,970.81** |
| DLinear | **674.30** | **812,739.38** | **901.52** | 1,986.60 |
| PI-DLinear | 712.78 | 895,841.25 | 946.49 | 2,073.23 |

**DLinear 的整体 MAE 最低。** 与 DLinear 相比，PI-DLinear 的 MAE 高 5.71%，RMSE 高 4.99%。本次使用一个随机种子和一种 `240→20` 配置，未运行论文的完整实验网格，也未单独测量修正时间步长的影响。结果不足以判断物理约束在其他负载和时间跨度下的效果。

### 预测误差随提前量的变化

![图 1。每个预测步的平均绝对误差，前五步持续性预测最低，后十五步 DLinear 最低](evidence/lead-mae.png)

**图 1　逐分钟比较。** 每个点是同一提前量在 749 个窗口上的平均绝对误差。第 1 分钟，持续性预测为 431.34 W，低于 DLinear 的 584.01 W。第 6 分钟起，DLinear 连续 15 个预测步的 MAE 最低。到第 20 分钟，DLinear 为 732.31 W，PI-DLinear 为 776.19 W，持续性预测为 782.07 W。横轴表示同一次 20 步预测中的不同提前量，所有点来自同一组模型。

### 绝对误差的分布

![图 2。三种方法的绝对误差累计分布、误差中位数和第 95 百分位数](evidence/error-distribution.png)

**图 2　典型误差与较大误差。** 绝对误差不超过 1 kW 的预测占比，DLinear 为 78.2%，PI-DLinear 和持续性预测均约为 76.1%。若关注第 95 百分位数，持续性预测比 DLinear 低约 16 W。两个指标关注的误差范围不同。

每种方法共有 $749 \times 20 = 14\,980$ 个“预测起点、提前量”组合。滑动窗口相互重叠，覆盖 **768 个不同的目标分钟**。这里用全部组合描述误差分布，不能将它们当作 14,980 次独立试验。

### 预测曲线与事件覆盖

![图 3。第 1 分钟和第 20 分钟的实际功率与两组模型的预测功率](evidence/forecast.png)

**图 3　按时间查看预测偏差。** 上、下两幅图分别固定在第 1 和第 20 个预测步，横轴为按时间排序的预测窗口，纵轴为功率（kW）。同一窗口在两幅图中对应的目标时刻相差 19 分钟。

上游[节流统计](exp/exp_long_term_forecasting.py#L1226)仅取每批首个窗口。此次另外检查全部 749 个测试窗口，在每个预测区间内逐对比较相邻分钟的实测功率，**没有窗口出现超过 15% 的单分钟下降**。该规则只是功率急降的代理指标，数据中也没有硬件节流标签，因此不能据此估算节流召回率。

### 真实终端截图

![图 4。Git Bash 实跑两组模型时的窗口截图，含命令、切片 SHA-256、模型指标和真值一致性检查](evidence/terminal.png)

**图 4　Windows 上的 Git Bash 实验窗口。** 截图记录了重新训练和测试结束时的原始输出。`(749, 20, 1)` 分别表示测试窗口数、预测步数和目标通道数。截图中的 `../../r2` 是本次使用的短输出路径，可替换为第 4 节的 `r`。重新运行后，两个模型的预测、真值与指标文件均与首次运行逐字节一致。

[DLinear 日志](evidence/DLinear.log) · [PI-DLinear 日志](evidence/PI-DLinear.log) · [运行配置与切片哈希](evidence/run-metrics.json) · [逐步误差及分位数](evidence/forecast-summary.json)

### 复算与绘图

在仓库根目录运行下列命令即可从[压缩预测数组](evidence/test-forecasts.npz)重绘图 1 和图 2。该路径只需要 Python、NumPy 和 Matplotlib，无需训练模型。已按第 4 节安装环境时可跳过前两行。

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install numpy==2.3.5 matplotlib==3.9.4
.venv\Scripts\python.exe course/analyze_results.py --bundle evidence/test-forecasts.npz --output figures
```

[复算脚本](course/analyze_results.py)从原始 MIT1 文件重建切片，检查 SHA-256，再校验每个目标值与时间窗口是否对齐。为容纳标准化和反变换的单精度舍入，功率允许 0.002 W 的绝对偏差。检查通过后，[绘图脚本](course/plot_results.py)生成 `lead-mae.png` 和 `error-distribution.png`，同时保存 `forecast-summary.json`。缺少中文字体时图中使用英文标签。

表中两组训练模型的 MAE、MSE、RMSE 沿用终端输出。复算脚本使用双精度计算，MSE 与单精度原始输出相差小于 0.05 W²。持续性预测及三种方法的百分位数均来自复算脚本。

[返回目录](#目录) · [查看开发记录](#7-git-开发记录)

## 6. 检索 Agent 与课程创新方向

参考李宏毅 2026 春 HW2 及 AIDE 的 `draft → debug → improve`，把解空间中的节点设为检索任务与查询，检索结果的相关性和新增证据数作为反馈。Agent 先覆盖三个分支，再补查最低覆盖的分支，保存请求、错误、重试、候选链接以及检索综述。当前记录使用内置策略。可选的语言模型规划器从同一分支的备选查询中选择下一条。 [官方 HW2](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/hw2.pdf) · [AIDE](https://arxiv.org/abs/2502.13138)

```powershell
py -3.12 research_agent/agent.py --budget 10 --report agent_progress.md --journal evidence/agent-run.json
py -3.12 research_agent/agent.py --offline --report offline_review.md --journal offline_run.json
```

在线调用 Crossref 和 arXiv。公开专利和近邻论文由人工核对后保存在 `research_agent/topic.json`，Agent 将它们与抓取的候选记录汇总。可选规划器由环境变量 `AGENT_PLAN_URL` 指定一个接受 chat-completions 格式的地址，`AGENT_PLAN_MODEL` 指定模型，`AGENT_PLAN_KEY` 提供可选访问令牌。查询和备选分支有限定，API 错误时使用内置策略。

初步查重发现，同类数据上已有自适应功率区间，数据中心已有观测器容错和预测功率预算专利。候选方向改为温度遥测可疑时保留多种故障解释，以所有可行假设共享的功率轨迹推导机架新增功率预算，空集或双温度通道失效时冻结新增预算。技术对照、证据缺口和实验计划见 [Agent 进展综述](agent_progress.md) 与 [检索日志](evidence/agent-run.json)。现阶段属于待验证技术方案，专利新颖性、创造性及技术效果尚待进一步核实。

## 7. Git 开发记录

课程开发从上游首提交创建 `coursework/pi-dlinear` 分支，并将完成的提交推送到 Fork 的 `main`。下表按开发顺序列出关键提交，点击短哈希可查看对应的文件差异。

| 日期 | 提交 | 具体改动 | 核查入口 |
| --- | --- | --- | --- |
| 2026-05-29 | [`787cd5e`](https://github.com/mohammad-alshaikh-saleh/PI-DLinear/commit/787cd5e0585b413daf7d28e5f2fda88b3a472dad) | 作者发布初始模型、MIT1 数据与训练代码 | [上游版本](https://github.com/mohammad-alshaikh-saleh/PI-DLinear/tree/787cd5e0585b413daf7d28e5f2fda88b3a472dad) |
| 2026-12-17 | [`4fba06e`](https://github.com/passion-you/PI-DLinear/commit/4fba06e25467833a473b176f3c95326c2646e65f) | 标注论文公式，向二阶热残差传递真实采样间隔 | [公式对照](#3-论文公式与代码对应) |
| 2026-12-17 | [`6e1a2ac`](https://github.com/passion-you/PI-DLinear/commit/6e1a2ac094cd5294cd119d2c5c9c0a970c64f0b3) | 添加检索 Agent、检索日志和相关工作综述 | [检索过程](agent_progress.md#检索过程) |
| 2026-12-17 | [`cfc9ed1`](https://github.com/passion-you/PI-DLinear/commit/cfc9ed14a63f87276c1c76ed1abc816540fd73bf) | 发布课程报告、CPU 复现脚本和首次实验结果 | [首次运行指标](evidence/run-metrics.json) |
| 2026-12-17 | [`ea2111e`](https://github.com/passion-you/PI-DLinear/commit/ea2111e58455e5e3ec752b9edf9498a519a319dc) | 整理终端输出，重新训练并截取实验窗口 | [终端截图](#真实终端截图) |
| 2026-12-17 | [`abfe042`](https://github.com/passion-you/PI-DLinear/commit/abfe042d4147a40dedbf4d94fa584393050c0bcf) | 加入持续性预测、全窗口复算、预测文件与两张分析图 | [复算与绘图](#复算与绘图) |

在本地克隆中可按顺序检查开发历史，并将课程改动与作者的首个版本比较。

```bash
git log --reverse --oneline 787cd5e..HEAD
git diff --stat 787cd5e..HEAD
git show 4fba06e -- exp/exp_long_term_forecasting.py
```

[完整提交历史](https://github.com/passion-you/PI-DLinear/commits/main/) · [课程改动总览](https://github.com/passion-you/PI-DLinear/compare/787cd5e0585b413daf7d28e5f2fda88b3a472dad...main) · [返回目录](#目录) · [仓库首页](README.md)
