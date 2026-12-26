# PI-DLinear 课程复现报告

**[独立阅读 report.md](report.md)　·　[Agent 生成的相关工作综述](agent_progress.md)　·　[课程创新方案与实验](innovation.md)　·　[上游原始说明](UPSTREAM.md)**

**研究问题**　当 GPU 负载突然变化时，在预测器中加入热平衡与节流约束，能否更准确地预测未来 20 分钟的功率？

**复现结论**　取 MIT1 最早三个互不重叠的连续周，各自训练和测试。DLinear 的三周平均绝对误差为 **933.71 W**，PI-DLinear 为 **1,001.31 W**。在这组设置中没有复现论文报告的平均优势。第三周沿用最近一次实测值的误差最低。

**课程扩展**　当温度偏置难以定位时，保留所有合理解释，并根据过去预测误差为新增负载预留余量。648 次人工故障回放中，超配次数从 138 降至 101，代价是平均少分配 0.85 kW。该结果来自离线模拟，未接入真实机架。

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

[三周对照与消融](#三周对照与时间步长消融) · [课程创新原型](#温度读数有偏差时的功率分配) · [逐项专利对照](research_agent/prior_art.md) · [单元测试截图](evidence/budget-terminal.png)

## 项目结构

![PI-DLinear 的数据与模型、实验与图表、检索与报告三组文件](evidence/project-map.svg)

图中路径均相对于仓库根目录。复现实验从 [quick_run.py](course/quick_run.py) 开始，查看物理约束可直接打开 [训练与测试代码](exp/exp_long_term_forecasting.py#L857)。如需核实检索过程，可对照 [Agent 源码](research_agent/agent.py) 和 [在线检索记录](evidence/agent-run.json)。

## 1. 选题资格

| 评分条件 | 证据 |
| --- | --- |
| CCF A 类 | KDD 2026 研究赛道正式会议长文，共 12 页。SIGKDD 属于 CCF 数据库 / 数据挖掘 / 内容检索 A 类。[KDD 论文目录](https://kdd2026.kdd.org/papers/) · [CCF 官方目录](https://www.ccf.org.cn/Academic_Evaluation/DM_CS/) |
| 近 12 个月发布代码 | 上游首提交为 `787cd5e`，提交日期 2026-05-29。公开 `v1.0.0` Release 于 2026-06-02 03:00:31（北京时间）发布。以 2026-12-26 核验日期为准，两个日期都在近 12 个月内。[首提交](https://github.com/mohammad-alshaikh-saleh/PI-DLinear/commit/787cd5e0585b413daf7d28e5f2fda88b3a472dad) · [Release](https://github.com/mohammad-alshaikh-saleh/PI-DLinear/releases/tag/v1.0.0) |
| 本届及历届未被同学选用 | **待课程选题登记表核对。** GitHub 记录可验证代码发布时间和版本，班级查重需依据课程内部记录。 |

## 2. 论文解决的问题

**困难。** 单看短期平均误差，很难判断模型能否及时跟上功率急降并准确预测恢复过程。测量数据又只有总功率，无法直接观察 GPU 和显存分别消耗了多少功率。

**论文的解法。** 用 DLinear 预测未来功率，再在训练期间把预测值分配到 GPU 和显存两个相互传热的节点，检查能量收支、变化速率和高负载时的功率方向。这样可以利用训练期的实测温度给预测器提供额外监督。

输入是过去 $L$ 分钟的 GPU 利用率、显存利用率、GPU 温度、显存温度和总功率。输出是未来 $H$ 分钟的 GPU 集群功率。下文统一用 $H$ 表示预测长度。

### 原文贡献

1. 作者将 PI-DLinear 表述为首个用于该任务的物理信息 DLinear 模型，把多节点集总热 RC 网络融入轻量 DLinear，面向语言、视觉和图神经网络等工作负载，在 240/360/480/600 分钟历史和 5/10/20/40/80 分钟预测跨度上进行系统评估。
2. 作者将这一耦合热约束的推导也列为首创贡献。论文推导两个耦合热节点的时间相关 ODE，将 GPU、显存温度和分配功率关联，并把物理关系写成可微训练约束。
3. 作者研究突发负载中的功率节流及节流后的恢复，并报告了多组窗口上的节流预测和检测改进。文中也给出了 5 分钟跨度的例外，检测优势随设置变化。
4. 论文对比了 16 个 Transformer 和非 Transformer 基线。作者报告跨所有窗口平均后，相对各基线的改进范围为 MSE 0.782%–39.08%、MAE 0.993%–51.82%、RMSE 0.370%–22.28%。
5. 作者发布了代码和实验数据入口，以便复现和扩展。 [原文 §1.2、§3 及附录](https://arxiv.org/html/2605.04074v1) · [作者仓库](https://github.com/mohammad-alshaikh-saleh/PI-DLinear)

### 方法流程与创新位置

图中绿色框标记原论文的三个创新位置，蓝色框是部署时的预测输出。课程新增的功率分配模块另见[创新方案流程图](innovation.md#1-从已有工作到候选发明)。

```mermaid
flowchart TB
    A["过去 L 分钟的五变量序列 · 式 1"] --> B["移动平均分解 · 图 2"]
    B --> C["余项线性投影 · 式 4"]
    B --> D["趋势线性投影 · 式 5"]
    C --> E["相加并取功率通道 · 式 6"]
    D --> E
    E --> F["预测未来 H 分钟的功率 · 式 2"]
    F --> G["均方误差 · 式 3、14"]
    F --> I["创新 1 · 双节点热平衡与变化率 · 式 7–10"]
    F --> J["创新 2 · 利用率和温度节流约束 · 式 11–12"]
    H["训练期监督信号：实测功率、温度、利用率"] --> G
    H --> I
    H --> J
    G --> K["创新 3 · 联合损失与权重更新 · 式 13、14"]
    I --> K
    J --> K
    K -.-> L["反向传播更新线性层"]
    classDef physics fill:#ddf3ed,stroke:#147a68,color:#122e29
    classDef output fill:#e2ebf4,stroke:#476688,color:#132f4c
    class I,J,K physics
    class F output
```

预测阶段到蓝色节点为止。DLinear 对各个通道分别作时间投影，默认在通道间共享同一组权重，最后只取功率通道。未来实测温度和利用率参与训练及验证时的辅助损失，前向预测不依赖这些未来测量。[模型入口](models/DLinear.py#L99-L102) · [监督信号](exp/exp_long_term_forecasting.py#L838-L842)

## 3. 论文公式与代码对应

公式以[作者公开的 v1 预印本](https://arxiv.org/html/2605.04074v1)为准。表中行号可跳转至源码，核心公式旁已加入中文注释。下表用 **训练文件** 指代 [`exp/exp_long_term_forecasting.py`](exp/exp_long_term_forecasting.py)。

| 公式 | 公式含义及实现 | 文件名与行号 |
| --- | --- | --- |
| (1) | 按时间切出 $L$ 行历史，标签序列末 $H$ 行为未来目标 | [pv_data_loader.py 180–189](data_provider/pv_data_loader.py#L180-L189) |
| (2) | $\hat y=f_\theta(X)$。前向映射只读历史，MS 任务取最后一列 | [DLinear.py 77–79](models/DLinear.py#L77-L79) · [训练文件 1051–1054](exp/exp_long_term_forecasting.py#L1051-L1054) |
| (3) | 监督目标是预测误差平方在样本和时间步上的均值。移动平均分解另见图 2 | [训练文件 799–801](exp/exp_long_term_forecasting.py#L799-L801) · [1056–1057](exp/exp_long_term_forecasting.py#L1056-L1057) · [Autoformer_EncDec.py 50–54](layers/Autoformer_EncDec.py#L50-L54) |
| (4) | $H_s=W_sX_s$，余项分支。源码线性层含偏置 | [DLinear.py 55–59](models/DLinear.py#L55-L59) · [71](models/DLinear.py#L71) |
| (5) | $H_t=W_tX_t$，趋势分支 | [DLinear.py 72](models/DLinear.py#L72) |
| (6) | 相加得到各通道预测，换回批次、时间、通道顺序 | [DLinear.py 73–75](models/DLinear.py#L73-L75) |
| (7) | GPU 节点的蓄热等于输入功率减去对环境散热和向显存传热 | [训练文件 418–423](exp/exp_long_term_forecasting.py#L418-L423) |
| (8) | 显存节点接收 GPU 的热流，节点间交换项符号相反 | [训练文件 418–424](exp/exp_long_term_forecasting.py#L418-L424) |
| (9) | 反解并求导，比较预测功率变化率与热平衡推导的变化率。代码同时计算显存项 | [训练文件 157–199](exp/exp_long_term_forecasting.py#L157-L199) · [526–539](exp/exp_long_term_forecasting.py#L526-L539) |
| (10) | $P_g=\alpha\hat P$，$P_m=(1-\alpha)\hat P$。RLS 估得的系数已存为常量，默认 $\alpha=0.5085$ | [训练文件 215–225](exp/exp_long_term_forecasting.py#L215-L225) · [414–416](exp/exp_long_term_forecasting.py#L414-L416) |
| (11) | 两项节流约束合并。发布代码还加入功率与利用率的符号耦合项及持续负载项 | [训练文件 718–731](exp/exp_long_term_forecasting.py#L718-L731) |
| (12) | 对高利用率、以及高温且高利用率两种情况，惩罚预测功率正增量 | [训练文件 667–672](exp/exp_long_term_forecasting.py#L667-L672) · [707–712](exp/exp_long_term_forecasting.py#L707-L712) |
| (13) | 数据、物理、节流损失联合加权。代码细分热损失，反转自适应权重的梯度并裁剪，节流系数固定 | [训练文件 1064–1072](exp/exp_long_term_forecasting.py#L1064-L1072) · [1112–1119](exp/exp_long_term_forecasting.py#L1112-L1119) |
| (14) | 数据项为功率 MSE，物理项为残差平方均值。代码还归一化并可按时间加权 | [训练文件 441–442](exp/exp_long_term_forecasting.py#L441-L442) · [1056–1057](exp/exp_long_term_forecasting.py#L1056-L1057) |

附录式 (15)–(17) 介绍通用物理信息神经网络目标，具体实现见上表的 (13)–(14)。式 (18)–(20) 对应[五变量读取](data_provider/pv_data_loader.py#L91)与[预测输出](models/DLinear.py#L99-L102)。式 (21)–(24) 是热电类比，式 (25)–(30) 推导节点平衡，式 (31)–(34) 推导变化率，分别落实在 (7)–(9)。式 (35) 用单个时间步的权重解释[线性投影](models/DLinear.py#L71-L75)，原文为便于说明略去偏置和双分支求和。

**采样间隔的实现差异。** 上游将 `--physics_dt 60` 传给[一阶热损失](exp/exp_long_term_forecasting.py#L857-L869)，调用二阶残差时漏传该参数，沿用了 1 秒默认值。课程版[二阶调用](exp/exp_long_term_forecasting.py#L872-L882)默认采用相同的 60 秒。添加 `--legacy_second_dt` 只恢复二阶项原有的 1 秒设置，用于[消融对照](#三周对照与时间步长消融)。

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

### 第一周的复现实验

在 Windows CPU 上对 DLinear 和 PI-DLinear 使用相同的 MIT1 切片、随机种子 2021、批大小 64 和最多 5 轮训练。切片从 2021-02-08 17:12 到 2021-02-15 17:11，按时间划分后得到 6,797 个训练窗口、1,757 个验证窗口和 749 个测试窗口。DLinear 完成 5 轮，PI-DLinear 在第 4 轮触发早停。测试使用各自验证损失最低的检查点。

为判断训练模型能否超过最简单的预测规则，另加**持续性预测**。每个窗口只读取历史序列最后一个功率值，把它作为未来 20 分钟每一分钟的预测值。三种方法使用相同的预测起点与实测真值。

| 方法 | MAE（W）↓ | MSE（W²）↓ | RMSE（W）↓ | 绝对误差 P95（W）↓ |
| --- | ---: | ---: | ---: | ---: |
| 持续性预测 | 697.64 | 862,032.47 | 928.46 | **1,970.81** |
| DLinear | **674.30** | **812,739.38** | **901.52** | 1,986.60 |
| PI-DLinear | 712.78 | 895,841.25 | 946.49 | 2,073.23 |

**第一周 DLinear 的整体 MAE 最低。** 与 DLinear 相比，PI-DLinear 的 MAE 高 5.71%，RMSE 高 4.99%。本次使用一个随机种子和一种 `240→20` 配置，未运行论文的完整实验网格。时间步长的影响另做三周对照。结果不足以判断物理约束在其他负载和时间跨度下的效果。

### 预测误差随提前量的变化

![图 1。每个预测步的平均绝对误差，前五步持续性预测最低，后十五步 DLinear 最低](evidence/lead-mae.png)

**图 1　逐分钟比较。** 每个点是首周同一提前量在 749 个窗口上的平均绝对误差。第 1 分钟，持续性预测为 431.34 W，低于 DLinear 的 584.01 W。第 6 分钟起，DLinear 连续 15 个预测步的 MAE 最低。到第 20 分钟，DLinear 为 732.31 W，PI-DLinear 为 776.19 W，持续性预测为 782.07 W。横轴表示同一次 20 步预测中的不同提前量，所有点来自同一组模型。

### 绝对误差的分布

![图 2。三种方法的绝对误差累计分布、误差中位数和第 95 百分位数](evidence/error-distribution.png)

**图 2　典型误差与较大误差。** 绝对误差不超过 1 kW 的预测占比，DLinear 为 78.2%，PI-DLinear 和持续性预测均约为 76.1%。若关注第 95 百分位数，持续性预测比 DLinear 低约 16 W。两个指标关注的误差范围不同。

每种方法共有 $749 \times 20 = 14\,980$ 个“预测起点、提前量”组合。滑动窗口相互重叠，覆盖 **768 个不同的目标分钟**。这里用全部组合描述误差分布，不能将它们当作 14,980 次独立试验。

### 预测曲线与事件覆盖

![图 3。第 1 分钟和第 20 分钟的实际功率与两组模型的预测功率](evidence/forecast.png)

**图 3　按时间查看预测偏差。** 上、下两幅图分别固定在第 1 和第 20 个预测步，横轴为按时间排序的预测窗口，纵轴为功率（kW）。同一窗口在两幅图中对应的目标时刻相差 19 分钟。

上游[节流统计](exp/exp_long_term_forecasting.py#L1227-L1228)仅取每批首个窗口。此次另外检查全部 749 个测试窗口，在每个预测区间内逐对比较相邻分钟的实测功率，**首周没有窗口出现超过 15% 的单分钟下降**。该规则只是功率急降的代理指标，数据中也没有硬件节流标签，因此不能据此估算节流召回率。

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

### 三周对照与时间步长消融

首周没有急降事件，单凭这段数据不足以评价模型面对突变时的表现。因此扩展到原始文件中按时间顺序最早的三个完整周。切片函数只按时间连续性取样，不按误差或急降次数筛选。每周单独划分训练、验证和测试集，重新拟合标准化器并训练三组模型，共 9 次训练。固定随机种子 2021、最多 5 轮、批大小 64、`240→20` 和相同数据顺序。每周 749 个测试窗口。持续性预测无需训练。

![图 5。三个互不重叠时间段上的平均绝对误差对比](evidence/weekly-mae.png)

**图 5　三周测试集 MAE（W）。** 前两周 DLinear 的误差最低，第三周持续性预测更好。两个 PI 版本在图上的差异很小，因此图中只绘制 60 秒版，表中给出两者及未四舍五入前的差值。

| 2021 年时间段 | 持续性预测 | DLinear | PI 二阶 1 s | PI 二阶 60 s | 60 s 减 1 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 02-08 至 02-15 | 697.64 | **674.30** | 712.78 | 712.78 | +0.00055 |
| 02-15 至 02-22 | 1,516.55 | **1,223.12** | 1,293.64 | 1,293.64 | +0.00097 |
| 02-22 至 03-01 | **754.85** | 903.71 | 997.53 | 997.53 | +0.00023 |
| 三周均值 | 989.68 | **933.71** | 1,001.31 | 1,001.31 | +0.00058 |

两个 PI 版本的一阶项均为 60 秒，只改变二阶项。三周的 MAE 变化都小于 0.001 W。修正统一了时间单位，未观察到有实际意义的精度改善。第一周重新生成的 DLinear、PI 二阶 60 s 预测及真值与原单周存档逐元素相同。

**功率急降单独核对。** 为防止滑动窗把同一分钟重复计数，这里每个起点只评估第 1 步，用最后一次实测功率作为分母。若下一分钟实测值或预测值低于它的 85%，分别记为实际急降或预测急降。三周共 2,247 个起点，实测急降分别为 0、30 和 3 次。该定义与首周对整个预测区间内部的扫描不同。

| 一分钟急降代理指标 | 命中 | 漏报 | 误报 |
| --- | ---: | ---: | ---: |
| 持续性预测 | 0 | 33 | 0 |
| DLinear | 4 | 29 | 8 |
| PI-DLinear，二阶 60 s | 4 | 29 | 23 |

两组模型都只命中 4/33 次，PI-DLinear 还多报了 15 次。这个对照只评价严格的一分钟功率急降，未使用硬件节流标签或宽松的事件时间容差，不能直接复现原论文的节流识别率。

使用第 4 节的完整环境运行。下列第一条命令会重新训练，后两条可直接用仓库中的文件复算和重绘，无需执行第一条。

```powershell
.venv\Scripts\python.exe course/week_study.py --train --output weeks-run
.venv\Scripts\python.exe course/week_study.py --bundle evidence/weeks.npz --output checks
.venv\Scripts\python.exe course/plot_studies.py --source evidence --output checks
```

[切片与评分程序](course/week_study.py) · [三周预测及真值](evidence/weeks.npz) · [逐周误差和命中统计](evidence/weeks.json) · [对照图脚本](course/plot_studies.py)

## 6. 检索 Agent 与课程创新方向

### 检索记录怎样改变选题

参考[李宏毅 2026 春 HW2](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/hw2.pdf) 和 [AIDE](https://arxiv.org/abs/2502.13138) 的 `draft → debug → improve`。Agent 先检索三个分支，记录失败和重试。随后优先补查直接相关证据最少的分支，直到用完预算或没有未尝试的检索式。当前默认使用规则规划器。可选语言模型仅从预设查询中选择，不参与结果真伪判定。

| 证据阶段 | 具体结果 | 核查入口 |
| --- | --- | --- |
| 2026-12-17 在线检索 | 通过 Crossref、arXiv 发出 10 次查询，累计返回 51 条记录，初筛去重后保留 9 条 | [保存的请求和结果](evidence/agent-run.json) |
| 2026-12-26 离线重放 | 同一题名或摘要句同时检查场景与任务线索，3 条直接相关，3 条相邻，排除 3 条 | [逐篇依据](agent_progress.md#候选文献筛选) · [命中词位置](evidence/agent-analysis.json) |
| 技术特征比较 | 自动核对 9 项特征。R01 和 R03 均提到预测区间，R03 还包含热引导 | [特征矩阵](agent_progress.md#技术特征对照) · [判定源码](research_agent/screening.py) |
| 人工复核 | 对照论文正文和专利权利要求，确认热约束功率优化、多模型容错已有先例 | [进展综述](agent_progress.md) · [专利及论文对照](research_agent/prior_art.md) |

综述保留 11 项人工复核笔记，其中 3 项与候选重复。原始日志只保存初筛入选项，离线重放不能还原其他文献。自动筛查给出的未命中项仅作为补查线索，不能证明某项技术从未公开。

以下第一条命令可用标准库重放本次分析，第二条执行新一轮在线检索并另存结果，第三条检查筛选逻辑。

```powershell
py -3.12 research_agent/agent.py --offline --as-of 2026-12-26 --report replay.md --analysis replay.json
py -3.12 research_agent/agent.py --budget 10 --report new_review.md --journal new_run.json --analysis new_analysis.json
py -3.12 -m unittest discover -s research_agent -p "test_*.py" -v
```

### 温度读数有偏差时的功率分配

**课程提出的问题。** 如果 GPU 和显存的温度读数与功率不一致，且没有足够证据判断哪一路有偏差，调度器还能为一项持续 20 分钟的新任务分配多少功率？

**方法。** 在两个热节点的总能量和差分方向上校准残差阈值，保留全部通过检验的偏置解释。用已经结束的预测段分别估计功率和温度误差余量。将同一新增功率叠加到 PI-DLinear 的 20 步预测上，求所有候选状态、热节点和预测步都允许的最大值，返回限制来源。没有有效候选、预热不足或基线不可行时冻结增量。

![图 6。五种预算策略在同一组模拟注入上的平均可增配功率及超配次数](evidence/budget-comparison.png)

**图 6　课程创新实验。** 在 27 个预热后的真实起点分别注入 24 种温度扰动，共 648 次配对回放。与只使用一组读数相比，多假设与误差余量使超配从 138 次降至 101 次，平均新增功率从 4.88 kW 降至 4.04 kW。超配按事后真实功率轨迹和未加扰初态计算的模型上限判断。两者可增配功率不同，不能断言在相同供电能力下风险更低。

**验证边界。** MIT1 没有独立机架配电单元记录和故障真值。本次未在真实硬件上执行控制。两路同时低报的集合外合成反例仍有 5/9 个场景过温。该工作是面向发明的课程技术方案和离线原型，尚不能保证专利新颖性、创造性或授权。

[算法推导与创新流程图](innovation.md) · [故障注入](course/fault_replay.py) · [预测驱动的预算原型](course/forecast_budget.py) · [原型运行截图](evidence/budget-terminal.png) · [逐次决策](evidence/forecast-budget.json)

```powershell
.venv\Scripts\python.exe course/fault_replay.py --output checks/fault-replay.json
.venv\Scripts\python.exe course/forecast_budget.py --output checks/forecast-budget.json
.venv\Scripts\python.exe -m unittest course.test_fault_replay course.test_forecast_budget -v
```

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
| 2026-12-17 | [`854fe23`](https://github.com/passion-you/PI-DLinear/commit/854fe234eeab8c5af68a7d1e58c54d4e8c05f955) | 增加目录、结构图和结果分析 | [项目结构](#项目结构) |
| 2026-12-26 | [`9657c87`](https://github.com/passion-you/PI-DLinear/commit/9657c87ad08b1744db3ee92c2f0772e816f2a4b7) | 修正公式编号，补三周对照、采样间隔消融和急降统计 | [三周对照](#三周对照与时间步长消融) |
| 2026-12-26 | [`8ead38b`](https://github.com/passion-you/PI-DLinear/commit/8ead38b52d3eb1620cf450899284175450451c7c) | 增加 Agent 分类、逐特征检索和离线重放 | [候选筛选](agent_progress.md#候选文献筛选) |
| 2026-12-26 | [`1018ad0`](https://github.com/passion-you/PI-DLinear/commit/1018ad0d9018d7a911e51dfe39ca2dcf9b1206e6) | 实现温度故障回放、共享功率上界与测试，补近邻专利对照 | [原型与实验](innovation.md) |

在本地克隆中可按顺序检查开发历史，并将课程改动与作者的首个版本比较。完整报告以 `report.md` 为准，仓库首页同步显示相同正文。可用 `python course/sync_homepage.py --check` 验证两份文件一致。

```bash
git log --reverse --oneline 787cd5e..HEAD
git diff --stat 787cd5e..HEAD
git show 4fba06e -- exp/exp_long_term_forecasting.py
```

[完整提交历史](https://github.com/passion-you/PI-DLinear/commits/main/) · [课程改动总览](https://github.com/passion-you/PI-DLinear/compare/787cd5e0585b413daf7d28e5f2fda88b3a472dad...main) · [返回目录](#目录) · [仓库首页](README.md)
