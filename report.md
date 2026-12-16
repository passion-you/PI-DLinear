# PI-DLinear 课程复现报告

- **选题** · A Physics-Aware Framework for Short-Term GPU Power Forecasting of AI Data Centers
- **作者** · Mohammad AlShaikh Saleh、Sanjay Chawla、Sertac Bayhan、Haitham Abu-Rub、Ali Ghrayeb
- **论文** · KDD 2026，pp. 4115–4126，DOI `10.1145/3770855.3818033`。公式编号采用作者公开的 arXiv v1。 [正式书目](https://elmi.hbku.edu.qa/en/publications/a-physics-aware-framework-for-short-term-gpu-power-forecasting-of-2/) · [作者预印本](https://arxiv.org/html/2605.04074v1)
- **仓库** · [作者源码](https://github.com/mohammad-alshaikh-saleh/PI-DLinear) · [课程项目 Fork](https://github.com/passion-you/PI-DLinear) · [相关工作检索 Agent 进展](agent_progress.md)

## 1. 选题资格

| 评分条件 | 证据 |
| --- | --- |
| CCF A 类 | KDD 2026 研究赛道正式会议长文，共 12 页。SIGKDD 属于 CCF 数据库 / 数据挖掘 / 内容检索 A 类。[KDD 论文目录](https://kdd2026.kdd.org/papers/) · [CCF 官方目录](https://www.ccf.org.cn/Academic_Evaluation/DM_CS/) |
| 近 12 个月发布代码 | 上游首提交为 `787cd5e`，提交日期 2026-05-29。公开 `v1.0.0` Release 于 2026-06-02 02:00:31（北京时间）发布。以 2026-12-17 核验日期为准，两个日期都在近 12 个月内。[首提交](https://github.com/mohammad-alshaikh-saleh/PI-DLinear/commit/787cd5e0585b413daf7d28e5f2fda88b3a472dad) · [Release](https://github.com/mohammad-alshaikh-saleh/PI-DLinear/releases/tag/v1.0.0) |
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
    D --> E["双线性投影 · 式 4–6"]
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
```

[MIT1.csv](dataset/MIT1/MIT1.csv) 是作者随代码发布的 MIT Supercloud 分钟级 GPU 聚合文件，共 330,508 条。字段顺序为 `minute, utilization_gpu_pct, utilization_memory_pct, temperature_gpu, temperature_memory, power_draw_W`，训练时只将后五列输入模型。完整文件存在少量时间缺口。本次脚本从原表按顺序选择首个连续 10,080 分钟区间，以保持 $\Delta t=60$ s。数据加载器按时间切分 70%/20%/10%，只用训练段拟合 `StandardScaler`。论文 3.1–3.2 节描述的是 Min-Max 归一化。这里按发布代码标准化，并在测试时反变换回 W。 [原始遥测说明](https://github.com/MIT-AI-Accelerator/MIT-Supercloud-Dataset) · [加载器](data_provider/pv_data_loader.py#L75)

### 完整数据单个配置

在仓库根目录运行下列命令可测试完整 MIT1 的 240→20 窗口。Windows 设 `--num_workers 0`。未启用长路径支持时，使用较短的克隆目录与运行目录。硬件有 CUDA 时可选择匹配驱动的 PyTorch 并设 `--gpu_type cuda`。 `--inverse` 让输出指标使用 W；为了按发布代码的默认归一化口径运行，可省略该选项。

```powershell
.venv\Scripts\python.exe -u run.py --task_name long_term_forecast --is_training 1 --model_id pi --model DLinear --data MIT1 --root_path ./dataset/MIT1 --data_path MIT1.csv --features MS --target power_draw_W --freq min --seq_len 240 --label_len 48 --pred_len 20 --enc_in 5 --dec_in 5 --c_out 1 --gpu_type cpu --num_workers 0 --batch_size 64 --use_physics --use_autodiff_physics True --learn_rc False --physics_dt 60 --physics_lambda 0.0025 --init_lambda_r 0.01 --throttle_lambda 0.1 --train_epochs 10 --itr 1 --inverse
```

在 Git Bash 或 Linux 上可用 `bash run_all.sh` 提交全配置网格。脚本结果保存在 `results_2/<setting>/`，包括 `metrics.npy`、`pred.npy`、`true.npy` 和节流样本，默认关闭 WandB。完整 17 模型 × 20 窗口网格属于原论文实验规模，实际检验范围见下一节。 [上游驱动脚本](run_all.sh)

## 5. 本地运行结果

在 Windows CPU 上实跑两组 `240→20`，使用同一真实数据切片、随机种子 2021、批大小 64 和最多 5 个 epoch。DLinear 完成 5 轮，PI-DLinear 在第 4 轮触发早停，测试使用各自验证损失最低的检查点。切片覆盖 2021-02-08 17:12 至 2021-02-15 17:11，划分后含 6,797 个训练窗、1,757 个验证窗、749 个测试窗。两组模型评估用到相同的真实功率数组，按保存的预测与真值重算并核对三个指标。

| 模型 | MAE（W） | MSE（W²） | RMSE（W） |
| --- | ---: | ---: | ---: |
| DLinear | 674.30 | 812,739.38 | 901.52 |
| PI-DLinear | 712.78 | 895,841.25 | 946.49 |

相对 DLinear，PI-DLinear 的 MAE 变化 +5.71%，RMSE 变化 +4.99%。这些差异来自同一周、单个窗口配置和一次训练。 全部 20 组窗口与基线网格未运行。上游测试时的节流计数每批只读第一个窗口，并将功率跌幅作为事件代理，因此截图中的节流计数不作为节流准确率结论。

![本地运行输出。图中取自保存的真实进程日志及指标数组](evidence/run-output.png)

![第 1 和 20 分钟预测步在测试集上的功率对比](evidence/forecast.png)

[原始 DLinear 日志](evidence/DLinear.log) · [原始 PI-DLinear 日志](evidence/PI-DLinear.log) · [复现配置、切片哈希与指标](evidence/run-metrics.json)

## 6. 检索 Agent 与课程创新方向

参考李宏毅 2026 春 HW2 及 AIDE 的 `draft → debug → improve`，把解空间中的节点设为检索任务与查询，检索结果的相关性和新增证据数作为反馈。Agent 先覆盖三个分支，再补查最低覆盖的分支，保存请求、错误、重试、候选链接以及检索综述。当前记录使用内置策略。可选的语言模型规划器从同一分支的备选查询中选择下一条。 [官方 HW2](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/hw2.pdf) · [AIDE](https://arxiv.org/abs/2502.13138)

```powershell
py -3.12 research_agent/agent.py --budget 10 --report agent_progress.md --journal evidence/agent-run.json
py -3.12 research_agent/agent.py --offline --report offline_review.md --journal offline_run.json
```

在线调用 Crossref 和 arXiv。公开专利和近邻论文由人工核对后保存在 `research_agent/topic.json`，Agent 将它们与抓取的候选记录汇总。可选规划器由环境变量 `AGENT_PLAN_URL` 指定一个接受 chat-completions 格式的地址，`AGENT_PLAN_MODEL` 指定模型，`AGENT_PLAN_KEY` 提供可选访问令牌。查询和备选分支有限定，API 错误时使用内置策略。

初步查重发现，同类数据上已有自适应功率区间，数据中心已有观测器容错和预测功率预算专利。候选方向改为温度遥测可疑时保留多种故障解释，以所有可行假设共享的功率轨迹推导机架新增功率预算，空集或双温度通道失效时冻结新增预算。技术对照、证据缺口和实验计划见 [Agent 进展综述](agent_progress.md) 与 [检索日志](evidence/agent-run.json)。现阶段属于待验证技术方案，专利新颖性、创造性及技术效果尚待进一步核实。

## 7. Git 复现记录

上游基点为 `787cd5e0585b413daf7d28e5f2fda88b3a472dad`。课程提交从该版本创建 `coursework/pi-dlinear`，按公式与时间修正、检索 Agent、报告与实验材料执行独立提交。`git log --oneline` 可查看每次提交，`git diff 787cd5e..HEAD` 可审核课程改动。GitHub 项目首页的 README 提供本报告与 Agent 综述入口。
