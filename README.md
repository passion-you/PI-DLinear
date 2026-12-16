# PI-DLinear: A Physics-Aware Framework for Short-Term GPU Power Forecasting of AI Data Centers

## 课程复现

**[课程报告 report.md](report.md)　·　[相关工作检索 Agent 综述](agent_progress.md)　·　[Git 开发记录](report.md#7-git-开发记录)**

| 阅读论文 | 复现实验 | 检查实验结果 |
| --- | --- | --- |
| [选题资格](report.md#1-选题资格) · [方法流程图](report.md#方法流程与创新位置) | [安装与数据准备](report.md#4-运行环境与数据准备) · [运行脚本](course/quick_run.py) | [指标与图表](report.md#5-本地运行结果) · [终端截图](report.md#真实终端截图) |
| [原文贡献](report.md#原文贡献) · [公式与源码行号](report.md#3-论文公式与代码对应) | [免训练重绘](report.md#复算与绘图) · [预测数据](evidence/test-forecasts.npz) | [逐步误差](evidence/forecast-summary.json) · [实验日志](evidence/) |

### 在这段 MIT1 数据上，哪种方法误差最低？

用过去 240 分钟预测接下来 20 分钟。对 749 个测试窗口逐步比较，**第 1–5 分钟沿用最近一次功率读数最准确，第 6–20 分钟 DLinear 的平均绝对误差最低**。整个预测区间内，DLinear、持续性预测和 PI-DLinear 的平均绝对误差分别为 674.30 W、697.64 W 和 712.78 W。结果仅覆盖一周切片和一种窗口配置。

[![逐分钟比较三种预测方法的平均绝对误差，点击查看完整分析](evidence/lead-mae.png)](report.md#5-本地运行结果)

### 项目结构

![按用途查找数据与模型、实验与图表、检索与报告的文件路径](evidence/project-map.svg)

[模型实现](models/DLinear.py) · [物理损失](exp/exp_long_term_forecasting.py) · [实验与绘图脚本](course/) · [检索 Agent](research_agent/) · [全部提交](https://github.com/passion-you/PI-DLinear/commits/main/)

---

## 上游项目说明

Official code for the KDD 2026 paper
**"A Physics-Aware Framework for Short-Term GPU Power Forecasting of AI Data Centers"**
by Mohammad AlShaikh Saleh, Sanjay Chawla, Sertac Bayhan, Haitham Abu-Rub, and Ali Ghrayeb.

PI-DLinear is the first **physics-informed DLinear** model for short-term (5–80 min ahead)
GPU power forecasting in AI data centers. It augments the lightweight
[DLinear](https://arxiv.org/abs/2205.13504) forecaster with a **coupled two-node
resistance–capacitance (2R2C) thermal model** (consistent with Newton's law of cooling),
turning power forecasting into a constrained dynamical inference problem. This improves
accuracy, transient recovery, and power-throttling characterization while keeping
DLinear's tiny computational footprint.

---

## Method at a glance

The total training loss combines a data term with physics-informed regularizers
(paper Eq. 13):

```
L = λ_u · L_data  +  λ_r · L_RC-residual  +  λ_θ · L_throttle
```

* **L_data** — standard MSE between predicted and observed power.
* **L_RC-residual** — residual of the coupled 2R2C thermal ODEs relating GPU power to
  GPU/memory temperature and utilization (Eqs. 7–9). First- and second-order (power-rate)
  residuals are computed; second-order temperature derivatives are obtained via **AutoDiff**
  on an RBF-smoothed interpolant of the observed temperatures.
* **L_throttle** — utilization-aware constraint encoding that sustained high
  GPU/memory utilization should precede power reduction (throttling).

The **RC parameters are fixed** at the paper's RLS-estimated values
(`Cg=5.408e6 J/K, Cm=5.481e6 J/K, Rga=2.037e-3 K/W, Rma=2.055e-3 K/W,
Rgm=6.064e-4 K/W, Ta=27 °C, α=0.5085`; Fig. 2). The loss weights are **self-adaptive**,
updated by gradient ascent in log-space.

---

## Repository structure

```
MIT_Codes_Github/
├── run.py                       # main entry point (argument parsing, train/test loop)
├── run_all.sh                   # driver: every model × every (seq_len, pred_len) case
├── requirements.txt
├── exp/
│   ├── exp_long_term_forecasting.py   # PI-DLinear physics losses + training/eval logic
│   ├── exp_basic.py                   # model registry
│   ├── PI_DLinear_Runs.txt            # original author run commands (reference)
│   └── Other_Models.txt               # original baseline run commands (reference)
├── models/                      # DLinear + 16 SOTA baselines (TSLib)
├── layers/                      # shared neural-network building blocks
├── data_provider/
│   ├── data_factory.py
│   ├── data_loader.py
│   └── pv_data_loader.py        # MIT1 dataset loader (Dataset_PV_Custom)
├── dataset/MIT1/
│   └── MIT1.csv                 # MIT Supercloud GPU trace (5 co-variates)
└── utils/
```

## The dataset (`dataset/MIT1/MIT1.csv`)

A real operational trace from the **MIT Supercloud** GPU cluster (NVIDIA V100),
sampled at **1-minute** granularity. Per the paper, **5 co-variates** are used
(memory-free and memory-used are dropped due to low correlation), in this column order:

| index | column                    | role               |
|------:|---------------------------|--------------------|
| 0     | `utilization_gpu_pct`     | input              |
| 1     | `utilization_memory_pct`  | input              |
| 2     | `temperature_gpu`         | input (physics)    |
| 3     | `temperature_memory`      | input (physics)    |
| 4     | `power_draw_W`            | **target**         |

So all runs use `--enc_in 5 --dec_in 5 --c_out 1 --features MS`. Data is
z-score-standardized (a scaler is fit on the training split and cached as
`MIT1_MS_scaler.pkl`); the physics loss inverse-transforms back to physical units so the
fixed SI RC parameters are dimensionally consistent.

---

## Installation

```bash
# 1) create an environment (Python 3.9+)
conda create -n pidlinear python=3.9 -y
conda activate pidlinear

# 2) install PyTorch matching your CUDA (see https://pytorch.org), e.g. CUDA 12.x:
pip install torch --index-url https://download.pytorch.org/whl/cu126

# 3) install the rest
pip install -r requirements.txt
```

> **Note (conda + system tools):** do **not** put a conda env's `lib/` on
> `LD_LIBRARY_PATH` (some TensorFlow setups do this). It shadows system libraries and
> breaks `bash`, `git`, etc. PyTorch finds its CUDA libraries via RPATH and does not need it.

---

## Quick start

Train + evaluate **PI-DLinear** for one window (look-back 240 min, horizon 20 min):

```bash
python -u run.py \
  --task_name long_term_forecast --is_training 1 \
  --root_path ./dataset/MIT1/ --data_path MIT1.csv --data MIT1 \
  --model DLinear --features MS --target power_draw_W \
  --seq_len 240 --pred_len 20 --enc_in 5 --dec_in 5 --c_out 1 \
  --use_physics --use_autodiff_physics True --learn_rc False \
  --physics_dt 60 --physics_lambda 0.0025 --init_lambda_r 0.01 --throttle_lambda 0.1 \
  --train_epochs 10 --itr 1
```

Train a **baseline** (e.g. DLinear) for the same window — just drop the physics flags:

```bash
python -u run.py --task_name long_term_forecast --is_training 1 \
  --root_path ./dataset/MIT1/ --data_path MIT1.csv --data MIT1 \
  --model DLinear --features MS --target power_draw_W \
  --seq_len 240 --pred_len 20 --enc_in 5 --dec_in 5 --c_out 1 \
  --train_epochs 10 --itr 1
```

Metrics (MSE/MAE/RMSE/MAPE) print to stdout, append to
`result_long_term_forecast.txt`, and arrays are saved under `./results_2/<setting>/`.

---

## Reproduce all models and cases (`run_all.sh`)

`run_all.sh` runs **PI-DLinear + all 16 SOTA baselines** across every look-back window
`seq_len ∈ {240, 360, 480, 600}` and horizon `pred_len ∈ {5, 10, 20, 40, 80}`
(Transformer, iTransformer, TimeXer, TiDE, TSMixer, Reformer, PatchTST,
Nonstationary Transformer, LightTS, FiLM, FEDformer, Pyraformer, DLinear, Crossformer,
NLinear, Linear).

```bash
# full paper grid (17 models × 20 windows — this is long; use a GPU)
bash run_all.sh

# fast sanity check (PI-DLinear + DLinear, seq_len=240, pred_len in {5,20}, 1 epoch)
QUICK=1 bash run_all.sh

# subset of models and/or windows
MODELS="PI-DLinear DLinear TiDE" SEQ_LENS="240 360" PRED_LENS="5 20" bash run_all.sh

# enable Weights & Biases logging (otherwise off by default)
USE_WANDB=True bash run_all.sh
```

Per-run logs are written to `logs/<setting>.log`.

---

## Key arguments

| Argument | Default | Meaning |
|---|---|---|
| `--model` | — | `DLinear` (use with physics flags for **PI-DLinear**) or any baseline |
| `--seq_len` / `--pred_len` | 96 / 96 | look-back window / forecast horizon (minutes) |
| `--use_physics` | off | enable the physics-informed loss (PI-DLinear) |
| `--use_autodiff_physics` | False | add the second-order (power-rate) AutoDiff constraint |
| `--learn_rc` | False | keep RC params **fixed** at paper values (True ⇒ relearn them) |
| `--physics_dt` | 1.0 | inter-sample interval **in seconds** (use **60** for the 1-min MIT1 trace) |
| `--physics_lambda` | 0.1 | physics weight (used when adaptive weighting is off) |
| `--init_lambda_r` | 0.005 | initial thermal-residual weight |
| `--throttle_lambda` | 0.1 | throttling-loss weight |
| `--adaptive_lambda` | True | self-adaptive loss weights via log-space gradient ascent |
| `--use_wandb` | False | log to Weights & Biases (`wandb login` first) |
| `--save_test_plots` | False | save per-sample prediction PDFs (slow; off for grid search) |

---

## Implementation notes (for faithful reproduction)

* **`physics_dt = 60`.** The RC parameters are SI (`J/K`, `K/W`), so the time step must be
  in **seconds**; the trace is 1-minute-sampled ⇒ `dt = 60`. `run_all.sh` sets this for you.
* **Fixed RC parameters.** By default the 2R2C parameters are held fixed at the paper's
  RLS values (Fig. 2). Pass `--learn_rc True` to learn them jointly instead.
* **Normalization.** The released loader uses `StandardScaler` (z-score). The paper text
  mentions Min-Max normalization; results are robust to this choice, and the physics
  residuals are computed in physical units regardless via inverse-transform.

---

## Citation

```bibtex
@inproceedings{alshaikhsaleh2026pidlinear,
  title     = {A Physics-Aware Framework for Short-Term GPU Power Forecasting of AI Data Centers},
  author    = {AlShaikh Saleh, Mohammad and Chawla, Sanjay and Bayhan, Sertac and Abu-Rub, Haitham and Ghrayeb, Ali},
  booktitle = {Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '26)},
  year      = {2026},
  address   = {Jeju Island, Republic of Korea},
  publisher = {ACM},
  doi       = {10.1145/3770855.3818033}
}
```

## License

The code is released under the **MIT License** (see `LICENSE`). The paper is licensed under
CC BY 4.0. The model framework builds on the
[Time-Series-Library (TSLib)](https://github.com/thuml/Time-Series-Library).
