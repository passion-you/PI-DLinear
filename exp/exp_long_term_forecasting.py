import os
import time
import warnings

import numpy as np
import torch
import torch.nn as nn
import wandb
from torch import optim

from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.dtw_metric import accelerated_dtw
from utils.metrics import metric
from utils.tools import EarlyStopping, adjust_learning_rate, visual
import matplotlib.pyplot as plt
import math
import pandas as pd

warnings.filterwarnings('ignore')

# ========================
# Feature indices for MIT1
# ========================
# The released MIT1.csv (dataset/MIT1/MIT1.csv) has a leading time column
# ("minute") followed by exactly the 5 co-variates used in the paper
# (the paper drops memory_free / memory_used due to low correlation):
#
#   minute, utilization_gpu_pct, utilization_memory_pct,
#           temperature_gpu, temperature_memory, power_draw_W
#
# The data loader (Dataset_PV_Custom) drops the time column and keeps the
# remaining columns *in order*, so the variate indices below match the CSV.
FEATURES_MIT1 = [
    "utilization_gpu_pct",      # 0
    "utilization_memory_pct",   # 1
    "temperature_gpu",          # 2
    "temperature_memory",       # 3
    "power_draw_W",             # 4 (target)
]

IDX_UTIL_GPU  = 0
IDX_UTIL_MEM  = 1
IDX_TEMP_GPU  = 2
IDX_TEMP_MEM  = 3
IDX_POWER     = 4


# ========================
# THROTTLING DETECTION UTILITIES
# ========================
def detect_throttling_events(power: torch.Tensor, threshold_pct: float = 0.15) -> torch.Tensor:
    power_padded = torch.cat([power[:, :1], power], dim=1)
    power_diff = power - power_padded[:, :-1]
    power_pct_change = power_diff / (power_padded[:, :-1] + 1e-6)
    throttle_mask = power_pct_change < -threshold_pct
    return throttle_mask


# ========================
# SMOOTH INTERPOLATION FOR AUTODIFF ON OBSERVED DATA
# ========================
class SmoothTemperatureInterpolator(nn.Module):
    """
    Creates a smooth, differentiable representation of observed temperatures.
    
    Uses cubic spline-like interpolation via learnable basis functions to allow
    autodiff computation of dT/dt and d²T/dt² from OBSERVED temperature data.
    
    This is NOT a prediction network - it just smooths the observed data
    to enable clean derivative computation.
    """
    def __init__(self, num_basis=16):
        super().__init__()
        self.num_basis = num_basis
        # Learnable smoothing parameters
        self.smoothing_weight = nn.Parameter(torch.tensor(0.1))
    
    def forward(self, T_obs, t):
        """
        Create smooth interpolation of observed temperatures.
        
        Args:
            T_obs: Observed temperatures [B, H] 
            t: Time tensor [B, H] with requires_grad=True
        
        Returns:
            T_smooth: Smoothed temperatures [B, H] connected to t via computational graph
        """
        B, H = T_obs.shape
        
        # Create basis functions (Gaussian RBF centered at each observation point)
        # This creates a smooth function that passes through observations
        t_centers = torch.linspace(0, 1, H, device=T_obs.device, dtype=T_obs.dtype)
        
        # Bandwidth for RBF (controls smoothness)
        bandwidth = self.smoothing_weight.abs() + 0.05  # Ensure positive
        
        # Compute RBF weights: [B, H, H] - weight of each center for each query point
        # t: [B, H] -> [B, H, 1]
        # t_centers: [H] -> [1, 1, H]
        t_expanded = t.unsqueeze(-1)  # [B, H, 1]
        centers_expanded = t_centers.unsqueeze(0).unsqueeze(0)  # [1, 1, H]
        
        # RBF kernel
        distances = (t_expanded - centers_expanded) ** 2  # [B, H, H]
        weights = torch.exp(-distances / (2 * bandwidth ** 2))  # [B, H, H]
        
        # Normalize weights
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-8)  # [B, H, H]
        
        # Interpolate: weighted sum of observed values
        # T_obs: [B, H] -> [B, 1, H]
        T_obs_expanded = T_obs.unsqueeze(1)  # [B, 1, H]
        
        # Weighted sum: [B, H, H] @ [B, H, 1] or einsum
        T_smooth = torch.einsum('bhc,bc->bh', weights, T_obs)  # [B, H]
        
        return T_smooth


def _rbf_smooth_series(series: torch.Tensor, t: torch.Tensor, smoothing_weight=0.1) -> torch.Tensor:
    """RBF smoothing/interpolation for any 1D time series.

    Args:
        series: [B, H] values (can require grad, e.g., predictions).
        t:      [B, H] query points in *normalized* time (typically linspace(0,1,H)).
                Each output series_smooth[b,h] depends only on t[b,h] (no cross-time coupling),
                so autograd.grad w.r.t t yields a pointwise derivative.
        smoothing_weight: scalar (float or tensor). Larger => smoother.

    Returns:
        series_smooth: [B, H]
    """
    B, H = series.shape
    device, dtype = series.device, series.dtype

    # RBF centers at observation points in normalized time
    t_centers = torch.linspace(0.0, 1.0, H, device=device, dtype=dtype)  # [H]

    sw = torch.as_tensor(smoothing_weight, device=device, dtype=dtype)
    bandwidth = sw.abs() + 0.05  # strictly positive

    # distances: [B, H, H]
    t_expanded = t.unsqueeze(-1)  # [B, H, 1]
    centers_expanded = t_centers.view(1, 1, H)  # [1, 1, H]
    distances_sq = (t_expanded - centers_expanded) ** 2

    weights = torch.exp(-distances_sq / (2.0 * bandwidth ** 2))  # [B, H, H]
    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-8)

    # weighted sum across centers
    series_smooth = torch.einsum('bhc,bc->bh', weights, series)
    return series_smooth


def compute_series_derivatives_autodiff(
    series: torch.Tensor,
    t: torch.Tensor,
    smoothing_weight=0.1,
    need_second: bool = True,
):
    """Compute d(series)/dt (and optionally d²(series)/dt²) via autograd.

    series is first smoothed with an RBF interpolant so the derivative is stable.

    Returns:
        series_smooth: [B, H]
        d1_dt:         [B, H]
        d2_dt2:        [B, H] (zeros if need_second=False)
    """
    series_smooth = _rbf_smooth_series(series, t, smoothing_weight=smoothing_weight)

    d1_dt = torch.autograd.grad(
        outputs=series_smooth,
        inputs=t,
        grad_outputs=torch.ones_like(series_smooth),
        create_graph=True,
        retain_graph=True,
        allow_unused=True,
    )[0]
    if d1_dt is None:
        d1_dt = torch.zeros_like(series_smooth)

    if not need_second:
        d2_dt2 = torch.zeros_like(series_smooth)
        return series_smooth, d1_dt, d2_dt2

    d2_dt2 = torch.autograd.grad(
        outputs=d1_dt,
        inputs=t,
        grad_outputs=torch.ones_like(d1_dt),
        create_graph=True,
        retain_graph=True,
        allow_unused=True,
    )[0]
    if d2_dt2 is None:
        d2_dt2 = torch.zeros_like(series_smooth)

    return series_smooth, d1_dt, d2_dt2


def compute_derivatives_autodiff_from_observed(T_obs, t, smoothing_weight=0.1):
    """Backwards-compatible wrapper for observed temperatures."""
    return compute_series_derivatives_autodiff(T_obs, t, smoothing_weight=smoothing_weight, need_second=True)


# ========================
# PHYSICS / CONSTRAINT LOSS (RC network)
# ========================
# Paper-reported RC parameters for the aggregate GPU rack (Fig. 2 caption).
# Estimated via Recursive Least Squares (RLS) on the training data and then kept
# FIXED for validation and testing. Units: Cg/Cm in J/K, Rga/Rma/Rgm in K/W,
# Ta in degrees Celsius, alpha dimensionless in [0,1].
PAPER_RC_PARAMS = {
    'Cg':  5.408e6,
    'Cm':  5.481e6,
    'Rga': 2.037e-3,
    'Rma': 2.055e-3,
    'Rgm': 6.064e-4,
    'Ta':  27.0,
    'alpha': 0.5085,
    # smoothing controls the RBF interpolant used for stable AutoDiff derivatives.
    # It is an implementation detail (not a physical RC parameter) and is held fixed.
    'smoothing': 0.1,
}


class _RCPhysicsParams(nn.Module):
    """Coupled 2R2C thermal-network parameters.

    By default the parameters are FIXED at the paper's RLS-estimated values
    (PAPER_RC_PARAMS), matching Fig. 2 of the paper ("pre-estimated via RLS ...
    then kept fixed for validation and testing"). Set ``learnable=True`` to relearn
    them jointly with the model (the legacy behaviour, exposed via ``--learn_rc``).

    Positive parameters (Cg, Cm, Rga, Rma, Rgm) are represented in log-space so that
    they stay strictly positive when learned; Ta is unconstrained; alpha is mapped to
    (0, 1) through a sigmoid. The ``forward`` signature is unchanged so the downstream
    physics loss code does not need to know whether the params are fixed or learned.
    """

    def __init__(self, learnable: bool = False, init: dict = None):
        super().__init__()
        init = dict(PAPER_RC_PARAMS if init is None else init)
        self.learnable = bool(learnable)
        self.eps = 1e-6

        log_Cg  = math.log(init['Cg'])
        log_Cm  = math.log(init['Cm'])
        log_Rga = math.log(init['Rga'])
        log_Rma = math.log(init['Rma'])
        log_Rgm = math.log(init['Rgm'])
        Ta0     = float(init['Ta'])
        a0      = float(min(max(init['alpha'], 1e-4), 1 - 1e-4))
        logit_a = math.log(a0 / (1.0 - a0))
        smooth0 = float(init['smoothing'])

        def make(value):
            t = torch.tensor(float(value))
            return nn.Parameter(t) if self.learnable else t

        if self.learnable:
            self.log_Cg  = nn.Parameter(torch.tensor(log_Cg))
            self.log_Cm  = nn.Parameter(torch.tensor(log_Cm))
            self.log_Rga = nn.Parameter(torch.tensor(log_Rga))
            self.log_Rma = nn.Parameter(torch.tensor(log_Rma))
            self.log_Rgm = nn.Parameter(torch.tensor(log_Rgm))
            self.raw_Ta    = nn.Parameter(torch.tensor(Ta0))
            self.raw_alpha = nn.Parameter(torch.tensor(logit_a))
        else:
            # Register as buffers so they move with .to(device) but are never trained.
            self.register_buffer('log_Cg',  torch.tensor(log_Cg))
            self.register_buffer('log_Cm',  torch.tensor(log_Cm))
            self.register_buffer('log_Rga', torch.tensor(log_Rga))
            self.register_buffer('log_Rma', torch.tensor(log_Rma))
            self.register_buffer('log_Rgm', torch.tensor(log_Rgm))
            self.register_buffer('raw_Ta',    torch.tensor(Ta0))
            self.register_buffer('raw_alpha', torch.tensor(logit_a))
        # smoothing is always fixed (implementation detail of the AutoDiff interpolant)
        self.register_buffer('smoothing_const', torch.tensor(smooth0))

    def forward(self):
        Cg  = torch.exp(self.log_Cg)
        Cm  = torch.exp(self.log_Cm)
        Rga = torch.exp(self.log_Rga)
        Rma = torch.exp(self.log_Rma)
        Rgm = torch.exp(self.log_Rgm)
        Ta  = self.raw_Ta
        alpha = torch.sigmoid(self.raw_alpha)
        smoothing = self.smoothing_const
        return Cg, Cm, Rga, Rma, Rgm, Ta, alpha, smoothing

    def get_params_dict(self):
        Cg, Cm, Rga, Rma, Rgm, Ta, alpha, smoothing = self.forward()
        return {
            'rc/Cg': Cg.item(),
            'rc/Cm': Cm.item(),
            'rc/Rga': Rga.item(),
            'rc/Rma': Rma.item(),
            'rc/Rgm': Rgm.item(),
            'rc/Ta': Ta.item(),
            'rc/alpha': alpha.item(),
            'rc/smoothing': smoothing.item(),
        }


# ========================
# ADAPTIVE LOSS WEIGHTS
# ========================
class _AdaptiveLossWeights(nn.Module):
    def __init__(
        self, 
        init_lambda_u: float = 1.0,
        init_lambda_r: float = 0.005,
        init_lambda_rate: float = 0.001,
        init_lambda_second: float = 0.001,
        log_lambda_min: float = -6.0,
        log_lambda_max: float = 2.0,
    ):
        super().__init__()
        self.log_lambda_u = nn.Parameter(torch.tensor(math.log(max(init_lambda_u, 1e-8))))
        self.log_lambda_r = nn.Parameter(torch.tensor(math.log(max(init_lambda_r, 1e-8))))
        self.log_lambda_rate = nn.Parameter(torch.tensor(math.log(max(init_lambda_rate, 1e-8))))
        self.log_lambda_second = nn.Parameter(torch.tensor(math.log(max(init_lambda_second, 1e-8))))
        self.log_lambda_min = log_lambda_min
        self.log_lambda_max = log_lambda_max
    
    def forward(self):
        lambda_u = torch.exp(self.log_lambda_u)
        lambda_r = torch.exp(self.log_lambda_r)
        lambda_rate = torch.exp(self.log_lambda_rate)
        lambda_second = torch.exp(self.log_lambda_second)
        return lambda_u, lambda_r, lambda_rate, lambda_second
    
    def clip_weights(self):
        with torch.no_grad():
            self.log_lambda_u.clamp_(self.log_lambda_min, self.log_lambda_max)
            self.log_lambda_r.clamp_(self.log_lambda_min, self.log_lambda_max)
            self.log_lambda_rate.clamp_(self.log_lambda_min, self.log_lambda_max)
            self.log_lambda_second.clamp_(self.log_lambda_min, self.log_lambda_max)
    
    def get_weights_dict(self):
        lambda_u, lambda_r, lambda_rate, lambda_second = self.forward()
        return {
            'weights/lambda_u': lambda_u.item(),
            'weights/lambda_r': lambda_r.item(),
            'weights/lambda_rate': lambda_rate.item(),
            'weights/lambda_second': lambda_second.item(),
        }


def _finite_difference_dt(T: torch.Tensor, dt: float) -> torch.Tensor:
    dT = (T[:, 1:] - T[:, :-1]) / float(dt)
    dT = torch.cat([dT, dT[:, -1:].clone()], dim=1)
    return dT


def rc_physics_loss_from_observed_temps(
    p_pred: torch.Tensor,
    tg_obs: torch.Tensor,
    tm_obs: torch.Tensor,
    rc_params: _RCPhysicsParams,
    dt: float = 1.0,
    use_time_weighting: bool = True,
    use_autodiff: bool = False,
    device: torch.device = None,
):
    """First-order 2R2C physics loss.

    If use_autodiff=True, dTg/dt and dTm/dt are computed via autograd on a smooth
    interpolant (stable derivatives). Otherwise, finite differences are used.

    Note: t is treated as normalized time in [0,1] for the interpolant. The dt argument
    is used to scale derivatives to physical time.
    """
    if p_pred.dim() == 3 and p_pred.size(-1) == 1:
        p_pred = p_pred[..., 0]
    if tg_obs.dim() == 3 and tg_obs.size(-1) == 1:
        tg_obs = tg_obs[..., 0]
    if tm_obs.dim() == 3 and tm_obs.size(-1) == 1:
        tm_obs = tm_obs[..., 0]

    if device is None:
        device = p_pred.device

    Cg, Cm, Rga, Rma, Rgm, Ta, alpha, smoothing = rc_params()

    B, H = p_pred.shape
    if H < 2:
        z = torch.tensor(0.0, device=device, dtype=p_pred.dtype)
        return z, z

    if use_autodiff:
        with torch.enable_grad():
            t = torch.linspace(0.0, 1.0, H, device=device, dtype=p_pred.dtype)
            t = t.unsqueeze(0).expand(B, -1).clone().requires_grad_(True)

            _, dTg_dt_norm, _ = compute_series_derivatives_autodiff(
                tg_obs, t, smoothing_weight=smoothing, need_second=False
            )
            _, dTm_dt_norm, _ = compute_series_derivatives_autodiff(
                tm_obs, t, smoothing_weight=smoothing, need_second=False
            )

        time_scale = float(max((H - 1) * dt, 1e-6))
        inv_ts = 1.0 / time_scale
        dTg = dTg_dt_norm * inv_ts
        dTm = dTm_dt_norm * inv_ts
    else:
        dTg = _finite_difference_dt(tg_obs, dt=dt)
        dTm = _finite_difference_dt(tm_obs, dt=dt)

    # PI-DLinear paper Eq. (10): split observed total power by alpha.
    Pg = alpha * p_pred
    Pm = (1.0 - alpha) * p_pred

    # PI-DLinear paper Eqs. (7)-(8), (22), (25)-(30): thermal flows and node balances.
    q_ga = (tg_obs - Ta) / Rga
    q_ma = (tm_obs - Ta) / Rma
    q_gm = (tg_obs - tm_obs) / Rgm

    r_g = (Cg * dTg) - (Pg - q_ga - q_gm)
    r_m = (Cm * dTm) - (Pm - q_ma + q_gm)

    # Normalize to stabilize training across scales
    scale = (torch.std(p_pred).detach() + torch.std(tg_obs).detach() + 1e-6)
    r_g = r_g / scale
    r_m = r_m / scale

    H = r_g.shape[1]
    if use_time_weighting and H > 1:
        tau = H / 2.0
        t_idx = torch.arange(H, device=r_g.device, dtype=r_g.dtype)
        time_weights = torch.exp(-t_idx / tau)
        time_weights = time_weights / time_weights.mean()
        time_weights = time_weights.unsqueeze(0)
    else:
        time_weights = 1.0

    # PI-DLinear paper Eq. (14): squared RC residual, scaled and time weighted here.
    L_thermal = torch.mean((r_g ** 2 + r_m ** 2) * time_weights)

    dr_g = r_g[:, 1:] - r_g[:, :-1]
    dr_m = r_m[:, 1:] - r_m[:, :-1]

    if use_time_weighting and H > 2:
        time_weights_rate = time_weights[:, 1:]
    else:
        time_weights_rate = 1.0

    L_rate = torch.mean((dr_g ** 2 + dr_m ** 2) * time_weights_rate)

    return L_thermal, L_rate


def rc_physics_loss_second_order_autodiff(
    p_pred: torch.Tensor,
    tg_obs: torch.Tensor,
    tm_obs: torch.Tensor,
    rc_params: _RCPhysicsParams,
    device: torch.device,
    dt: float = 1.0,
    use_time_weighting: bool = True,
):
    """Second-order RC (2R2C) constraint using AutoDiff.

    This implements the *derived* second-order relationships obtained by differentiating
    the 2R2C ODEs, yielding two consistent estimates of dP/dt:

      From GPU node (Tg):
        dP/dt = (1/α)[ Cg·d²Tg/dt² + (1/Rga + 1/Rgm)·dTg/dt - (1/Rgm)·dTm/dt ]

      From MEM node (Tm):
        dP/dt = (1/(1-α))[ Cm·d²Tm/dt² + (1/Rma + 1/Rgm)·dTm/dt - (1/Rgm)·dTg/dt ]

    Temperature derivatives are computed from **observed** Tg/Tm using a differentiable
    RBF interpolant and PyTorch autograd (AutoDiff). For dP/dt we also use the same
    AutoDiff route (smooth interpolant over p_pred) so gradients flow to predictions.

    Args:
        p_pred: [B, H] or [B, H, 1] predicted power over the horizon (H = pred_len).
        tg_obs: [B, H] observed GPU temperatures aligned to the same horizon.
        tm_obs: [B, H] observed MEM temperatures aligned to the same horizon.
        dt:     physical timestep between samples (e.g., minutes). Used to scale from
                normalized time t∈[0,1] to physical time.

    Returns:
        L_second_order: scalar physics loss.
    """
    if p_pred.dim() == 3 and p_pred.size(-1) == 1:
        p_pred = p_pred[..., 0]
    if tg_obs.dim() == 3 and tg_obs.size(-1) == 1:
        tg_obs = tg_obs[..., 0]
    if tm_obs.dim() == 3 and tm_obs.size(-1) == 1:
        tm_obs = tm_obs[..., 0]

    B, H = p_pred.shape
    if H < 3:
        return torch.tensor(0.0, device=device, dtype=p_pred.dtype)

    Cg, Cm, Rga, Rma, Rgm, Ta, alpha, smoothing = rc_params()

    eps = 1e-6
    alpha_g = alpha + eps
    alpha_m = (1.0 - alpha) + eps

    with torch.enable_grad():
        t = torch.linspace(0.0, 1.0, H, device=device, dtype=p_pred.dtype)
        t = t.unsqueeze(0).expand(B, -1).clone().requires_grad_(True)

        _, dTg_dt_norm, d2Tg_dt2_norm = compute_derivatives_autodiff_from_observed(
            tg_obs, t, smoothing_weight=smoothing
        )
        _, dTm_dt_norm, d2Tm_dt2_norm = compute_derivatives_autodiff_from_observed(
            tm_obs, t, smoothing_weight=smoothing
        )

        _, dP_dt_norm, _ = compute_series_derivatives_autodiff(
            p_pred, t, smoothing_weight=smoothing, need_second=False
        )

    time_scale = float(max((H - 1) * dt, 1e-6))
    inv_ts = 1.0 / time_scale
    inv_ts2 = inv_ts * inv_ts

    dP_dt = dP_dt_norm * inv_ts
    dTg_dt = dTg_dt_norm * inv_ts
    dTm_dt = dTm_dt_norm * inv_ts
    d2Tg_dt2 = d2Tg_dt2_norm * inv_ts2
    d2Tm_dt2 = d2Tm_dt2_norm * inv_ts2

    # PI-DLinear paper Eq. (9) and Eqs. (31)-(34): differentiated GPU balance.
    # The released implementation also differentiates the memory balance.
    dP_dt_phys_g = (Cg * d2Tg_dt2 + (1.0 / Rga + 1.0 / Rgm) * dTg_dt - (1.0 / Rgm) * dTm_dt) / alpha_g
    dP_dt_phys_m = (Cm * d2Tm_dt2 + (1.0 / Rma + 1.0 / Rgm) * dTm_dt - (1.0 / Rgm) * dTg_dt) / alpha_m

    res_g = dP_dt - dP_dt_phys_g
    res_m = dP_dt - dP_dt_phys_m

    # Normalize by BOTH sides of the constraint so the residual is O(1) regardless of
    # the (possibly large, physical-unit) RC parameters. Using only std(dP_dt) makes the
    # term explode when Cg is large; including the physics-side scale keeps it balanced.
    scale = (torch.std(dP_dt.detach())
             + torch.std(dP_dt_phys_g.detach())
             + torch.std(dP_dt_phys_m.detach()) + 1e-6)
    res_g = res_g / scale
    res_m = res_m / scale

    if use_time_weighting and H > 1:
        tau = H / 2.0
        t_idx = torch.arange(H, device=device, dtype=p_pred.dtype)
        time_weights = torch.exp(-t_idx / tau)
        time_weights = (time_weights / time_weights.mean()).unsqueeze(0)
    else:
        time_weights = 1.0

    L_second_order = torch.mean((res_g ** 2 + res_m ** 2) * time_weights)
    return L_second_order


import torch

def compute_throttling_physics_loss(
    p_pred: torch.Tensor,
    p_true: torch.Tensor,
    tg_obs: torch.Tensor,
    util_gpu: torch.Tensor,
    util_mem: torch.Tensor,
    rc_params: "_RCPhysicsParams",
) -> torch.Tensor:
    """
    Throttling-aware physics loss.

    Fixes vs original:
      - Robust to utilization scale (percent vs fraction vs standardized)
      - Robust thresholds via quantiles when standardized
      - Sustained throttle uses an adaptive expected drop threshold from p_true (unit-consistent)
    """

    # ----------------------------
    # 1) Shape normalization
    # ----------------------------
    if p_pred.dim() == 3 and p_pred.size(-1) == 1:
        p_pred = p_pred[..., 0]
    if p_true.dim() == 3 and p_true.size(-1) == 1:
        p_true = p_true[..., 0]

    # tg_obs/util could be [B,H,1] or [B,H]; force [B,H]
    if tg_obs.dim() == 3:
        tg_obs = tg_obs[..., 0] if tg_obs.size(-1) >= 1 else tg_obs.squeeze(-1)
    if util_gpu.dim() == 3:
        util_gpu = util_gpu[..., 0] if util_gpu.size(-1) >= 1 else util_gpu.squeeze(-1)
    if util_mem.dim() == 3:
        util_mem = util_mem[..., 0] if util_mem.size(-1) >= 1 else util_mem.squeeze(-1)

    # Ensure float tensors
    p_pred = p_pred.float()
    p_true = p_true.float()
    tg_obs = tg_obs.float()
    util_gpu = util_gpu.float()
    util_mem = util_mem.float()

    # ----------------------------
    # 2) RC params (only alpha used here)
    # ----------------------------
    _, _, _, _, _, _, alpha, _ = rc_params()
    # avoid extreme alpha (helps stability)
    alpha = torch.clamp(alpha, 1e-3, 1.0 - 1e-3)

    util_combined = alpha * util_gpu + (1.0 - alpha) * util_mem  # [B,H]

    # ----------------------------
    # 3) Helper: infer scale and build thresholds
    # ----------------------------
    def _to_fraction_if_percent(u: torch.Tensor) -> torch.Tensor:
        # If looks like percent (max usually > 1.5), convert to [0,1]
        umax = u.detach().abs().max()
        if umax > 1.5:
            return u / 100.0
        return u

    def _looks_standardized(x: torch.Tensor) -> bool:
        # heuristic: mean near 0 and std around 1
        m = x.detach().mean().abs()
        s = x.detach().std()
        return (m < 0.75) and (s > 0.5) and (s < 2.0)

    # Utilization: percent -> fraction; if standardized, use quantile threshold
    util_frac = _to_fraction_if_percent(util_combined)

    if _looks_standardized(util_frac):
        # standardized util: pick top 10% as "high"
        high_util_threshold = torch.quantile(util_frac.detach(), 0.90)
    else:
        # fraction util: dynamic mean+std but never below 0.85
        util_mean = util_frac.detach().mean()
        util_std = util_frac.detach().std() + 1e-6
        high_util_threshold = torch.clamp(util_mean + util_std, min=0.85)

    # Temperature: decide whether Celsius-ish or standardized, then threshold
    if _looks_standardized(tg_obs):
        high_temp_threshold = torch.quantile(tg_obs.detach(), 0.90)
    else:
        # Celsius-ish: mean + 0.5 std (your original), but robust
        temp_mean = tg_obs.detach().mean()
        temp_std = tg_obs.detach().std() + 1e-6
        high_temp_threshold = temp_mean + 0.5 * temp_std

    # ----------------------------
    # 4) CONSTRAINT 1: Power–Utilization coupling (sign agreement)
    # ----------------------------
    dP_pred = p_pred[:, 1:] - p_pred[:, :-1]          # [B,H-1]
    dU = util_frac[:, 1:] - util_frac[:, :-1]         # [B,H-1]

    dP_scale = torch.std(dP_pred.detach()) + 1e-6
    dU_scale = torch.std(dU.detach()) + 1e-6

    dP_norm = dP_pred / dP_scale
    dU_norm = dU / dU_scale

    sign_agreement = dP_norm * dU_norm
    sign_violation = torch.clamp(-sign_agreement, min=0.0)
    L_coupling = sign_violation.mean()

    # ----------------------------
    # PI-DLinear paper Eq. (12), L_high.
    # 5) CONSTRAINT 2: High-util → discourage power increases
    # ----------------------------
    high_util_mask = (util_frac[:, :-1] > high_util_threshold).float()  # [B,H-1]
    power_increase = torch.clamp(dP_pred, min=0.0)                      # [B,H-1]
    L_high_util_no_increase = (high_util_mask * power_increase.pow(2)).mean()

    # ----------------------------
    # 6) CONSTRAINT 3: Sustained high util → expect a drop (adaptive threshold)
    # ----------------------------
    window = min(5, util_frac.shape[1] // 4)

    if window > 1 and util_frac.shape[1] > window:
        # sustained high util score in [0,1]
        sustained_high_util = torch.zeros_like(util_frac[:, window:])  # [B,H-window]
        H = util_frac.shape[1]
        for w in range(window):
            sustained_high_util += (util_frac[:, w:H - window + w] > high_util_threshold).float()
        sustained_high_util = sustained_high_util / window
        sustained_mask = (sustained_high_util > 0.8).float()           # [B,H-window]

        # adaptive expected drop threshold from true power changes (5th percentile)
        dP_true = (p_true[:, 1:] - p_true[:, :-1]).detach()            # [B,H-1]
        # if there are real drops, this will be negative
        drop_q = torch.quantile(dP_true.reshape(-1), 0.05)
        # use a conservative fraction of typical drop magnitude
        expected_drop_threshold = 0.5 * drop_q  # negative (or near 0 if no drops)

        # predicted change aligned with sustained_mask
        p_pred_aligned = p_pred[:, window:]       # [B,H-window]
        p_pred_prev = p_pred[:, window - 1:-1]    # [B,H-window]
        dP_sustained = p_pred_aligned - p_pred_prev

        # penalize "not dropping enough" (i.e., dP is above expected_drop_threshold)
        insufficient_drop = torch.clamp(dP_sustained - expected_drop_threshold, min=0.0)
        L_sustained_throttle = (sustained_mask * insufficient_drop.pow(2)).mean()
    else:
        L_sustained_throttle = torch.tensor(0.0, device=p_pred.device)

    # ----------------------------
    # PI-DLinear paper Eq. (12), L_stress.
    # 7) CONSTRAINT 4: High util + high temp → discourage power increases
    # ----------------------------
    high_temp_mask = (tg_obs[:, :-1] > high_temp_threshold).float()    # [B,H-1]
    combined_stress = high_util_mask * high_temp_mask                  # [B,H-1]
    L_thermal_util_stress = (combined_stress * power_increase.pow(2)).mean()

    # ----------------------------
    # 8) Normalize + combine
    # ----------------------------
    p_scale2 = (torch.std(p_pred.detach()).pow(2) + 1e-6)

    L_coupling_norm = 0.1 * L_coupling
    L_high_util_norm = L_high_util_no_increase / p_scale2
    L_sustained_norm = L_sustained_throttle / p_scale2
    L_stress_norm = L_thermal_util_stress / p_scale2

    # PI-DLinear paper Eq. (11): the code adds coupling and sustained-drop terms.
    L_throttle = (
        0.25 * L_coupling_norm +
        0.30 * L_high_util_norm +
        0.25 * L_sustained_norm +
        0.20 * L_stress_norm
    )

    return L_throttle



class Exp_Long_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        super(Exp_Long_Term_Forecast, self).__init__(args)

        self.rc_params = None
        self.adaptive_weights = None
        self.weight_optim = None

        # Per-feature standardization stats (mean/std) used to inverse-transform the
        # standardized power/temperatures back to PHYSICAL units inside the physics
        # loss, so the fixed physical RC parameters are dimensionally consistent.
        # Populated lazily from the training scaler in train()/test()/vali().
        self._phys_mu = None
        self._phys_sd = None

        if getattr(args, 'use_physics', False) and (args.data == 'MIT1' or ('MIT1' in getattr(args, 'data_path', ''))):
            base_model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
            learn_rc = getattr(args, 'learn_rc', False)
            if not hasattr(base_model, "rc_params"):
                base_model.rc_params = _RCPhysicsParams(learnable=learn_rc).to(self.device)
            self.rc_params = base_model.rc_params

            if learn_rc:
                print("[MIT1] RC parameters are LEARNABLE (initialized at the paper's RLS values)")
            else:
                print("[MIT1] RC parameters are FIXED at the paper's RLS values (Fig. 2): "
                      f"Cg={PAPER_RC_PARAMS['Cg']:.3e}, Cm={PAPER_RC_PARAMS['Cm']:.3e}, "
                      f"Rga={PAPER_RC_PARAMS['Rga']:.3e}, Rma={PAPER_RC_PARAMS['Rma']:.3e}, "
                      f"Rgm={PAPER_RC_PARAMS['Rgm']:.3e}, Ta={PAPER_RC_PARAMS['Ta']}, "
                      f"alpha={PAPER_RC_PARAMS['alpha']}")

            if getattr(args, 'use_autodiff_physics', False):
                print(f"[MIT1] Autodiff enabled for second-order physics (using OBSERVED temperatures)")
            
            use_adaptive = getattr(args, 'adaptive_lambda', True)
            if use_adaptive:
                self.adaptive_weights = _AdaptiveLossWeights(
                    init_lambda_u=getattr(args, 'init_lambda_u', 1.0),
                    init_lambda_r=getattr(args, 'init_lambda_r', 0.005),
                    init_lambda_rate=getattr(args, 'init_lambda_rate', 0.001),
                    init_lambda_second=getattr(args, 'init_lambda_second', 0.001),
                ).to(self.device)
            
            print("[MIT1] RC-physics enabled: 2R2C thermal network (Cg,Cm,Rga,Rma,Rgm,Ta,alpha,smoothing)")
            if self.adaptive_weights:
                w = self.adaptive_weights.get_weights_dict()
                print(f"[MIT1] Adaptive weights: λ_u={w['weights/lambda_u']:.4f}, λ_r={w['weights/lambda_r']:.4f}, λ_rate={w['weights/lambda_rate']:.6f}, λ_second={w['weights/lambda_second']:.6f}")

    def _build_model(self):
        model = self.model_dict[self.args.model].Model(self.args).float()
        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        # Only model parameters - no extra temperature head!
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):
        criterion = nn.MSELoss()
        return criterion

    def _ensure_phys_norm(self, dataset):
        """Capture per-feature (mean, std) from the dataset's StandardScaler so the
        physics loss can inverse-transform standardized power/temperatures into the
        PHYSICAL units expected by the fixed RC parameters. No-op if unavailable."""
        if self._phys_mu is not None:
            return
        scaler = getattr(dataset, 'scaler', None)
        if scaler is None or not hasattr(scaler, 'mean_') or not hasattr(scaler, 'scale_'):
            return
        if len(scaler.mean_) <= IDX_POWER:
            return  # not the 5-covariate MS layout; leave un-normalization off
        mu = torch.tensor(scaler.mean_, dtype=torch.float32, device=self.device)
        sd = torch.tensor(scaler.scale_, dtype=torch.float32, device=self.device)
        sd = torch.where(sd == 0, torch.ones_like(sd), sd)
        self._phys_mu = mu
        self._phys_sd = sd

    def _wandb_log(self, d):
        """Log to Weights & Biases only when it is enabled and initialized."""
        if getattr(self.args, 'use_wandb', False) and getattr(wandb, 'run', None) is not None:
            getattr(wandb, 'log')(d)

    def _physics_loss(self, p_pred, y_true_full, p_true=None):
        """
        Physics loss using OBSERVED temperatures (not predicted).
        """
        zeros = torch.tensor(0.0, device=p_pred.device)
        
        if not getattr(self.args, 'use_physics', False):
            return zeros, zeros, zeros, zeros

        if getattr(self.args, 'data', None) == 'MIT1' and getattr(self, 'rc_params', None) is not None:
            if y_true_full is None or y_true_full.dim() != 3 or y_true_full.shape[-1] <= max(IDX_TEMP_GPU, IDX_TEMP_MEM):
                return zeros, zeros, zeros, zeros

            # Extract OBSERVED temperatures / utilizations from ground truth
            tg_obs = y_true_full[..., IDX_TEMP_GPU]
            tm_obs = y_true_full[..., IDX_TEMP_MEM]
            util_gpu = y_true_full[..., IDX_UTIL_GPU]
            util_mem = y_true_full[..., IDX_UTIL_MEM]

            # Inverse-transform standardized values back to PHYSICAL units (deg C, %, W)
            # so they are consistent with the fixed physical RC parameters. This is an
            # affine map, so gradients still flow to p_pred. No-op if no scaler is set.
            if self._phys_mu is not None and self._phys_sd is not None:
                mu, sd = self._phys_mu, self._phys_sd
                tg_obs   = tg_obs   * sd[IDX_TEMP_GPU] + mu[IDX_TEMP_GPU]
                tm_obs   = tm_obs   * sd[IDX_TEMP_MEM] + mu[IDX_TEMP_MEM]
                util_gpu = util_gpu * sd[IDX_UTIL_GPU] + mu[IDX_UTIL_GPU]
                util_mem = util_mem * sd[IDX_UTIL_MEM] + mu[IDX_UTIL_MEM]
                p_pred = p_pred * sd[IDX_POWER] + mu[IDX_POWER]
                if p_true is not None:
                    p_true = p_true * sd[IDX_POWER] + mu[IDX_POWER]

            dt = float(getattr(self.args, 'physics_dt', 1.0))

            # First-order physics loss (finite differences)
            L_thermal, L_rate = rc_physics_loss_from_observed_temps(
                p_pred=p_pred,
                tg_obs=tg_obs,
                tm_obs=tm_obs,
                rc_params=self.rc_params,
                dt=dt,
                use_time_weighting=getattr(self.args, 'use_time_weighting', True),
                use_autodiff=getattr(self.args, 'use_autodiff_physics', False),
                device=self.device,
            )
            
            # Second-order physics loss (autodiff on OBSERVED temperatures)
            L_second_order = zeros
            if getattr(self.args, 'use_autodiff_physics', False):
                L_second_order = rc_physics_loss_second_order_autodiff(
                    p_pred=p_pred,
                    tg_obs=tg_obs,
                    tm_obs=tm_obs,
                    rc_params=self.rc_params,
                    device=self.device,
                    dt=dt,
                    use_time_weighting=getattr(self.args, 'use_time_weighting', True),
                )
            
            # Throttling-aware loss
            L_throttle = zeros
            if getattr(self.args, 'use_throttle_loss', True) and p_true is not None:
                L_throttle = compute_throttling_physics_loss(
                    p_pred=p_pred,
                    p_true=p_true,
                    tg_obs=tg_obs,
                    util_gpu=util_gpu,
                    util_mem=util_mem,
                    rc_params=self.rc_params,
                )
            
            return L_thermal, L_rate, L_throttle, L_second_order

        # Generic fallback
        lower = getattr(self.args, 'physics_lower', None)
        upper = getattr(self.args, 'physics_upper', None)
        if lower is None and (upper is None or math.isinf(upper)):
            return zeros, zeros, zeros, zeros

        if p_pred.dim() == 3 and p_pred.size(-1) == 1:
            p = p_pred[..., 0]
        else:
            p = p_pred

        loss = 0.0
        count = 0

        if lower is not None:
            lower_t = torch.tensor(lower, dtype=p.dtype, device=p.device)
            loss += (torch.clamp(lower_t - p, min=0.0) ** 2).mean()
            count += 1

        if upper is not None and not math.isinf(upper):
            upper_t = torch.tensor(upper, dtype=p.dtype, device=p.device)
            loss += (torch.clamp(p - upper_t, min=0.0) ** 2).mean()
            count += 1

        if count == 0:
            return zeros, zeros, zeros, zeros

        return loss / count, zeros, zeros, zeros

    def vali(self, vali_data, vali_loader, criterion):
        self._ensure_phys_norm(vali_data)
        total_loss = []
        self.model.eval()
        if self.args.dBG:
            for dBG_dataset in self.dBG_dataset:
                dBG_dataset.augment = True
        
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                if self.args.dBG:
                    dbg_mask = [dBG_dataset.generate_mask(batch_x) for dBG_dataset in self.dBG_dataset]
                else:
                    dbg_mask = None
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        raw_outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark, dbg_mask)
                else:
                    raw_outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark, dbg_mask)

                f_dim = -1 if self.args.features == 'MS' else 0
                batch_y_full = batch_y[:, -self.args.pred_len:, :]
                outputs = raw_outputs[:, -self.args.pred_len:, f_dim:]
                batch_y_target = batch_y[:, -self.args.pred_len:, f_dim:]

                # PI-DLinear paper Eq. (14): MSE on the predicted power channel.
                data_loss = criterion(outputs, batch_y_target)
                
                # Physics loss uses OBSERVED temperatures from batch_y_full
                L_thermal, L_rate, L_throttle, L_second = self._physics_loss(
                    outputs, batch_y_full, p_true=batch_y_target
                )

                # PI-DLinear paper Eq. (13): combine data, RC and throttling losses.
                if self.adaptive_weights is not None:
                    lambda_u, lambda_r, lambda_rate, lambda_second = self.adaptive_weights()
                    loss = lambda_u * data_loss + lambda_r * L_thermal + lambda_rate * L_rate + lambda_second * L_second
                else:
                    loss = data_loss + self.args.physics_lambda * (L_thermal + L_rate + L_second)
                
                throttle_lambda = getattr(self.args, 'throttle_lambda', 0.01)
                loss = loss + throttle_lambda * L_throttle
                
                total_loss.append(loss.detach().cpu())

        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        # Capture standardization stats (for physical-unit physics residuals)
        self._ensure_phys_norm(train_data)

        if self.args.dBG:
            for dBG_dataset in self.dBG_dataset:
                dBG_dataset.augment = False

        path = os.path.join(self.args.checkpoints, setting)
        print("path:", path)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()
        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()
        
        if self.adaptive_weights is not None:
            self.weight_optim = optim.Adam(
                self.adaptive_weights.parameters(),
                lr=getattr(self.args, 'lambda_lr', 0.01)
            )

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()
            
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                if i % 1200 == 0:
                    print(i, ", ", end="")

                if self.args.dBG:
                    dbg_mask = [dBG_dataset.generate_mask(batch_x) for dBG_dataset in self.dBG_dataset]
                else:
                    dbg_mask = None
                iter_count += 1
                model_optim.zero_grad()
                if self.weight_optim is not None:
                    self.weight_optim.zero_grad()
                    
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        raw_outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark, dbg_mask)
                else:
                    raw_outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark, dbg_mask)

                f_dim = -1 if self.args.features == 'MS' else 0
                batch_y_full = batch_y[:, -self.args.pred_len:, :]
                outputs = raw_outputs[:, -self.args.pred_len:, f_dim:]
                batch_y_target = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                # PI-DLinear paper Eq. (14): MSE on the predicted power channel.
                data_loss = criterion(outputs, batch_y_target)

                # Physics loss uses OBSERVED temperatures
                L_thermal, L_rate, L_throttle, L_second = self._physics_loss(
                    outputs, batch_y_full, p_true=batch_y_target
                )

                # PI-DLinear paper Eq. (13): combine data, RC and throttling losses.
                if self.adaptive_weights is not None:
                    lambda_u, lambda_r, lambda_rate, lambda_second = self.adaptive_weights()
                    loss = lambda_u * data_loss + lambda_r * L_thermal + lambda_rate * L_rate + lambda_second * L_second
                else:
                    loss = data_loss + self.args.physics_lambda * (L_thermal + L_rate + L_second)
                
                throttle_lambda = getattr(self.args, 'throttle_lambda', 0.01)
                loss = loss + throttle_lambda * L_throttle
                
                train_loss.append(loss.item())

                if (i + 1) % 20 == 0:
                    log_dict = {
                        "iteration": i + 1,
                        "epoch": epoch + 1,
                        "loss": loss.item(),
                    }
                    if getattr(self.args, 'use_physics', False):
                        log_dict["loss/data"] = data_loss.item()
                        log_dict["loss/thermal"] = L_thermal.item() if torch.is_tensor(L_thermal) else L_thermal
                        log_dict["loss/rate"] = L_rate.item() if torch.is_tensor(L_rate) else L_rate
                        log_dict["loss/throttle"] = L_throttle.item() if torch.is_tensor(L_throttle) else L_throttle
                        log_dict["loss/second_order"] = L_second.item() if torch.is_tensor(L_second) else L_second
                    if self.adaptive_weights is not None:
                        log_dict.update(self.adaptive_weights.get_weights_dict())
                    if self.rc_params is not None:
                        log_dict.update(self.rc_params.get_params_dict())
                    
                    self._wandb_log(log_dict)
                    
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    self._wandb_log({
                        "speed_s_per_iter": speed,
                        "estimated_time_left_s": left_time,
                    })
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    model_optim.step()

                # PI-DLinear paper Sec. 2.3.3: log-weight gradient ascent with clipping.
                if self.weight_optim is not None:
                    with torch.no_grad():
                        for p in self.adaptive_weights.parameters():
                            if p.grad is not None:
                                p.grad.neg_()
                    self.weight_optim.step()
                    self.adaptive_weights.clip_weights()

            epoch_duration = time.time() - epoch_time
            self._wandb_log({
                "epoch": epoch + 1,
                "epoch_duration_s": epoch_duration,
            })
            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = self.vali(test_data, test_loader, criterion)

            self._wandb_log({
                "train_loss": train_loss,
                "vali_loss": vali_loss,
                "test_loss": test_loss,
                "steps_per_epoch": train_steps,
            })
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            adjust_learning_rate(model_optim, epoch + 1, self.args)

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        return self.model

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')
        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth')))

        preds = []
        trues = []
        gts = []
        pds = []
        
        throttle_samples = []
        throttle_metrics = {'mae': [], 'mse': [], 'detected': 0, 'total': 0}

        if self.args.dBG:
            for dBG_dataset in self.dBG_dataset:
                dBG_dataset.augment = False
        
        folder_path = './test_results/' + setting + '/'
        throttle_folder = './test_results/' + setting + '/throttle_events/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        if not os.path.exists(throttle_folder):
            os.makedirs(throttle_folder)

        self.model.eval()
            
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                if self.args.dBG:
                    dbg_mask = [dBG_dataset.generate_mask(batch_x) for dBG_dataset in self.dBG_dataset]
                else:
                    dbg_mask = None
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark, dbg_mask)
                else:
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark, dbg_mask)

                f_dim = -1 if self.args.features == 'MS' else 0
                
                batch_y_full = batch_y.detach().cpu().numpy()
                
                outputs = outputs[:, -self.args.pred_len:, :]
                batch_y = batch_y[:, -self.args.pred_len:, :].to(self.device)
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()
                
                if test_data.scale and self.args.inverse:
                    shape = batch_y.shape
                    if outputs.shape[-1] != batch_y.shape[-1]:
                        outputs = np.tile(outputs, [1, 1, int(batch_y.shape[-1] / outputs.shape[-1])])
                    outputs = test_data.inverse_transform(outputs.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    batch_y = test_data.inverse_transform(batch_y.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    shape_full = batch_y_full.shape
                    batch_y_full = test_data.inverse_transform(batch_y_full.reshape(shape_full[0] * shape_full[1], -1)).reshape(shape_full)

                outputs = outputs[:, :, f_dim:]
                batch_y = batch_y[:, :, f_dim:]

                pred = outputs
                true = batch_y

                preds.append(pred)
                trues.append(true)
                
                input_data = batch_x.detach().cpu().numpy()
                if test_data.scale and self.args.inverse:
                    shape = input_data.shape
                    input_data = test_data.inverse_transform(input_data.reshape(shape[0] * shape[1], -1)).reshape(shape)
                
                power_true = true[0, :, -1] if true.shape[-1] > 0 else true[0, :, 0]
                power_pred = pred[0, :, -1] if pred.shape[-1] > 0 else pred[0, :, 0]
                
                has_throttle = False
                throttle_info = {}
                
                if len(power_true) > 1:
                    power_diff = np.diff(power_true)
                    power_pct_change = power_diff / (power_true[:-1] + 1e-6)
                    
                    drop_threshold = -0.15
                    drop_indices = np.where(power_pct_change < drop_threshold)[0]
                    
                    if len(drop_indices) > 0:
                        has_throttle = True
                        throttle_info['drop_indices'] = drop_indices
                        throttle_info['max_drop'] = power_pct_change.min() * 100
                        throttle_info['num_drops'] = len(drop_indices)
                        throttle_metrics['total'] += 1
                        
                        pred_diff = np.diff(power_pred)
                        pred_pct_change = pred_diff / (power_pred[:-1] + 1e-6)
                        
                        pred_drops = np.where(pred_pct_change < drop_threshold)[0]
                        detected = len(set(drop_indices) & set(pred_drops)) > 0 or \
                                   any(pred_pct_change[max(0,idx-2):min(len(pred_pct_change),idx+3)].min() < drop_threshold 
                                       for idx in drop_indices if idx < len(pred_pct_change))
                        
                        if detected:
                            throttle_metrics['detected'] += 1
                        
                        for idx in drop_indices:
                            if idx < len(power_pred) - 1:
                                throttle_metrics['mae'].append(np.abs(power_true[idx] - power_pred[idx]))
                                throttle_metrics['mse'].append((power_true[idx] - power_pred[idx])**2)
                
                # Always collect the (cheap) numpy traces used for metrics / .npy dumps.
                gt = np.concatenate((input_data[0, :, -1], true[0, :, -1]), axis=0)
                pd_viz = np.concatenate((input_data[0, :, -1], pred[0, :, -1]), axis=0)

                gts.append(gt.reshape(1,-1,1))
                pds.append(pd_viz.reshape(1,-1,1))

                # Per-sample matplotlib/PDF rendering is expensive (tens of thousands of
                # windows). Only do it when explicitly requested via --save_test_plots.
                if getattr(self.args, 'save_test_plots', False):
                    visual(gt, pd_viz, os.path.join(folder_path, str(i) + '.pdf'))

                    fig, ax = plt.subplots()
                    ax.plot(np.arange(len(gt)), gt, label='Ground Truth')
                    ax.plot(np.arange(len(pd_viz)), pd_viz, label='Prediction')
                    ax.set_title(f'Test sample {i}')
                    ax.legend()
                    self._wandb_log({
                        "test_sample_plot": wandb.Image(fig),
                        "test_sample_index": i,
                    })
                    plt.close(fig)

                if has_throttle:
                    throttle_samples.append({
                        'index': i,
                        'gt': gt.copy(),
                        'pred': pd_viz.copy(),
                        'info': throttle_info,
                        'power_true': power_true.copy(),
                        'power_pred': power_pred.copy(),
                    })

                if has_throttle and getattr(self.args, 'save_throttle_plots', False):
                    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
                    
                    ax1 = axes[0]
                    seq_len = len(input_data[0, :, -1])
                    pred_len = len(power_true)
                    
                    ax1.plot(np.arange(len(gt)), gt, 'b-', linewidth=2, label='Ground Truth')
                    ax1.plot(np.arange(len(pd_viz)), pd_viz, 'r--', linewidth=2, label='Prediction')
                    ax1.axvline(x=seq_len, color='gray', linestyle=':', label='Prediction Start')
                    
                    for idx in throttle_info['drop_indices']:
                        ax1.axvline(x=seq_len + idx, color='orange', linestyle='-', alpha=0.7, linewidth=2)
                    
                    ax1.set_xlabel('Time (minutes)')
                    ax1.set_ylabel('Power (W)')
                    ax1.set_title(f'Sample {i} - THROTTLE EVENT (Max Drop: {throttle_info["max_drop"]:.1f}%)')
                    ax1.legend()
                    ax1.grid(True, alpha=0.3)
                    
                    ax2 = axes[1]
                    x_pred = np.arange(pred_len)
                    ax2.plot(x_pred, power_true, 'b-', linewidth=2, label='True Power', marker='o', markersize=3)
                    ax2.plot(x_pred, power_pred, 'r--', linewidth=2, label='Predicted Power', marker='x', markersize=3)
                    
                    for idx in throttle_info['drop_indices']:
                        ax2.axvspan(max(0, idx-1), min(pred_len-1, idx+1), color='orange', alpha=0.3)
                        ax2.annotate(f'{power_pct_change[idx]*100:.1f}%', 
                                    xy=(idx, power_true[idx]), 
                                    xytext=(idx, power_true[idx] + 1000),
                                    fontsize=9, color='red',
                                    arrowprops=dict(arrowstyle='->', color='red'))
                    
                    ax2.set_xlabel('Prediction Horizon (minutes)')
                    ax2.set_ylabel('Power (W)')
                    ax2.set_title(f'Prediction Horizon - {throttle_info["num_drops"]} Throttle Event(s)')
                    ax2.legend()
                    ax2.grid(True, alpha=0.3)
                    
                    plt.tight_layout()
                    plt.savefig(os.path.join(throttle_folder, f'throttle_{i}.pdf'), dpi=150)
                    
                    self._wandb_log({
                        "throttle_event_plot": wandb.Image(fig),
                        "throttle_sample_index": i,
                        "throttle_max_drop_pct": throttle_info["max_drop"],
                        "throttle_num_drops": throttle_info["num_drops"],
                    })
                    plt.close(fig)

        print("gts[0] shape: ", gts[0].shape)
        print("pds[0] shape: ", pds[0].shape)
        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        print('test shape:', preds.shape, trues.shape)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        print('test shape:', preds.shape, trues.shape)

        gts = np.concatenate(gts, axis=0)
        pds = np.concatenate(pds, axis=0)
        print('with input test shape:', gts.shape, pds.shape)

        folder_path = './results_2/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        if self.args.use_dtw:
            dtw_list = []
            manhattan_distance = lambda x, y: np.abs(x - y)
            for i in range(preds.shape[0]):
                x = preds[i].reshape(-1, 1)
                y = trues[i].reshape(-1, 1)
                if i % 100 == 0:
                    print("calculating dtw iter:", i)
                d, _, _, _ = accelerated_dtw(x, y, dist=manhattan_distance)
                dtw_list.append(d)
            dtw = np.array(dtw_list).mean()
        else:
            dtw = 'Not calculated'

        mae, mse, rmse, mape, mspe = metric(preds, trues)
        print('mse:{}, mae:{}, dtw:{}'.format(mse, mae, dtw))
        
        print('\n' + '='*60)
        print('THROTTLE EVENT ANALYSIS')
        print('='*60)
        print(f"Total samples with throttle events: {throttle_metrics['total']}")
        print(f"Throttle events detected by model: {throttle_metrics['detected']}")
        if throttle_metrics['total'] > 0:
            detection_rate = throttle_metrics['detected'] / throttle_metrics['total'] * 100
            print(f"Detection rate: {detection_rate:.1f}%")
        if throttle_metrics['mae']:
            throttle_mae = np.mean(throttle_metrics['mae'])
            throttle_mse = np.mean(throttle_metrics['mse'])
            throttle_rmse = np.sqrt(throttle_mse)
            print(f"MAE at throttle events: {throttle_mae:.2f}")
            print(f"RMSE at throttle events: {throttle_rmse:.2f}")
        print(f"Throttle event plots saved to: {throttle_folder}")
        print('='*60 + '\n')

        self._wandb_log({
            "mse": mse,
            "mae": mae,
            "rmse": rmse,
            "mape": mape,
            "mspe": mspe,
            "dtw": dtw,
            "throttle/total_events": throttle_metrics['total'],
            "throttle/detected_events": throttle_metrics['detected'],
            "throttle/detection_rate": throttle_metrics['detected'] / max(1, throttle_metrics['total']) * 100,
            "throttle/mae": np.mean(throttle_metrics['mae']) if throttle_metrics['mae'] else 0,
            "throttle/rmse": np.sqrt(np.mean(throttle_metrics['mse'])) if throttle_metrics['mse'] else 0,
        })

        f = open("result_long_term_forecast.txt", 'a')
        f.write(setting + "  \n")
        f.write('mse:{}, mae:{}, dtw:{}'.format(mse, mae, dtw))
        f.write('\n')
        if throttle_metrics['total'] > 0:
            f.write(f'throttle_events:{throttle_metrics["total"]}, detection_rate:{throttle_metrics["detected"]/throttle_metrics["total"]*100:.1f}%')
            f.write('\n')
        f.write('\n')
        f.close()

        np.save(folder_path + 'metrics.npy', np.array([mae, mse, rmse, mape, mspe]))
        np.save(folder_path + 'pred.npy', preds)
        np.save(folder_path + 'true.npy', trues)
        np.save(folder_path + 'with_input_pred.npy', pds)
        np.save(folder_path + 'with_input_true.npy', gts)
        
        if throttle_samples:
            np.save(folder_path + 'throttle_samples.npy', throttle_samples)
            print(f"Saved {len(throttle_samples)} throttle sample details to {folder_path}throttle_samples.npy")

        return
