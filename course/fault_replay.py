"""Causal temperature-fault replay for the course proposal, separate from PI-DLinear.

Run from repository root:
  python course/fault_replay.py --output evidence/fault-replay.json
No rack-level PDU, sensor fault labels, hardware actions or forecasts are used.
"""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

if __package__:
    from .quick_run import slice_csv
else:
    from quick_run import slice_csv


# exp/exp_long_term_forecasting.py, PAPER_RC_PARAMS (Fig. 2). SI units, temperatures in °C.
C = np.array([5.408e6, 5.481e6])
R = np.array([2.037e-3, 2.055e-3])
R_GM, TA, DT = 6.064e-4, 27.0, 60.0
SHARE = np.array([.5085, .4915])
SPAN, BLOCK = 12, 24
LEVEL = .95
BIAS_GRID = (-4, -3, -2, -1, 1, 2, 3, 4)
PROFILES = {
    "step": np.r_[0., np.ones(SPAN)],
    "drift": np.linspace(0., 1., SPAN + 1),
    "persistent": np.ones(SPAN + 1),
}
METHODS = ("temperature_gap", "node_residuals", "sum_difference")


def residuals(w):
    """Eqs. 7–10 adapted to causal, integrated balances. w[..., 13, :] = Tg, Tm, P."""
    t = w[..., :2]
    end = t[..., 1:, :]
    p = w[..., 1:, 2:3]
    q_gm = (end[..., :1] - end[..., 1:]) / R_GM
    flows = (end - TA) / R + q_gm * np.array([1., -1.]) - p * SHARE
    return C * (t[..., -1, :] - t[..., 0, :]) / (DT * SPAN) + flows.mean(axis=-2)


def features(w, method):
    if method == "temperature_gap":
        return (w[..., -1, 0] - w[..., -1, 1])[..., None]
    r = residuals(w)
    if method == "node_residuals":
        return r
    if method == "sum_difference":
        # Inter-node flux cancels in the sum, and appears twice in the difference.
        return r @ np.array([[1., 1.], [1., -1.]])
    raise ValueError(method)


def windows(split):
    """The 12 one-minute transitions are entirely inside one temporal partition."""
    return np.lib.stride_tricks.sliding_window_view(split, SPAN + 1, axis=0).swapaxes(-1, -2)


def fit(training, calibration, method):
    train = features(windows(training), method)
    center = np.median(train, axis=0)
    scale = np.maximum(np.median(np.abs(train - center), axis=0), 1e-9)
    cal = features(windows(calibration), method)
    scores = np.max(np.abs((cal - center) / scale), axis=-1)
    return center, scale, float(np.quantile(scores, LEVEL, method="higher"))


def accepts(w, method, fitted):
    center, scale, limit = fitted
    score = np.max(np.abs((features(w, method) - center) / scale), axis=-1)
    return np.isfinite(w).all(axis=(-1, -2)) & (score <= limit)


def hypotheses(w, fitted):
    """Keep every compatible nominal or signed single-channel correction, no forced winner."""
    corrections = [np.zeros((SPAN + 1, 3))]
    channels = [0]  # 0 nominal, 1 GPU, 2 memory
    for channel in (1, 2):
        for profile in PROFILES.values():
            for bias in BIAS_GRID:
                c = np.zeros_like(corrections[0])
                c[:, channel - 1] = bias * profile
                corrections.append(c)
                channels.append(channel)
    candidates = w[:, None] - np.array(corrections)
    valid = accepts(candidates, "sum_difference", fitted)
    groups = np.array(channels)
    masks = np.stack([valid[:, groups == k].any(axis=1) for k in range(3)], axis=1)
    states = [trial[keep, -1, :2] for trial, keep in zip(candidates, valid, strict=True)]
    return masks, states


def constant_budget(states, *, committed, cap, ramp, limits, steps=20):
    """Synthetic operation only. Extra watts for ONE constant shared power over all steps.

    Starting from the committed load, a single jump is allowed. Each possible initial
    temperature must obey the same two limits throughout the forward-Euler rollout.
    Zero means no new grant. It does not certify safety of pre-existing commitments.
    """
    states = np.asarray(states, dtype=float).reshape(-1, 2)
    limits = np.asarray(limits, dtype=float).reshape(2)
    if steps < 1 or min(committed, cap, ramp) < 0:
        raise ValueError("positive horizon and non-negative watt limits required")
    if (not len(states) or not np.isfinite(states).all() or
            not np.isfinite([committed, cap, ramp, *limits]).all() or (states > limits).any()):
        return 0.
    conductance = np.diag(1 / R) + np.array([[1., -1.], [-1., 1.]]) / R_GM
    a = np.eye(2) - DT * conductance / C[:, None]
    b = DT * SHARE / C
    # T_k = TA + displacement_k + sensitivity_k * P. Sensitivities are positive here.
    displacement, sensitivity = states - TA, np.zeros(2)
    upper = min(cap, committed + ramp)
    for _ in range(steps):
        displacement = displacement @ a.T
        sensitivity = a @ sensitivity + b
        upper = min(upper, float(np.min((limits - TA - displacement) / sensitivity)))
    return max(0., upper - committed)


def inject(blocks, profile, amplitude):
    """Same disjoint anchors for both signs and channels, evaluated only at block end."""
    trials, labels = [], []
    for channel in (0, 1):
        for sign in (-1., 1.):
            trial = blocks.copy()
            trial[:, :, channel] += sign * amplitude * profile
            trials.append(trial)
            labels.extend([channel + 1] * len(trial))
    return np.concatenate(trials), np.asarray(labels)


def evaluate(trials, fits, labels=None):
    flags = {m: int((~accepts(trials, m, fits[m])).sum()) for m in METHODS}
    masks, _ = hypotheses(trials, fits["sum_difference"])
    n = masks.sum(axis=1)
    result = {"trials": len(trials), "alarms": flags,
              "no_feasible_hypothesis": int((n == 0).sum()),
              "multiple_feasible_classes": int((n > 1).sum())}
    if labels is not None:
        retained = masks[np.arange(len(trials)), labels]
        result.update(correct_channel_retained=int(retained.sum()),
                      correct_channel_unique=int((retained & (n == 1)).sum()))
    return result


def rollout(initial, power, steps):
    """Independent scalar forward-Euler check on a specified synthetic true state."""
    tg, tm = map(float, initial)
    history = []
    for _ in range(steps):
        exchange = (tg - tm) / R_GM
        net_g = SHARE[0] * power - (tg - TA) / R[0] - exchange
        net_m = SHARE[1] * power - (tm - TA) / R[1] + exchange
        tg, tm = tg + DT * net_g / C[0], tm + DT * net_m / C[1]
        history.append((tg, tm))
    return np.asarray(history)


def synthetic_budget():
    """A finite control sanity check, not a learned detector or a PDU trial.

    Equal weight per case is a grid convention, not an estimated fault prior.
    The three supplied hypotheses are held fixed before selecting the true case.
    """
    config = dict(committed=20000., cap=50000., ramp=20000., limits=[60., 60.], steps=20)
    temperatures = [57, 58, 59]
    offsets = np.array([[0, 0], [1, 0], [0, 1]])
    methods = ("nominal", "freeze", "shared", "oracle")
    rows = {key: {m: [] for m in methods} for key in ("in_set", "outside_set")}
    for tg in temperatures:
        for tm in temperatures:
            obs = np.array([tg, tm])
            possible = obs + offsets
            nominal = constant_budget([obs], **config)
            shared = constant_budget(possible, **config)
            for group, truths in (("in_set", possible), ("outside_set", [obs + 1])):
                for true in truths:
                    oracle = constant_budget([true], **config)
                    options = (nominal, 0., shared, oracle)
                    for method, grant in zip(methods, options, strict=True):
                        path = rollout(true, config["committed"] + grant, config["steps"])
                        excess = max(0., float(np.max(path - config["limits"])))
                        rows[group][method].append([grant, excess, max(0., oracle - grant)])
    result = {
        "scope": "Synthetic constant power only. No MIT1 telemetry or controller actions.",
        "config_w_c_minutes": config,
        "observed_grid_per_channel_c": temperatures,
        "possible_offsets_c": offsets.tolist(),
        "outside_set_offset_c": [1, 1],
        "violation_tolerance_c": 1e-8,
    }
    for group, by_method in rows.items():
        result[group] = {}
        for method, cases in by_method.items():
            grants, excess, lost = np.asarray(cases).T
            result[group][method] = {
                "cases": len(cases), "mean_grant_w": round(float(grants.mean()), 3),
                "over_limit_cases": int((excess > result["violation_tolerance_c"]).sum()),
                "max_excess_c": round(float(excess.max()), 6),
                "mean_unused_oracle_grant_w": round(float(lost.mean()), 3),
            }
    return result


def replay():
    start, end, raw = slice_csv()
    fields = ("temperature_gpu", "temperature_memory", "power_draw_W")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
    data = np.array([[float(r[k]) for k in fields] for r in rows])
    if len(data) != 10080 or not np.isfinite(data).all():
        raise ValueError("Expected one continuous week with finite readings")
    train, cal, test = np.split(data, [7056, 9072])
    fits = {m: fit(train, cal, m) for m in METHODS}
    anchors = test.reshape(-1, BLOCK, 3)[:, -(SPAN + 1):, :]
    result = {
        "scope": "Retrospective MIT1 temperature fault injection. No independent PDU or fault labels.",
        "start": start, "end": end, "slice_sha256": hashlib.sha256(raw).hexdigest(),
        "rows_train_calibration_test": [len(train), len(cal), len(test)],
        "train_windows": len(windows(train)), "calibration_windows": len(windows(cal)),
        "block_minutes": BLOCK, "balance_minutes": SPAN, "test_anchors": len(anchors),
        "decision_times": [rows[i]["minute"] for i in range(9072 + BLOCK - 1, len(rows), BLOCK)],
        "threshold_quantile": LEVEL, "quantile_method": "higher",
        "correction_grid_c": BIAS_GRID, "profiles": list(PROFILES),
        "fits": {m: {"median": c.tolist(), "mad": s.tolist(), "threshold": q}
                 for m, (c, s, q) in fits.items()},
        "unaltered": evaluate(anchors, fits), "injected": {},
    }
    for amplitude in (1.5, 2.5):
        cases = {}
        for name, profile in PROFILES.items():
            trials, labels = inject(anchors, profile, amplitude)
            cases[name] = evaluate(trials, fits, labels)
        result["injected"][str(amplitude)] = cases
    # Missing observations are an availability check, not a successful fault detection.
    missing = anchors.copy()
    missing[:, -1, :2] = np.nan
    _, states = hypotheses(missing, fits["sum_difference"])
    result["both_temperatures_missing"] = {
        "trials": len(states), "empty_sets": sum(len(s) == 0 for s in states),
        "zero_new_grants": sum(constant_budget(s, committed=15000., cap=30000., ramp=3000.,
                                                limits=[60., 60.]) == 0. for s in states),
    }
    result["synthetic_budget"] = synthetic_budget()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = replay()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Anchor blocks:", result["test_anchors"], " Unaltered alarms:", result["unaltered"]["alarms"])
    for amplitude, scenarios in result["injected"].items():
        for name, summary in scenarios.items():
            print(amplitude, name, summary)
    print("Missing temperatures:", result["both_temperatures_missing"])
    for group in ("in_set", "outside_set"):
        print("Synthetic constant load", group, result["synthetic_budget"][group])
