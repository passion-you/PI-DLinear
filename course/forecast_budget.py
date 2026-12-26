"""Forecast-driven extension of the constant-power check in fault_replay.py.

All extra loads and limits are a simulation. The 20-step power paths come from
held-out PI-DLinear predictions. Only score_afterwards() sees the future trace.
"""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import fault_replay as fr
else:
    import fault_replay as fr

SOURCE = Path(__file__).resolve().parents[1] / "evidence" / "test-forecasts.npz"
HISTORY, HORIZON = 240, 20
MAX_ADDITION = 5000.0
G = np.diag(1 / fr.R) + np.array([[1., -1.], [-1., 1.]]) / fr.R_GM
A = np.eye(2) - fr.DT * G / fr.C[:, None]
B = fr.DT * fr.SHARE / fr.C


def past_margins(preds, observed, origin):
    """Upper errors of completed, non-overlapping forecasts, ending by origin.

    The first lead of row i is timestamp HISTORY+i in zero-based test time.
    Return None during warm-up. Quantiles are empirical, not coverage promises.
    """
    rows = np.arange(0, origin - HISTORY - HORIZON + 2, HORIZON)
    if len(rows) < 5:
        return None
    indices = HISTORY + rows[:, None] + np.arange(HORIZON)
    if indices.max() > origin or len(observed) <= origin:
        raise ValueError("Incomplete forecast history")
    err = observed[indices] - preds[rows]
    x = np.zeros((len(rows), 2))
    temp_errors = []
    for e in err.T:
        x = x @ A.T + e[:, None] * B
        temp_errors.append(x)
    def margin(values):
        return np.maximum(0., np.quantile(values, .90, axis=0, method="higher"))
    return margin(err), margin(np.stack(temp_errors, axis=1))


def bound(states, power, limits, cap, max_addition=MAX_ADDITION, margins=None):
    """Return a common constant increment over a nonconstant forecast, in W.

    The binding step/node/state form a checkable witness. A zero decision never
    guarantees that the already committed baseline satisfies the constraints.
    """
    states = np.asarray(states, dtype=float).reshape(-1, 2)
    power = np.asarray(power, dtype=float)
    limits = np.asarray(limits, dtype=float).reshape(2)
    if (power.ndim != 1 or not power.size or not np.isfinite(power).all()
            or (power < 0).any() or not np.isfinite([cap, max_addition, *limits]).all()
            or min(cap, max_addition) < 0):
        raise ValueError("Expected a finite nonnegative power path and finite limits")
    if not len(states) or not np.isfinite(states).all():
        return {"grant_w": 0., "binding": "unavailable", "feasible": False}
    if (states > limits).any():
        return {"grant_w": 0., "binding": "initial", "feasible": False}
    room, reason, step, state = max_addition, "increment", 0, None
    if margins is None:
        margins = np.zeros(len(power)), np.zeros((len(power), 2))
    if (margins[0].shape != power.shape or margins[1].shape != (len(power), 2)
            or any(not np.isfinite(v).all() or (v < 0).any() for v in margins)):
        raise ValueError("Invalid power or thermal margin")
    x = states - fr.TA
    sensitivity = np.zeros(2)
    for k, p in enumerate(power, 1):
        # Temperature at increment u equals Ta + x + sensitivity * u.
        x = x @ A.T + B * p
        sensitivity = A @ sensitivity + B
        if np.any(sensitivity <= 0):
            raise ValueError("Nonpositive thermal sensitivity")
        power_room = cap - p - margins[0][k - 1]
        if power_room < room:
            room, reason, step, state = power_room, "power", k, None
        allowed = (limits - margins[1][k - 1] - fr.TA - x) / sensitivity
        i, node = np.unravel_index(np.argmin(allowed), allowed.shape)
        if allowed[i, node] < room:
            room, reason, step, state = allowed[i, node], ("gpu", "memory")[node], k, int(i)
    return dict(grant_w=max(0., float(room)), binding=reason, step=step,
                state=state, feasible=bool(room >= 0))


def decide(trials, forecasts, fitted, limits, cap, margins):
    """No future labels. Each group uses the same forecasts and grant ceiling."""
    if len(trials) != len(forecasts):
        raise ValueError("Missing prediction or history")
    _, sets = fr.hypotheses(trials, fitted)
    decisions = []
    for trial, states, forecast, guard in zip(trials, sets, forecasts, margins, strict=True):
        nominal = bound(trial[-1:, :2], forecast, limits, cap)
        shared = bound(states, forecast, limits, cap)
        if guard is None:
            protected = guarded_single = {"grant_w": 0., "binding": "warmup"}
        else:
            protected = bound(states, forecast, limits, cap, margins=guard)
            guarded_single = bound(trial[-1:, :2], forecast, limits, cap, margins=guard)
        decisions.append({"nominal": nominal, "shared": shared, "guarded_single": guarded_single,
                          "protected": protected, "count": len(states)})
    return decisions


def score_afterwards(decisions, clean_t, future, limits, cap):
    """Offline comparator: measured future power and unaltered initial temperatures."""
    refs = [bound(t, p, limits, cap) for t, p in zip(clean_t, future, strict=True)]
    valid = np.array([r["feasible"] for r in refs])
    upper = np.array([r["grant_w"] for r in refs])
    summary = {"trials": len(refs), "baseline_infeasible": int((~valid).sum()),
               "ambiguous": sum(d["count"] > 1 for d in decisions),
               "shared_binding": dict(Counter(d["shared"]["binding"] for d in decisions))}
    ready = np.array([d["protected"]["binding"] != "warmup" for d in decisions])
    summary["after_warmup"] = int(ready.sum())
    summary["protected_binding"] = dict(Counter(d["protected"]["binding"] for d in decisions))
    for method in ("nominal", "shared", "guarded_single", "protected", "freeze"):
        grants = np.array([d[method]["grant_w"] if method != "freeze" else 0. for d in decisions])
        # Count only *additional* violations on initially feasible baseline trajectories.
        excess = grants[valid] - upper[valid]
        summary[method] = {
            "mean_grant_w": float(np.mean(grants)), "zero_grants": int((grants == 0).sum()),
            "grants_when_baseline_infeasible": int(np.sum(grants[~valid] > 0)),
            "over_budget": int(np.sum(excess > 1e-6)),
            "post_warmup_over_budget": int(np.sum((grants > upper + 1e-6) & valid & ready)),
            "post_warmup_mean_grant_w": float(grants[ready].mean()) if ready.any() else None,
            "mean_excess_w": float(np.maximum(0., excess).mean()) if valid.any() else None,
        }
    return summary


def replay():
    _, _, raw = fr.slice_csv()
    data = np.array([[float(r[k]) for k in ("temperature_gpu", "temperature_memory", "power_draw_W")]
                     for r in csv.DictReader(io.StringIO(raw.decode()))])
    train, cal, test = np.split(data, [7056, 9072])
    fitted = fr.fit(train, cal, "sum_difference")
    # Illustrative stress limits from training only. Not device thermal specifications.
    limits = np.quantile(train[:, :2], .95, axis=0)
    cap = float(np.quantile(train[:, 2], .99))
    with np.load(SOURCE, allow_pickle=False) as archive:
        if archive["sha256"].item() != hashlib.sha256(raw).hexdigest():
            raise ValueError("Unexpected MIT1 slice")
        preds, truth = archive["pi"], archive["observed"]
    origins = np.arange(HISTORY - 1, len(test) - HORIZON, fr.BLOCK)
    idx = origins - (HISTORY - 1)
    histories = np.stack([test[o-fr.SPAN:o+1] for o in origins])
    margins = [past_margins(preds, test[:o+1, 2], o) for o in origins]
    future = np.stack([test[o+1:o+1+HORIZON, 2] for o in origins])
    np.testing.assert_allclose(future, truth[idx], atol=.002, rtol=0)
    result = {"source_sha256": hashlib.sha256(raw).hexdigest(),
              "forecast_file_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
              "forecast_rows_zero_based": idx.tolist(), "temperature_limits_c": limits.tolist(),
              "power_cap_w": cap, "maximum_increment_w": MAX_ADDITION,
              "reserve": {"quantile": .90, "minimum_completed_blocks": 5,
                          "stride": HORIZON, "warmup_action": "freeze"},
              "scope": "Simulated grants over PI-DLinear paths, no PDU or hardware control.",
              "cases": {}}
    for name, amp in [("unaltered", 0.)] + [(n, a) for n in fr.PROFILES for a in (1.5, 2.5)]:
        trials = fr.inject(histories, fr.PROFILES[name], amp)[0] if amp else histories
        repeats = len(trials) // len(origins)
        decisions = decide(trials, np.tile(preds[idx], (repeats, 1)), fitted, limits,
                           cap, margins * repeats)
        key = f"{name}_{amp}" if amp else name
        result["cases"][key] = score_afterwards(
            decisions, np.tile(histories[:, -1, :2], (repeats, 1)),
            np.tile(future, (repeats, 1)), limits, cap)
        result["cases"][key]["protected_trace"] = [
            dict(row=int(idx[i % len(idx)]), states=d["count"], **d["protected"])
            for i, d in enumerate(decisions)]
    # Summaries exclude the control group and the initial margin warm-up.
    items = [v for k, v in result["cases"].items() if k != "unaltered"]
    n = sum(v["after_warmup"] for v in items)
    result["injected_after_warmup"] = {
        "trials": n, "methods": {
            method: dict(
                over_budget=sum(v[method]["post_warmup_over_budget"] for v in items),
                mean_grant_w=sum(v[method]["post_warmup_mean_grant_w"] * v["after_warmup"]
                                 for v in items) / n)
            for method in ("nominal", "shared", "guarded_single", "protected", "freeze")
        }}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    output = parser.parse_args().output
    result = replay()
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    stats = result["injected_after_warmup"]
    print("Injected trials after warm-up:", stats["trials"])
    for name, s in stats["methods"].items():
        print(f"{name:<16} over budget: {s['over_budget']:3}  mean grant: {s['mean_grant_w']:.2f} W")
