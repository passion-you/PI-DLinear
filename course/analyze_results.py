"""Audit the MIT1 course run and plot its 20 forecast steps without retraining.

The portable archive holds model outputs and targets in watts. Persistence is
computed from the last *input* observation in MIT1, never from a forecast target.
"""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from quick_run import MODEL_IDS, ROWS, slice_csv


HISTORY, HORIZON = 240, 20
BASELINE = "Persistence"
ARCHIVE = "test-forecasts.npz"


def read_run(path):
    """Check both upstream .npy outputs before creating a portable bundle."""
    fields = {}
    for name, tag in MODEL_IDS.items():
        folder, = (path / "results_2").glob(f"*_{tag}_DLinear_MIT1_*")
        pred = np.load(folder / "pred.npy", allow_pickle=False)
        truth = np.load(folder / "true.npy", allow_pickle=False)
        if pred.shape != truth.shape or truth.shape[1:] != (HORIZON, 1):
            raise ValueError(f"{name}: expected matching [N, {HORIZON}, 1] arrays")
        y = truth[:, :, 0]
        np.testing.assert_array_equal(fields.setdefault("observed", y), y)
        fields[tag] = pred[:, :, 0]
        error = fields[tag].astype(float) - y
        mse = np.mean(error ** 2)
        stored = np.load(folder / "metrics.npy", allow_pickle=False)
        np.testing.assert_allclose([np.abs(error).mean(), mse, np.sqrt(mse)],
                                   stored[:3], rtol=1e-6)
    source = path / "slice" / "MIT1_course.csv"
    fields["sha256"] = np.array(hashlib.sha256(source.read_bytes()).hexdigest())
    return fields


def aligned_windows(fields):
    """Recreate the loader's chronological 70/20/10 split and verify alignment."""
    _, _, data = slice_csv()
    if hashlib.sha256(data).hexdigest() != fields["sha256"].item():
        raise ValueError("MIT1 slice SHA-256 mismatch")
    rows = csv.DictReader(io.StringIO(data.decode("utf-8")))
    power = np.array([float(row["power_draw_W"]) for row in rows])
    start = int(ROWS * .7) + int(ROWS * .2)
    windows = np.lib.stride_tricks.sliding_window_view(power[start:], HISTORY + HORIZON)
    truth = fields["observed"].astype(float)
    # Allow float32 rounding from normalization followed by inverse scaling.
    np.testing.assert_allclose(truth, windows[:, HISTORY:], atol=.002, rtol=0)
    preds = {name: fields[tag].astype(float) for name, tag in MODEL_IDS.items()}
    preds[BASELINE] = np.broadcast_to(windows[:, HISTORY - 1, None], truth.shape)
    for name, values in preds.items():
        if values.shape != truth.shape or not np.isfinite(values).all():
            raise ValueError(f"{name}: invalid shape or non-finite values")
    if not np.isfinite(truth).all():
        raise ValueError("Non-finite target")
    return truth, preds


def summarize(truth, preds):
    # One score per (forecast origin, lead) pair. Adjacent origins overlap.
    errors = {name: np.abs(pred - truth) for name, pred in preds.items()}
    models = {}
    for name, err in errors.items():
        models[name] = {
            "mae_w": float(err.mean()),
            "mse_w2": float(np.mean(err ** 2)),
            "rmse_w": float(np.sqrt(np.mean(err ** 2))),
            "mae_by_lead_w": err.mean(axis=0).tolist(),
            "p50_w": float(np.quantile(err, .50)),
            "p90_w": float(np.quantile(err, .90)),
            "p95_w": float(np.quantile(err, .95)),
            "share_at_most_1kw": float(np.mean(err <= 1000)),
        }
    drops = np.diff(truth, axis=1) / (truth[:, :-1] + 1e-6) < -.15
    metrics = {
        "windows": len(truth), "lead_minutes": list(range(1, truth.shape[1] + 1)),
        "forecast_pairs": truth.size, "unique_target_minutes": len(truth) + truth.shape[1] - 1,
        "windows_with_drop_over_15pct": int(drops.any(axis=1).sum()),
        "models": models,
    }
    return metrics, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path, help="completed quick_run.py output directory")
    source.add_argument("--bundle", type=Path, help="portable test-forecasts.npz from a course run")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.run:
        fields = read_run(args.run)
    else:
        with np.load(args.bundle, allow_pickle=False) as bundle:
            fields = dict(bundle)
    truth, preds = aligned_windows(fields)
    metrics, errors = summarize(truth, preds)
    metrics["slice_sha256"] = fields["sha256"].item()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if args.run:
        np.savez_compressed(out / ARCHIVE, **fields)
    (out / "forecast-summary.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"PASS  MIT1 slice and targets match | {len(truth)} windows x {HORIZON} steps")
    print(f"{'Method':<15}{'MAE (W)':>10}{'RMSE (W)':>12}{'P50 (W)':>11}{'P95 (W)':>11}")
    for name, m in metrics["models"].items():
        print(f"{name:<15}{m['mae_w']:>10.2f}{m['rmse_w']:>12.2f}"
              f"{m['p50_w']:>11.2f}{m['p95_w']:>11.2f}")
    print("Windows with >15% one-minute drop:", metrics["windows_with_drop_over_15pct"])
    from plot_results import draw
    draw(metrics, errors, out)
    print("Saved lead-mae.png, error-distribution.png and forecast-summary.json")


if __name__ == "__main__":
    main()
