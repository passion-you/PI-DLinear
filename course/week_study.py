"""Paired 240->20 study on the first three non-overlapping, gap-free MIT1 weeks.

Use --train to rerun nine fits, or --bundle to audit published results with NumPy.
Only the second-order residual's sample period differs between the two PI cases.
"""
import argparse
import csv
from datetime import datetime, timedelta
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from quick_run import MODEL_IDS, ROWS, TRACE, run_case

CASES = {"DLinear": "DLinear", "PI-1s": "PI-DLinear", "PI-60s": "PI-DLinear"}
N_WEEKS = 3
HISTORY, HORIZON = 240, 20


def weeks():
    """Select by timestamp alone. Discard partial weeks at gaps."""
    with TRACE.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        block, last, count = [], None, 0
        for row in reader:
            stamp = datetime.strptime(row[0], "%d/%m/%Y %H:%M")
            if last is not None and stamp - last != timedelta(minutes=1):
                block.clear()
            block.append(row)
            last = stamp
            if len(block) != ROWS:
                continue
            buf = io.StringIO()
            csv.writer(buf, lineterminator="\n").writerows([header, *block])
            yield block, buf.getvalue().encode()
            count += 1
            if count == N_WEEKS:
                return
            block = []
    raise ValueError("MIT1 has too few complete weeks")


def train(directory, data, tag):
    model = CASES[tag]
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "tmp").mkdir()
    (directory / "slice").mkdir()
    (directory / "slice" / "MIT1_course.csv").write_bytes(data)
    run_case(directory, model, 5, legacy_second_dt=(tag == "PI-1s"))
    result, = (directory / "results_2").glob(f"*_{MODEL_IDS[model]}_DLinear_MIT1_*")
    pred, truth, scores = (np.load(result / f"{k}.npy", allow_pickle=False)
                           for k in ("pred", "true", "metrics"))
    err = pred.astype(float) - truth
    mse = np.mean(err**2)
    np.testing.assert_allclose([np.mean(abs(err)), mse, np.sqrt(mse)], scores[:3], rtol=1e-6)
    return pred.squeeze(-1), truth.squeeze(-1)


def score(truth, pred, last):
    """Count one-step events once per target minute, including the input boundary."""
    if pred.shape != truth.shape or not np.isfinite(pred).all():
        raise ValueError("Bad prediction array")
    err = pred.astype(float) - truth
    observed = truth[:, 0] < .85 * last
    predicted = pred[:, 0] < .85 * last
    return dict(mae_w=float(abs(err).mean()), rmse_w=float(np.sqrt(np.mean(err**2))),
                mae_first_w=float(abs(err[:, 0]).mean()),
                mae_first_drop_w=float(abs(err[observed, 0]).mean()) if observed.any() else None,
                hits=int(np.sum(observed & predicted)), false_alarms=int(np.sum(~observed & predicted)))


def study(out, bundle=None):
    result = dict(history=HISTORY, horizon=HORIZON, seed=2021, epoch_limit=5,
                  split=[.7, .2, .1], drop_rule="lead 1 < 0.85 * last observed W", weeks=[])
    arrays = {}
    if bundle:
        with np.load(bundle, allow_pickle=False) as z:
            arrays = dict(z)
    for i, (block, data) in enumerate(weeks(), 1):
        key = f"w{i}"
        digest = hashlib.sha256(data).hexdigest()
        if bundle and arrays[f"{key}_sha"].item() != digest:
            raise ValueError(f"{key}: source slice mismatch")
        arrays[f"{key}_sha"] = np.array(digest)
        start = int(.7 * ROWS) + int(.2 * ROWS)
        power = np.array([float(r[-1]) for r in block[start:]])
        win = np.lib.stride_tricks.sliding_window_view(power, HISTORY + HORIZON)
        last = win[:, HISTORY - 1]
        print(f"{key}: {block[0][0]} to {block[-1][0]}", flush=True)
        if not bundle:
            for tag in CASES:
                print(f"{key} / {tag}", flush=True)
                pred, truth = train(out / f"{i}{list(CASES).index(tag)}", data, tag)
                np.testing.assert_array_equal(arrays.setdefault(f"{key}_truth", truth), truth)
                arrays[f"{key}_{tag}"] = pred
        truth = arrays[f"{key}_truth"].astype(float)
        np.testing.assert_allclose(truth, win[:, HISTORY:], rtol=0, atol=.002)
        preds = {tag: arrays[f"{key}_{tag}"] for tag in CASES}
        preds["Persistence"] = np.broadcast_to(last[:, None], truth.shape)
        scores = {tag: score(truth, pred, last) for tag, pred in preds.items()}
        result["weeks"].append(dict(start=block[0][0], end=block[-1][0], sha256=digest,
                                    test_windows=len(win), first_target=block[start+HISTORY][0],
                                    last_target=block[-HORIZON][0],
                                    drops=int(np.sum(truth[:, 0] < .85 * last)), models=scores))
        print("MAE (W)", {k: round(v["mae_w"], 3) for k, v in scores.items()}, flush=True)
    result["mean_mae_w"] = {tag: float(np.mean([w["models"][tag]["mae_w"] for w in result["weeks"]]))
                            for tag in [*CASES, "Persistence"]}
    if not bundle:
        np.savez_compressed(out / "weeks.npz", **arrays)
    (out / "weeks.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", action="store_true", help="Use a short, empty output path")
    mode.add_argument("--bundle", type=Path, help="Replay a saved weeks.npz without training")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    out = args.output.resolve()
    out.mkdir(exist_ok=True, parents=True)
    if args.train and any(out.iterdir()):
        ap.error("Training requires a new or empty output directory.")
    print(study(out, args.bundle)["mean_mae_w"])
