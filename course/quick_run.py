"""Run one PI-DLinear/DLinear pair on a contiguous real-MIT1 CPU subset."""

import argparse
import csv
from datetime import datetime, timedelta
import hashlib
import io
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TRACE = ROOT / "dataset" / "MIT1" / "MIT1.csv"
ROWS = 10080
MODEL_IDS = {"DLinear": "base", "PI-DLinear": "pi"}


def slice_csv():
    """Use the first complete one-week span and keep the upstream CSV format."""
    with TRACE.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source)
        header = next(reader)
        block = []
        prior = None
        for row in reader:
            stamp = datetime.strptime(row[0], "%d/%m/%Y %H:%M")
            if prior is not None and stamp - prior != timedelta(minutes=1):
                block.clear()
            block.append(row)
            prior = stamp
            if len(block) == ROWS:
                break
    if len(block) != ROWS:
        raise ValueError(f"No uninterrupted span of {ROWS} minutes in {TRACE}")
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(block)
    return block[0][0], block[-1][0], output.getvalue().encode("utf-8")


def prepare_slice(target):
    start, end, data = slice_csv()
    target.write_bytes(data)
    return start, end, hashlib.sha256(data).hexdigest()


def run_case(output, name, epochs, *, legacy_second_dt=False):
    args = [
        sys.executable, "-u", str(ROOT / "run.py"),
        "--task_name", "long_term_forecast", "--is_training", "1",
        "--root_path", "./slice", "--data_path", "MIT1_course.csv", "--data", "MIT1",
        "--model", "DLinear", "--model_id", MODEL_IDS[name], "--features", "MS",
        "--target", "power_draw_W", "--freq", "min",
        "--seq_len", "240", "--label_len", "48", "--pred_len", "20",
        "--enc_in", "5", "--dec_in", "5", "--c_out", "1",
        "--gpu_type", "cpu", "--num_workers", "0", "--batch_size", "64",
        "--train_epochs", str(epochs), "--itr", "1", "--inverse", "--course_short_paths",
    ]
    if name == "PI-DLinear":
        args += [
            "--use_physics", "--use_autodiff_physics", "True", "--learn_rc", "False",
            "--physics_dt", "60", "--physics_lambda", "0.0025", "--init_lambda_r", "0.01",
            "--throttle_lambda", "0.1",
        ]
    if legacy_second_dt:
        if name != "PI-DLinear":
            raise ValueError("Only PI-DLinear has a second-order physics loss")
        args.append("--legacy_second_dt")
    scratch = str(output / "tmp")
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", PYTHONUTF8="1",
               TMP=scratch, TEMP=scratch, TMPDIR=scratch)
    path = output / f"{name}.log"
    print(f"Training {name:<11} | CPU | up to {epochs} epochs | log: {path.name}", flush=True)
    with path.open("w", encoding="utf-8", newline="\n") as log:
        # Keep the evidence portable by stripping host paths from the command line.
        log.write("$ python -u run.py " + " ".join(args[3:]) + "\n")
        log.flush()
        subprocess.run(args, cwd=output, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def plot_case(output):
    import numpy as np
    from matplotlib import pyplot as plt

    arrays = {}
    for name in ("DLinear", "PI-DLinear"):
        folder, = (output / "results_2").glob(f"*_{MODEL_IDS[name]}_DLinear_MIT1_*")
        preds = np.load(folder / "pred.npy")
        actual = np.load(folder / "true.npy")
        metrics = np.load(folder / "metrics.npy")
        arrays[name] = (preds, actual)
        if len(arrays) == 1:
            print(f"\nTest tensor: {preds.shape}  (windows, forecast steps, channels)")
            print(f"{'Model':<16}{'MAE (W)':>14}{'MSE (W^2)':>18}{'RMSE (W)':>16}")
        print(f"{name:<16}{metrics[0]:>14.4f}{metrics[1]:>18.2f}{metrics[2]:>16.4f}", flush=True)
    truth = arrays["DLinear"][1]
    np.testing.assert_array_equal(truth, arrays["PI-DLinear"][1])
    print("PASS  Both models evaluated on identical ground truth.", flush=True)
    # Display two fixed lead times across all held-out forecast windows.
    fig, axes = plt.subplots(nrows=2, figsize=(11, 6.5), sharex=True, layout="constrained")
    for ax, lead in zip(axes, (1, 20), strict=True):
        ax.plot(truth[:, lead - 1, 0] / 1000, color="#202938", lw=1.6, label="Observed")
        for name, color in (("DLinear", "#be6b24"), ("PI-DLinear", "#126b83")):
            ax.plot(arrays[name][0][:, lead - 1, 0] / 1000, lw=1.0, alpha=0.85,
                    label=name, color=color)
        ax.set(ylabel="GPU power (kW)", title=f"{lead}-minute lead")
        ax.grid(alpha=0.2)
    axes[0].legend(loc="upper right", ncol=3)
    axes[-1].set_xlabel("Forecast window index in chronological test split")
    fig.suptitle("MIT1 · one-week subset · held-out test forecasts", weight="bold")
    fig.savefig(output / "forecast.png", dpi=180)
    plt.close(fig)
    print("Saved forecast.png and results_2/ prediction arrays.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="new or empty directory for all run outputs")
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()) or args.epochs < 1:
        parser.error("output must be empty and epochs must be positive")
    data = output / "slice"
    data.mkdir()
    (output / "tmp").mkdir()
    start, end, digest = prepare_slice(data / "MIT1_course.csv")
    print(f"MIT1 | {ROWS:,} minutes | {start} to {end}")
    print(f"Slice SHA-256: {digest}", flush=True)
    for name in ("DLinear", "PI-DLinear"):
        run_case(output, name, args.epochs)
    plot_case(output)


if __name__ == "__main__":
    main()
