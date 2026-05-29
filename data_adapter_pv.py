#!/usr/bin/env python3
"""
Data Adapter utilities for PV and MIT1 GPU datasets to MultdBG format.

For MIT1 (GPU dataset):
- Read raw MIT1.csv (with 'minute' timestamp and GPU features)
- Create a proper 'date' column (datetime)
- Rename 'power_draw_W' -> 'OT' (target)
- Add 'site_id' (single site = 1)
- Save back to ./dataset/MIT1/MIT1.csv (in-place) plus JSON metadata.

For PV datasets:
- Convert PV forecasting datasets into MultdBG format
  (same as your previous implementation).
"""

import os
import json
from pathlib import Path

import numpy as np
import pandas as pd


# ===========================================================
# MIT1 GPU CONVERTER
# ===========================================================

def convert_mit1_to_multdbg_format(mit1_csv_path: str, output_path: str, dataset_name: str = "MIT1"):
    """
    Convert the GPU MIT1.csv file to MultdBG-style custom dataset.

    Expects RAW MIT1.csv to have at least:
        'minute',
        'utilization_gpu_pct',
        'utilization_memory_pct',
        'memory_free_MiB',
        'memory_used_MiB',
        'temperature_gpu',
        'temperature_memory',
        'power_draw_W'

    After conversion, the output CSV will have:
        'date', <all GPU features>, 'OT', 'site_id'

    and will be saved to:  output_path / f"{dataset_name}.csv"
    plus two JSON files:   MIT1_site_info.json, MIT1_splits.json
    """

    mit1_csv_path = Path(mit1_csv_path)
    output_path = Path(output_path)
    if not mit1_csv_path.exists():
        raise FileNotFoundError(f"MIT1 csv not found at: {mit1_csv_path}")

    print(f"\n[MIT1] Converting from: {mit1_csv_path}")
    df = pd.read_csv(mit1_csv_path)

    # If already converted (has 'date' and 'OT'), do nothing
    if "date" in df.columns and "OT" in df.columns and "site_id" in df.columns:
        print("[MIT1] Detected 'date', 'OT', and 'site_id' columns. "
              "Assuming MIT1 is already in MultdBG format. Skipping conversion.")
        return str(mit1_csv_path), str(output_path / f"{dataset_name}_site_info.json"), str(output_path / f"{dataset_name}_splits.json")

    # ------------------------------------------------------------------
    # 1. Parse time column 'minute' -> 'date'
    # ------------------------------------------------------------------
    if "minute" not in df.columns:
        raise KeyError(
            "Expected a 'minute' column in MIT1.csv for timestamp. "
            f"Found columns: {list(df.columns)}"
        )

    df["date"] = pd.to_datetime(
        df["minute"],
        format='%d/%m/%Y %H:%M',   # adjust if your format differs
        dayfirst=True,
        errors="coerce"
    )

    before = len(df)
    df = df.dropna(subset=["date"]).reset_index(drop=True)
    after = len(df)
    print(f"[MIT1] Dropped {before - after} rows due to invalid timestamps.")

    # ------------------------------------------------------------------
    # 2. Rename target to 'OT'
    # ------------------------------------------------------------------
    if "power_draw_W" not in df.columns:
        raise KeyError(
            "Expected 'power_draw_W' column in MIT1.csv as the target. "
            f"Found columns: {list(df.columns)}"
        )

    df = df.rename(columns={"power_draw_W": "OT"})

    # ------------------------------------------------------------------
    # 3. Add single site_id
    # ------------------------------------------------------------------
    df["site_id"] = 1

    # ------------------------------------------------------------------
    # 4. Reorder columns into a clean layout
    # ------------------------------------------------------------------
    # Keep all GPU features that exist + OT + site_id
    gpu_feature_cols = [
        "utilization_gpu_pct",
        "utilization_memory_pct",
        "memory_free_MiB",
        "memory_used_MiB",
        "temperature_gpu",
        "temperature_memory",
        # 'OT' is the target, added below
    ]

    # Filter only those that actually exist in the file
    gpu_feature_cols = [c for c in gpu_feature_cols if c in df.columns]

    column_order = ["date"] + gpu_feature_cols + ["OT", "site_id"]
    # Make sure we don't accidentally drop any required column
    missing = [c for c in column_order if c not in df.columns]
    if missing:
        raise KeyError(
            f"[MIT1] Missing expected columns after conversion: {missing}. "
            f"Current columns: {list(df.columns)}"
        )

    df = df[column_order]

    # ------------------------------------------------------------------
    # 5. Save to output_path / MIT1.csv (overwriting or creating)
    # ------------------------------------------------------------------
    output_path.mkdir(parents=True, exist_ok=True)
    output_file = output_path / f"{dataset_name}.csv"
    df.to_csv(output_file, index=False)

    print(f"[MIT1] Saved converted data to: {output_file}")
    print(f"[MIT1] Shape: {df.shape}")
    print(f"[MIT1] Date range: {df['date'].min()} to {df['date'].max()}")

    # ------------------------------------------------------------------
    # 6. Save minimal site info JSON
    # ------------------------------------------------------------------
    site_info = {
        1: {
            "filename": mit1_csv_path.name,
            "data_points": int(len(df))
        }
    }
    site_info_file = output_path / f"{dataset_name}_site_info.json"
    with open(site_info_file, "w") as f:
        json.dump(site_info, f, indent=2)
    print(f"[MIT1] Saved site info to: {site_info_file}")

    # ------------------------------------------------------------------
    # 7. Simple time-based split config (train/val/test ratios)
    # ------------------------------------------------------------------
    split_config = {
        "train": 0.75,
        "val": 0.10,
        "test": 0.15,
    }
    split_info_file = output_path / f"{dataset_name}_splits.json"
    with open(split_info_file, "w") as f:
        json.dump(split_config, f, indent=2)
    print(f"[MIT1] Saved split config to: {split_info_file}")

    print("\n=== MIT1 Dataset Summary ===")
    print(f"Total data points: {len(df)}")
    print(f"Features: {[c for c in df.columns if c not in ['date', 'site_id', 'OT']]}")
    print("Target variable: OT (renamed from power_draw_W)")

    return str(output_file), str(site_info_file), str(split_info_file)


# ===========================================================
# PV DATA CONVERTER (your original logic, kept as-is)
# ===========================================================

def convert_pv_to_multdbg_format(pv_data_path, output_path, dataset_name):
    """
    Convert PV forecasting data to MultdBG format.

    pv_data_path: Path to PV data directory (e.g., DKASC_AliceSprings)
    output_path: Path to save converted data
    dataset_name: Name of the dataset
    """

    # Mapping from PV features to MultdBG format
    feature_mapping = {
        "timestamp": "date",
        "Active_Power": "OT",
        "Global_Horizontal_Radiation": "GHR",
        "Weather_Temperature_Celsius": "Temp_C",
        "Weather_Relative_Humidity": "RH",
        "Wind_Speed": "WS",
    }

    # Site-based or time-based splits
    split_configs = {
        "DKASC_AliceSprings": {
            "train": [1, 4, 7, 9, 10, 13, 15, 16, 17, 18, 19, 21, 22, 23, 24, 25, 26, 27, 29, 30, 31, 33, 34, 35, 36],
            "val": [2, 5, 8, 11, 14],
            "test": [3, 6, 12, 20, 28, 32],
        },
        "DKASC_Yulara": {
            "train": [1, 4, 7],
            "val": [2, 5],
            "test": [3, 6],
        },
        "GIST": {
            "train": [1, 4, 5, 6, 7, 8, 9, 10, 11, 13],
            "val": [2, 12],
            "test": [3, 14],
        },
        "Germany": {
            "train": [2, 3, 4, 5, 6, 7, 8],
            "val": [9],
            "test": [1],
        },
        "Miryang": {
            "train": [1, 2, 3, 5, 7],
            "val": [6],
            "test": [4],
        },
        "OEDI_California": {
            "train": 0.75,
            "val": 0.10,
            "test": 0.15,
        },
        "OEDI_Georgia": {
            "train": 0.75,
            "val": 0.10,
            "test": 0.15,
        },
        "MIT": {
            "train": 0.75,
            "val": 0.10,
            "test": 0.15,
        },
        "UK": {
            "train": 0.75,
            "val": 0.10,
            "test": 0.15,
        },
    }

    split_config = split_configs[dataset_name]
    is_time_based = isinstance(list(split_config.values())[0], float)

    print(f"Processing dataset: {dataset_name}")
    print(f"Split type: {'Time-based' if is_time_based else 'Site-based'}")

    # Prefer processed directories
    candidate_dirs = [
        "processed_data_all",
        "processed_data_all_reduced_16",
        "processed_data_all_reduced_8",
        "uniform_format_data",
        "raw",
    ]
    chosen_dir = None
    for candidate in candidate_dirs:
        candidate_path = os.path.join(pv_data_path, candidate)
        if os.path.exists(candidate_path):
            chosen_dir = candidate_path
            break

    print(f"Using data directory: {chosen_dir}")
    uniform_data_path = chosen_dir

    csv_files = [f for f in os.listdir(uniform_data_path) if f.endswith(".csv")]
    print(f"Found {len(csv_files)} CSV files")

    all_data = []
    site_info = {}

    for i, csv_file in enumerate(csv_files):
        print(f"Processing file {i + 1}/{len(csv_files)}: {csv_file}")
        file_path = os.path.join(uniform_data_path, csv_file)
        df = pd.read_csv(file_path)

        df["timestamp"] = pd.to_datetime(
            df["timestamp"],
            format="mixed",
            dayfirst=True,
            errors="coerce",
        )

        site_id = i + 1
        df["site_id"] = site_id

        site_info[site_id] = {
            "filename": csv_file,
            "capacity": df["Active_Power"].max() if "Active_Power" in df.columns else 1.0,
            "data_points": len(df),
        }

        df = df.sort_values("timestamp").reset_index(drop=True)
        all_data.append(df)

    print("Concatenating all data with proper site organization...")
    combined_df = pd.concat(all_data, ignore_index=True)

    print("Renaming columns...")
    combined_df = combined_df.rename(columns=feature_mapping)

    column_order = ["date", "GHR", "Temp_C", "RH", "WS", "OT", "site_id"]
    combined_df = combined_df[column_order]

    os.makedirs(output_path, exist_ok=True)
    output_file = os.path.join(output_path, f"{dataset_name}.csv")
    combined_df.to_csv(output_file, index=False)
    print(f"Saved consolidated data to: {output_file}")
    print(f"Data shape: {combined_df.shape}")
    print(f"Date range: {combined_df['date'].min()} to {combined_df['date'].max()}")

    site_info_file = os.path.join(output_path, f"{dataset_name}_site_info.json")
    with open(site_info_file, "w") as f:
        json.dump(site_info, f, indent=2)
    print(f"Saved site information to: {site_info_file}")

    split_info_file = os.path.join(output_path, f"{dataset_name}_splits.json")
    with open(split_info_file, "w") as f:
        json.dump(split_config, f, indent=2)
    print(f"Saved split configuration to: {split_info_file}")

    print("\n=== Dataset Summary ===")
    print(f"Total data points: {len(combined_df)}")
    print(f"Number of sites: {len(site_info)}")
    print(f"Features: {[col for col in combined_df.columns if col not in ['date', 'site_id']]}")
    print("Target variable: OT (renamed from Active_Power)")

    return output_file, site_info_file, split_info_file


# ===========================================================
# MAIN: only MIT1 conversion for your current HPC setup
# ===========================================================

def main():
    """
    For your current use case on the HPC cluster, we only need to convert MIT1
    into the MultdBG format used by pv_data_loader.

    Assumes this file is located in:
        MultdBG-Time-Series-Library-main/data_provider/data_adapter_pv.py

    and your training CSV is at:
        MultdBG-Time-Series-Library-main/dataset/MIT1/MIT1.csv
    """

    project_root = Path(__file__).resolve().parents[1]
    multdbg_data_root = project_root / "dataset"

    mit1_input = multdbg_data_root / "MIT1" / "MIT1.csv"
    mit1_output_dir = multdbg_data_root / "MIT1"

    print(f"\n{'=' * 60}")
    print("Processing MIT1.csv (GPU dataset) for MultdBG pipeline")
    print(f"{'=' * 60}")

    try:
        convert_mit1_to_multdbg_format(
            mit1_csv_path=str(mit1_input),
            output_path=str(mit1_output_dir),
            dataset_name="MIT1",
        )
        print("\n[MIT1] Conversion finished successfully.")
    except Exception as e:
        print(f"\n[MIT1] Error during conversion: {e}")

    print(f"\n{'=' * 60}")
    print("Done.")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
