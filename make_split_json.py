import os
import json
import glob
import random
import argparse

"""
Create train/val/test split JSON by whole cell files.

Usage:
    python make_split_json.py --chem_dir ./dataset/BATTERY_CHEMISTRY/Na-ion --seed 42
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--chem_dir', required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--train_ratio', type=float, default=0.7)
    parser.add_argument('--val_ratio', type=float, default=0.15)
    parser.add_argument('--out', default='battery_cells_splits.json')
    args = parser.parse_args()

    files = sorted([os.path.basename(f) for f in glob.glob(os.path.join(args.chem_dir, '*.csv'))])
    if len(files) < 3:
        raise ValueError('Need at least 3 CSV files to make train/val/test splits.')

    rng = random.Random(args.seed)
    rng.shuffle(files)

    n = len(files)
    n_train = max(1, int(n * args.train_ratio))
    n_val = max(1, int(n * args.val_ratio))

    train = files[:n_train]
    val = files[n_train:n_train + n_val]
    test = files[n_train + n_val:]

    if not test:
        test = [val.pop()] if len(val) > 1 else [train.pop()]

    out = {
        'train': train,
        'val': val,
        'test': test,
    }

    out_path = os.path.join(args.chem_dir, args.out)
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)

    print(f'Saved split file to: {out_path}')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
