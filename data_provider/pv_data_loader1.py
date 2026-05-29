"""
PV Data Loader for MultdBG-Time-Series-Library

This module provides data loaders for PV forecasting datasets that have been
converted from the transfer-learning-PV-forecasting format to MultdBG format.

Key features:
- Handles site-based splits (different sites for train/val/test)
- Supports both time-based and site-based split configurations
- Maintains site_id tracking for evaluation
- Compatible with MultdBG's existing data loader interface
"""

import os
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler
from utils.timefeatures import time_features


class Dataset_PV_Custom(Dataset):
    """
    Custom dataset class for PV / MIT forecasting data in MultdBG format

    Supports:
    - site-based split (different sites for train/val/test)
    - time-based split (single time series with ratios)
    - univariate MIT (date, OT) with active-window filtering
    """

    def __init__(self, args, root_path, flag='train', size=None,
                 features='M', data_path='DKASC_AliceSprings.csv',
                 target='OT', scale=True, timeenc=0, freq='h', seasonal_patterns=None):

        if size is None:
            self.seq_len   = 96
            self.label_len = 48
            self.pred_len  = 48
        else:
            self.seq_len   = size[0]
            self.label_len = size[1]
            self.pred_len  = size[2]

        assert flag in ['train', 'test', 'val']

        self.args = args
        self.root_path = root_path
        self.flag = flag
        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        # save dataset name (e.g. DKASC_AliceSprings, MIT, MIT1, ...)
        self.data_path = os.path.join(root_path, data_path)
        self.dataset_name = data_path.replace('.csv', '')

        # will be set in _read_data
        self.scaler = None
        self.data_x = None
        self.data_y = None
        self.data_stamp = None
        self.site_ids = None

        # for MIT univariate, we will build valid_indices
        self.valid_indices = None

        # load split configuration
        self.split_config = self._load_split_config()

        # load site information
        self.site_info = self._load_site_info()

        # read and process data
        self._read_data()

    def _load_split_config(self):
        split_file = os.path.join(self.root_path, f"{self.dataset_name}_splits.json")
        if os.path.exists(split_file):
            with open(split_file, 'r') as f:
                return json.load(f)
        else:
            # default time-based split
            return {'train': 0.7, 'val': 0.2, 'test': 0.1}

    def _load_site_info(self):
        site_file = os.path.join(self.root_path, f"{self.dataset_name}_site_info.json")
        if os.path.exists(site_file):
            with open(site_file, 'r') as f:
                return json.load(f)
        else:
            return {}

    def _time_based_split(self, df_raw):
        """
        Simple time-based split by index order
        """
        total_len = len(df_raw)
        train_end = int(total_len * self.split_config['train'])
        val_end = train_end + int(total_len * self.split_config['val'])

        if self.flag == 'train':
            df_split = df_raw.iloc[:train_end].reset_index(drop=True)
            print(f"Time-based split - train: {len(df_split)} data points")
        elif self.flag == 'val':
            df_split = df_raw.iloc[train_end:val_end].reset_index(drop=True)
            print(f"Time-based split - val: {len(df_split)} data points")
        else:
            df_split = df_raw.iloc[val_end:].reset_index(drop=True)
            print(f"Time-based split - test: {len(df_split)} data points")

        return df_split

    def _site_based_split(self, df_raw):
        """
        Filter by site_id according to split_config for site-based datasets
        """
        target_sites = self.split_config[self.flag]
        df_split = df_raw[df_raw['site_id'].isin(target_sites)].reset_index(drop=True)
        print(f"Site-based split - {self.flag}: {len(target_sites)} sites, {len(df_split)} data points")
        return df_split

    def _read_data(self):
        # ------------ Load raw CSV ------------
        df_raw = pd.read_csv(self.data_path)

        # ==========================================================
        # MIT1 compatibility: CSV uses 'minute' (string timestamp).
        # Create a proper datetime 'date' column and ensure the
        # original string timestamp does NOT enter the scaler.
        # ==========================================================
        if 'date' not in df_raw.columns and 'minute' in df_raw.columns:
            # If your timestamps are DD/MM/YYYY use dayfirst=True; if MM/DD/YYYY use False.
            df_raw['date'] = pd.to_datetime(df_raw['minute'], errors='coerce', dayfirst=True)
            # IMPORTANT: drop the original string timestamp column so it can't be scaled later
            df_raw = df_raw.drop(columns=['minute'])

        # Drop bad timestamps (NaT) so later indexing stays consistent
        if 'date' in df_raw.columns:
            df_raw = df_raw.dropna(subset=['date']).reset_index(drop=True)

        print(f"[Dataset_PV_Custom] Loaded {self.data_path} with columns: {list(df_raw.columns)}")

        # 1) Ensure we have a datetime column named 'date'
        if 'date' not in df_raw.columns:
            # For MIT1 we used 'minute'; for other special cases, adapt here if needed
            if 'minute' in df_raw.columns:
                print(f"[Dataset_PV_Custom] 'date' column not found. Using 'minute' to create 'date' for {self.dataset_name}.")
                df_raw['date'] = pd.to_datetime(
                    df_raw['minute'],
                    format='mixed',
                    dayfirst=True,
                    errors='coerce'
                )
                # IMPORTANT: drop the original string timestamp column so it can't be scaled later
                df_raw = df_raw.drop(columns=['minute'])
            else:
                raise KeyError(
                    f"'date' column not found in {self.data_path} "
                    f"and no fallback time column is defined for dataset {self.dataset_name}."
                )
        else:
            df_raw['date'] = pd.to_datetime(
                df_raw['date'],
                format='mixed',
                dayfirst=True,
                errors='coerce'
            )

        # drop any rows with invalid timestamps
        before = len(df_raw)
        df_raw = df_raw.dropna(subset=['date']).reset_index(drop=True)
        after = len(df_raw)
        if after < before:
            print(f"[Dataset_PV_Custom] Dropped {before - after} rows with invalid dates.")

        # 2) Determine split type (site-based vs time-based)
        first_value = list(self.split_config.values())[0]
        is_site_based = isinstance(first_value, list)

        if is_site_based:
            if 'site_id' not in df_raw.columns:
                raise KeyError(f"site_id column missing in {self.data_path} for site-based split.")
            df_split = self._site_based_split(df_raw)
        else:
            df_split = self._time_based_split(df_raw)

        # 3) Prepare feature matrix depending on features='M','MS','S'
        if self.features in ['M', 'MS']:
            # use all features except date & site_id (and make sure no raw time string column sneaks in)
            feature_cols = [c for c in df_split.columns if c not in ['date', 'site_id', 'minute']]
            df_data = df_split[feature_cols]
        elif self.features == 'S':
            if self.target not in df_split.columns:
                raise KeyError(f"Target column '{self.target}' not found in {self.data_path}.")
            df_data = df_split[[self.target]]

        # 4) Scaling
        if self.scale:
            self.scaler = StandardScaler()
            scaler_path = os.path.join(self.root_path, f"{self.dataset_name}_{self.features}_scaler.pkl")
            if self.flag == 'train':
                self.scaler.fit(df_data.values)
                import pickle
                with open(scaler_path, 'wb') as f:
                    pickle.dump(self.scaler, f)
            else:
                import pickle
                if os.path.exists(scaler_path):
                    with open(scaler_path, 'rb') as f:
                        loaded_scaler = pickle.load(f)
                    # quick shape check
                    if hasattr(loaded_scaler, 'n_features_in_') and loaded_scaler.n_features_in_ != df_data.shape[1]:
                        print(
                            f"Warning: Loaded scaler expects {loaded_scaler.n_features_in_} features "
                            f"but data has {df_data.shape[1]}. Refitting scaler on full split."
                        )
                        self.scaler = StandardScaler()
                        self.scaler.fit(df_data.values)
                        try:
                            with open(scaler_path, 'wb') as f:
                                pickle.dump(self.scaler, f)
                        except Exception as e:
                            print(f"Warning: Failed to overwrite scaler at {scaler_path}: {e}")
                    else:
                        self.scaler = loaded_scaler
                else:
                    print(f"Warning: Scaler not found at {scaler_path}, proceeding unscaled.")
                    self.scaler = None

            if self.scaler is not None:
                data = self.scaler.transform(df_data.values)
            else:
                data = df_data.values
        else:
            data = df_data.values

        # 5) Time features
        df_stamp = df_split[['date']].copy()
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp['date'].dt.month
            df_stamp['day'] = df_stamp['date'].dt.day
            df_stamp['weekday'] = df_stamp['date'].dt.weekday
            df_stamp['hour'] = df_stamp['date'].dt.hour
            data_stamp = df_stamp.drop(['date'], axis=1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)
        else:
            data_stamp = None

        self.data_x = data
        self.data_y = data
        self.data_stamp = data_stamp
        self.site_ids = df_split['site_id'].values if 'site_id' in df_split.columns else None

        print(f"Data loaded - X shape: {self.data_x.shape}, Y shape: {self.data_y.shape}")

        # 6) For MIT univariate (date, OT) use active-window filtering to avoid completely flat windows
        if self.dataset_name == 'MIT' and self.features == 'S':
            print("[Dataset_PV_Custom] Enabling active-window filtering for MIT univariate.")
            # threshold on std in original scale (before scaling), so recompute from df_split['OT']
            series = df_split[self.target].values.astype(float)
            total_len = len(series)
            max_start = total_len - (self.seq_len + self.pred_len)
            active_indices = []

            # standard deviation threshold: tune if needed
            std_thr = 1e-3  # small value; increase if still too many flat windows

            for i in range(max_start):
                window = series[i:i + self.seq_len + self.pred_len]
                if np.std(window) > std_thr:
                    active_indices.append(i)

            if len(active_indices) == 0:
                print("[Dataset_PV_Custom] WARNING: No active windows found; falling back to all indices.")
                self.valid_indices = None
            else:
                print(f"[Dataset_PV_Custom] Found {len(active_indices)} active windows out of {max_start}.")
                self.valid_indices = np.array(active_indices, dtype=int)
        else:
            self.valid_indices = None

    def __getitem__(self, index):
        """
        Standard sliding-window sampler:
        x: [seq_len]
        y: [label_len + pred_len]
        with overlapping label segment (like other MultdBG datasets).
        """
        # If we have active-window filtering (MIT univariate), map index
        if self.valid_indices is not None:
            base = int(self.valid_indices[index])
        else:
            base = index

        s_begin = base
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]

        if self.data_stamp is not None:
            seq_x_mark = self.data_stamp[s_begin:s_end]
            seq_y_mark = self.data_stamp[r_begin:r_end]
        else:
            # fallback zeros if no time enc
            seq_x_mark = np.zeros((self.seq_len, 1), dtype=float)
            seq_y_mark = np.zeros((self.label_len + self.pred_len, 1), dtype=float)

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        if self.valid_indices is not None:
            return len(self.valid_indices)
        # default length when we use all possible starting positions
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        if self.scale and self.scaler is not None:
            return self.scaler.inverse_transform(data)
        return data

    def get_site_ids(self):
        if self.site_ids is not None:
            # only defined in a simple way for full sequence; not strictly needed here
            return self.site_ids[:-self.seq_len - self.pred_len + 1]
        else:
            return None


# mapping for data_factory
pv_data_dict = {
    'DKASC_AliceSprings': Dataset_PV_Custom,
    'DKASC_Yulara':       Dataset_PV_Custom,
    'GIST':               Dataset_PV_Custom,
    'Germany':            Dataset_PV_Custom,
    'Miryang':            Dataset_PV_Custom,
    'OEDI_California':    Dataset_PV_Custom,
    'OEDI_Georgia':       Dataset_PV_Custom,
    'UK':                 Dataset_PV_Custom,
    'MIT':                Dataset_PV_Custom,
    'MIT1':               Dataset_PV_Custom,
}
