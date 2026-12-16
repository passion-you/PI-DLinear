
import os
import json
import glob
import pickle
import numpy as np
import pandas as pd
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
            self.seq_len = 96
            self.label_len = 48
            self.pred_len = 48
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]

        assert flag in ['train', 'test', 'val']

        self.args = args
        self.root_path = root_path
        self.flag = flag
        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.data_path = os.path.join(root_path, data_path)
        self.dataset_name = data_path.replace('.csv', '')

        self.scaler = None
        self.data_x = None
        self.data_y = None
        self.data_stamp = None
        self.site_ids = None
        self.valid_indices = None

        self.split_config = self._load_split_config()
        self.site_info = self._load_site_info()
        self._read_data()

    def _load_split_config(self):
        split_file = os.path.join(self.root_path, f"{self.dataset_name}_splits.json")
        if os.path.exists(split_file):
            with open(split_file, 'r') as f:
                return json.load(f)
        return {'train': 0.7, 'val': 0.2, 'test': 0.1}

    def _load_site_info(self):
        site_file = os.path.join(self.root_path, f"{self.dataset_name}_site_info.json")
        if os.path.exists(site_file):
            with open(site_file, 'r') as f:
                return json.load(f)
        return {}

    def _time_based_split(self, df_raw):
        total_len = len(df_raw)
        train_end = int(total_len * self.split_config['train'])
        val_end = train_end + int(total_len * self.split_config['val'])

        if self.flag == 'train':
            return df_raw.iloc[:train_end].reset_index(drop=True)
        elif self.flag == 'val':
            return df_raw.iloc[train_end:val_end].reset_index(drop=True)
        return df_raw.iloc[val_end:].reset_index(drop=True)

    def _site_based_split(self, df_raw):
        target_sites = self.split_config[self.flag]
        return df_raw[df_raw['site_id'].isin(target_sites)].reset_index(drop=True)

    def _read_data(self):
        # PI-DLinear paper Eq. (19): MIT1 CSV columns encode u_g, u_m, T_g, T_m, P.
        df_raw = pd.read_csv(self.data_path)

        if 'date' not in df_raw.columns and 'minute' in df_raw.columns:
            df_raw['date'] = pd.to_datetime(df_raw['minute'], errors='coerce', dayfirst=True)
            df_raw = df_raw.drop(columns=['minute'])

        if 'date' in df_raw.columns:
            df_raw = df_raw.dropna(subset=['date']).reset_index(drop=True)

        if 'date' not in df_raw.columns:
            if 'minute' in df_raw.columns:
                df_raw['date'] = pd.to_datetime(df_raw['minute'], format='mixed', dayfirst=True, errors='coerce')
                df_raw = df_raw.drop(columns=['minute'])
            else:
                raise KeyError(f"'date' column not found in {self.data_path}.")
        else:
            df_raw['date'] = pd.to_datetime(df_raw['date'], format='mixed', dayfirst=True, errors='coerce')

        df_raw = df_raw.dropna(subset=['date']).reset_index(drop=True)

        first_value = list(self.split_config.values())[0]
        is_site_based = isinstance(first_value, list)
        if is_site_based:
            if 'site_id' not in df_raw.columns:
                raise KeyError(f"site_id column missing in {self.data_path} for site-based split.")
            df_split = self._site_based_split(df_raw)
        else:
            df_split = self._time_based_split(df_raw)

        if self.features in ['M', 'MS']:
            feature_cols = [c for c in df_split.columns if c not in ['date', 'site_id', 'minute']]
            df_data = df_split[feature_cols]
        elif self.features == 'S':
            if self.target not in df_split.columns:
                raise KeyError(f"Target column '{self.target}' not found in {self.data_path}.")
            df_data = df_split[[self.target]]
        else:
            raise ValueError(f"Unsupported features mode: {self.features}")

        if self.scale:
            self.scaler = StandardScaler()
            scaler_path = os.path.join(self.root_path, f"{self.dataset_name}_{self.features}_scaler.pkl")
            if self.flag == 'train':
                self.scaler.fit(df_data.values)
                with open(scaler_path, 'wb') as f:
                    pickle.dump(self.scaler, f)
            else:
                if os.path.exists(scaler_path):
                    with open(scaler_path, 'rb') as f:
                        self.scaler = pickle.load(f)
                else:
                    self.scaler = None
            data = self.scaler.transform(df_data.values) if self.scaler is not None else df_data.values
        else:
            data = df_data.values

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

        if self.dataset_name == 'MIT' and self.features == 'S':
            series = df_split[self.target].values.astype(float)
            total_len = len(series)
            max_start = total_len - (self.seq_len + self.pred_len)
            active_indices = []
            std_thr = 1e-3
            for i in range(max_start):
                window = series[i:i + self.seq_len + self.pred_len]
                if np.std(window) > std_thr:
                    active_indices.append(i)
            self.valid_indices = np.array(active_indices, dtype=int) if len(active_indices) > 0 else None
        else:
            self.valid_indices = None

    def __getitem__(self, index):
        # PI-DLinear paper Eqs. (1)-(2), (18)-(20): host history and target horizon.
        base = int(self.valid_indices[index]) if self.valid_indices is not None else index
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
            seq_x_mark = np.zeros((self.seq_len, 1), dtype=float)
            seq_y_mark = np.zeros((self.label_len + self.pred_len, 1), dtype=float)

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        if self.valid_indices is not None:
            return len(self.valid_indices)
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        if self.scale and self.scaler is not None:
            return self.scaler.inverse_transform(data)
        return data

    def get_site_ids(self):
        if self.site_ids is not None:
            return self.site_ids[:-self.seq_len - self.pred_len + 1]
        return None


class Dataset_Battery_Chemistry(Dataset):
    CHEMISTRY_ALIASES = {
        'NAION': 'Na-ion',
        'ZNION': 'Zn-ion',
        'NMC': 'NMC',
        'NCA': 'NCA',
        'LFP': 'LFP',
        'NA-ION': 'Na-ion',
        'ZN-ION': 'Zn-ion',
        'SODIUM-ION': 'Na-ion',
        'ZINC-ION': 'Zn-ion',
        'LI-ION-NMC': 'NMC',
        'LI-ION-NCA': 'NCA',
        'LI-ION-LFP': 'LFP',
    }

    DEFAULT_FEATURE_PRIORITY = [
        'cycle_number',
        'SOH_percent',
        'cycle_duration_s',
        'Q_charge_Ah',
        'Q_discharge_Ah',
        'voltage_in_V_mean',
        'voltage_in_V_std',
        'voltage_in_V_min',
        'voltage_in_V_max',
        'current_in_A_mean',
        'current_in_A_std',
        'current_in_A_min',
        'current_in_A_max',
        'temperature_in_C_mean',
        'temperature_in_C_std',
        'temperature_in_C_min',
        'temperature_in_C_max',
        'internal_resistance_in_ohm',
        'energy_charge_Wh',
        'energy_discharge_Wh',
    ]

    def __init__(self, args, root_path, flag='train', size=None,
                 features='M', data_path='Na-ion', target='SOH_percent',
                 scale=True, timeenc=0, freq='d', seasonal_patterns=None):
        if size is None:
            self.seq_len = 32
            self.label_len = 16
            self.pred_len = 16
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]

        assert flag in ['train', 'val', 'test']

        self.args = args
        self.root_path = root_path
        self.flag = flag
        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.data_path = data_path

        self.chemistry_name = self._resolve_chemistry_name()
        self.chemistry_root = self._resolve_chemistry_root()
        self.config = self._load_chemistry_config()

        self.scaler = None
        self.data_x = []
        self.data_y = []
        self.data_stamp = []
        self.raw_feature_data = []
        self.raw_time_index = []
        self.cell_names = []
        self.index_map = []
        self.feature_cols = []
        self.target_index = None
        self.cycle_index = None
        self.initial_soh_by_cell = {}

        self._read_data()

    def _resolve_chemistry_name(self):
        candidates = []
        if hasattr(self.args, 'data') and self.args.data is not None:
            candidates.append(str(self.args.data))
        if self.data_path is not None:
            candidates.append(str(self.data_path).replace('.csv', ''))

        for cand in candidates:
            key = cand.strip().upper()
            if key in self.CHEMISTRY_ALIASES:
                return self.CHEMISTRY_ALIASES[key]
            if cand in ['Na-ion', 'Zn-ion', 'NMC', 'NCA', 'LFP']:
                return cand

        raise ValueError(
            f"Could not infer chemistry from args.data={getattr(self.args, 'data', None)} "
            f"or data_path={self.data_path}. Use one of Na-ion, Zn-ion, NMC, NCA, LFP."
        )

    def _resolve_chemistry_root(self):
        direct = os.path.join(self.root_path, self.chemistry_name)
        if os.path.isdir(direct):
            return direct
        if os.path.isdir(self.root_path):
            csvs = sorted(glob.glob(os.path.join(self.root_path, '*.csv')))
            if csvs:
                return self.root_path
        raise FileNotFoundError(
            f"Chemistry folder not found. Expected {direct} or CSV files directly under {self.root_path}."
        )

    def _load_chemistry_config(self):
        cfg_path = os.path.join(self.chemistry_root, 'chemistry_config.json')
        if os.path.exists(cfg_path):
            with open(cfg_path, 'r') as f:
                return json.load(f)
        return {}

    def _get_all_files(self):
        files = sorted(glob.glob(os.path.join(self.chemistry_root, '*.csv')))
        if len(files) == 0:
            raise FileNotFoundError(f"No CSV files found in {self.chemistry_root}")
        return files

    def _split_file_path(self):
        candidates = [
            os.path.join(self.chemistry_root, 'battery_cells_splits.json'),
            os.path.join(self.chemistry_root, f"{self.chemistry_name}_splits.json"),
        ]
        for p in candidates:
            if os.path.exists(p):
                return p
        return None

    def _load_split_config(self):
        split_path = self._split_file_path()
        if split_path is None:
            return None
        with open(split_path, 'r') as f:
            return json.load(f)

    def _get_filter_bounds(self):
        max_start_soh = getattr(self.args, 'max_start_soh', None)
        if max_start_soh is None:
            max_start_soh = self.config.get('max_start_soh', None)
        min_start_soh = getattr(self.args, 'min_start_soh', None)
        if min_start_soh is None:
            min_start_soh = self.config.get('min_start_soh', None)
        return min_start_soh, max_start_soh

    def _filter_files_by_start_soh(self, files, raw_map, target_col):
        min_start_soh, max_start_soh = self._get_filter_bounds()
        if min_start_soh is None and max_start_soh is None:
            return files

        kept = []
        dropped = []
        for f in files:
            name = os.path.basename(f)
            df = raw_map[name]
            start_soh = float(df[target_col].iloc[0])
            keep = True
            if min_start_soh is not None and start_soh < float(min_start_soh):
                keep = False
            if max_start_soh is not None and start_soh > float(max_start_soh):
                keep = False
            if keep:
                kept.append(f)
            else:
                dropped.append((name, start_soh))

        print(f"[Dataset_Battery_Chemistry] start-SOH filter for {self.flag}: kept={len(kept)}, dropped={len(dropped)}")
        if dropped:
            preview = ', '.join([f"{n}({s:.2f})" for n, s in dropped[:8]])
            print(f"[Dataset_Battery_Chemistry] dropped preview: {preview}")
        if len(kept) == 0:
            raise ValueError(
                f"All files were dropped by start-SOH filtering in {self.chemistry_name} split={self.flag}. "
                f"Adjust min_start_soh/max_start_soh."
            )
        return kept

    def _split_files(self, files, raw_map, target_col):
        split_config = self._load_split_config()
        if split_config is not None:
            selected = set(split_config[self.flag])
            chosen = [f for f in files if os.path.basename(f) in selected]
            if len(chosen) == 0:
                raise ValueError(f"No files selected for split='{self.flag}' in {self.chemistry_root}")
        else:
            n = len(files)
            n_train = max(1, int(0.7 * n))
            n_val = max(1, int(0.15 * n)) if n >= 3 else 0
            if self.flag == 'train':
                chosen = files[:n_train]
            elif self.flag == 'val':
                chosen = files[n_train:n_train + n_val] if n_val > 0 else files[:1]
            else:
                test_files = files[n_train + n_val:]
                chosen = test_files if len(test_files) > 0 else files[-1:]

        return self._filter_files_by_start_soh(chosen, raw_map, target_col)

    def _infer_feature_columns(self, raw_dfs):
        common_cols = set(raw_dfs[0].columns)
        for df in raw_dfs[1:]:
            common_cols &= set(df.columns)

        target_col = self.config.get('target', self.target)
        if target_col not in common_cols:
            raise KeyError(f"Target column '{target_col}' not present in all files for {self.chemistry_name}")

        ordered = [c for c in self.DEFAULT_FEATURE_PRIORITY if c in common_cols]
        sample_df = raw_dfs[0]
        extra_numeric = []
        for c in sample_df.columns:
            if c in ordered:
                continue
            if c in ['date', 'minute', 'timestamp', 'time', 'datetime', 'cell_id', 'site_id', 'chemistry']:
                continue
            if c in common_cols and pd.api.types.is_numeric_dtype(sample_df[c]):
                extra_numeric.append(c)

        if target_col not in ordered:
            ordered.insert(0, target_col)

        feature_cols = ordered + [c for c in extra_numeric if c not in ordered]
        if self.features == 'S':
            return [target_col], target_col
        return feature_cols, target_col

    def _build_time_index(self, df):
        if 'cycle_number' in df.columns:
            # Cycle-based "time": one row = one cycle
            cycle_vals = pd.to_numeric(df['cycle_number'], errors='coerce')
            if cycle_vals.notna().all():
                # still return a pseudo-date for compatibility with time_features; one day per cycle
                return pd.Series(pd.date_range(start='2000-01-01', periods=len(df), freq='D'))
        if 'date' in df.columns:
            dt = pd.to_datetime(df['date'], errors='coerce')
            if dt.notna().all():
                return dt.reset_index(drop=True)
        if 'minute' in df.columns:
            dt = pd.to_datetime(df['minute'], errors='coerce', dayfirst=True)
            if dt.notna().all():
                return dt.reset_index(drop=True)
        return pd.Series(pd.date_range(start='2000-01-01', periods=len(df), freq='D'))

    def _scaler_path(self):
        return os.path.join(self.chemistry_root, f"{self.chemistry_name}_{self.features}_global_scaler.pkl")

    def _fit_or_load_scaler(self, train_frames):
        scaler_path = self._scaler_path()
        if self.flag == 'train':
            scaler = StandardScaler()
            scaler.fit(pd.concat(train_frames, axis=0, ignore_index=True).values)
            with open(scaler_path, 'wb') as f:
                pickle.dump(scaler, f)
            return scaler

        if os.path.exists(scaler_path):
            with open(scaler_path, 'rb') as f:
                return pickle.load(f)

        scaler = StandardScaler()
        scaler.fit(pd.concat(train_frames, axis=0, ignore_index=True).values)
        return scaler

    def _read_data(self):
        all_files = self._get_all_files()

        raw_map = {}
        raw_dfs = []
        for f in all_files:
            df = pd.read_csv(f)
            if 'cycle_number' in df.columns:
                df = df.sort_values('cycle_number').reset_index(drop=True)
            else:
                df = df.reset_index(drop=True)
            raw_map[os.path.basename(f)] = df
            raw_dfs.append(df)

        self.feature_cols, self.target = self._infer_feature_columns(raw_dfs)
        self.target_index = self.feature_cols.index(self.target)
        self.cycle_index = self.feature_cols.index('cycle_number') if 'cycle_number' in self.feature_cols else None

        split_files = self._split_files(all_files, raw_map, self.target)

        split_cfg = self._load_split_config()
        if split_cfg is not None:
            train_names = set(split_cfg['train'])
            train_files = [f for f in all_files if os.path.basename(f) in train_names]
        else:
            n = len(all_files)
            n_train = max(1, int(0.7 * n))
            train_files = all_files[:n_train]
        train_files = self._filter_files_by_start_soh(train_files, raw_map, self.target)

        train_frames = [raw_map[os.path.basename(f)][self.feature_cols].astype(float).copy() for f in train_files]
        self.scaler = self._fit_or_load_scaler(train_frames) if self.scale else None

        for cell_idx, f in enumerate(split_files):
            name = os.path.basename(f)
            df = raw_map[name].copy()
            time_index = self._build_time_index(df)
            df_num = df[self.feature_cols].astype(float).copy()

            start_soh = float(df_num[self.target].iloc[0])
            self.initial_soh_by_cell[name] = start_soh

            data_vals = self.scaler.transform(df_num.values) if self.scaler is not None else df_num.values

            if self.timeenc == 0:
                df_stamp = pd.DataFrame({'date': time_index})
                df_stamp['month'] = df_stamp['date'].dt.month
                df_stamp['day'] = df_stamp['date'].dt.day
                df_stamp['weekday'] = df_stamp['date'].dt.weekday
                data_stamp = df_stamp.drop(['date'], axis=1).values
            else:
                data_stamp = time_features(pd.to_datetime(time_index.values), freq=self.freq)
                data_stamp = data_stamp.transpose(1, 0)

            self.data_x.append(data_vals)
            self.data_y.append(data_vals)
            self.data_stamp.append(data_stamp)
            self.raw_feature_data.append(df_num.values.astype(float))
            self.raw_time_index.append(time_index)
            self.cell_names.append(name)

            max_start = len(data_vals) - self.seq_len - self.pred_len + 1
            for start in range(max(0, max_start)):
                self.index_map.append((cell_idx, start))

        if len(self.index_map) == 0:
            raise ValueError(
                f"No valid windows for chemistry {self.chemistry_name}. "
                f"Reduce seq_len/pred_len or provide longer cell trajectories."
            )

        print(
            f"[Dataset_Battery_Chemistry] chemistry={self.chemistry_name}, flag={self.flag}, "
            f"cells={len(split_files)}, windows={len(self.index_map)}, features={len(self.feature_cols)}"
        )

    def __getitem__(self, index):
        cell_idx, s_begin = self.index_map[index]
        x = self.data_x[cell_idx]
        y = self.data_y[cell_idx]
        stamp = self.data_stamp[cell_idx]

        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = x[s_begin:s_end]
        seq_y = y[r_begin:r_end]
        seq_x_mark = stamp[s_begin:s_end]
        seq_y_mark = stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.index_map)

    def inverse_transform(self, data):
        if self.scaler is not None:
            return self.scaler.inverse_transform(data)
        return data

    def inverse_transform_target(self, arr):
        arr = np.asarray(arr, dtype=float)
        if self.scaler is None:
            return arr
        mean = float(self.scaler.mean_[self.target_index])
        scale = float(self.scaler.scale_[self.target_index])
        return arr * scale + mean

    def get_sample_metadata(self):
        out = []
        for cell_idx, start in self.index_map:
            out.append({
                'cell_idx': cell_idx,
                'cell_name': self.cell_names[cell_idx],
                'start': int(start),
            })
        return out

    def get_cell_raw_target(self, cell_idx):
        return self.raw_feature_data[cell_idx][:, self.target_index]

    def get_cell_cycles(self, cell_idx):
        if self.cycle_index is not None:
            return self.raw_feature_data[cell_idx][:, self.cycle_index]
        return np.arange(len(self.raw_feature_data[cell_idx]), dtype=float)


pv_data_dict = {
    'DKASC_AliceSprings': Dataset_PV_Custom,
    'DKASC_Yulara': Dataset_PV_Custom,
    'GIST': Dataset_PV_Custom,
    'Germany': Dataset_PV_Custom,
    'Miryang': Dataset_PV_Custom,
    'OEDI_California': Dataset_PV_Custom,
    'OEDI_Georgia': Dataset_PV_Custom,
    'UK': Dataset_PV_Custom,
    'MIT': Dataset_PV_Custom,
    'MIT1': Dataset_PV_Custom,
    'NAION': Dataset_Battery_Chemistry,
    'ZNION': Dataset_Battery_Chemistry,
    'NMC': Dataset_Battery_Chemistry,
    'NCA': Dataset_Battery_Chemistry,
    'LFP': Dataset_Battery_Chemistry,
}
