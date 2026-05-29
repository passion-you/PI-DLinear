
from torch.utils.data import DataLoader

from data_provider.data_loader import Dataset_ETT_hour, Dataset_ETT_minute, Dataset_Custom, Dataset_M4, PSMSegLoader, \
    MSLSegLoader, SMAPSegLoader, SMDSegLoader, SWATSegLoader, UEAloader
from data_provider.uea import collate_fn
from data_provider.pv_data_loader import pv_data_dict

data_dict = {
    'ETTh1': Dataset_ETT_hour,
    'ETTh2': Dataset_ETT_hour,
    'ETTm1': Dataset_ETT_minute,
    'ETTm2': Dataset_ETT_minute,
    'custom': Dataset_Custom,
    'm4': Dataset_M4,
    'PSM': PSMSegLoader,
    'MSL': MSLSegLoader,
    'SMAP': SMAPSegLoader,
    'SMD': SMDSegLoader,
    'SWAT': SWATSegLoader,
    'UEA': UEAloader,
    'Alice_Spring_v1': Dataset_Custom,
    # PV datasets
    'DKASCAS': pv_data_dict['DKASC_AliceSprings'],
    'DKASCY': pv_data_dict['DKASC_Yulara'],
    'GIST': pv_data_dict['GIST'],
    'Germany': pv_data_dict['Germany'],
    'Miryang': pv_data_dict['Miryang'],
    'OEDICL': pv_data_dict['OEDI_California'],
    'OEDIGA': pv_data_dict['OEDI_Georgia'],
    'UK': pv_data_dict['UK'],
    'MIT': pv_data_dict['MIT'],
    'MIT1': pv_data_dict['MIT1'],
    # Generic multi-series loader alias (same class as above, clearer name
    # for non-solar data that uses the site_id split mechanism).
    'Dataset_MultiSeries': pv_data_dict['Miryang'],
    # NRL whole-facility power profiles (this work, legacy sweep)
    'NRL_colocation': pv_data_dict['Miryang'],
    'NRL_u20': pv_data_dict['Miryang'],
    'NRL_u40': pv_data_dict['Miryang'],
    'NRL_u60': pv_data_dict['Miryang'],
    'NRL_u80': pv_data_dict['Miryang'],
    # Inference-only whole-facility profiles (legacy)
    'NRL_inf_u20': pv_data_dict['Miryang'],
    'NRL_inf_u40': pv_data_dict['Miryang'],
    'NRL_inf_u60': pv_data_dict['Miryang'],
    'NRL_inf_u80': pv_data_dict['Miryang'],
    # Per-AI-workload datasets (new, with per-component CPU+GPU telemetry)
    'NRL_train_llama2':       pv_data_dict['Miryang'],
    'NRL_train_sd':           pv_data_dict['Miryang'],
    'NRL_inf_offline':        pv_data_dict['Miryang'],
    'NRL_inf_online_finite':  pv_data_dict['Miryang'],
    'NRL_inf_online_rate':    pv_data_dict['Miryang'],
    # Ablation variants — S-mode (OT-only, enc_in=1) uses same keys above with features=S
    # GPU-sum 2-channel (enc_in=2)
    'NRL_train_llama2_gpusum':      pv_data_dict['Miryang'],
    'NRL_train_sd_gpusum':          pv_data_dict['Miryang'],
    'NRL_inf_offline_gpusum':       pv_data_dict['Miryang'],
    'NRL_inf_online_finite_gpusum': pv_data_dict['Miryang'],
    'NRL_inf_online_rate_gpusum':   pv_data_dict['Miryang'],
    # Dark-power-removed active OT (enc_in=13)
    'NRL_train_llama2_active':      pv_data_dict['Miryang'],
    'NRL_train_sd_active':          pv_data_dict['Miryang'],
    'NRL_inf_offline_active':       pv_data_dict['Miryang'],
    'NRL_inf_online_finite_active': pv_data_dict['Miryang'],
    'NRL_inf_online_rate_active':   pv_data_dict['Miryang'],
    # GPU power + GPU temp, no CPU (enc_in=9)
    'NRL_train_llama2_gputemp':      pv_data_dict['Miryang'],
    'NRL_train_sd_gputemp':          pv_data_dict['Miryang'],
    'NRL_inf_offline_gputemp':       pv_data_dict['Miryang'],
    'NRL_inf_online_finite_gputemp': pv_data_dict['Miryang'],
    'NRL_inf_online_rate_gputemp':   pv_data_dict['Miryang'],
    # Regime-aware Stable Diffusion (enc_in=14)
    'NRL_train_sd_regime':           pv_data_dict['Miryang'],
    # Facility-level dataset: all concurrent jobs aggregated (Change 3)
    'NRL_facility_all':       pv_data_dict['Miryang'],
    # Battery chemistry datasets
    'NAION': pv_data_dict['NAION'],
    'ZNION': pv_data_dict['ZNION'],
    'NMC': pv_data_dict['NMC'],
    'NCA': pv_data_dict['NCA'],
    'LFP': pv_data_dict['LFP'],
}


def data_provider(args, flag):
    Data = data_dict[args.data]
    timeenc = 0 if args.embed != 'timeF' else 1

    shuffle_flag = False if (flag == 'test' or flag == 'TEST') else True
    drop_last = False
    batch_size = args.batch_size
    freq = args.freq

    if args.task_name == 'anomaly_detection':
        drop_last = False
        data_set = Data(
            args=args,
            root_path=args.root_path,
            win_size=args.seq_len,
            flag=flag,
        )
        print(flag, len(data_set))
        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last)
        return data_set, data_loader
    elif args.task_name == 'classification':
        drop_last = False
        data_set = Data(
            args=args,
            root_path=args.root_path,
            flag=flag,
        )

        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last,
            collate_fn=lambda x: collate_fn(x, max_len=args.seq_len)
        )
        return data_set, data_loader
    else:
        if args.data == 'm4':
            drop_last = False
        data_set = Data(
            args=args,
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            features=args.features,
            target=args.target,
            timeenc=timeenc,
            freq=freq,
            seasonal_patterns=args.seasonal_patterns
        )
        print(flag, len(data_set))
        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last)
        return data_set, data_loader
