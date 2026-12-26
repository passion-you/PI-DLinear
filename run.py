import argparse
import random
import numpy as np
import torch
import torch.backends
import wandb

from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from exp.exp_imputation import Exp_Imputation
from exp.exp_short_term_forecasting import Exp_Short_Term_Forecast
from exp.exp_anomaly_detection import Exp_Anomaly_Detection
from exp.exp_classification import Exp_Classification
from utils.print_args import print_args


def str2bool(v):
    if isinstance(v, bool):
        return v
    return str(v).lower() in ('true', '1', 'yes', 'y')


if __name__ == '__main__':
    fix_seed = 2021
    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)

    parser = argparse.ArgumentParser(description='TimesNet')

    # basic config
    parser.add_argument('--task_name', type=str, required=True, default='long_term_forecast',
                        help='task name, options:[long_term_forecast, short_term_forecast, imputation, classification, anomaly_detection]')
    parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
    parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
    parser.add_argument('--model', type=str, required=True, default='Autoformer',
                        help='model name, options: [Autoformer, Transformer, TimesNet]')

    # data loader
    parser.add_argument('--data', type=str, required=True, default='ETTh1', help='dataset type')
    parser.add_argument('--root_path', type=str, default='./data/ETT/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file or chemistry folder name for battery datasets')
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')

    # forecasting task
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='start token length')
    parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
    parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')
    parser.add_argument('--inverse', action='store_true', help='inverse output data', default=False)

    # imputation task
    parser.add_argument('--mask_rate', type=float, default=0.25, help='mask ratio')

    # anomaly detection task
    parser.add_argument('--anomaly_ratio', type=float, default=0.25, help='prior anomaly ratio (%%)')

    # model define
    parser.add_argument('--expand', type=int, default=2, help='expansion factor for Mamba')
    parser.add_argument('--d_conv', type=int, default=4, help='conv kernel size for Mamba')
    parser.add_argument('--top_k', type=int, default=5, help='for TimesBlock')
    parser.add_argument('--num_kernels', type=int, default=6, help='for Inception')
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size')
    parser.add_argument('--d_model', type=int, default=512, help='dimension of model')
    parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
    parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=2048, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--channel_independence', type=int, default=1,
                        help='0: channel dependence 1: channel independence for FreTS model')
    parser.add_argument('--decomp_method', type=str, default='moving_avg',
                        help='method of series decompsition, only support moving_avg or dft_decomp')
    parser.add_argument('--use_norm', type=int, default=1, help='whether to use normalize; True 1 False 0')
    parser.add_argument('--down_sampling_layers', type=int, default=0, help='num of down sampling layers')
    parser.add_argument('--down_sampling_window', type=int, default=1, help='down sampling window size')
    parser.add_argument('--down_sampling_method', type=str, default=None,
                        help='down sampling method, only support avg, max, conv')
    parser.add_argument('--seg_len', type=int, default=96,
                        help='the length of segmen-wise iteration of SegRNN')

    # optimization
    parser.add_argument('--num_workers', type=int, default=10, help='data loader num workers')
    parser.add_argument('--itr', type=int, default=3, help='experiments times')
    parser.add_argument('--train_epochs', type=int, default=10, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')
    parser.add_argument('--patience', type=int, default=3, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
    parser.add_argument('--des', type=str, default='test', help='exp description')
    parser.add_argument('--loss', type=str, default='MSE', help='loss function')
    parser.add_argument('--lradj', type=str, default='type1', help='adjust learning rate')
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)

    # Physics-Informed Learning
    parser.add_argument('--use_physics', action='store_true', default=False,
                        help='Enable physics-informed loss')
    parser.add_argument('--physics_lambda', type=float, default=0.1,
                        help='Weight for physics loss (thermal + rate)')
    parser.add_argument('--physics_dt', type=float, default=1.0,
                        help='Sample period in seconds for the RC model (60 for MIT1)')
    parser.add_argument('--legacy_second_dt', action='store_true',
                        help='Ablation only: keep the upstream one-second default for Eq. (9)')
    parser.add_argument('--course_short_paths', action='store_true',
                        help='Short output directory names for isolated course runs on Windows')
    parser.add_argument('--use_autodiff_physics', type=str2bool, default=False,
                        help='Use autodiff for second-order physics constraint')
    parser.add_argument('--learn_rc', type=str2bool, default=False,
                        help='If True, learn the 2R2C RC parameters jointly (initialized at the '
                             'paper RLS values). Default False keeps them FIXED at the paper values (Fig. 2).')
    parser.add_argument('--init_lambda_second', type=float, default=0.001,
                        help='Initial weight for second-order physics loss')
    parser.add_argument('--temp_head_hidden', type=int, default=64,
                        help='Hidden dimension for temperature head network')

    # Adaptive Lambda Weights
    parser.add_argument('--adaptive_lambda', type=str2bool, default=True,
                        help='Use adaptive loss weighting via gradient ascent')
    parser.add_argument('--init_lambda_u', type=float, default=1.0,
                        help='Initial weight for data loss')
    parser.add_argument('--init_lambda_r', type=float, default=0.005,
                        help='Initial weight for thermal loss')
    parser.add_argument('--init_lambda_rate', type=float, default=0.001,
                        help='Initial weight for rate loss')
    parser.add_argument('--lambda_lr', type=float, default=0.01,
                        help='Learning rate for adaptive weights')

    # Throttling Constraint
    parser.add_argument('--use_throttle_loss', type=str2bool, default=True,
                        help='Enable throttling-aware physics loss')
    parser.add_argument('--throttle_lambda', type=float, default=0.1,
                        help='Weight for throttling loss')

    # Time Weighting
    parser.add_argument('--use_time_weighting', type=str2bool, default=True,
                        help='Apply exponential decay to physics loss over horizon')

    # Plot Saving
    parser.add_argument('--save_test_plots', action='store_true', default=False,
                        help='Save test sample plots (disable for faster grid search)')
    parser.add_argument('--save_throttle_plots', action='store_true', default=False,
                        help='Save throttle event plots (disable for faster grid search)')

    # Battery forecasting options
    parser.add_argument('--use_battery_constraints', type=str2bool, default=False,
                        help='Enable battery-aware regularization in exp_long_term_forecasting')
    parser.add_argument('--battery_lambda_monotonic', type=float, default=0.0,
                        help='Weight for monotonic SOH degradation penalty')
    parser.add_argument('--battery_lambda_smooth', type=float, default=0.0,
                        help='Weight for smooth SOH trajectory penalty')
    parser.add_argument('--battery_lambda_temp', type=float, default=0.0,
                        help='Weight for temperature-stress penalty')
    parser.add_argument('--battery_lambda_cycle', type=float, default=0.0,
                        help='Weight for cycle-consistency penalty')
    parser.add_argument('--eol_threshold', type=float, default=80.0,
                        help='SOH threshold used when converting forecasts to EOL/RUL')
    parser.add_argument('--battery_chemistry', type=str, default='',
                        help='Optional battery chemistry tag, e.g. Na-ion, Zn-ion, NMC, NCA, LFP')

    # wandb
    parser.add_argument('--use_wandb', type=str2bool, default=False,
                        help='log metrics and figures to Weights & Biases (opt-in; requires `wandb login`)')

    # GPU
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--gpu_type', type=str, default='cuda', help='gpu type')
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')

    # de-stationary projector params
    parser.add_argument('--p_hidden_dims', type=int, nargs='+', default=[128, 128],
                        help='hidden layer dimensions of projector (List)')
    parser.add_argument('--p_hidden_layers', type=int, default=2, help='number of hidden layers in projector')

    # metrics (dtw)
    parser.add_argument('--use_dtw', type=bool, default=False,
                        help='the controller of using dtw metric (dtw is time consuming, not suggested unless necessary)')

    # Augmentation
    parser.add_argument('--augmentation_ratio', type=int, default=0, help='How many times to augment')
    parser.add_argument('--seed', type=int, default=2, help='Randomization seed')
    parser.add_argument('--jitter', default=False, action='store_true', help='Jitter preset augmentation')
    parser.add_argument('--scaling', default=False, action='store_true', help='Scaling preset augmentation')
    parser.add_argument('--permutation', default=False, action='store_true', help='Equal Length Permutation preset augmentation')
    parser.add_argument('--randompermutation', default=False, action='store_true', help='Random Length Permutation preset augmentation')
    parser.add_argument('--magwarp', default=False, action='store_true', help='Magnitude warp preset augmentation')
    parser.add_argument('--timewarp', default=False, action='store_true', help='Time warp preset augmentation')
    parser.add_argument('--windowslice', default=False, action='store_true', help='Window slice preset augmentation')
    parser.add_argument('--windowwarp', default=False, action='store_true', help='Window warp preset augmentation')
    parser.add_argument('--rotation', default=False, action='store_true', help='Rotation preset augmentation')
    parser.add_argument('--spawner', default=False, action='store_true', help='SPAWNER preset augmentation')
    parser.add_argument('--dtwwarp', default=False, action='store_true', help='DTW warp preset augmentation')
    parser.add_argument('--shapedtwwarp', default=False, action='store_true', help='Shape DTW warp preset augmentation')
    parser.add_argument('--wdba', default=False, action='store_true', help='Weighted DBA preset augmentation')
    parser.add_argument('--discdtw', default=False, action='store_true', help='Discrimitive DTW warp preset augmentation')
    parser.add_argument('--discsdtw', default=False, action='store_true', help='Discrimitive shapeDTW warp preset augmentation')
    parser.add_argument('--extra_tag', type=str, default='', help='Anything extra')

    # TimeXer
    parser.add_argument('--patch_len', type=int, default=16, help='patch length')

    # dBG_encoder Parameters
    parser.add_argument('--dBG', action='store_true', help='Enable dBG_encoder features')
    parser.add_argument('--reverse', action='store_true', help='Reverses the dBG edge directions')
    parser.add_argument('--undirected', action='store_true', help='Converts dBG into an undirected graph')
    parser.add_argument('--k', type=int, default=4, help='k parameter for dBG_encoder')
    parser.add_argument('--d_graph', type=int, default=8, help='Encoding dims for the dBG_encoder')
    parser.add_argument('--disc', type=int, nargs='+', default=[20, 25, 30], help='List of alphabet sizes for dBG_encoder')
    parser.add_argument('--dBG_enc_layers', type=int, default=3, help='Number of layers for dBG_encoder')
    parser.add_argument('--use_gdc', action='store_true', help='Enables GDC transformation')
    parser.add_argument('--node_feat_size', type=int, default=8, help='Feature size for each node')
    parser.add_argument('--dBG_heads', type=int, default=8, help='Number of attention heads in the dBG_encoder')
    parser.add_argument('--dBG_dropout', type=float, default=0.4, help='Dropout rate in the dBG_encoder')
    parser.add_argument('--dBG_topk', type=int, default=128, help='Top-K parameter for GDC sparsification in dBG_encoder')
    parser.add_argument('--ppr_alpha', type=float, default=0.05, help='Alpha value for PPR in GDC diffusion in dBG_encoder')

    args = parser.parse_args()

    print('throttle_lambda =', getattr(args, 'throttle_lambda', None))
    print('use_physics     =', getattr(args, 'use_physics', None))
    print('use_throttle_loss =', getattr(args, 'use_throttle_loss', None))
    print('use_autodiff_physics =', getattr(args, 'use_autodiff_physics', None))
    print('use_battery_constraints =', getattr(args, 'use_battery_constraints', None))
    print('battery_chemistry =', getattr(args, 'battery_chemistry', None))

    battery_datasets = {'NAION', 'ZNION', 'NMC', 'NCA', 'LFP'}
    if args.data in battery_datasets:
        if args.target == 'OT':
            args.target = 'SOH_percent'
        if args.freq == 'h':
            args.freq = 'd'
        if not getattr(args, 'battery_chemistry', ''):
            args.battery_chemistry = args.data_path

    if torch.cuda.is_available() and args.use_gpu:
        args.device = torch.device(f'cuda:{args.gpu}')
        print('Using GPU')
    else:
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            args.device = torch.device('mps')
        else:
            args.device = torch.device('cpu')
        print('Using cpu or mps')

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]

    print('Args in experiment:')
    print_args(args)

    if args.task_name == 'long_term_forecast':
        Exp = Exp_Long_Term_Forecast
    elif args.task_name == 'short_term_forecast':
        Exp = Exp_Short_Term_Forecast
    elif args.task_name == 'imputation':
        Exp = Exp_Imputation
    elif args.task_name == 'anomaly_detection':
        Exp = Exp_Anomaly_Detection
    elif args.task_name == 'classification':
        Exp = Exp_Classification
    else:
        Exp = Exp_Long_Term_Forecast

    exp_name = f'dBG_{args.dBG}_{args.data}'

    def output_name(setting, iteration):
        if args.course_short_paths:
            tag = "legacy" if args.legacy_second_dt else "standard"
            return f"course_{args.model_id}_{args.model}_{args.data}_{args.seq_len}_{args.pred_len}_{tag}_{iteration}"
        return setting

    def maybe_init_wandb():
        if args.use_wandb:
            return wandb.init(project=exp_name, config=vars(args), reinit=True)
        return None

    def maybe_finish_wandb():
        if args.use_wandb and wandb.run is not None:
            wandb.finish()

    if args.is_training:
        for ii in range(args.itr):
            exp = Exp(args)
            setting = 'dBG_{}_{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_exd{}_dc{}_fc{}_eb{}_dt{}_{}_{}'.format(
                args.dBG,
                args.task_name,
                args.model_id,
                args.model,
                args.data,
                args.features,
                args.seq_len,
                args.label_len,
                args.pred_len,
                args.d_model,
                args.n_heads,
                args.e_layers,
                args.d_layers,
                args.d_ff,
                args.expand,
                args.d_conv,
                args.factor,
                args.embed,
                args.distil,
                args.des, ii)

            setting = output_name(setting, ii)
            maybe_init_wandb()
            print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
            exp.train(setting)
            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            exp.test(setting)
            maybe_finish_wandb()

            if args.gpu_type == 'mps' and hasattr(torch.backends, 'mps'):
                torch.mps.empty_cache()
            elif args.gpu_type == 'cuda' and torch.cuda.is_available():
                torch.cuda.empty_cache()
    else:
        exp = Exp(args)
        ii = 0
        setting = 'dBG_{}_{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_exd{}_dc{}_fc{}_eb{}_dt{}_{}_{}'.format(
            args.dBG,
            args.task_name,
            args.model_id,
            args.model,
            args.data,
            args.features,
            args.seq_len,
            args.label_len,
            args.pred_len,
            args.d_model,
            args.n_heads,
            args.e_layers,
            args.d_layers,
            args.d_ff,
            args.expand,
            args.d_conv,
            args.factor,
            args.embed,
            args.distil,
            args.des, ii)

        setting = output_name(setting, ii)
        maybe_init_wandb()
        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.test(setting, test=1)
        maybe_finish_wandb()

        if args.gpu_type == 'mps' and hasattr(torch.backends, 'mps'):
            torch.mps.empty_cache()
        elif args.gpu_type == 'cuda' and torch.cuda.is_available():
            torch.cuda.empty_cache()
