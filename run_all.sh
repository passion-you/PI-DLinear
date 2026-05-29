#!/bin/bash
# =============================================================================
#  run_all.sh
#  Reproduce every model and case from:
#    "A Physics-Aware Framework for Short-Term GPU Power Forecasting of
#     AI Data Centers" (KDD 2026)
#
#  This driver runs the proposed PI-DLinear model and all 16 SOTA baselines on
#  the MIT Supercloud GPU trace (dataset/MIT1/MIT1.csv) across every look-back
#  window (seq_len) and prediction horizon (pred_len) reported in the paper.
#
#  USAGE
#    bash run_all.sh                 # full paper grid (17 models x 20 windows)
#    QUICK=1 bash run_all.sh         # fast sanity check (PI-DLinear + DLinear,
#                                    #   seq_len=240, pred_len in {5,20}, 1 epoch)
#    MODELS="PI-DLinear DLinear TiDE" bash run_all.sh    # subset of models
#    SEQ_LENS="240" PRED_LENS="20" bash run_all.sh       # subset of windows
#    EPOCHS=10 ITR=1 bash run_all.sh                     # override training knobs
#    USE_WANDB=True bash run_all.sh                      # enable W&B logging
#
#  Results are appended to result_long_term_forecast.txt and saved under
#  ./results_2/<setting>/ (metrics.npy, pred.npy, true.npy).
# =============================================================================
set -u

# ----------------------------- configuration --------------------------------
DATASET=MIT1
ROOT_PATH=./dataset/${DATASET}/
DATA_PATH=${DATASET}.csv
TARGET=power_draw_W
NUM_FEATURES=5            # 5 co-variates used in the paper (Table 1)
LABEL_LEN=${LABEL_LEN:-6}
ITR=${ITR:-1}             # the paper averages over 5 seeds; default 1 for speed
EPOCHS=${EPOCHS:-10}
PATIENCE=${PATIENCE:-3}
USE_WANDB=${USE_WANDB:-False}

# Physics settings for PI-DLinear (see paper Sec. 2.3).
# physics_dt is the inter-sample interval IN SECONDS (the trace is 1-min sampled,
# and the RC parameters are SI units J/K, K/W), so dt = 60.
PHYSICS_DT=${PHYSICS_DT:-60}
PHYSICS_LAMBDA=${PHYSICS_LAMBDA:-0.0025}
INIT_LAMBDA_R=${INIT_LAMBDA_R:-0.01}
THROTTLE_LAMBDA=${THROTTLE_LAMBDA:-0.1}
LEARN_RC=${LEARN_RC:-False}   # False => RC params fixed at the paper's RLS values

# Grid (paper: seq in {240,360,480,600}, pred in {5,10,20,40,80}).
SEQ_LENS=${SEQ_LENS:-"240 360 480 600"}
PRED_LENS=${PRED_LENS:-"5 10 20 40 80"}

# All 16 baselines from the paper + the proposed model.
ALL_MODELS="PI-DLinear DLinear NLinear Linear TiDE TSMixer FiLM LightTS \
Transformer iTransformer TimeXer Reformer PatchTST Nonstationary_Transformer \
FEDformer Pyraformer Crossformer"
MODELS=${MODELS:-"$ALL_MODELS"}

if [ "${QUICK:-0}" = "1" ]; then
  echo "[run_all] QUICK mode: PI-DLinear + DLinear, seq_len=240, pred_len in {5,20}, 1 epoch"
  MODELS="PI-DLinear DLinear"
  SEQ_LENS="240"
  PRED_LENS="5 20"
  EPOCHS=1
fi

mkdir -p logs

# ----------------------------- helpers --------------------------------------
# Common arguments shared by every run.
common_args() {
  local model_id=$1
  echo "--task_name long_term_forecast --is_training 1 \
        --root_path ${ROOT_PATH} --data_path ${DATA_PATH} --data ${DATASET} \
        --features MS --target ${TARGET} \
        --enc_in ${NUM_FEATURES} --dec_in ${NUM_FEATURES} --c_out 1 \
        --label_len ${LABEL_LEN} --train_epochs ${EPOCHS} --patience ${PATIENCE} \
        --use_wandb ${USE_WANDB} --itr ${ITR} --model_id ${model_id}"
}

# Per-model architecture overrides (kept close to the authors' baseline scripts).
model_overrides() {
  case "$1" in
    TiDE)        echo "--e_layers 2 --d_layers 2 --d_model 256 --d_ff 256 --dropout 0.3 --batch_size 512 --learning_rate 0.1 --patience 5" ;;
    DLinear|NLinear|Linear) echo "--batch_size 64 --moving_avg 15" ;;
    PatchTST|Crossformer|FEDformer|Reformer|Transformer|TimeXer|TSMixer|iTransformer|Nonstationary_Transformer|LightTS|FiLM|Pyraformer) \
                 echo "--e_layers 2 --d_layers 1 --factor 3 --batch_size 64" ;;
    *)           echo "--batch_size 64" ;;
  esac
}

run_one() {
  local model=$1 seq_len=$2 pred_len=$3
  local model_id="${DATASET}_${seq_len}_${pred_len}_${model}"
  local log="logs/${model_id}.log"
  local physics=""
  local run_model="$model"

  if [ "$model" = "PI-DLinear" ]; then
    run_model="DLinear"
    model_id="${DATASET}_${seq_len}_${pred_len}_PI-DLinear"
    physics="--use_physics --use_autodiff_physics True --learn_rc ${LEARN_RC} \
             --physics_dt ${PHYSICS_DT} --physics_lambda ${PHYSICS_LAMBDA} \
             --init_lambda_r ${INIT_LAMBDA_R} --throttle_lambda ${THROTTLE_LAMBDA} \
             --use_throttle_loss True --use_time_weighting True --adaptive_lambda True"
  fi

  echo "=============================================================="
  echo "[run_all] model=${model}  seq_len=${seq_len}  pred_len=${pred_len}"
  echo "          log -> ${log}"
  echo "=============================================================="
  python -u run.py \
      $(common_args "${model_id}") \
      --model "${run_model}" \
      --seq_len "${seq_len}" --pred_len "${pred_len}" \
      $(model_overrides "$model") \
      ${physics} 2>&1 | tee "${log}"
}

# ----------------------------- main loop ------------------------------------
echo "[run_all] models     : ${MODELS}"
echo "[run_all] seq_lens   : ${SEQ_LENS}"
echo "[run_all] pred_lens  : ${PRED_LENS}"
echo "[run_all] epochs=${EPOCHS} itr=${ITR} use_wandb=${USE_WANDB}"
echo ""

for model in ${MODELS}; do
  for seq_len in ${SEQ_LENS}; do
    for pred_len in ${PRED_LENS}; do
      run_one "${model}" "${seq_len}" "${pred_len}"
    done
  done
done

echo ""
echo "[run_all] DONE. Aggregate metrics are in result_long_term_forecast.txt"
echo "[run_all] Per-run arrays are under ./results_2/<setting>/ (metrics.npy, pred.npy, true.npy)."
