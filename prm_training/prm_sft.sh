#!/usr/bin/env bash
set -euo pipefail

##############################################
# PRM SFT training on 2 GPUs (DeepSeek-R1)  #
##############################################

# ==== CONFIG (edit these for your setup) ====

# Path to your JSONL dataset
JSONL_PATH="./../memory_bank/dual_memory4/epoch1_step_step_reward_combined_10pct_new.jsonl"

# Base model (or local checkpoint dir)
# MODEL_NAME_OR_PATH="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
MODEL_NAME_OR_PATH="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"

# Where to save the SFT checkpoint
OUTPUT_DIR="/path/to/checkpoints/prm_sft3"

# Sequence length
MAX_LENGTH=4096

# Per-GPU batch sizes
TRAIN_BATCH_SIZE=2
EVAL_BATCH_SIZE=1

# Gradient accumulation (effective batch size = TRAIN_BATCH_SIZE * GRAD_ACC_STEPS * num_gpus)
GRAD_ACC_STEPS=16

# Training schedule
NUM_EPOCHS=50
LEARNING_RATE=3e-6
WARMUP_RATIO=0.03
WEIGHT_DECAY=0.01

# GPUs to use 
export CUDA_VISIBLE_DEVICES=0

# Torch distributed settings
export MASTER_PORT=29500

echo "========== PRM SFT CONFIG =========="
echo "JSONL_PATH           = ${JSONL_PATH}"
echo "MODEL_NAME_OR_PATH   = ${MODEL_NAME_OR_PATH}"
echo "OUTPUT_DIR           = ${OUTPUT_DIR}"
echo "MAX_LENGTH           = ${MAX_LENGTH}"
echo "TRAIN_BATCH_SIZE     = ${TRAIN_BATCH_SIZE}"
echo "EVAL_BATCH_SIZE      = ${EVAL_BATCH_SIZE}"
echo "GRAD_ACC_STEPS       = ${GRAD_ACC_STEPS}"
echo "NUM_EPOCHS           = ${NUM_EPOCHS}"
echo "LEARNING_RATE        = ${LEARNING_RATE}"
echo "WARMUP_RATIO         = ${WARMUP_RATIO}"
echo "WEIGHT_DECAY         = ${WEIGHT_DECAY}"
echo "CUDA_VISIBLE_DEVICES = ${CUDA_VISIBLE_DEVICES}"
echo "===================================="
echo

mkdir -p "${OUTPUT_DIR}"

python ./sft_train.py \
  --jsonl_path "${JSONL_PATH}" \
  --model_name_or_path "${MODEL_NAME_OR_PATH}" \
  --output_dir "${OUTPUT_DIR}" \
  --max_length "${MAX_LENGTH}" \
  --train_batch_size "${TRAIN_BATCH_SIZE}" \
  --eval_batch_size "${EVAL_BATCH_SIZE}" \
  --gradient_accumulation_steps "${GRAD_ACC_STEPS}" \
  --num_train_epochs "${NUM_EPOCHS}" \
  --learning_rate "${LEARNING_RATE}" \
  --warmup_ratio "${WARMUP_RATIO}" \
  --weight_decay "${WEIGHT_DECAY}"

echo "[SFT] Finished SFT run. Checkpoint saved to: ${OUTPUT_DIR}"