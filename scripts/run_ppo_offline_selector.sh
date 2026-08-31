#!/usr/bin/env bash
set -euo pipefail

##############################################################################
# Offline PPO training for memory selector (Memory-R1 style baseline)
#
# Trains a selector model to pick the best memories from a candidate pool,
# using only logged episode outcomes (no environment interaction).
#
# This serves as a baseline to show that online RL (our PPO) is necessary.
##############################################################################

# ==== Model ====
MODEL_NAME="Qwen/Qwen3-4B-Instruct-2507"
OUTPUT_DIR="/path/to/checkpoints/memoryr1_selector"

# ==== Data ====
MEMORY_FILE="memory_bank/agent_cosine_train/memory_train300.json"
EPISODE_LOG_DIR="outputs/zero_shot/20260325_030748/"
DATA_PATH="./data/bird-interact-lite/bird_interact_data300.jsonl"

# Optional: cache the collected training data to avoid re-embedding
TRAINING_DATA_CACHE="${OUTPUT_DIR}/training_data_cache.json"

# ==== PPO Hyperparams ====
EPOCHS=3
BATCH_SIZE=64               # examples per PPO rollout batch
MINI_BATCH_SIZE=16            # mini-batch for gradient updates
PPO_EPOCHS=4                 # PPO update passes per rollout batch
LEARNING_RATE=5e-7
CLIP_EPSILON=0.2
CLIPRANGE_VALUE=0.2          # value function clip range (veRL style)
CLIP_RATIO_C=1.5             # dual-clip lower bound for negative advantages
VALUE_COEF=0.1               # reduced: v_loss was dominating total loss (was 0.5)
ENTROPY_COEF=0.01
KL_COEF=0.05
KL_PENALTY_MODE="k3"        # veRL k3 (low-variance KL estimator)
GAMMA=1.0                    # GAE discount (1.0 for bandit/single-step reward)
LAM=1.0                      # GAE lambda (1.0 = Monte Carlo returns)
TEMPERATURE=1.0              # sampling temp during rollout (1.0 for exploration)

# ==== Retrieval ====
K_CANDIDATES=10              # number of candidate memories retrieved per query
K_SELECT=1                   # how many the selector should pick

# ==== LoRA ====
LORA_R=16
LORA_ALPHA=32
LORA_DROPOUT=0.05

# ==== GPU ====
NUM_GPUS=4                                      # set to number of GPUs available
export CUDA_VISIBLE_DEVICES="0,1,2,3"           # adjust if needed

# ==== Misc ====
SEED=42
SAVE_EVERY=50
LOG_EVERY=5
LOG_WITH="wandb"             # "wandb" or "none"
# MAX_EXAMPLES=50            # uncomment for debugging

# ==== Parse overrides ====
while (( "$#" )); do
  case "$1" in
    --model_name=*)           MODEL_NAME="${1#*=}"; shift ;;
    --output_dir=*)           OUTPUT_DIR="${1#*=}"; shift ;;
    --memory_file=*)          MEMORY_FILE="${1#*=}"; shift ;;
    --episode_log_dir=*)      EPISODE_LOG_DIR="${1#*=}"; shift ;;
    --data_path=*)            DATA_PATH="${1#*=}"; shift ;;
    --epochs=*)               EPOCHS="${1#*=}"; shift ;;
    --batch_size=*)           BATCH_SIZE="${1#*=}"; shift ;;
    --mini_batch_size=*)      MINI_BATCH_SIZE="${1#*=}"; shift ;;
    --ppo_epochs=*)           PPO_EPOCHS="${1#*=}"; shift ;;
    --learning_rate=*)        LEARNING_RATE="${1#*=}"; shift ;;
    --clip_epsilon=*)         CLIP_EPSILON="${1#*=}"; shift ;;
    --cliprange_value=*)      CLIPRANGE_VALUE="${1#*=}"; shift ;;
    --clip_ratio_c=*)         CLIP_RATIO_C="${1#*=}"; shift ;;
    --value_coef=*)           VALUE_COEF="${1#*=}"; shift ;;
    --entropy_coef=*)         ENTROPY_COEF="${1#*=}"; shift ;;
    --kl_coef=*)              KL_COEF="${1#*=}"; shift ;;
    --kl_penalty_mode=*)      KL_PENALTY_MODE="${1#*=}"; shift ;;
    --gamma=*)                GAMMA="${1#*=}"; shift ;;
    --lam=*)                  LAM="${1#*=}"; shift ;;
    --k_candidates=*)         K_CANDIDATES="${1#*=}"; shift ;;
    --k_select=*)             K_SELECT="${1#*=}"; shift ;;
    --log_with=*)             LOG_WITH="${1#*=}"; shift ;;
    --seed=*)                 SEED="${1#*=}"; shift ;;
    --max_examples=*)         MAX_EXAMPLES="${1#*=}"; shift ;;
    --num_gpus=*)             NUM_GPUS="${1#*=}"; shift ;;
    --cuda_visible_devices=*) export CUDA_VISIBLE_DEVICES="${1#*=}"; shift ;;
    -h|--help)
      echo "Usage: $0 [--key=value ...]"
      echo "See script header for all options."
      exit 0 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

# Update cache path if output_dir changed
TRAINING_DATA_CACHE="${OUTPUT_DIR}/training_data_cache.json"

echo "========== Offline PPO Selector (Memory-R1 Baseline) =========="
echo "Model:          ${MODEL_NAME}"
echo "Output:         ${OUTPUT_DIR}"
echo "Memory file:    ${MEMORY_FILE}"
echo "Episode logs:   ${EPISODE_LOG_DIR}"
echo "Dataset:        ${DATA_PATH}"
echo "Epochs:         ${EPOCHS}"
echo "Batch size:     ${BATCH_SIZE}"
echo "Mini-batch:     ${MINI_BATCH_SIZE}"
echo "PPO epochs:     ${PPO_EPOCHS}"
echo "K candidates:   ${K_CANDIDATES}"
echo "K select:       ${K_SELECT}"
echo "Temperature:    ${TEMPERATURE}"
echo "GPUs:           ${NUM_GPUS} (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES})"
echo "================================================================"
echo

mkdir -p "${OUTPUT_DIR}"

CMD="PYTHONUNBUFFERED=1 PYTHONPATH=$(pwd) python baselines/memoryR1_ppo_offline_memory_selector.py"
CMD+=" --model_name ${MODEL_NAME}"
CMD+=" --output_dir ${OUTPUT_DIR}"
CMD+=" --memory_file ${MEMORY_FILE}"
CMD+=" --episode_log_dir ${EPISODE_LOG_DIR}"
CMD+=" --data_path ${DATA_PATH}"
CMD+=" --training_data_cache ${TRAINING_DATA_CACHE}"
CMD+=" --epochs ${EPOCHS}"
CMD+=" --batch_size ${BATCH_SIZE}"
CMD+=" --mini_batch_size ${MINI_BATCH_SIZE}"
CMD+=" --ppo_epochs ${PPO_EPOCHS}"
CMD+=" --learning_rate ${LEARNING_RATE}"
CMD+=" --clip_epsilon ${CLIP_EPSILON}"
CMD+=" --cliprange_value ${CLIPRANGE_VALUE}"
CMD+=" --clip_ratio_c ${CLIP_RATIO_C}"
CMD+=" --value_coef ${VALUE_COEF}"
CMD+=" --entropy_coef ${ENTROPY_COEF}"
CMD+=" --kl_coef ${KL_COEF}"
CMD+=" --kl_penalty_mode ${KL_PENALTY_MODE}"
CMD+=" --gamma ${GAMMA}"
CMD+=" --lam ${LAM}"
CMD+=" --temperature ${TEMPERATURE}"
CMD+=" --k_candidates ${K_CANDIDATES}"
CMD+=" --k_select ${K_SELECT}"
CMD+=" --lora_r ${LORA_R}"
CMD+=" --lora_alpha ${LORA_ALPHA}"
CMD+=" --lora_dropout ${LORA_DROPOUT}"
CMD+=" --seed ${SEED}"
CMD+=" --save_every ${SAVE_EVERY}"
CMD+=" --log_every ${LOG_EVERY}"
CMD+=" --log_with ${LOG_WITH}"

if [ -n "${MAX_EXAMPLES:-}" ]; then
  CMD+=" --max_examples ${MAX_EXAMPLES}"
fi

echo "Running: ${CMD}"
echo
eval ${CMD}
echo "--- Offline PPO Training Complete ---"
