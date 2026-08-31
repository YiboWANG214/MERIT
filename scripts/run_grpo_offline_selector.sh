#!/usr/bin/env bash
set -euo pipefail

##############################################################################
# Offline GRPO training for memory selector (Memory-R1 style baseline)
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
MEMORY_FILE="memory_bank/agent_topick/memory5-final.json"
EPISODE_LOG_DIR="outputs/zero_shot/20260323_051359/"
DATA_PATH="./data/bird-interact-lite/bird_interact_data300.jsonl"

# Optional: cache the collected training data to avoid re-embedding
TRAINING_DATA_CACHE="${OUTPUT_DIR}/training_data_cache.json"

# ==== GRPO Hyperparams ====
EPOCHS=3
BATCH_SIZE=4                # examples per GRPO step
GROUP_SIZE=8                # G: candidate responses per example
LEARNING_RATE=1e-5
CLIP_EPSILON=0.2
KL_COEF=0.01
TEMPERATURE=0.7
GRAD_ACCUM_STEPS=4

# ==== Retrieval ====
K_CANDIDATES=10             # number of candidate memories retrieved per query
K_SELECT=1                  # how many the selector should pick

# ==== LoRA ====
LORA_R=16
LORA_ALPHA=32
LORA_DROPOUT=0.05

# ==== Misc ====
SEED=42
SAVE_EVERY=50
LOG_EVERY=5
LOG_WITH="wandb"            # "wandb" or "none"
# MAX_EXAMPLES=100          # uncomment for debugging

# ==== Parse overrides ====
while (( "$#" )); do
  case "$1" in
    --model_name=*)       MODEL_NAME="${1#*=}"; shift ;;
    --output_dir=*)       OUTPUT_DIR="${1#*=}"; shift ;;
    --memory_file=*)      MEMORY_FILE="${1#*=}"; shift ;;
    --episode_log_dir=*)  EPISODE_LOG_DIR="${1#*=}"; shift ;;
    --data_path=*)        DATA_PATH="${1#*=}"; shift ;;
    --epochs=*)           EPOCHS="${1#*=}"; shift ;;
    --batch_size=*)       BATCH_SIZE="${1#*=}"; shift ;;
    --group_size=*)       GROUP_SIZE="${1#*=}"; shift ;;
    --learning_rate=*)    LEARNING_RATE="${1#*=}"; shift ;;
    --k_candidates=*)     K_CANDIDATES="${1#*=}"; shift ;;
    --k_select=*)         K_SELECT="${1#*=}"; shift ;;
    --log_with=*)         LOG_WITH="${1#*=}"; shift ;;
    --seed=*)             SEED="${1#*=}"; shift ;;
    --max_examples=*)     MAX_EXAMPLES="${1#*=}"; shift ;;
    -h|--help)
      echo "Usage: $0 [--key=value ...]"
      echo "See script header for all options."
      exit 0 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

# Update cache path if output_dir changed
TRAINING_DATA_CACHE="${OUTPUT_DIR}/training_data_cache.json"

echo "========== Offline GRPO Selector (Memory-R1 Baseline) =========="
echo "Model:          ${MODEL_NAME}"
echo "Output:         ${OUTPUT_DIR}"
echo "Memory file:    ${MEMORY_FILE}"
echo "Episode logs:   ${EPISODE_LOG_DIR}"
echo "Dataset:        ${DATA_PATH}"
echo "Epochs:         ${EPOCHS}"
echo "Batch size:     ${BATCH_SIZE}"
echo "Group size (G): ${GROUP_SIZE}"
echo "K candidates:   ${K_CANDIDATES}"
echo "K select:       ${K_SELECT}"
echo "================================================================"
echo

mkdir -p "${OUTPUT_DIR}"

CMD="PYTHONPATH=$(pwd) python baselines/memoryR1_grpo_offline_memory_selector.py"
CMD+=" --model_name ${MODEL_NAME}"
CMD+=" --output_dir ${OUTPUT_DIR}"
CMD+=" --memory_file ${MEMORY_FILE}"
CMD+=" --episode_log_dir ${EPISODE_LOG_DIR}"
CMD+=" --data_path ${DATA_PATH}"
CMD+=" --training_data_cache ${TRAINING_DATA_CACHE}"
CMD+=" --epochs ${EPOCHS}"
CMD+=" --batch_size ${BATCH_SIZE}"
CMD+=" --group_size ${GROUP_SIZE}"
CMD+=" --learning_rate ${LEARNING_RATE}"
CMD+=" --clip_epsilon ${CLIP_EPSILON}"
CMD+=" --kl_coef ${KL_COEF}"
CMD+=" --temperature ${TEMPERATURE}"
CMD+=" --grad_accum_steps ${GRAD_ACCUM_STEPS}"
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
echo "--- Offline GRPO Training Complete ---"
