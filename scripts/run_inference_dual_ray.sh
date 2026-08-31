#!/bin/bash
set -e

# =============================================================================
# PURE INFERENCE — dual-memory (episode + step) selectors with Ray rollouts.
#
# This script is the inference-only counterpart of run_experiment_dual_ppo_ray.sh.
# It produces per-episode trajectory JSONL files in $LOG_DIR which are then
# converted into a BIRD-INTERACT submission file via:
#
#   python scripts/convert_to_submission.py \
#       --input_dir "$LOG_DIR" \
#       --output    ./submission.jsonl \
#       --setting   a-Interact
#
# All PPO / training knobs have been removed.  Adjust the parameters below
# to point to your trained selectors, optional PRM checkpoint, dataset, and
# LLM provider configuration.
# =============================================================================

# --- Base model used to load LoRA selectors ---
MODEL_NAME="Qwen/Qwen3-4B-Instruct-2507"

# --- Trained selector checkpoints (required) ---
EPISODE_SELECTOR_DIR="/path/to/checkpoints/dual/episode_selector"
STEP_SELECTOR_DIR="/path/to/checkpoints/dual/step_selector"

# --- Output / artifact directories ---
OUTPUT_DIR="./memory_bank/inference_dual_run"
LOG_DIR="./outputs/inference_dual_run/"

# --- Memory bank to retrieve from (an `_inference` shard is written) ---
USE_MEMORY=true
MEMORY_FILE="$OUTPUT_DIR/ppo_learned_memories.json"
MEMORY_TOP_K=3
K_CANDIDATES=10
K_SELECT=2
STEP_K_SELECT=2
POSITIVE_ONLY=true
EXCLUDE_SELF_INSTANCE=false

# --- Inference data + DB ---
DATA_PATH="./data/bird-interact-full/bird_interact_data.jsonl"           # (also fed to ExperimentWrapper for compat)
EVAL_DATA_PATH="./data/bird-interact-full/bird_interact_data.jsonl"      # tasks the agent actually runs on
DB_HOST="bird-interact-postgresql-full"
EVAL_DB_HOST="bird-interact-postgresql-full"
DB_PORT=5432
ENV="bird_interact_sql"

# --- Agent + user-simulator LLMs ---
AGENT_MODEL="claude-opus-4-6"
USER_MODEL="claude-haiku-4-5"
AGENT_MODEL_PROVIDER="cortex"
USER_MODEL_PROVIDER="cortex"
REASONING_EFFORT="low"

# --- Budgets ---
MAX_TURNS=100
USER_PATIENCE_BUDGET=6
ENV_INTERACT_BUDGET=3
SUBMIT_BUDGET=3

# --- Misc ---
USE_ENCODER_DECODER=true
DEBUG_MODE=false
VERBOSE=false
DEBUG_SOL_SQL=false
DEBUG_NUM=600            # cap on number of examples (set empty to run all)

# --- PRM (step-reward model) — set PRM=API if you don't have a local PRM ---
PRM="PRM"
PRM_MODEL_PATH="/path/to/checkpoints/prm_grpo/prm_grpo_run_new_harsh_format2/global_step_300"
PRM_TOKENIZER="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"

# --- Ray rollout settings ---
ROLLOUT_PARALLELISM=32        # total Ray rollout actors across all GPU ranks
ROLLOUT_MP_START="spawn"
ROLLOUT_TIMEOUT_S=3600
ROLLOUT_ACTOR_CPUS=0.05
RAY_ACTOR_READY_TIMEOUT_S=60
STEP_SELECTOR_BATCH_SIZE=8

# --- API rate limiter (global across all workers) ---
export T2SQL_INIT_RPM=200
export T2SQL_MIN_RPM=10
export T2SQL_MAX_RPM=800

# --- Number of GPUs / Accelerate processes ---
NUM_PROCESSES=4

# =============================================================================

echo "--- Starting PURE INFERENCE (dual memory) ---"
echo "Episode selector: $EPISODE_SELECTOR_DIR"
echo "Step    selector: $STEP_SELECTOR_DIR"
echo "Memory bank:      $MEMORY_FILE"
echo "Log dir:          $LOG_DIR"
echo "Step-reward backend (PRM): $PRM${PRM_MODEL_PATH:+ ($PRM_MODEL_PATH)}"
echo "Dataset:          $EVAL_DATA_PATH (cap=${DEBUG_NUM:-all})"

mkdir -p "$OUTPUT_DIR" "$LOG_DIR" "$(dirname "$MEMORY_FILE")"

CMD="accelerate launch --num_processes=$NUM_PROCESSES experiments/inference_dual_memory_text_completion_ray.py"

# Required model / selector paths
CMD+=" --model_name $MODEL_NAME"
CMD+=" --episode_selector_dir $EPISODE_SELECTOR_DIR"
CMD+=" --step_selector_dir $STEP_SELECTOR_DIR"
CMD+=" --output_dir $OUTPUT_DIR"

# Data + env
CMD+=" --data_path $DATA_PATH"
CMD+=" --eval_data_path $EVAL_DATA_PATH"
CMD+=" --log_dir $LOG_DIR"
CMD+=" --env $ENV"
CMD+=" --agent_model $AGENT_MODEL"
CMD+=" --user_model $USER_MODEL"
CMD+=" --agent_model_provider $AGENT_MODEL_PROVIDER"
CMD+=" --user_model_provider $USER_MODEL_PROVIDER"
CMD+=" --db_host $DB_HOST"
CMD+=" --eval_db_host $EVAL_DB_HOST"
CMD+=" --db_port $DB_PORT"
CMD+=" --max_turns $MAX_TURNS"
CMD+=" --user_patience_budget $USER_PATIENCE_BUDGET"
CMD+=" --env_interact_budget $ENV_INTERACT_BUDGET"
CMD+=" --submit_budget $SUBMIT_BUDGET"

# Memory
if [ "$USE_MEMORY" = true ]; then
  CMD+=" --use_memory"
fi
CMD+=" --memory_file $MEMORY_FILE"
CMD+=" --memory_top_k $MEMORY_TOP_K"
CMD+=" --k_candidates $K_CANDIDATES"
CMD+=" --k_select $K_SELECT"
CMD+=" --step_k_select $STEP_K_SELECT"
if [ "$POSITIVE_ONLY" = true ]; then
  CMD+=" --positive_only"
fi
if [ "$EXCLUDE_SELF_INSTANCE" = true ]; then
  CMD+=" --exclude_self_instance"
fi

# Flags
if [ "$USE_ENCODER_DECODER" = true ]; then
  CMD+=" --use_encoder_decoder"
fi
if [ "$DEBUG_MODE" = true ]; then
  CMD+=" --debug_mode"
fi
if [ "$VERBOSE" = true ]; then
  CMD+=" --verbose"
fi
if [ "$DEBUG_SOL_SQL" = true ]; then
  CMD+=" --debug_sol_sql"
fi
if [ -n "$DEBUG_NUM" ]; then
  CMD+=" --debug_num $DEBUG_NUM"
fi
if [ -n "$REASONING_EFFORT" ]; then
  CMD+=" --reasoning_effort $REASONING_EFFORT"
fi

# PRM
CMD+=" --prm $PRM"
if [ "$PRM" = "PRM" ] && [ -n "$PRM_MODEL_PATH" ]; then
  CMD+=" --prm_model_path $PRM_MODEL_PATH"
fi
if [ "$PRM" = "PRM" ] && [ -n "${PRM_TOKENIZER:-}" ]; then
  CMD+=" --prm_tokenizer $PRM_TOKENIZER"
fi

# Ray rollouts
CMD+=" --rollout_parallelism $ROLLOUT_PARALLELISM"
CMD+=" --rollout_mp_start $ROLLOUT_MP_START"
CMD+=" --rollout_timeout_s $ROLLOUT_TIMEOUT_S"
CMD+=" --rollout_actor_cpus $ROLLOUT_ACTOR_CPUS"
CMD+=" --ray_actor_ready_timeout_s $RAY_ACTOR_READY_TIMEOUT_S"
CMD+=" --step_selector_batch_size $STEP_SELECTOR_BATCH_SIZE"

echo "Running command:"
echo "$CMD"
echo ""

eval $CMD
echo "--- Inference Finished ---"
echo ""
echo "Per-episode trajectories: $LOG_DIR"
echo "To produce a BIRD-INTERACT submission, run:"
echo ""
echo "  python scripts/convert_to_submission.py \\"
echo "      --input_dir $LOG_DIR \\"
echo "      --output    ./submission.jsonl \\"
echo "      --setting   a-Interact"
