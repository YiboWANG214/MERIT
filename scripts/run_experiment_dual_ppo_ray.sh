#!/bin/bash
set -e

# =============================================================================
# SCRIPT TO RUN PPO TRAINING OR PURE INFERENCE (PARITY) WITH RAY
# (Dual memory: episode-wise + step-wise)
# =============================================================================

# --- Mode toggle ---
INFERENCE_ONLY=false   # set to true to run pure inference (no PPO updates)

# --- PPO-Specific Settings ---
PPO_MODEL_NAME="Qwen/Qwen3-4B-Instruct-2507"
OUTPUT_DIR="./memory_bank/dual_memory_prm_final6_pos_neg"
EPOCHS=2
START_EPOCH=1  # 0-based: skip epochs 1-2, run epochs 3-4
BATCH_SIZE=128
MINI_BATCH_SIZE=16
LEARNING_RATE=1e-7
LOG_WITH="none" # "wandb" or "none"
K_CANDIDATES=10
K_SELECT=1
STEP_K_SELECT=1

# PPO stability knobs
PPO_EPOCHS=2
VF_COEF=0.2
CLIPRANGE=0.2
ENTROPY_COEF=0.01
INIT_KL_COEF=0.02
ROLLOUTS_PER_EXAMPLE=1
# Step PPO: value loss clipping (0 = off); reward normalization (--normalize_rewards to enable)
CLIPRANGE_VALUE=0.2
NORMALIZE_REWARDS=false

# --- RAY ROLLOUT SETTINGS (same param names as episode-wise Ray trainer) ---
# Total Ray rollout workers across all ranks. 0 = auto cap.
ROLLOUT_PARALLELISM=24
# Kept for compatibility (Ray itself doesn't use mp start for actors)
ROLLOUT_MP_START="spawn"
# Per-episode timeout (seconds). 0 disables timeouts.
ROLLOUT_TIMEOUT_S=3600
# Logical CPU reservation per rollout actor
ROLLOUT_ACTOR_CPUS=0.05
# How long to wait for rollout actors to come up
RAY_ACTOR_READY_TIMEOUT_S=60

# --- API Rate Limiter (global across all workers) ---
# AIMD ramps up on success; these are the initial/min/max RPM (cluster-wide token bucket).
# Snowflake Cortex is much stricter than Azure — if you see HTTP 429 from Cortex, lower
# these and/or ROLLOUT_PARALLELISM. Example: export T2SQL_INIT_RPM=40 T2SQL_MAX_RPM=120
export T2SQL_INIT_RPM=200
export T2SQL_MIN_RPM=10
export T2SQL_MAX_RPM=800

# --- Environment Settings ---
# DATA_PATH="./data/bird-interact-full/bird_interact_data.jsonl"
DATA_PATH="./data/bird-interact-lite/bird_interact_data_7000_auto_diverse_llm.jsonl"
# Agent: default Azure. For Snowflake Cortex agent, use:
# USER_MODEL="gpt-4o"
USER_MODEL="gpt-4o-akozubek"
# USER_MODEL="claude-haiku-4-5"
# AGENT_MODEL="claude-opus-4-6"
AGENT_MODEL="gpt-5"
# AGENT_MODEL="openai-gpt-5.4"
AGENT_MODEL_PROVIDER="azure"
USER_MODEL_PROVIDER="azure"
USE_ENCODER_DECODER=true
REASONING_EFFORT="low"                                # e.g. "low", "medium", "high" for reasoning models
DEBUG_MODE=false
VERBOSE=false
DEBUG_SOL_SQL=false
DB_HOST="bird-interact-postgresql"
# Eval uses full BIRD DB (all template DBs); training may use lite.
EVAL_DB_HOST="bird-interact-postgresql-full"
DB_PORT=5432
ENV="bird_interact_sql"
LOG_DIR="./outputs/dual_pos_neg_3/"

# --- Selector checkpoint dirs (best model by eval reward) ---
CHECKPOINT_BASE="/path/to/checkpoints/dual_pos_neg_3"
EPISODE_SELECTOR_DIR="$CHECKPOINT_BASE/episode_selector"
# EPISODE_SELECTOR_DIR="./empty_selector_ep"
STEP_SELECTOR_DIR="$CHECKPOINT_BASE/step_selector"
# STEP_SELECTOR_DIR="./empty_selector_ep"

# --- Memory Settings ---
USE_MEMORY=true
MEMORY_FILE="$OUTPUT_DIR/ppo_learned_memories.json"
MEMORY_TOP_K=3
POSITIVE_ONLY=true   # true = retrieve only POSITIVE memories; false = retrieve both positive and negative
# Prevent the episode selector from retrieving a memory whose query text matches
# the current example (avoids self-retrieval leakage across different dataset
# files/orderings). Step memory is unaffected. Recommended for evaluation.
EXCLUDE_SELF_INSTANCE=true

# --- Process Reward Model (PRM) Settings ---
# PRM="API"   : use LLM-as-Judge via Azure OpenAI (default, no extra model needed)
# PRM="PRM"   : use a locally trained PRM checkpoint for step-wise memory reward
#               Requires PRM_MODEL_PATH to point to a HuggingFace model directory
#               (e.g. the actor checkpoint produced by prm_grpo.sh).
#               Each GPU rank loads its own copy; Ray workers fall back to API.
PRM="PRM"
PRM_MODEL_PATH="/path/to/checkpoints/prm_grpo/prm_grpo_run_new_harsh_format2/global_step_300"
# Load PRM tokenizer from base model (avoids Mistral regex warning; use same base as PRM training)
PRM_TOKENIZER="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"


# Shared
MAX_TURNS=100
USER_PATIENCE_BUDGET=6
ENV_INTERACT_BUDGET=3
SUBMIT_BUDGET=3
DEBUG_NUM=7000

# =============================================================================

if [ "$INFERENCE_ONLY" = true ]; then
  echo "--- Starting PURE INFERENCE (parity) ---"
  NUM_PROCESSES=4
else
  echo "--- Starting PPO Training ---"
  NUM_PROCESSES=4
fi

echo "Saving output to: $OUTPUT_DIR"
echo "Memory file: $MEMORY_FILE"
echo "Dataset size (debug_num): ${DEBUG_NUM:-all}"
echo "Step-reward backend (PRM): $PRM${PRM_MODEL_PATH:+ ($PRM_MODEL_PATH)}"

# --- Wandb: ensure login when using wandb for episode/step RL logging ---
# Optional env: WANDB_PROJECT, WANDB_ENTITY (set before running to override defaults)
if [ "$LOG_WITH" = "wandb" ]; then
  if [ -z "${WANDB_API_KEY:-}" ]; then
    echo "WANDB_API_KEY not set. Running wandb login (use WANDB_API_KEY=... to skip interactive login)."
    wandb login
  else
    export WANDB_API_KEY
    echo "Using WANDB_API_KEY from environment for episode/step-wise RL logging."
  fi
fi

# echo "--- Cleaning up Zombie Ray Processes ---"
# ray stop --force || true
# pkill -9 -f "raylet" || true
# pkill -9 -f "gcs_server" || true
# pkill -9 -f "plasma_store" || true
# rm -rf /tmp/ray/* || true

CMD="accelerate launch --num_processes=$NUM_PROCESSES experiments/ppo_dual_memory_trainer_text_completion_ray.py"

# Common args
CMD+=" --output_dir $OUTPUT_DIR"
CMD+=" --episode_selector_dir $EPISODE_SELECTOR_DIR"
CMD+=" --step_selector_dir $STEP_SELECTOR_DIR"
CMD+=" --data_path $DATA_PATH"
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

# Memory flags
if [ "$USE_MEMORY" = true ]; then
  CMD+=" --use_memory"
fi
CMD+=" --memory_file $MEMORY_FILE"
CMD+=" --memory_top_k $MEMORY_TOP_K"
if [ "$POSITIVE_ONLY" = true ]; then
  CMD+=" --positive_only"
fi
if [ "$EXCLUDE_SELF_INSTANCE" = true ]; then
  CMD+=" --exclude_self_instance"
fi

# Debug/options
if [ -n "$DEBUG_NUM" ]; then
  CMD+=" --debug_num $DEBUG_NUM"
fi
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

# PPO-specific args
CMD+=" --model_name $PPO_MODEL_NAME"
CMD+=" --epochs $EPOCHS"
if [ -n "$START_EPOCH" ] && [ "$START_EPOCH" -gt 0 ]; then
  CMD+=" --start_epoch $START_EPOCH"
fi
CMD+=" --batch_size $BATCH_SIZE"
CMD+=" --mini_batch_size $MINI_BATCH_SIZE"
CMD+=" --learning_rate $LEARNING_RATE"
CMD+=" --log_with $LOG_WITH"
CMD+=" --k_candidates $K_CANDIDATES"
CMD+=" --k_select $K_SELECT"
CMD+=" --step_k_select $STEP_K_SELECT"
CMD+=" --ppo_epochs $PPO_EPOCHS"
CMD+=" --vf_coef $VF_COEF"
CMD+=" --cliprange $CLIPRANGE"
CMD+=" --entropy_coef $ENTROPY_COEF"
CMD+=" --init_kl_coef $INIT_KL_COEF"
CMD+=" --rollouts_per_example $ROLLOUTS_PER_EXAMPLE"
CMD+=" --cliprange_value $CLIPRANGE_VALUE"
if [ "$NORMALIZE_REWARDS" = true ]; then
  CMD+=" --normalize_rewards"
fi

# Ray rollout args (included but ignored if Ray rollouts are disabled internally)
CMD+=" --rollout_parallelism $ROLLOUT_PARALLELISM"
CMD+=" --rollout_mp_start $ROLLOUT_MP_START"
CMD+=" --rollout_timeout_s $ROLLOUT_TIMEOUT_S"
CMD+=" --rollout_actor_cpus $ROLLOUT_ACTOR_CPUS"
CMD+=" --ray_actor_ready_timeout_s $RAY_ACTOR_READY_TIMEOUT_S"

if [ "$INFERENCE_ONLY" = true ]; then
  CMD+=" --inference_only"
fi

# Reasoning effort
if [ -n "$REASONING_EFFORT" ]; then
  CMD+=" --reasoning_effort $REASONING_EFFORT"
fi

# PRM args
CMD+=" --prm $PRM"
if [ "$PRM" = "PRM" ] && [ -n "$PRM_MODEL_PATH" ]; then
  CMD+=" --prm_model_path $PRM_MODEL_PATH"
fi
if [ "$PRM" = "PRM" ] && [ -n "${PRM_TOKENIZER:-}" ]; then
  CMD+=" --prm_tokenizer $PRM_TOKENIZER"
fi

echo "Running command:"
echo "$CMD"
echo ""

# --- Memory shard pre-creation (episode + step) ---
MEMORY_STEM="${MEMORY_FILE%.*}"            # strips extension (.json/.jsonl)
mkdir -p "$(dirname "$MEMORY_STEM")"
mkdir -p "$EPISODE_SELECTOR_DIR" "$STEP_SELECTOR_DIR"

# Create shard files only if they don't already exist (safe for resume)
for i in $(seq 0 $((NUM_PROCESSES - 1))); do
  [ -f "${MEMORY_STEM}_p${i}.jsonl" ]     || : > "${MEMORY_STEM}_p${i}.jsonl"
  [ -f "${MEMORY_STEM}_step_p${i}.jsonl" ] || : > "${MEMORY_STEM}_step_p${i}.jsonl"
done

eval $CMD
echo "--- Run Finished ---"
