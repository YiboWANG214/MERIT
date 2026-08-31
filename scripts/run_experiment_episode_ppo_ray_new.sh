#!/bin/bash
set -e

# =============================================================================
# SCRIPT TO RUN PPO TRAINING OR PURE INFERENCE (PARITY) WITH RAY
# (Episode-only memory with text-completion API)
# =============================================================================

# --- Mode toggle ---
INFERENCE_ONLY=true   # set to true to run pure inference (no PPO updates)

# --- PPO-Specific Settings ---
PPO_MODEL_NAME="Qwen/Qwen3-4B-Instruct-2507"
OUTPUT_DIR="./memory_bank/episode_memory_prm_final7"
EPOCHS=1
BATCH_SIZE=64
MINI_BATCH_SIZE=16
LEARNING_RATE=1e-7
LOG_WITH="wandb" # "wandb" or "none"
K_CANDIDATES=10
K_SELECT=1

# PPO stability knobs
PPO_EPOCHS=2
VF_COEF=0.1
CLIPRANGE=0.2
ENTROPY_COEF=0.01
INIT_KL_COEF=0.02
ROLLOUTS_PER_EXAMPLE=1
# Value loss clipping (0 = off); reward normalization (--normalize_rewards to enable)
CLIPRANGE_VALUE=0.2
NORMALIZE_REWARDS=false

# --- RAY ROLLOUT SETTINGS ---
ROLLOUT_PARALLELISM=32
ROLLOUT_MP_START="spawn"
ROLLOUT_TIMEOUT_S=3600
ROLLOUT_ACTOR_CPUS=0.05
RAY_ACTOR_READY_TIMEOUT_S=60

# --- API Rate Limiter (global across all workers) ---
export T2SQL_INIT_RPM=150
export T2SQL_MIN_RPM=5
export T2SQL_MAX_RPM=800

# --- Environment Settings ---
# DATA_PATH="./data/bird-interact-lite/bird_interact_data_7000_auto_diverse_llm.jsonl"
DATA_PATH="./data/bird-interact-full/bird_interact_data.jsonl"
USER_MODEL="gpt-4o-akozubek"
AGENT_MODEL="gpt-5"
AGENT_MODEL_PROVIDER="azure"
USER_MODEL_PROVIDER="azure"
USE_ENCODER_DECODER=true
REASONING_EFFORT="low"
DEBUG_MODE=false
VERBOSE=false
DEBUG_SOL_SQL=false
DB_HOST="bird-interact-postgresql-full"
EVAL_DB_HOST="bird-interact-postgresql-full"
DB_PORT=5432
ENV="bird_interact_sql"
LOG_DIR="./outputs/episode_ppo/"

# --- Selector checkpoint dir (best model by eval reward) ---
CHECKPOINT_BASE="/path/to/checkpoints/episode_only"
EPISODE_SELECTOR_DIR="$CHECKPOINT_BASE/episode_selector"

# --- Memory Settings ---
USE_MEMORY=true
MEMORY_FILE="$OUTPUT_DIR/ppo_learned_memories.json"
MEMORY_TOP_K=3

# Shared
MAX_TURNS=100
USER_PATIENCE_BUDGET=6
ENV_INTERACT_BUDGET=3
SUBMIT_BUDGET=3
DEBUG_NUM=600

# =============================================================================

if [ "$INFERENCE_ONLY" = true ]; then
  echo "--- Starting PURE INFERENCE (parity) ---"
  NUM_PROCESSES=1
else
  echo "--- Starting PPO Training ---"
  NUM_PROCESSES=4
fi

echo "Saving output to: $OUTPUT_DIR"
echo "Memory file: $MEMORY_FILE"
echo "Dataset size (debug_num): ${DEBUG_NUM:-all}"

# --- Wandb: ensure login when using wandb for episode RL logging ---
# Optional env: WANDB_PROJECT, WANDB_ENTITY (set before running to override defaults)
if [ "$LOG_WITH" = "wandb" ]; then
  if [ -z "${WANDB_API_KEY:-}" ]; then
    echo "WANDB_API_KEY not set. Running wandb login (use WANDB_API_KEY=... to skip interactive login)."
    wandb login
  else
    export WANDB_API_KEY
    echo "Using WANDB_API_KEY from environment for episode RL logging."
  fi
fi

# echo "--- Cleaning up Zombie Ray Processes ---"
# # Commented out: another trainer (dual) is already running with its own Ray cluster.
# # Uncommment these if running this script alone.
# ray stop --force || true
# pkill -9 -f "raylet" || true
# pkill -9 -f "gcs_server" || true
# pkill -9 -f "plasma_store" || true
# rm -rf /tmp/ray/* || true

CMD="accelerate launch --num_processes=$NUM_PROCESSES experiments/ppo_episode_memory_trainer_text_completion_ray.py"

# Common args
CMD+=" --output_dir $OUTPUT_DIR"
CMD+=" --episode_selector_dir $EPISODE_SELECTOR_DIR"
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
CMD+=" --batch_size $BATCH_SIZE"
CMD+=" --mini_batch_size $MINI_BATCH_SIZE"
CMD+=" --learning_rate $LEARNING_RATE"
CMD+=" --log_with $LOG_WITH"
CMD+=" --k_candidates $K_CANDIDATES"
CMD+=" --k_select $K_SELECT"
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

# Ray rollout args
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

echo "Running command:"
echo "$CMD"
echo ""

# --- Memory shard pre-creation (episode only) ---
MEMORY_STEM="${MEMORY_FILE%.*}"            # strips extension (.json/.jsonl)
mkdir -p "$(dirname "$MEMORY_STEM")"
mkdir -p "$EPISODE_SELECTOR_DIR"

# Start clean (sharded jsonl writers)
rm -f "${MEMORY_STEM}_p"*.jsonl

for i in $(seq 0 $((NUM_PROCESSES - 1))); do
  : > "${MEMORY_STEM}_p${i}.jsonl"
done

eval $CMD
echo "--- Run Finished ---"
