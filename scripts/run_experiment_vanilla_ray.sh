#!/usr/bin/env bash
# =============================================================================
# Vanilla (one-shot) GPT-5 baseline for BIRD-Interact.
#
# No multi-turn agent, no tools, no memory, no demos.
# The model receives full DB context and produces SQL in a single LLM call.
# =============================================================================
DATA_PATH="./data/bird-interact-full/bird_interact_data.jsonl"
LOG_DIR="./outputs/vanilla_one_shot"
AGENT_MODEL="gpt-5"
AGENT_MODEL_PROVIDER="azure"
USER_MODEL="gpt-4o-akozubek"
USER_MODEL_PROVIDER="azure"
USE_ENCODER_DECODER=true
REASONING_EFFORT="low"

#### Debug / run control
DEBUG_MODE=false
VERBOSE=false
# DEBUG_NUM=2
RESUME=false
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

#### DB settings
DB_HOST="bird-interact-postgresql-full"
DB_PORT=5432

#### Ray settings
ROLLOUT_PARALLELISM=24
ROLLOUT_TIMEOUT_S=3600
ROLLOUT_ACTOR_CPUS=0.05
RAY_ACTOR_READY_TIMEOUT_S=120
RATE_LIMITER_INIT_RPM=120
RATE_LIMITER_MAX_RPM=600
RATE_LIMITER_MIN_RPM=5

# Parse command-line arguments
while (( "$#" )); do
  case "$1" in
    --data_path=*)       DATA_PATH="${1#*=}"; shift ;;
    --log_dir=*)         LOG_DIR="${1#*=}"; shift ;;
    --db_host=*)         DB_HOST="${1#*=}"; shift ;;
    --agent_model=*)     AGENT_MODEL="${1#*=}"; shift ;;
    --user_model=*)      USER_MODEL="${1#*=}"; shift ;;
    --reasoning_effort=*) REASONING_EFFORT="${1#*=}"; shift ;;
    --encoder-decoder)   USE_ENCODER_DECODER=true; shift ;;
    --debug)             DEBUG_MODE=true; shift ;;
    --verbose)           VERBOSE=true; shift ;;
    --debug_num=*)       DEBUG_NUM="${1#*=}"; shift ;;
    --full)              DEBUG_NUM=""; shift ;;
    --rollout_parallelism=*)      ROLLOUT_PARALLELISM="${1#*=}"; shift ;;
    --rollout_timeout_s=*)        ROLLOUT_TIMEOUT_S="${1#*=}"; shift ;;
    --rollout_actor_cpus=*)       ROLLOUT_ACTOR_CPUS="${1#*=}"; shift ;;
    --ray_actor_ready_timeout_s=*) RAY_ACTOR_READY_TIMEOUT_S="${1#*=}"; shift ;;
    --rate_limiter_init_rpm=*)    RATE_LIMITER_INIT_RPM="${1#*=}"; shift ;;
    --rate_limiter_max_rpm=*)     RATE_LIMITER_MAX_RPM="${1#*=}"; shift ;;
    --rate_limiter_min_rpm=*)     RATE_LIMITER_MIN_RPM="${1#*=}"; shift ;;
    -h|--help)
      echo "Usage: $0 [options]"
      echo "Options:"
      echo "  --data_path=PATH           Path to BIRD-Interact dataset"
      echo "  --log_dir=DIR              Directory to store logs"
      echo "  --db_host=HOST             PostgreSQL host"
      echo "  --agent_model=MODEL        LLM for SQL generation"
      echo "  --user_model=MODEL         LLM for user simulator (submit eval)"
      echo "  --reasoning_effort=LEVEL   Reasoning effort: none/minimal/low/medium/high/xhigh"
      echo "  --encoder-decoder          Use encoder-decoder for user simulator"
      echo "  --debug                    Enable debug mode"
      echo "  --verbose                  Enable verbose output"
      echo "  --debug_num=N              Number of examples to debug"
      echo "  --full                     Run on full dataset"
      echo ""
      echo "Ray options:"
      echo "  --rollout_parallelism=N"
      echo "  --rollout_timeout_s=N"
      echo "  --rollout_actor_cpus=N"
      echo "  --ray_actor_ready_timeout_s=N"
      echo "  --rate_limiter_init_rpm=N"
      echo "  --rate_limiter_max_rpm=N"
      echo "  --rate_limiter_min_rpm=N"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1"
      echo "Use --help to see available options"
      exit 1
      ;;
  esac
done

# Add timestamp
LOG_DIR="${LOG_DIR}/${TIMESTAMP}"

echo "--- Cleaning up Zombie Ray Processes ---"
ray stop --force 2>/dev/null || true
pkill -9 -f "raylet" 2>/dev/null || true
pkill -9 -f "gcs_server" 2>/dev/null || true
pkill -9 -f "plasma_store" 2>/dev/null || true
rm -rf /tmp/ray/* 2>/dev/null || true
sleep 1

# Build command
CMD="PYTHONPATH=$(pwd) python baselines/eval_vanilla_text_completion_ray_inference.py"
CMD+=" --env bird_interact_sql"
CMD+=" --data_path $DATA_PATH"
CMD+=" --log_dir $LOG_DIR"
CMD+=" --agent_model $AGENT_MODEL"
CMD+=" --agent_model_provider $AGENT_MODEL_PROVIDER"
CMD+=" --user_model $USER_MODEL"
CMD+=" --user_model_provider $USER_MODEL_PROVIDER"
CMD+=" --db_host $DB_HOST"
CMD+=" --db_port $DB_PORT"

# Ray settings
CMD+=" --rollout_parallelism $ROLLOUT_PARALLELISM"
CMD+=" --rollout_timeout_s $ROLLOUT_TIMEOUT_S"
CMD+=" --rollout_actor_cpus $ROLLOUT_ACTOR_CPUS"
CMD+=" --ray_actor_ready_timeout_s $RAY_ACTOR_READY_TIMEOUT_S"
CMD+=" --rate_limiter_init_rpm $RATE_LIMITER_INIT_RPM"
CMD+=" --rate_limiter_max_rpm $RATE_LIMITER_MAX_RPM"
CMD+=" --rate_limiter_min_rpm $RATE_LIMITER_MIN_RPM"

if [ -n "$REASONING_EFFORT" ]; then
  CMD+=" --reasoning_effort $REASONING_EFFORT"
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

if [ -n "$DEBUG_NUM" ]; then
  CMD+=" --debug_num $DEBUG_NUM"
fi

if [ "$RESUME" = true ]; then
  CMD+=" --resume"
fi

# Print and run
echo "Running vanilla (one-shot) experiment with command:"
echo "$CMD"
echo ""
echo "Results will be saved to: $LOG_DIR"
echo "Ray workers: $ROLLOUT_PARALLELISM"

mkdir -p "$LOG_DIR"

eval $CMD
