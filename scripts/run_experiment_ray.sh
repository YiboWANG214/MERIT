# =============================================================================
# Default settings – edit these params or override via command line (--key=value)
# =============================================================================
DATA_PATH="./data/bird-interact-full/bird_interact_data.jsonl"
# DATA_PATH="./data/bird-interact-lite/bird_interact_data_7000_auto_diverse_llm.jsonl"
LOG_DIR="./outputs/agent_memrl_lite"
MAX_TURNS=100
AGENT_MODEL="gpt-5"
AGENT_MODEL_PROVIDER="azure"
USER_MODEL="gpt-4o-akozubek"
USER_MODEL_PROVIDER="azure"
USER_PATIENCE_BUDGET=6
USE_ENCODER_DECODER=true
REASONING_EFFORT="low"                                # e.g. "low", "medium", "high" for reasoning models

#### Memory settings (set MEMORY_FILE to a path to enable memory when USE_MEMORY=true)
USE_MEMORY=true
MEMORY_FILE="memory_bank/agent_memrl/memory_lite.json"                                    # e.g. "memory_bank/agent_topick/memory_full.json" or leave "" to disable
MEMORY_TOP_K=1
MEMORY_RETRIEVAL="memrl"                           # cosine, bm25, topicK, memoryr1, memento, or memrl
TOPICK_ARTIFACT_DIR=""                              # e.g. "topick_artifacts" (required when MEMORY_RETRIEVAL="topicK")

MEMORYR1_MODEL_PATH=""                                              # e.g. "/path/to/checkpoints/memoryr1_selector/best" (required when MEMORY_RETRIEVAL="memoryr1")
MEMORYR1_BASE_MODEL=""                  # "Qwen/Qwen3-4B-Instruct-2507" base model for memoryr1 selector
MEMORYR1_CANDIDATE_NUM=10                                           # cosine candidates before learned selection
MEMORYR1_NUM_GPUS=4                                                # GPUs for parallel memoryr1 inference (0 = single-GPU fallback)

MEMENTO_MODEL_PATH=""                                               # e.g. "memory_bank/memento/ckpts/best.pt" (required when MEMORY_RETRIEVAL="memento")
MEMENTO_POOL_PATH=""                                                # e.g. "memory_bank/memento/memory_pool.jsonl" (optional)
MEMENTO_ENCODER_NAME="princeton-nlp/sup-simcse-roberta-base"        # SimCSE encoder for Memento retriever
MEMENTO_CANDIDATE_NUM=10                                            # cosine candidates before Memento scoring

#### MemRL settings (Q-learning on memory items, no GPU needed)
MEMRL_ALPHA=0.1                                                     # Q-learning step size
MEMRL_GAMMA=0.0                                                     # discount factor (0 = single-step bandit)
MEMRL_EPSILON=0.1                                                   # epsilon-greedy exploration rate
MEMRL_SUCCESS_REWARD=1.0                                            # reward for successful episodes
MEMRL_FAILURE_REWARD=-1.0                                           # reward for failed episodes
MEMRL_WEIGHT_SIM=0.5                                                # similarity weight in hybrid score
MEMRL_WEIGHT_Q=0.5                                                  # Q-value weight in hybrid score
MEMRL_CANDIDATE_NUM=10                                              # cosine candidates before Q re-ranking
MEMRL_SIM_NORM_MEAN=0.0                                             # precomputed corpus sim mean (0 = per-call stats)
MEMRL_SIM_NORM_STD=0.0                                              # precomputed corpus sim std (0 = per-call stats)
MEMRL_Q_FLOOR=""                                                    # optional minimum Q-value (empty = disabled)
MEMRL_RECENCY_BOOST=0.0                                             # additive boost for recently-used memories
MEMRL_PHASE="train"                                                  # "train" (update Q + write memories) or "eval" (frozen, no explore)

#### Debug / run control
DEBUG_MODE=false
VERBOSE=false
# DEBUG_NUM=2
DEBUG_SOL_SQL=false
RESUME=false
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
HUMAN_MODE=false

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
    --data_path=*)
      DATA_PATH="${1#*=}"
      shift
      ;;
    --log_dir=*)
      LOG_DIR="${1#*=}"
      shift
      ;;
    --db_host=*)
      DB_HOST="${1#*=}"
      shift
      ;;
    --max_turns=*)
      MAX_TURNS="${1#*=}"
      shift
      ;;
    --agent_model=*)
      AGENT_MODEL="${1#*=}"
      shift
      ;;
    --user_model=*)
      USER_MODEL="${1#*=}"
      shift
      ;;
    --user_patience_budget=*)
      USER_PATIENCE_BUDGET="${1#*=}"
      shift
      ;;
    --reasoning_effort=*)
      REASONING_EFFORT="${1#*=}"
      shift
      ;;
    --encoder-decoder)
      USE_ENCODER_DECODER=true
      shift
      ;;
    --use_memory=*)
      _mem="${1#*=}"
      case "$_mem" in
        true|1|yes|on) USE_MEMORY=true ;;
        false|0|no|off) USE_MEMORY=false ;;
        *)
          echo "Invalid --use_memory value: $_mem (use true or false)" >&2
          exit 1
          ;;
      esac
      shift
      ;;
    --use_memory)
      USE_MEMORY=true
      shift
      ;;
    --memory_file=*)
      MEMORY_FILE="${1#*=}"
      shift
      ;;
    --memory_top_k=*)
      MEMORY_TOP_K="${1#*=}"
      shift
      ;;
    --memory_retrieval=*)
      MEMORY_RETRIEVAL="${1#*=}"
      shift
      ;;
    --topick_artifact_dir=*)
      TOPICK_ARTIFACT_DIR="${1#*=}"
      shift
      ;;
    --memoryr1_model_path=*)
      MEMORYR1_MODEL_PATH="${1#*=}"
      shift
      ;;
    --memoryr1_base_model=*)
      MEMORYR1_BASE_MODEL="${1#*=}"
      shift
      ;;
    --memoryr1_candidate_num=*)
      MEMORYR1_CANDIDATE_NUM="${1#*=}"
      shift
      ;;
    --memoryr1_num_gpus=*)
      MEMORYR1_NUM_GPUS="${1#*=}"
      shift
      ;;
    --memento_model_path=*)
      MEMENTO_MODEL_PATH="${1#*=}"
      shift
      ;;
    --memento_pool_path=*)
      MEMENTO_POOL_PATH="${1#*=}"
      shift
      ;;
    --memento_encoder_name=*)
      MEMENTO_ENCODER_NAME="${1#*=}"
      shift
      ;;
    --memento_candidate_num=*)
      MEMENTO_CANDIDATE_NUM="${1#*=}"
      shift
      ;;
    --memrl_alpha=*)
      MEMRL_ALPHA="${1#*=}"
      shift
      ;;
    --memrl_gamma=*)
      MEMRL_GAMMA="${1#*=}"
      shift
      ;;
    --memrl_epsilon=*)
      MEMRL_EPSILON="${1#*=}"
      shift
      ;;
    --memrl_success_reward=*)
      MEMRL_SUCCESS_REWARD="${1#*=}"
      shift
      ;;
    --memrl_failure_reward=*)
      MEMRL_FAILURE_REWARD="${1#*=}"
      shift
      ;;
    --memrl_weight_sim=*)
      MEMRL_WEIGHT_SIM="${1#*=}"
      shift
      ;;
    --memrl_weight_q=*)
      MEMRL_WEIGHT_Q="${1#*=}"
      shift
      ;;
    --memrl_candidate_num=*)
      MEMRL_CANDIDATE_NUM="${1#*=}"
      shift
      ;;
    --memrl_sim_norm_mean=*)
      MEMRL_SIM_NORM_MEAN="${1#*=}"
      shift
      ;;
    --memrl_sim_norm_std=*)
      MEMRL_SIM_NORM_STD="${1#*=}"
      shift
      ;;
    --memrl_q_floor=*)
      MEMRL_Q_FLOOR="${1#*=}"
      shift
      ;;
    --memrl_recency_boost=*)
      MEMRL_RECENCY_BOOST="${1#*=}"
      shift
      ;;
    --memrl_phase=*)
      MEMRL_PHASE="${1#*=}"
      shift
      ;;
    --debug)
      DEBUG_MODE=true
      shift
      ;;
    --debug_sol_sql)
      DEBUG_SOL_SQL=true
      shift
      ;;
    --verbose)
      VERBOSE=true
      shift
      ;;
    --debug_num=*)
      DEBUG_NUM="${1#*=}"
      shift
      ;;
    --full)
      DEBUG_NUM=""
      shift
      ;;
    --human_mode)
      HUMAN_MODE=true
      shift
      ;;
    --rollout_parallelism=*)
      ROLLOUT_PARALLELISM="${1#*=}"
      shift
      ;;
    --rollout_timeout_s=*)
      ROLLOUT_TIMEOUT_S="${1#*=}"
      shift
      ;;
    --rollout_actor_cpus=*)
      ROLLOUT_ACTOR_CPUS="${1#*=}"
      shift
      ;;
    --ray_actor_ready_timeout_s=*)
      RAY_ACTOR_READY_TIMEOUT_S="${1#*=}"
      shift
      ;;
    --rate_limiter_init_rpm=*)
      RATE_LIMITER_INIT_RPM="${1#*=}"
      shift
      ;;
    --rate_limiter_max_rpm=*)
      RATE_LIMITER_MAX_RPM="${1#*=}"
      shift
      ;;
    --rate_limiter_min_rpm=*)
      RATE_LIMITER_MIN_RPM="${1#*=}"
      shift
      ;;
    -h|--help)
      echo "Usage: $0 [options]"
      echo "Options:"
      echo "  --data_path=PATH      Path to BIRD-Interact dataset (default: $DATA_PATH)"
      echo "  --log_dir=DIR         Directory to store logs (default: $LOG_DIR)"
      echo "  --db_host=HOST        PostgreSQL host (default: $DB_HOST)"
      echo "  --max_turns=N         Maximum interaction turns (default: $MAX_TURNS)"
      echo "  --agent_model=MODEL   LLM for agent (default: $AGENT_MODEL)"
      echo "  --user_model=MODEL    LLM for user simulator (default: $USER_MODEL)"
      echo "  --user_patience_budget=N     User patience budget (default: $USER_PATIENCE_BUDGET)"
      echo "  --reasoning_effort=LEVEL     Reasoning effort: none/minimal/low/medium/high/xhigh"
      echo "  --encoder-decoder     Use encoder-decoder approach for user simulator"
      echo "  --use_memory          Enable long-term memory system"
      echo "  --use_memory=BOOL     true/false to enable or disable memory (default in script: $USE_MEMORY)"
      echo "  --memory_file=FILE    Memory file name (default: $MEMORY_FILE)"
      echo "  --memory_top_k=N      Number of memories to retrieve (default: $MEMORY_TOP_K)"
      echo "  --memory_retrieval=M  Retrieval method: cosine, bm25, topicK, memoryr1, memento, or memrl (default: $MEMORY_RETRIEVAL)"
      echo "  --topick_artifact_dir=DIR  TopicK artifacts directory (required for topicK)"
      echo "  --memoryr1_model_path=DIR  Trained LoRA checkpoint for memoryr1 selector"
      echo "  --memoryr1_base_model=M    Base model for memoryr1 selector (default: $MEMORYR1_BASE_MODEL)"
      echo "  --memoryr1_candidate_num=N Cosine candidates before learned selection (default: $MEMORYR1_CANDIDATE_NUM)"
      echo "  --memoryr1_num_gpus=N      GPUs for parallel memoryr1 inference (default: $MEMORYR1_NUM_GPUS, 0=single-GPU)"
      echo "  --memento_model_path=PATH  Trained Memento retriever .pt checkpoint"
      echo "  --memento_pool_path=PATH   Memento memory_pool.jsonl (optional)"
      echo "  --memento_encoder_name=M   SimCSE encoder for Memento (default: $MEMENTO_ENCODER_NAME)"
      echo "  --memento_candidate_num=N  Cosine candidates before Memento scoring (default: $MEMENTO_CANDIDATE_NUM)"
      echo "  --memrl_alpha=F            MemRL Q-learning step size (default: $MEMRL_ALPHA)"
      echo "  --memrl_gamma=F            MemRL discount factor (default: $MEMRL_GAMMA)"
      echo "  --memrl_epsilon=F          MemRL epsilon-greedy rate (default: $MEMRL_EPSILON)"
      echo "  --memrl_success_reward=F   MemRL success reward (default: $MEMRL_SUCCESS_REWARD)"
      echo "  --memrl_failure_reward=F   MemRL failure reward (default: $MEMRL_FAILURE_REWARD)"
      echo "  --memrl_weight_sim=F       MemRL similarity weight in hybrid score (default: $MEMRL_WEIGHT_SIM)"
      echo "  --memrl_weight_q=F         MemRL Q-value weight in hybrid score (default: $MEMRL_WEIGHT_Q)"
      echo "  --memrl_candidate_num=N    MemRL cosine candidates before Q re-ranking (default: $MEMRL_CANDIDATE_NUM)"
      echo "  --memrl_phase=S            MemRL phase: train or eval (default: $MEMRL_PHASE)"
      echo "  --debug               Enable debug mode"
      echo "  --verbose             Enable verbose output"
      echo "  --debug_num=N         Number of examples to debug (default: $DEBUG_NUM)"
      echo "  --full                Run on full dataset (overrides debug_num)"
      echo ""
      echo "Ray options:"
      echo "  --rollout_parallelism=N       Number of Ray workers (default: $ROLLOUT_PARALLELISM)"
      echo "  --rollout_timeout_s=N         Per-episode timeout in seconds (default: $ROLLOUT_TIMEOUT_S)"
      echo "  --rollout_actor_cpus=N        Logical CPUs per worker (default: $ROLLOUT_ACTOR_CPUS)"
      echo "  --ray_actor_ready_timeout_s=N Timeout for workers to start (default: $RAY_ACTOR_READY_TIMEOUT_S)"
      echo "  --rate_limiter_init_rpm=N     Initial API RPM (default: $RATE_LIMITER_INIT_RPM)"
      echo "  --rate_limiter_max_rpm=N      Max API RPM (default: $RATE_LIMITER_MAX_RPM)"
      echo "  --rate_limiter_min_rpm=N      Min RPM after 429 backoff (default: $RATE_LIMITER_MIN_RPM)"
      echo "  -h, --help            Show this help message"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1"
      echo "Use --help to see available options"
      exit 1
      ;;
  esac
done

# Add timestamp to log directory to avoid overwriting previous results
LOG_DIR="${LOG_DIR}/${TIMESTAMP}"

echo "--- Cleaning up Zombie Ray Processes ---"
ray stop --force 2>/dev/null || true
pkill -9 -f "raylet" 2>/dev/null || true
pkill -9 -f "gcs_server" 2>/dev/null || true
pkill -9 -f "plasma_store" 2>/dev/null || true
rm -rf /tmp/ray/* 2>/dev/null || true
sleep 1

# Build command
CMD="PYTHONPATH=$(pwd) python baselines/eval_react_bird_interact_text_completion_ray_inference.py"
CMD+=" --env bird_interact_sql"
CMD+=" --data_path $DATA_PATH"
CMD+=" --log_dir $LOG_DIR"
CMD+=" --max_turns $MAX_TURNS"
CMD+=" --agent_model $AGENT_MODEL"
CMD+=" --user_model $USER_MODEL"
CMD+=" --user_patience_budget $USER_PATIENCE_BUDGET"
CMD+=" --agent_model_provider $AGENT_MODEL_PROVIDER"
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

# Add optional flags
if [ -n "$REASONING_EFFORT" ]; then
  CMD+=" --reasoning_effort $REASONING_EFFORT"
fi

if [ "$USE_ENCODER_DECODER" = true ]; then
  CMD+=" --use_encoder_decoder"
fi

if [ "$USE_MEMORY" = true ]; then
  CMD+=" --use_memory"
  CMD+=" --memory_file $MEMORY_FILE"
  CMD+=" --memory_top_k $MEMORY_TOP_K"
  CMD+=" --memory_retrieval $MEMORY_RETRIEVAL"
  if [ -n "$TOPICK_ARTIFACT_DIR" ]; then
    CMD+=" --topick_artifact_dir $TOPICK_ARTIFACT_DIR"
  fi
  if [ -n "$MEMORYR1_MODEL_PATH" ]; then
    CMD+=" --memoryr1_model_path $MEMORYR1_MODEL_PATH"
  fi
  if [ -n "$MEMORYR1_BASE_MODEL" ]; then
    CMD+=" --memoryr1_base_model $MEMORYR1_BASE_MODEL"
  fi
  if [ -n "$MEMORYR1_CANDIDATE_NUM" ]; then
    CMD+=" --memoryr1_candidate_num $MEMORYR1_CANDIDATE_NUM"
  fi
  if [ -n "$MEMORYR1_NUM_GPUS" ] && [ "$MEMORYR1_NUM_GPUS" -gt 0 ] 2>/dev/null; then
    CMD+=" --memoryr1_num_gpus $MEMORYR1_NUM_GPUS"
  fi
  if [ -n "$MEMENTO_MODEL_PATH" ]; then
    CMD+=" --memento_model_path $MEMENTO_MODEL_PATH"
  fi
  if [ -n "$MEMENTO_POOL_PATH" ]; then
    CMD+=" --memento_pool_path $MEMENTO_POOL_PATH"
  fi
  if [ -n "$MEMENTO_ENCODER_NAME" ]; then
    CMD+=" --memento_encoder_name $MEMENTO_ENCODER_NAME"
  fi
  if [ -n "$MEMENTO_CANDIDATE_NUM" ]; then
    CMD+=" --memento_candidate_num $MEMENTO_CANDIDATE_NUM"
  fi
  # MemRL parameters (always passed when memory is on; only used when retrieval=memrl)
  if [ "$MEMORY_RETRIEVAL" = "memrl" ]; then
    CMD+=" --memrl_alpha $MEMRL_ALPHA"
    CMD+=" --memrl_gamma $MEMRL_GAMMA"
    CMD+=" --memrl_epsilon $MEMRL_EPSILON"
    CMD+=" --memrl_success_reward $MEMRL_SUCCESS_REWARD"
    CMD+=" --memrl_failure_reward $MEMRL_FAILURE_REWARD"
    CMD+=" --memrl_weight_sim $MEMRL_WEIGHT_SIM"
    CMD+=" --memrl_weight_q $MEMRL_WEIGHT_Q"
    CMD+=" --memrl_candidate_num $MEMRL_CANDIDATE_NUM"
    CMD+=" --memrl_sim_norm_mean $MEMRL_SIM_NORM_MEAN"
    CMD+=" --memrl_sim_norm_std $MEMRL_SIM_NORM_STD"
    if [ -n "$MEMRL_Q_FLOOR" ]; then
      CMD+=" --memrl_q_floor $MEMRL_Q_FLOOR"
    fi
    CMD+=" --memrl_recency_boost $MEMRL_RECENCY_BOOST"
    CMD+=" --memrl_phase $MEMRL_PHASE"
  fi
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

if [ "$DEBUG_SOL_SQL" = true ]; then
  CMD+=" --debug_sol_sql"
fi

if [ "$HUMAN_MODE" = true ]; then
  CMD+=" --human_mode"
fi

# Print the command
echo "Running Ray-parallelized experiment with command:"
echo "$CMD"
echo ""
echo "Results will be saved to: $LOG_DIR"
echo "Ray workers: $ROLLOUT_PARALLELISM"
if [ "$USE_MEMORY" = true ]; then
  echo "Memory system enabled: $MEMORY_FILE (top-k=$MEMORY_TOP_K, retrieval=$MEMORY_RETRIEVAL)"
  if [ -n "$TOPICK_ARTIFACT_DIR" ]; then
    echo "TopicK artifacts: $TOPICK_ARTIFACT_DIR"
  fi
  if [ "$MEMORY_RETRIEVAL" = "memoryr1" ] && [ -n "$MEMORYR1_MODEL_PATH" ]; then
    echo "MemoryR1 selector: $MEMORYR1_MODEL_PATH (base=$MEMORYR1_BASE_MODEL, candidates=$MEMORYR1_CANDIDATE_NUM, gpus=$MEMORYR1_NUM_GPUS)"
  fi
  if [ "$MEMORY_RETRIEVAL" = "memento" ] && [ -n "$MEMENTO_MODEL_PATH" ]; then
    echo "Memento retriever: $MEMENTO_MODEL_PATH (encoder=$MEMENTO_ENCODER_NAME, candidates=$MEMENTO_CANDIDATE_NUM)"
  fi
  if [ "$MEMORY_RETRIEVAL" = "memrl" ]; then
    echo "MemRL: phase=$MEMRL_PHASE α=$MEMRL_ALPHA γ=$MEMRL_GAMMA ε=$MEMRL_EPSILON w_sim=$MEMRL_WEIGHT_SIM w_q=$MEMRL_WEIGHT_Q candidates=$MEMRL_CANDIDATE_NUM"
  fi
fi

# Create log directory if it doesn't exist
mkdir -p "$LOG_DIR"

# Run the experiment
eval $CMD
