#!/bin/bash
set -e

# Dataset paths
DATA_PATH="/path/to/MERIT/data/bird-interact-lite/bird_interact_data300.jsonl"
OUTPUT_DATA_PATH="/path/to/MERIT/data/bird-interact-lite/bird_interact_data_7000_auto_diverse_llm.jsonl"

# Target size after augmentation
TARGET_TOTAL=7000

# RNG seed
SEED=13

# Categories to use as seeds for augmentation
AUGMENT_CATEGORIES="Query"     # e.g., "Query" or "Query,Management"

# Generation knobs
STATEMENT_TIMEOUT_MS=8000
MAX_ATTEMPTS=100000
MAX_ATTEMPTS_PER_ITEM=50

# DB settings (same style as provided)
DB_HOST="bird-interact-postgresql"
DB_PORT=5432
DB_USER="postgres"
DB_PASSWORD="123123"
ROOT_DB="postgres"

# How to interpret `selected_database`:
#   auto    : try dbname first, else schema under ROOT_DB
#   schema  : always treat selected_database as schema under ROOT_DB
#   database: always treat selected_database as a database name
RESOLUTION_MODE="auto"

# Logging
LOG_DIR="./outputs/data_augmentation_runs/"
mkdir -p "$LOG_DIR"

# Python script path
PY_SCRIPT="augment_auto_llm.py"

# ------------------------------
# Print config
# ------------------------------
TS="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${LOG_DIR}/augment_${TS}.log"

echo "============================================================"
echo "Auto-template Text2SQL augmentation (fixed config)"
echo "------------------------------------------------------------"
echo "DATA_PATH=$DATA_PATH"
echo "OUTPUT_DATA_PATH=$OUTPUT_DATA_PATH"
echo "TARGET_TOTAL=$TARGET_TOTAL"
echo "SEED=$SEED"
echo "AUGMENT_CATEGORIES=$AUGMENT_CATEGORIES"
echo "STATEMENT_TIMEOUT_MS=$STATEMENT_TIMEOUT_MS"
echo "MAX_ATTEMPTS=$MAX_ATTEMPTS"
echo "MAX_ATTEMPTS_PER_ITEM=$MAX_ATTEMPTS_PER_ITEM"
echo ""
echo "DB_HOST=$DB_HOST"
echo "DB_PORT=$DB_PORT"
echo "DB_USER=$DB_USER"
echo "ROOT_DB=$ROOT_DB"
echo "RESOLUTION_MODE=$RESOLUTION_MODE"
echo ""
echo "PY_SCRIPT=$PY_SCRIPT"
echo "LOG_FILE=$LOG_FILE"
echo "============================================================"

# ------------------------------
# Sanity checks
# ------------------------------
if [ ! -f "$DATA_PATH" ]; then
  echo "ERROR: DATA_PATH not found: $DATA_PATH" >&2
  exit 1
fi

if [ ! -f "$PY_SCRIPT" ]; then
  echo "ERROR: PY_SCRIPT not found: $PY_SCRIPT" >&2
  echo "Make sure you run this script from the directory containing augment_auto.py," >&2
  echo "or change PY_SCRIPT to the correct path." >&2
  exit 1
fi

# Optional dependency check (fail fast)
python - <<'PY'
import sys
try:
    import psycopg2  # noqa
    import sqlparse  # noqa
except Exception as e:
    print("Missing dependency:", e)
    sys.exit(1)
print("✓ Python deps OK (psycopg2, sqlparse)")
PY

# Export password for compatibility (optional, but convenient)
export PGPASSWORD="$DB_PASSWORD"

# ------------------------------
# Build command (same style as PPO script)
# ------------------------------
CMD="python -u $PY_SCRIPT"

CMD+=" --input $DATA_PATH"
CMD+=" --output $OUTPUT_DATA_PATH"
CMD+=" --target_total $TARGET_TOTAL"
CMD+=" --seed $SEED"

CMD+=" --db_host $DB_HOST"
CMD+=" --db_port $DB_PORT"
CMD+=" --db_user $DB_USER"
CMD+=" --db_password $DB_PASSWORD"
CMD+=" --root_db $ROOT_DB"
CMD+=" --resolution_mode $RESOLUTION_MODE"

CMD+=" --statement_timeout_ms $STATEMENT_TIMEOUT_MS"
CMD+=" --augment_categories $AUGMENT_CATEGORIES"
CMD+=" --max_attempts $MAX_ATTEMPTS"
CMD+=" --max_attempts_per_item $MAX_ATTEMPTS_PER_ITEM"

echo ""
echo "Running command:"
echo "$CMD"
echo ""

# ------------------------------
# Run + log (keep correct exit code with tee)
# ------------------------------
set +e
eval $CMD 2>&1 | tee "$LOG_FILE"
EXIT_CODE=${PIPESTATUS[0]}
set -e

if [ $EXIT_CODE -ne 0 ]; then
  echo "ERROR: augmentation failed (exit code=$EXIT_CODE). See log: $LOG_FILE" >&2
  exit $EXIT_CODE
fi

echo ""
echo "✓ Augmentation finished"
echo "Output dataset: $OUTPUT_DATA_PATH"
echo "Log file: $LOG_FILE"
