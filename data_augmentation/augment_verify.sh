#!/bin/bash
set -e

# =============================================================================
# SCRIPT TO VERIFY EXECUTABILITY OF A JSONL DATASET (BASE + FOLLOW-UP SQL)
# =============================================================================

DATA_PATH="/path/to/MERIT/data/bird-interact-lite/bird_interact_data.jsonl"
FAILURES_OUT="./outputs/data_augmentation_runs/exec_failures_3000_llm.jsonl"

DB_HOST="bird-interact-postgresql"
DB_PORT=5432
DB_USER="postgres"
DB_PASSWORD="123123"
ROOT_DB="postgres"
RESOLUTION_MODE="auto"

STATEMENT_TIMEOUT_MS=8000

# Strict mode:
#   - false (default): SELECT wrapped with LIMIT 1 (fast)
#   - true            : SELECT wrapped with COUNT(*) (stricter, may timeout more)
STRICT_SELECT=false

mkdir -p "$(dirname "$FAILURES_OUT")"

CMD="python augment_verify.py"
CMD+=" --input $DATA_PATH"
CMD+=" --failures_out $FAILURES_OUT"
CMD+=" --db_host $DB_HOST"
CMD+=" --db_port $DB_PORT"
CMD+=" --db_user $DB_USER"
CMD+=" --db_password $DB_PASSWORD"
CMD+=" --root_db $ROOT_DB"
CMD+=" --resolution_mode $RESOLUTION_MODE"
CMD+=" --statement_timeout_ms $STATEMENT_TIMEOUT_MS"

if [ "$STRICT_SELECT" = true ]; then
  CMD+=" --strict_select"
fi

echo "Running:"
echo "$CMD"
echo ""

eval $CMD
