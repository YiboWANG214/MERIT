"""Snowflake Cortex (OpenAI-compatible) defaults. Secrets: set SNOWFLAKE_PAT in the environment."""

import os

model_config = {
    "cortex": {
        "api_key": os.environ.get("SNOWFLAKE_PAT", ""),
        "base_url": os.environ.get("CORTEX_BASE_URL", "https://snowhouse.snowflakecomputing.com/api/v2/cortex/v1")
    }
}
