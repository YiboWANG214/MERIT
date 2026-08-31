import os

model_config = {
    "openai": {
        # Set via environment: OPENAI_API_KEY / OPENAI_BASE_URL
        "api_key": os.environ.get("OPENAI_API_KEY", ""),
        "base_url": os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        "embedding_model": "text-embedding-3-small",
    },
}