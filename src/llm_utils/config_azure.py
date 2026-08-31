import os

model_config = {
    "azure_openai": {
        # Set via environment: AZURE_OPENAI_API_KEY / AZURE_OPENAI_ENDPOINT
        "api_key": os.environ.get("AZURE_OPENAI_API_KEY", ""),
        "endpoint": os.environ.get("AZURE_OPENAI_ENDPOINT", ""),
        "api_version": "2025-04-01-preview",
        "deployment_name": "gpt-5"
    }
}