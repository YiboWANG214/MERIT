import os
import time
from typing import Dict, List, Optional, Union, Any
from openai import AzureOpenAI, OpenAI
from src.llm_utils.config_azure import model_config
from src.llm_utils.config_cortex import model_config as cortex_model_config
# from src.llm_utils.config_openai import model_config

class LLMProvider:
    """
    Centralized LLM provider that supports multiple LLM backends.
    
    Currently supported:
    - OpenAI (default)
    - Azure OpenAI
    """
    
    def __init__(
        self, 
        provider: str = "azure", 
        model_id: str = "",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        # Azure-specific parameters
        azure_endpoint: Optional[str] = None,
        api_version: Optional[str] = None,
        azure_deployment: Optional[str] = None,
        token_counter = None,
        max_retries: int = 5,
        retry_delay: float = 5.0
    ):
        """
        Initialize the LLM provider.
        
        Args:
            provider: The LLM provider to use ('openai' or 'azure')
            model_id: The model ID to use
            api_key: The API key for the provider
            base_url: The base URL for the provider (OpenAI only)
            azure_endpoint: The Azure OpenAI endpoint URL
            api_version: The Azure OpenAI API version (e.g., "2024-02-15-preview")
            azure_deployment: The Azure deployment name
            token_counter: Optional token counter instance to track token usage
            max_retries: Maximum number of retries for failed API calls
            retry_delay: Initial delay between retries in seconds
        """
        self.provider = provider.lower()
        self.model_id = model_id
        self.token_counter = token_counter
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        
        # Set up OpenAI config
        if self.provider == "openai":
            # Get configuration from parameters, config file, or environment variables
            self.api_key = (api_key or
                          model_config.get("openai", {}).get("api_key") or
                          os.getenv("OPENAI_API_KEY"))

            self.azure_endpoint = (azure_endpoint or
                                 base_url or
                                 model_config.get("openai", {}).get("base_url") or
                                 os.getenv("OPENAI_BASE_URL"))

            self.api_version = (api_version or
                              model_config.get("openai", {}).get("api_version") or
                              os.getenv("OPENAI_API_VERSION") or
                              "2024-02-15-preview")

            self.azure_deployment = (azure_deployment or
                                   model_config.get("openai", {}).get("deployment_name") or
                                   self.model_id)
            
            if not self.api_key:
                raise ValueError("OpenAI API key is required. Set it via parameter, config file, or AZURE_OPENAI_API_KEY environment variable.")
            
            if not self.azure_endpoint:
                raise ValueError("OpenAI endpoint is required. Set it via parameter, config file, or AZURE_OPENAI_ENDPOINT environment variable.")
            
            # Set up Azure OpenAI client
            self.client = OpenAI(
                api_key=self.api_key,
                base_url=self.azure_endpoint,
                default_headers={"api_version":self.api_version}

            )
            
            print(f"Using OpenAI model: {self.model_id} (deployment: {self.azure_deployment})")
            
            
        # Set up Azure OpenAI config
        elif self.provider == "azure":
            # Get configuration from parameters, config file, or environment variables
            # Support both standard and custom environment variable names
            self.api_key = (api_key or 
                          model_config.get("azure_openai", {}).get("api_key") or 
                          os.getenv("AZURE_OPENAI_API_KEY") or
                          os.getenv("AZURE_OPENAI_KEY"))  # Support your custom naming
            
            self.azure_endpoint = (azure_endpoint or 
                                 model_config.get("azure_openai", {}).get("endpoint") or 
                                 os.getenv("AZURE_OPENAI_ENDPOINT") or
                                 os.getenv("AZURE_OPENAI_BASE"))  # Support your custom naming
            
            self.api_version = (api_version or 
                              model_config.get("azure_openai", {}).get("api_version") or 
                              os.getenv("AZURE_OPENAI_API_VERSION") or 
                              "2024-02-15-preview")
            
            self.azure_deployment = (azure_deployment or 
                                   model_config.get("azure_openai", {}).get("deployment_name") or 
                                   os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME") or 
                                   self.model_id)
            
            if not self.api_key:
                raise ValueError("Azure OpenAI API key is required. Set it via parameter, config file, or AZURE_OPENAI_API_KEY environment variable.")
            
            if not self.azure_endpoint:
                raise ValueError("Azure OpenAI endpoint is required. Set it via parameter, config file, or AZURE_OPENAI_ENDPOINT environment variable.")
            
            # Set up Azure OpenAI client
            self.client = AzureOpenAI(
                api_key=self.api_key,
                azure_endpoint=self.azure_endpoint,
                api_version=self.api_version
            )
            
            print(f"Using Azure OpenAI model: {self.model_id} (deployment: {self.azure_deployment})")

        elif self.provider == "cortex":
            cfg = cortex_model_config.get("cortex", {})
            self.api_key = api_key or cfg.get("api_key") or os.getenv("SNOWFLAKE_PAT")
            base = base_url or cfg.get("base_url") or os.getenv("SNOWFLAKE_CORTEX_BASE_URL")
            self.azure_endpoint = (azure_endpoint or base or "").rstrip("/")
            self.azure_deployment = (
                azure_deployment or self.model_id or cfg.get("default_model") or "openai-gpt-5"
            )
            if not self.api_key:
                raise ValueError(
                    "Cortex API key required: set SNOWFLAKE_PAT or pass api_key (see config_cortex.py)."
                )
            if not self.azure_endpoint:
                raise ValueError(
                    "Cortex base URL required: set SNOWFLAKE_CORTEX_BASE_URL or pass base_url."
                )
            self.client = OpenAI(api_key=self.api_key, base_url=self.azure_endpoint)
            print(f"Using Snowflake Cortex model: {self.model_id} (chat model: {self.azure_deployment})")

        else:
            raise ValueError(
                f"Unsupported provider: {self.provider}. Supported providers: 'openai', 'azure', 'cortex'"
            )
    
    def get_client(self):
        """Get the underlying client for the current provider."""
        return self.client
    
    def _should_retry_error(self, error: Exception) -> bool:
        """Determine if an error should trigger a retry."""
        error_str = str(error).lower()
        return any(
            err in error_str
            for err in [
                "429",
                "503",
                "socket closed",
                "unavailable",
                "timeout",
                "rate limit",
            ]
        )

    @staticmethod
    def _ray_acquire_before_internal_retry() -> None:
        """Extra pacing before LLMProvider-internal retries (outer retry_api_call only runs once)."""
        try:
            from src.common.eval_react_utils import _ray_acquire_slot

            _ray_acquire_slot()
        except Exception:
            return

    @staticmethod
    def _ray_report_429(wait_s: float) -> None:
        try:
            from src.common.eval_react_utils import _ray_report_rate_limit

            _ray_report_rate_limit(float(wait_s))
        except Exception:
            return

    def _execute_with_retry(self, func, *args, **kwargs):
        """
        Execute a function with retry logic.
        
        Args:
            func: The function to execute
            *args: Positional arguments for the function
            **kwargs: Keyword arguments for the function
            
        Returns:
            The result of the function call
            
        Raises:
            Exception: If all retries fail
        """
        last_error = None
        current_delay = self.retry_delay

        for attempt in range(self.max_retries):
            # Outer retry_api_call acquires once per chat_completion; internal retries
            # would otherwise hammer the API (e.g. Snowflake Cortex 429). Pace retries.
            if attempt > 0:
                self._ray_acquire_before_internal_retry()
            try:
                return func(*args, **kwargs)
            except Exception as e:
                last_error = e
                if attempt < self.max_retries - 1:  # Don't sleep on the last attempt
                    print(f"Attempt {attempt + 1} failed with error: {e}")
                    if self._should_retry_error(e):
                        low = str(e).lower()
                        if "429" in low or "rate limit" in low:
                            self._ray_report_429(min(current_delay, 10.0))
                        print(f"Retrying in {current_delay} seconds...")
                        time.sleep(current_delay)
                        current_delay *= 1.5  # Exponential backoff
                    else:
                        # For non-retryable errors, fail immediately
                        raise e
                continue
        
        # If we get here, all retries failed
        raise Exception(f"All {self.max_retries} attempts failed. Last error: {last_error}")

    def chat_completion(
        self, 
        messages: List[Dict[str, str]], 
        temperature: Optional[float] = None,
        max_tokens: int = 4096,
        top_p: float = 1.0,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        stop: Optional[List[str]] = None,
        tools: Optional[List[Dict]] = None,
        tool_choice: Optional[Union[str, Dict]] = None,
        reasoning_effort: Optional[str] = None,
    ) -> Any:
        """
        Get a chat completion from the LLM provider with retry logic.
        
        Args:
            messages: A list of message objects with 'role' and 'content'
            temperature: The temperature for generation (None to use model default)
            max_tokens: The maximum number of tokens to generate
            top_p: The top-p value for sampling
            frequency_penalty: The frequency penalty
            presence_penalty: The presence penalty
            stop: A list of stop sequences
            tools: List of available functions/tools for function calling
            tool_choice: How the model should choose tools ("auto", "none", or specific tool)
            reasoning_effort: Reasoning depth for reasoning models ("low", "medium", "high", etc.)
            
        Returns:
            The full response object (to access tool_calls) or just text for backward compatibility
        """

        def _chat_completion_impl():
            if self.token_counter:
                for msg in messages:
                    if msg.get("role") == "user" and msg.get("content"):
                        self.token_counter.add_system_input(msg["content"])
            
            completion_kwargs = {
                "model": self.azure_deployment,
                "messages": messages,
            }
            
            if tools:
                completion_kwargs["tools"] = tools
                completion_kwargs["tool_choice"] = tool_choice or "auto"
            
            if max_tokens:
                if self.provider in ("azure", "cortex"):
                    completion_kwargs["max_completion_tokens"] = max_tokens
                else:
                    completion_kwargs["max_tokens"] = max_tokens
                
            if temperature is not None:
                completion_kwargs["temperature"] = temperature

            if reasoning_effort is not None:
                completion_kwargs["reasoning_effort"] = reasoning_effort
            
            response = self.client.chat.completions.create(**completion_kwargs)

            choice = response.choices[0]
            finish_reason = getattr(choice, 'finish_reason', None)
            response_content = choice.message.content

            if not response_content and finish_reason == 'length':
                print(f"WARNING: Response truncated (finish_reason='length') with "
                      f"max_completion_tokens={completion_kwargs.get('max_completion_tokens', completion_kwargs.get('max_tokens', 'N/A'))}. "
                      f"The model likely exhausted its token budget on internal reasoning.")

            if not response_content:
                usage = getattr(response, 'usage', None)
                print(f"WARNING: Empty response content. finish_reason={finish_reason}, "
                      f"usage={usage}")

            # Track token usage if a counter is provided
            if self.token_counter:
                if response_content:
                    self.token_counter.add_system_output(response_content)
            
            if tools:
                return choice.message
            return (response_content or "").strip()

        return self._execute_with_retry(_chat_completion_impl)

    def simple_completion(
        self,
        prompt: str,
        system_content: str = "You are a helpful assistant.",
        temperature: Optional[float] = None,
        max_tokens: int = 4096,
        top_p: float = 1.0,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        stop: Optional[List[str]] = None,
        reasoning_effort: Optional[str] = None,
    ) -> str:
        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": prompt}
        ]

        return self.chat_completion(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            stop=stop,
            reasoning_effort=reasoning_effort,
        )

    def chat_completion_with_functions(
        self,
        messages: List[Dict[str, str]],
        functions: List[Dict],
        temperature: Optional[float] = None,  # Make temperature optional
        max_tokens: int = 1000
    ) -> Any:
        """
        Convenience method for function calling that matches the expected interface.
        
        Args:
            messages: List of message objects
            functions: List of function definitions
            temperature: Generation temperature (None to use model default)
            max_tokens: Maximum tokens to generate
            
        Returns:
            Full response object with potential tool_calls
        """
        # Convert function definitions to tools format
        tools = [{"type": "function", "function": func["function"]} for func in functions]
        
        return self.chat_completion(
            messages=messages,
            tools=tools,
            tool_choice="auto",
            temperature=temperature,  # Pass through temperature (could be None)
            max_tokens=max_tokens
        )
