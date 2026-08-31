"""
LLM agent implementation using the LLMProvider.
"""

from typing import Optional, List, Dict, Any
from .human_agent import Agent
from .llm_provider_azure import LLMProvider

class LLMAgent(Agent):
    """An agent that uses an LLM for responses."""
    
    def __init__(self, llm_provider: LLMProvider, model_id: str):
        """
        Initialize the LLM agent.
        
        Args:
            llm_provider: The LLM provider to use
            model_id: The model ID to use
        """
        self.llm_provider = llm_provider
        self.model_id = model_id
        
    def get_response(self, prompt: str, system_content: Optional[str] = None,
                      reasoning_effort: Optional[str] = None) -> str:
        """
        Get response from the LLM.
        
        Args:
            prompt: The current prompt/context
            system_content: System message (optional)
            reasoning_effort: Reasoning depth for reasoning models ("low", "medium", "high", etc.)
            
        Returns:
            str: LLM's response
        """
        return self.llm_provider.simple_completion(
            prompt=prompt,
            system_content=system_content or "You are a helpful assistant.",
            reasoning_effort=reasoning_effort,
        ) 
    
    def get_response_with_functions(self, messages: List[Dict], functions: List[Dict]) -> Any:
        """
        Get response with function calling capability.
        
        Args:
            messages: List of chat messages
            functions: List of function definitions (already in correct format)
            
        Returns:
            Response message object with potential tool_calls
        """
        try:
            # Debug: Print function format to understand the structure
            if functions and len(functions) > 0:
                print(f"DEBUG: First function structure: {functions[0]}")
            
            # Your functions from get_function_definitions() are already in the right format:
            # [{"type": "function", "function": {...}}, ...]
            # So we can use them directly as tools
            tools = functions  # They're already in the correct format!
            
            # Use the LLMProvider's chat_completion method with function calling
            # Don't specify temperature - let it use the model's default (1.0)
            response = self.llm_provider.chat_completion(
                messages=messages,
                tools=tools,
                tool_choice="auto",
            )
            
            # Debug: Print response structure
            print(f"DEBUG: Response type: {type(response)}")
            if hasattr(response, 'tool_calls'):
                print(f"DEBUG: Tool calls: {response.tool_calls}")
            if hasattr(response, 'content'):
                print(f"DEBUG: Response content: {response.content}")
            
            return response
            
        except Exception as e:
            print(f"Error in function calling: {e}")
            import traceback
            traceback.print_exc()
            
            # Create a mock response object that indicates failure
            class MockResponse:
                def __init__(self, error_msg):
                    self.content = f"Error: Function calling failed - {error_msg}"
                    self.tool_calls = None
                    
            return MockResponse(str(e))