"""
LLM Client for interacting with OpenAI-compatible APIs
"""

import sys
import openai
from pathlib import Path
from typing import Optional, Dict, Any
from . import config
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cost_tracker import cost_tracker as _ct


class LLMClient:
    """Client for making LLM API calls."""
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.7
    ):
        """
        Initialize LLM client.
        
        Args:
            api_key: OpenAI API key (defaults to config)
            base_url: OpenAI base URL (defaults to config)
            model: Model name (defaults to config.INTENT_MODEL)
            temperature: Sampling temperature
        """
        self.api_key = api_key or config.OPENAI_API_KEY
        self.base_url = base_url or config.OPENAI_BASE_URL
        self.model = model or config.INTENT_MODEL
        self.temperature = temperature
        
        # Initialize OpenAI client
        self.client = openai.OpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )
    
    def generate(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> str:
        """
        Generate text using the LLM.
        
        Args:
            prompt: The prompt to send to the LLM
            model: Model to use (overrides default)
            temperature: Temperature for sampling (overrides default)
            max_tokens: Maximum tokens to generate
            **kwargs: Additional arguments to pass to the API
            
        Returns:
            Generated text
        """
        model = model or self.model
        temperature = temperature if temperature is not None else self.temperature
        
        messages = [{"role": "user", "content": prompt}]
        
        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs
            )
            _ct.log_call("query_gen", model,
                         response.usage.prompt_tokens, response.usage.completion_tokens)
            return response.choices[0].message.content.strip()

        except Exception as e:
            print(f"Error calling LLM API: {str(e)}")
            raise

    def generate_with_system(
        self,
        system_prompt: str,
        user_prompt: str,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> str:
        """
        Generate text using system and user prompts.
        
        Args:
            system_prompt: System prompt
            user_prompt: User prompt
            model: Model to use (overrides default)
            temperature: Temperature for sampling (overrides default)
            max_tokens: Maximum tokens to generate
            **kwargs: Additional arguments to pass to the API
            
        Returns:
            Generated text
        """
        model = model or self.model
        temperature = temperature if temperature is not None else self.temperature
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs
            )
            _ct.log_call("query_gen", model,
                         response.usage.prompt_tokens, response.usage.completion_tokens)
            return response.choices[0].message.content.strip()

        except Exception as e:
            print(f"Error calling LLM API: {str(e)}")
            raise

