"""Ollama client for the Homework 7 workflow."""
import os
import requests

OLLAMA_URL = os.getenv('OLLAMA_URL', 'http://homework7-ollama:11434/api/chat')


class LLMClient:
    def __init__(self, ollama_url: str = OLLAMA_URL):
        if not isinstance(ollama_url, str):
            raise TypeError('ollama_url must be a string.')
        if not ollama_url.strip():
            raise ValueError('ollama_url must not be empty.')
        
        self.ollama_url = ollama_url.strip()

    def call_llm(self, request: dict) -> str:
        if not isinstance(request, dict):
            raise TypeError('request must be a dictionary.')
        
        required_fields = {
            'model_name', 'temperature', 'seed', 'system_prompt',
            'user_prompt', 'output_schema',
        }

        if set(request.keys()) != required_fields:
            raise ValueError(f'Request must contain exactly these fields: {sorted(required_fields)}')
        
        model_name = request['model_name']
        temperature = request['temperature']
        seed = request['seed']
        system_prompt = request['system_prompt']
        user_prompt = request['user_prompt']

        if not isinstance(model_name, str):
            raise TypeError('model_name must be a string.')
        if not model_name.strip():
            raise ValueError('model_name must contain at least one non-whitespace character.')
        if temperature is not None and (isinstance(temperature, bool) or not isinstance(temperature, int)):
            raise TypeError('temperature must be an integer or None.')
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise TypeError('seed must be an integer or None.')
        if not isinstance(system_prompt, str):
            raise TypeError('system_prompt must be a string.')
        if not system_prompt.strip():
            raise ValueError('system_prompt must contain at least one non-whitespace character.')
        if not isinstance(user_prompt, str):
            raise TypeError('user_prompt must be a string.')
        if not user_prompt.strip():
            raise ValueError('user_prompt must contain at least one non-whitespace character.')
        if temperature is None:
            temperature = 0
        if seed is None:
            seed = 42

        payload = {
            'model': model_name,
            'stream': False,
            'format': request['output_schema'],
            'options': {'temperature': temperature, 'seed': seed},
            'messages': [
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': user_prompt},
            ],
        }
        try:
            response = requests.post(self.ollama_url, json=payload, timeout=180)
            response.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(f'Unable to call Ollama at {self.ollama_url}: {exc}') from exc
        try:
            content = response.json()['message']['content']
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError('Unexpected Ollama response structure.') from exc
        if not isinstance(content, str) or not content.strip():
            raise ValueError('Ollama returned an empty response.')
        return content
