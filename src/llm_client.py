"""Unified client for OpenAI, Anthropic, Mistral, and Ollama LLM providers."""

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional
from urllib import error as urllib_error
from urllib import request as urllib_request
import json

import yaml
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    """Response from an LLM API call."""

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""
    provider: str = ""
    latency: float = 0.0


@dataclass
class LLMClient:
    """Unified LLM client supporting OpenAI, Anthropic, Mistral, and Ollama.

    Initializes from config.yaml and routes requests to the appropriate SDK.
    """

    provider: str = "anthropic"
    model: Optional[str] = None
    temperature: float = 0.0
    max_tokens: int = 4096
    max_retries: int = 3
    retry_delay: float = 1.0
    _config: Dict[str, Any] = field(default_factory=dict, repr=False)
    _client: Any = field(default=None, repr=False, init=False)

    def __post_init__(self):
        if not self._config:
            self._config = _load_config()

        provider_cfg = self._config.get("providers", {}).get(self.provider, {})
        if not provider_cfg:
            raise ValueError(
                f"Unknown provider '{self.provider}'. "
                f"Available: {list(self._config.get('providers', {}).keys())}"
            )

        self.model = self.model or provider_cfg.get("model")
        self.temperature = provider_cfg.get("temperature", self.temperature)
        self.max_tokens = provider_cfg.get("max_tokens", self.max_tokens)

        processing_cfg = self._config.get("processing", {})
        self.max_retries = processing_cfg.get("max_retries", self.max_retries)
        self.retry_delay = processing_cfg.get("retry_delay_seconds", self.retry_delay)

        if self.provider == "ollama":
            self._client = self._init_client(api_key=None)
            return

        api_key = os.environ.get(provider_cfg.get("api_key_env", ""))
        if not api_key:
            raise ValueError(
                f"API key not found. Set the {provider_cfg.get('api_key_env', '???')} "
                f"environment variable."
            )
        self._client = self._init_client(api_key=api_key)

    def _init_client(self, api_key: Optional[str]) -> Any:
        """Initialize the provider-specific SDK client."""
        if self.provider == "openai":
            from openai import OpenAI
            return OpenAI(api_key=api_key)
        elif self.provider == "anthropic":
            import anthropic
            return anthropic.Anthropic(api_key=api_key)
        elif self.provider == "mistral":
            from mistralai import Mistral
            return Mistral(api_key=api_key)
        elif self.provider == "ollama":
            provider_cfg = self._config.get("providers", {}).get("ollama", {})
            base_url = os.environ.get(
                "OLLAMA_BASE_URL", provider_cfg.get("base_url", "http://localhost:11434")
            )
            return str(base_url).rstrip("/")
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")

    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Send a prompt to the configured LLM and return the response.

        Handles retries with exponential backoff on transient errors.

        Args:
            system_prompt: System message defining the LLM's role.
            user_prompt: User message with the transformation request.

        Returns:
            LLMResponse with the text and token usage metadata.
        """
        last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                start = time.time()
                response = self._call_provider(system_prompt, user_prompt)
                response.latency = time.time() - start
                return response
            except Exception as e:
                last_error = e
                if attempt < self.max_retries:
                    delay = self.retry_delay * (2 ** attempt)
                    logger.warning(
                        "LLM call failed (attempt %d/%d): %s. Retrying in %.1fs...",
                        attempt + 1,
                        self.max_retries + 1,
                        str(e),
                        delay,
                    )
                    time.sleep(delay)

        raise RuntimeError(
            f"LLM call failed after {self.max_retries + 1} attempts: {last_error}"
        ) from last_error

    def _call_provider(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Route to the appropriate provider SDK."""
        if self.provider == "openai":
            return self._call_openai(system_prompt, user_prompt)
        elif self.provider == "anthropic":
            return self._call_anthropic(system_prompt, user_prompt)
        elif self.provider == "mistral":
            return self._call_mistral(system_prompt, user_prompt)
        elif self.provider == "ollama":
            return self._call_ollama(system_prompt, user_prompt)
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")

    def _call_openai(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Call OpenAI's chat completions API."""
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            response_format={"type": "json_object"},
        )
        choice = response.choices[0]
        usage = response.usage
        return LLMResponse(
            text=choice.message.content,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            model=self.model or "",
            provider=self.provider,
        )

    def _call_anthropic(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Call Anthropic's messages API."""
        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
            temperature=self.temperature,
        )
        text = response.content[0].text
        usage = response.usage
        return LLMResponse(
            text=text,
            input_tokens=usage.input_tokens if usage else 0,
            output_tokens=usage.output_tokens if usage else 0,
            model=self.model or "",
            provider=self.provider,
        )

    def _call_mistral(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Call Mistral's chat API."""
        response = self._client.chat.complete(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        choice = response.choices[0]
        usage = response.usage
        return LLMResponse(
            text=choice.message.content,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            model=self.model or "",
            provider=self.provider,
        )

    def _call_ollama(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Call Ollama's local chat API."""
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib_request.Request(
            url=f"{self._client}/api/chat",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib_request.urlopen(req, timeout=120) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib_error.URLError as e:
            raise RuntimeError(f"Ollama request failed: {e}") from e

        message = body.get("message", {}) if isinstance(body, dict) else {}
        text = message.get("content", "")
        return LLMResponse(
            text=text,
            input_tokens=int(body.get("prompt_eval_count", 0) or 0),
            output_tokens=int(body.get("eval_count", 0) or 0),
            model=self.model or "",
            provider=self.provider,
        )


def _load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file."""
    path = _find_config(config_path)
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _find_config(config_path: str) -> str:
    """Search for config.yaml starting from CWD and walking up."""
    from pathlib import Path

    # Try the path as-is
    if os.path.isfile(config_path):
        return config_path

    # Walk up from CWD
    current = Path.cwd()
    while True:
        candidate = current / config_path
        if candidate.is_file():
            return str(candidate)
        parent = current.parent
        if parent == current:
            break
        current = parent

    raise FileNotFoundError(
        f"Config file '{config_path}' not found. "
        f"Searched from {Path.cwd()} upwards."
    )
