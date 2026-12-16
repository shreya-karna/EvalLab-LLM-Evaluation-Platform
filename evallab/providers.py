"""Small OpenAI-compatible chat-completions adapter using the Python standard library."""
from __future__ import annotations

import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class OpenAICompatibleChat:
    """Callable chat model adapter for OpenAI-compatible /chat/completions APIs.

    Pass an API key explicitly or set OPENAI_API_KEY. The key is only sent in
    the Authorization header and is never included in raised error messages.
    """

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 30.0,
        system_prompt: str = "You are a helpful assistant.",
    ) -> None:
        import os

        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.system_prompt = system_prompt
        if not self.model.strip():
            raise ValueError("model must not be empty")
        if not self.api_key:
            raise ValueError("Set OPENAI_API_KEY or pass api_key to use this provider")
        if self.timeout <= 0:
            raise ValueError("timeout must be positive")

    def __call__(self, prompt: str) -> str:
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        payload = json.dumps({
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0,
        }).encode("utf-8")
        request = Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            raise RuntimeError(f"model provider returned HTTP {exc.code}") from exc
        except URLError as exc:
            raise RuntimeError("could not reach model provider") from exc
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise RuntimeError("model provider returned invalid JSON") from exc

        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("model provider response is missing choices[0].message.content") from exc
        if not isinstance(content, str):
            raise RuntimeError("model provider returned non-text message content")
        return content
