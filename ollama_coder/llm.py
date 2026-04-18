from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass


@dataclass(frozen=True)
class OllamaClient:
    host: str = "http://localhost:11434/v1"
    model: str = "qwen2.5-coder"
    temperature: float = 0.2
    top_p: float = 0.9
    repeat_penalty: float = 1.1
    timeout: float = 30.0

    def generate(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "response_format": {"type": "json_object"},
            "temperature": self.temperature,
            "top_p": self.top_p,
            "extra_body": {
                "temperature": self.temperature,
                "top_p": self.top_p,
                "repeat_penalty": self.repeat_penalty,
            },
        }
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            f"{self.host.rstrip('/')}/chat/completions",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(_http_error_message(exc)) from exc
        except socket.timeout as exc:
            raise RuntimeError(
                f"Ollama request timed out after {self.timeout:g}s for model {self.model!r}."
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Could not reach Ollama at {self.host}: {exc}") from exc

        try:
            text = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("Ollama response did not include chat content.") from exc

        if not isinstance(text, str):
            raise RuntimeError("Ollama chat content was not text.")
        return text


def _http_error_message(exc: urllib.error.HTTPError) -> str:
    details = exc.reason
    try:
        raw = exc.read().decode("utf-8")
    except Exception:
        raw = ""

    if raw:
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            details = raw
        else:
            details = body.get("error") or body.get("message") or raw

    return f"Ollama HTTP {exc.code}: {details}"
