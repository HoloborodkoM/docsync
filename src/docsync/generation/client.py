from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

RETRY_STATUS = (408, 429, 500, 502, 503, 504)

class GenerationError(RuntimeError):
    pass

@dataclass
class Completion:
    text: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    model: str
    provider: str | None = None

class ChatClient:
    def __init__(self, settings: dict):
        self.settings = settings
        self.base_url = settings["base_url"].rstrip("/")
        self.model = settings["model"]
        self.temperature = float(settings.get("temperature", 0))
        self.max_tokens = int(settings.get("max_tokens", 1024))
        self.timeout = float(settings.get("timeout", 120))
        self.retries = int(settings.get("retries", 3))

        self.price_in = float(settings.get("price_in") or 0)
        self.price_out = float(settings.get("price_out") or 0)

    def api_key(self) -> str | None:
        name = self.settings.get("api_key_env")
        key = os.environ.get(name) if name else None
        local = self.base_url.startswith(("http://localhost", "http://127.0.0.1"))
        if not key and not local:
            raise GenerationError(f"environment variable {name} with the API key is not set")
        return key

    def body(self, messages: list[dict]) -> dict:
        body = {"model": self.model, "messages": messages, "temperature": self.temperature,
                "max_tokens": self.max_tokens}
        if self.settings.get("seed") is not None:
            body["seed"] = int(self.settings["seed"])
        if self.settings.get("provider"):
            body["provider"] = self.settings["provider"]
        if self.settings.get("reasoning"):
            body["reasoning"] = self.settings["reasoning"]
        return body

    def _post(self, payload: bytes, headers: dict) -> dict:
        request = urllib.request.Request(f"{self.base_url}/chat/completions", data=payload, headers=headers)
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def complete(self, messages: list[dict]) -> Completion:
        headers = {"Content-Type": "application/json", "X-Title": "docsync"}
        key = self.api_key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        payload = json.dumps(self.body(messages)).encode("utf-8")
        started, delay = time.perf_counter(), 2.0

        for attempt in range(self.retries + 1):
            try:
                data = self._post(payload, headers)
                break
            except urllib.error.HTTPError as err:
                detail = err.read().decode("utf-8", errors="replace")[:300]
                if err.code not in RETRY_STATUS or attempt == self.retries:
                    raise GenerationError(f"HTTP {err.code} from {self.base_url}: {detail}") from err
            except (urllib.error.URLError, TimeoutError) as err:
                if attempt == self.retries:
                    raise GenerationError(f"cannot reach {self.base_url}: {err}") from err
            time.sleep(delay)
            delay *= 2
        if "error" in data:
            raise GenerationError(f"model error: {data['error']}")
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError) as err:
            raise GenerationError(f"unexpected response: {str(data)[:300]}") from err
        usage = data.get("usage") or {}
        return Completion(text, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0)),
                          round(time.perf_counter() - started, 3), data.get("model", self.model), data.get("provider"))

    def cost(self, completion: Completion) -> float:
        return (completion.prompt_tokens * self.price_in + completion.completion_tokens * self.price_out) / 1e6

def make_client(config: dict, role: str = "generator") -> ChatClient:
    return ChatClient(config["models"][role])