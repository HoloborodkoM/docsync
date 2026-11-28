from __future__ import annotations

import logging

log = logging.getLogger("docsync.context")

class TokenCounter:
    def __init__(self, tokenizer: str | None = None, revision: str | None = None, chars_per_token: float = 3.0):
        self.tokenizer_name = tokenizer
        self.revision = revision
        self.chars_per_token = chars_per_token
        self._tokenizer = None
        self.exact = False
        if tokenizer:
            try:
                from transformers import AutoTokenizer
                self._tokenizer = AutoTokenizer.from_pretrained(tokenizer, revision=revision)
                self.exact = True
            except Exception as err:
                reason = str(err).splitlines()[0][:120]
                log.warning("tokenizer %s is unavailable (%s); token counts are estimated", tokenizer, reason)

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._tokenizer is not None:
            return len(self._tokenizer.encode(text, add_special_tokens=False))
        return int(len(text) / self.chars_per_token) + 1

    @property
    def label(self) -> str:
        return self.tokenizer_name if self.exact else f"estimate ({self.chars_per_token} chars per token)"


def make_counter(config: dict) -> TokenCounter:
    settings = config["models"]["generator"]
    return TokenCounter(settings.get("tokenizer"), settings.get("tokenizer_revision"))