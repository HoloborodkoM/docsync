from __future__ import annotations

from .symbols import documented_params, text_symbols
from .verifier import known

def parameter_agreement(text: str, signature: list[str]) -> float | None:
    documented = documented_params(text)
    if not documented:
        return None
    return len(set(documented) & set(signature)) / len(set(documented))

def hallucination_rate(text: str, code_symbols: set[str]) -> float | None:
    symbols = text_symbols(text)
    if not symbols:
        return None
    return sum(1 for s in symbols if not known(s, code_symbols)) / len(symbols)