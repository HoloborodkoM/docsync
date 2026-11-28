from __future__ import annotations

import re
from dataclasses import dataclass, field

from .symbols import documented_params, mentions, text_symbols

PATH_PARAM = re.compile(r"{(\w+)}")

@dataclass
class Check:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    symbols: list[str] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)
    documented: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return dict(self.__dict__)

def known(symbol: str, code_symbols: set[str]) -> bool:
    parts = symbol.split(".")
    return symbol in code_symbols or parts[-1] in code_symbols

def check_symbols(new_text: str, old_text: str, code_symbols: set[str], stale: set[str], result: Check) -> None:
    result.symbols = text_symbols(new_text)
    result.unknown = [s for s in result.symbols if not known(s, code_symbols)]
    for symbol in result.unknown:

        if not mentions(old_text, symbol.split(".")[-1]):
            result.errors.append(f"unknown symbol `{symbol}` is not defined in the code")
    for name in sorted(stale):
        if mentions(new_text, name):
            result.errors.append(f"text still mentions `{name}`, which was removed from the interface")

def same_text(a: str, b: str) -> bool:
    return " ".join((a or "").split()) == " ".join((b or "").split())

def check_required(new_text: str, required: set[str], result: Check) -> None:
    for name in sorted(required):
        if not mentions(new_text, name):
            result.errors.append(f"new parameter `{name}` is not described")

def verify_text(new_text: str, old_text: str, code_symbols: set[str], stale: set[str] | None = None,
                signature: list[str] | None = None, required: set[str] | None = None,
                edited: bool = False) -> Check:
    result = Check()
    if not (new_text or "").strip():
        result.errors.append("empty text")
        return result
    if same_text(new_text, old_text):
        if edited:
            result.warnings.append("the fragment was already updated in this change; no edit is needed")
        else:
            result.errors.append("the text is unchanged, although the code change requires an update")
    check_symbols(new_text, old_text, code_symbols, stale or set(), result)
    check_required(new_text, required or set(), result)
    if signature is not None:
        result.documented = documented_params(new_text)
        params = set(signature)
        for name in result.documented:
            if name not in params:
                result.errors.append(f"parameter `{name}` is documented but absent from the signature")
        if result.documented:
            for name in signature:

                if name not in result.documented:
                    result.warnings.append(f"parameter `{name}` is not documented")
    return result

def verify_api(fields: dict, old_text: str, code_symbols: set[str], route: str | None,
               handler_params: list[str] | None, stale: set[str] | None = None,
               required: set[str] | None = None) -> Check:
    result = Check()
    text = "\n".join(str(fields.get(k) or "") for k in ("summary", "description"))
    params = fields.get("parameters") or {}
    responses = fields.get("responses") or {}
    text += "\n" + "\n".join(str(v) for v in [*params.values(), *responses.values()])
    if not text.strip():
        result.errors.append("empty operation description")
        return result
    check_symbols(text, old_text, code_symbols, stale or set(), result)
    check_required(text + "\n" + "\n".join(params), required or set(), result)
    allowed = set(handler_params or []) | set(PATH_PARAM.findall(route or ""))
    result.documented = list(params)
    if handler_params is not None:
        for name in params:
            if name not in allowed:
                result.errors.append(f"parameter `{name}` does not exist in the handler or the path")
    for key in fields:
        if key not in ("summary", "description", "parameters", "responses"):
            result.errors.append(f"field `{key}` must not be changed")
    return result