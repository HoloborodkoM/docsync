from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

class SkipFile(Exception):
    def __init__(self, path: str, reason: str):
        super().__init__(f"{path}: {reason}")
        self.path = path
        self.reason = reason

@dataclass
class Param:
    name: str
    kind: str = "regular"
    annotation: str | None = None
    default: str | None = None

@dataclass
class Entity:
    qualname: str
    name: str
    kind: str
    path: str
    start_line: int
    end_line: int
    start_byte: int
    end_byte: int
    parent: str | None = None

    is_method: bool = False
    signature: str = ""
    params: list[Param] = field(default_factory=list)
    returns: str | None = None
    docstring: str | None = None
    docstring_lines: tuple[int, int] | None = None
    code_text: str = ""
    tokens: tuple[tuple[str, str], ...] = ()

    @property
    def param_names(self) -> list[str]:
        names = [p.name for p in self.params]
        if self.is_method and names and names[0] in ("self", "cls"):
            names = names[1:]
        return names

    @property
    def fingerprint(self) -> str:
        raw = "\x1f".join(f"{t}\x1e{v}" for t, v in self.tokens)
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()