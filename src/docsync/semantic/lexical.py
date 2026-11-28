from __future__ import annotations

import builtins
import keyword
import re

from ..parsing import Entity

IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
IGNORED = frozenset(keyword.kwlist) | frozenset(dir(builtins)) | {"self", "cls"}

def interface(entity: Entity) -> set[str]:
    return ({entity.name} | set(entity.param_names)) - IGNORED

def mentioned(text: str) -> set[str]:
    return set(IDENT.findall(text or ""))

def lexical_sign(old: Entity, new: Entity, fragment_text: str) -> tuple[int, list[str]]:
    words = mentioned(fragment_text)
    reasons = []
    stale = sorted((interface(old) - interface(new)) & words)
    if stale:
        reasons.append("stale reference: " + ", ".join(f"`{t}`" for t in stale))
    documented = (set(old.param_names) - IGNORED) & words
    missing = sorted((set(new.param_names) - set(old.param_names) - IGNORED) - words)
    if documented and missing:
        reasons.append("parameter list incomplete: " + ", ".join(f"`{t}`" for t in missing))
    return (1 if reasons else 0), reasons