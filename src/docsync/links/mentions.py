from __future__ import annotations

import re
from collections import defaultdict

from ..parsing import Entity
from .model import Fragment

IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*(?:\.py)?")
CAMEL = re.compile(r"^[A-Z][a-z0-9]+[A-Z]?\w*$")

def build_index(entities: list[Entity]) -> dict[str, set[str]]:
    index: dict[str, set[str]] = defaultdict(set)
    for e in entities:
        parts = e.qualname.split(".")
        for i in range(len(parts)):
            index[".".join(parts[i:])].add(e.qualname)
        if e.kind == "module":
            index[e.path].add(e.qualname)
            index[e.path.rsplit("/", 1)[-1]].add(e.qualname)
    return index

def _code_like(token: str, follow: str, kinds: dict[str, str], index: dict[str, set[str]]) -> bool:
    if "_" in token or "." in token or follow == "(":
        return True
    targets = index.get(token, set())
    return bool(targets) and all(kinds.get(q) == "class" for q in targets) and bool(CAMEL.match(token))

def _resolve(token: str, index: dict[str, set[str]], kinds: dict[str, str],
             in_code: bool) -> str | None:
    candidates = [token]
    if in_code and "." in token:

        candidates.append(token.rsplit(".", 1)[-1])
    for candidate in candidates:
        targets = index.get(candidate)
        if targets and len(targets) == 1:
            target = next(iter(targets))
            if kinds.get(target) == "module" and "." not in candidate:
                return None
            return target
    return None

def find_mentions(fragment: Fragment, index: dict[str, set[str]],
                  kinds: dict[str, str]) -> dict[str, str]:
    found: dict[str, str] = {}
    for span in fragment.code_spans:
        for m in IDENT.finditer(span):
            target = _resolve(m.group(0), index, kinds, in_code=True)
            if target and target not in found:
                found[target] = m.group(0)
    prose = fragment.text
    for span in fragment.code_spans:
        prose = prose.replace(span, " ")
    for m in IDENT.finditer(prose):
        token = m.group(0)
        follow = prose[m.end():m.end() + 1]
        if not _code_like(token, follow, kinds, index):
            continue
        target = _resolve(token, index, kinds, in_code=False)
        if target and target not in found:
            found[target] = token
    return found

def fragments_mentioning(fragments: list[Fragment], name: str) -> list[Fragment]:

    pattern = re.compile(rf"(?<!\w){re.escape(name)}(?!\w)")
    return [f for f in fragments if pattern.search(f.text)]