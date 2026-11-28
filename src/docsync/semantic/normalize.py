from __future__ import annotations

import re

from ..parsing import Entity, SkipFile, get_adapter

BLANK = re.compile(r"\n\s*\n")

def canonical(text: str) -> str:
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())

def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())

def _pack(pieces: list[str], max_chars: int, sep: str) -> list[str]:
    chunks, current = [], ""
    for piece in pieces:
        while len(piece) > max_chars:
            cut = piece.rfind("\n", 0, max_chars)
            cut = cut if cut > 0 else max_chars
            if current:
                chunks.append(current)
                current = ""
            chunks.append(piece[:cut])
            piece = piece[cut:].lstrip("\n")
        if current and len(current) + len(sep) + len(piece) > max_chars:
            chunks.append(current)
            current = piece
        else:
            current = f"{current}{sep}{piece}" if current else piece
    if current:
        chunks.append(current)
    return chunks

def code_blocks(code_text: str) -> list[str]:
    lines = [ln for ln in code_text.splitlines() if ln.strip()]
    if len(lines) < 2:
        return ["\n".join(lines)] if lines else []
    base = min(_indent(ln) for ln in lines[1:])
    blocks, current = [], [lines[0]]
    for line in lines[1:]:
        if _indent(line) <= base and current and len(current) > 1:
            blocks.append("\n".join(current))
            current = []
        current.append(line)
    blocks.append("\n".join(current))
    return blocks

def code_chunks(code_text: str, max_chars: int) -> list[str]:
    chunks = _pack(code_blocks(code_text), max_chars, "\n")
    return [c for c in (canonical(chunk) for chunk in chunks) if c]

def text_chunks(text: str, max_chars: int) -> list[str]:
    paragraphs = [p.strip() for p in BLANK.split(text or "") if p.strip()]
    return [c for c in _pack(paragraphs, max_chars, "\n\n") if c.strip()]

def snippet_entity(code: str, kind: str = "function", language: str = "python") -> Entity | None:
    try:
        entities = get_adapter(language).parse_source(code.encode("utf-8"), "snippet.py")
    except SkipFile:
        return None
    wanted = [e for e in entities if e.kind == kind] or [e for e in entities if e.kind != "module"]
    return wanted[0] if wanted else (entities[0] if entities else None)

def normalized_code(code: str, kind: str = "function", language: str = "python") -> tuple[str, str | None]:
    entity = snippet_entity(code, kind, language)
    if entity is None:
        return canonical(code), None
    return entity.code_text, entity.fingerprint