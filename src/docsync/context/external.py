from __future__ import annotations

import importlib.util
from functools import lru_cache
from pathlib import Path

from ..parsing import SkipFile, get_adapter

MAX_BYTES = 2_000_000

def _module_file(parts: list[str]) -> tuple[Path, int] | None:
    try:
        spec = importlib.util.find_spec(parts[0])
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.origin or not spec.origin.endswith(".py"):
        return None
    current, used = Path(spec.origin), 1
    for part in parts[1:]:
        folder = current.parent
        if current.name != "__init__.py":
            break
        if (folder / part / "__init__.py").is_file():
            current, used = folder / part / "__init__.py", used + 1
        elif (folder / f"{part}.py").is_file():
            current, used = folder / f"{part}.py", used + 1
        else:
            break
    return current, used

@lru_cache(maxsize=512)
def external_doc(dotted: str, language: str = "python") -> str | None:
    parts = dotted.split(".")
    found = _module_file(parts)
    if found is None:
        return None
    path, used = found
    if path.stat().st_size > MAX_BYTES:
        return None
    rest = parts[used:]
    if not rest:
        return None
    try:
        entities = get_adapter(language).parse_source(path.read_bytes(), path.name)
    except SkipFile:
        return None
    suffix = "." + ".".join(rest)
    for e in entities:
        if e.kind in ("function", "class") and e.qualname.endswith(suffix) and e.docstring:
            return f"{e.signature}\n{e.docstring}"
    return None