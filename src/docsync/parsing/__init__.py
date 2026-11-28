from __future__ import annotations

import fnmatch
import logging
from pathlib import Path

from . import python_adapter  # noqa: F401
from .base import LanguageAdapter, get_adapter, to_posix
from .cache import ParseCache, repo_cache
from .model import Entity, Param, SkipFile

log = logging.getLogger("docsync.parsing")

def matches(path: str, patterns: list[str]) -> bool:
    for pattern in patterns:
        if fnmatch.fnmatch(path, pattern) or fnmatch.fnmatch("/" + path, "*/" + pattern):
            return True
        if pattern.startswith("**/") and fnmatch.fnmatch(path, pattern[3:]):
            return True
        if "/**/" in pattern and fnmatch.fnmatch(path, pattern.replace("/**/", "/")):
            return True
    return False

def parse_repository(repo_root: str | Path, config: dict,
                     cache: ParseCache | None = None) -> tuple[list[Entity], list[SkipFile]]:
    root = Path(repo_root)
    adapter = get_adapter(config.get("language", "python"))
    include, exclude = config["files"]["include"], config["files"]["exclude"]
    entities, skipped = [], []
    for file in sorted(root.rglob("*")):
        if not file.is_file() or file.suffix not in adapter.extensions:
            continue
        rel = to_posix(str(file.relative_to(root)))
        if not matches(rel, include) or matches(rel, exclude):
            continue
        try:
            data = file.read_bytes()
            entities.extend(cache.parse(adapter, data, rel) if cache else adapter.parse_source(data, rel))
        except SkipFile as err:
            log.warning(str(err))
            skipped.append(err)
    if cache is not None:
        cache.save()
    return entities, skipped