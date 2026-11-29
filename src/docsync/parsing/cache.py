from __future__ import annotations

import hashlib
import importlib.metadata as md
import pickle
from pathlib import Path

from .model import Entity, SkipFile

FORMAT = 1

def _version() -> str:
    parts = [f"format={FORMAT}"]
    for package in ("docsync", "tree-sitter", "tree-sitter-python"):
        try:
            parts.append(f"{package}={md.version(package)}")
        except md.PackageNotFoundError:
            parts.append(f"{package}=none")
    return ";".join(parts)

class ParseCache:
    """Entities of a file keyed by its path and content hash (incremental update, 2.3.4)."""

    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path else None
        self.version = _version()
        self.items: dict[tuple[str, str], list[Entity] | SkipFile] = {}
        self.used: set[tuple[str, str]] = set()
        self.hits = 0
        self.misses = 0
        if self.path is not None and self.path.is_file():
            try:
                with open(self.path, "rb") as fh:
                    data = pickle.load(fh)
                if data.get("version") == self.version:
                    self.items = data["items"]
            except Exception:
                self.items = {}

    def parse(self, adapter, data: bytes, rel: str) -> list[Entity]:
        key = (rel, hashlib.sha1(data).hexdigest())
        self.used.add(key)
        found = self.items.get(key)
        if found is None:
            self.misses += 1
            try:
                found = adapter.parse_source(data, rel)
            except SkipFile as err:
                found = err
            self.items[key] = found
        else:
            self.hits += 1
        if isinstance(found, SkipFile):
            raise found
        return found

    def save(self) -> None:
        """Keeps only the files of the version parsed since the previous save, in memory and on disk."""
        keep = {k: v for k, v in self.items.items() if k in self.used}
        if self.path is not None and self.misses:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            with open(tmp, "wb") as fh:
                pickle.dump({"version": self.version, "items": keep}, fh, protocol=pickle.HIGHEST_PROTOCOL)
            tmp.replace(self.path)
        self.items, self.used, self.misses = keep, set(), 0

_shared: dict[Path, ParseCache] = {}

def repo_cache(repo: str | Path) -> ParseCache:
    path = Path(repo).resolve() / ".docsync" / "cache" / "entities.pickle"
    if path not in _shared:
        _shared[path] = ParseCache(path)
    return _shared[path]