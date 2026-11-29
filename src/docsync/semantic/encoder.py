from __future__ import annotations

import hashlib
import re
import sqlite3
import time
from pathlib import Path

import numpy as np

from .normalize import code_chunks, text_chunks
from ..progress import Ticker, stage

WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]")
SPLIT = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|_")

class VectorCache:
    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path else None
        self._db = None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(self.path)
            self._db.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, data BLOB)")

    def get(self, keys: list[str]) -> dict[str, np.ndarray]:
        if self._db is None or not keys:
            return {}
        found = {}
        for start in range(0, len(keys), 500):
            part = keys[start:start + 500]
            marks = ",".join("?" * len(part))
            for key, data in self._db.execute(f"SELECT key, data FROM vectors WHERE key IN ({marks})", part):
                found[key] = np.frombuffer(data, dtype=np.float32)
        return found

    def put(self, items: dict[str, np.ndarray]) -> None:
        if self._db is None or not items:
            return
        rows = [(k, v.astype(np.float32).tobytes()) for k, v in items.items()]
        self._db.executemany("INSERT OR REPLACE INTO vectors (key, data) VALUES (?, ?)", rows)
        self._db.commit()

    def close(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None

def unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 0 else vector

class Encoder:
    name = "encoder"
    revision: str | None = None

    def __init__(self, max_chars: int = 2000, cache: VectorCache | None = None):
        self.max_chars = max_chars
        self.cache = cache or VectorCache(None)
        self.calls = 0
        self.ticker = Ticker("new vectors encoded", vectors=True)

    @property
    def model_id(self) -> str:
        return f"{self.name}@{self.revision or 'default'}"

    def embed(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    def _key(self, kind: str, chunk: str) -> str:
        digest = hashlib.sha1(chunk.encode("utf-8")).hexdigest()
        return f"{self.model_id}|{kind}|{digest}"

    def chunk_vectors(self, chunks: list[str], kind: str) -> list[np.ndarray]:
        keys = [self._key(kind, c) for c in chunks]
        found = self.cache.get(sorted(set(keys)))
        missing = sorted({k: c for k, c in zip(keys, chunks) if k not in found}.items())
        if missing:
            vectors = self.embed([c for _, c in missing])
            self.calls += len(missing)
            self.ticker.tick(len(missing))
            new = {k: unit(np.asarray(v, dtype=np.float32)) for (k, _), v in zip(missing, vectors)}
            self.cache.put(new)
            found.update(new)
        return [found[k] for k in keys]

    def _mean(self, chunks: list[str], kind: str) -> np.ndarray | None:
        if not chunks:
            return None
        return unit(np.mean(self.chunk_vectors(chunks, kind), axis=0))

    def code(self, code_text: str) -> np.ndarray | None:
        return self._mean(code_chunks(code_text, self.max_chars), "code")

    def text(self, text: str) -> np.ndarray | None:
        return self._mean(text_chunks(text, self.max_chars), "text")

    def prefetch(self, codes: list[str], texts: list[str], batch: int = 32, log=None) -> None:
        jobs = [(c, "code") for code in codes for c in code_chunks(code, self.max_chars)]
        jobs += [(c, "text") for text in texts for c in text_chunks(text, self.max_chars)]
        unique = sorted({self._key(kind, c): (c, kind) for c, kind in jobs}.items())
        known = set(self.cache.get([k for k, _ in unique]))
        todo = [(k, c, kind) for k, (c, kind) in unique if k not in known]
        stage(f"vectors: {len(unique) - len(todo)} cached, {len(todo)} to encode")
        ticker = Ticker("encoding vectors", total=len(todo), show_vectors=False)
        for start in range(0, len(todo), batch):
            part = todo[start:start + batch]
            for kind in ("code", "text"):
                chunks = [c for _, c, k in part if k == kind]
                if chunks:
                    self.chunk_vectors(chunks, kind)
            ticker.tick(len(part))
        ticker.done()

class HashEncoder(Encoder):
    name = "hash"
    revision = "v1"

    def __init__(self, dim: int = 512, **kwargs):
        super().__init__(**kwargs)
        self.dim = dim

    @staticmethod
    def tokens(text: str) -> list[str]:
        result = []
        for word in WORD.findall(text):
            result.append(word.lower())
            parts = [p.lower() for p in SPLIT.split(word) if p]
            if len(parts) > 1:
                result.extend(parts)
        return result

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in self.tokens(text):
                h = int.from_bytes(hashlib.md5(token.encode("utf-8")).digest()[:8], "little")
                out[row, h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return out

class SentenceEncoder(Encoder):
    def __init__(self, name: str, revision: str | None = None, device: str = "cpu",
                 max_tokens: int = 1024, batch_size: int = 8, code_revision: str | None = None, **kwargs):
        super().__init__(**kwargs)
        self.name = name
        self.revision = revision
        self.code_revision = code_revision
        self.device = device
        self.max_tokens = max_tokens
        self.batch_size = batch_size
        self._model = None

    @property
    def model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as err:
                raise SystemExit("sentence-transformers is not installed: pip install -e \".[ml]\"") from err
            pinned = {"code_revision": self.code_revision} if self.code_revision else {}
            stage(f"loading encoder {self.name} on {self.device} ...")
            started = time.perf_counter()
            self._model = SentenceTransformer(self.name, revision=self.revision, device=self.device,
                                              trust_remote_code=True, model_kwargs=pinned or None,
                                              config_kwargs=pinned or None)
            self._model.max_seq_length = self.max_tokens
            stage(f"encoder loaded in {time.perf_counter() - started:.0f} s")
        return self._model

    @property
    def dimension(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    def embed(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False)

def make_encoder(config: dict, root: str | Path = ".", name: str | None = None,
                 revision: str | None = None, cache: str | Path | bool | None = None) -> Encoder:
    settings = config["models"]["encoder"]
    name = name or settings["name"]
    if revision is None and name == settings["name"]:
        revision = settings.get("revision")
    default = Path(root) / settings.get("cache", ".docsync/cache/vectors.sqlite")
    store = VectorCache(None if cache is False else (default if cache is None else cache))
    max_chars = int(settings.get("max_chars", 2000))
    if name == "hash":
        return HashEncoder(max_chars=max_chars, cache=store)
    return SentenceEncoder(name, revision=revision, device=settings.get("device", "cpu"),
                           max_tokens=int(settings.get("max_tokens", 1024)),
                           batch_size=int(settings.get("batch_size", 8)),
                           code_revision=settings.get("code_revision") if name == settings["name"] else None,
                           max_chars=max_chars, cache=store)