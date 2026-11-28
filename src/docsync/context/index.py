from __future__ import annotations

import hashlib
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..links import Graph
from ..parsing import Entity
from ..progress import Ticker, stage
from ..semantic.encoder import Encoder

CODE = "code"
COMMIT = "commit"
TEXT_KINDS = ("docstring", "readme_section", "api_endpoint", COMMIT)

@dataclass
class Entry:
    key: str
    kind: str
    ref: str
    path: str
    title: str
    text: str
    hash: str

@dataclass
class Hit:
    entry: Entry
    score: float


def digest(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()

def code_entries(entities: list[Entity]) -> list[Entry]:
    return [Entry(f"code:{e.qualname}", CODE, e.qualname, e.path, e.signature or e.qualname, e.code_text,
                  e.fingerprint) for e in entities if e.kind in ("function", "class") and e.code_text]

def fragment_entries(graph: Graph) -> list[Entry]:
    return [Entry(f"doc:{f.id}", f.kind, f.id, f.path, f.title, f.text, digest(f.text))
            for f in graph.fragments.values() if f.text.strip()]

def commit_entries(commits: list[tuple[str, str]]) -> list[Entry]:
    return [Entry(f"commit:{sha}", COMMIT, sha, "", message.splitlines()[0] if message else sha, message,
                  digest(message)) for sha, message in commits if message.strip()]

class ContextIndex:
    def __init__(self, path: str | Path, encoder: Encoder):
        from qdrant_client import QdrantClient
        self.encoder = encoder
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.client = QdrantClient(path=str(self.path))
        self.collection = "docsync_" + digest(encoder.model_id)[:10]
        self.dimension: int | None = None

    def vector(self, entry: Entry) -> np.ndarray | None:
        if entry.kind == CODE:
            return self.encoder.code(entry.text)
        return self.encoder.text(entry.text)

    def _ensure(self, size: int) -> None:
        from qdrant_client import models

        if self.client.collection_exists(self.collection):
            info = self.client.get_collection(self.collection)
            if info.config.params.vectors.size == size:
                self.dimension = size
                return
            self.client.delete_collection(self.collection)
        self.client.create_collection(self.collection, vectors_config=models.VectorParams(
            size=size, distance=models.Distance.COSINE))
        self.dimension = size

    def existing(self) -> dict[str, str]:
        if not self.client.collection_exists(self.collection):
            return {}
        found, offset = {}, None
        while True:
            points, offset = self.client.scroll(self.collection, limit=1000, offset=offset, with_payload=True)
            found.update({p.payload["key"]: p.payload["hash"] for p in points})
            if offset is None:
                return found

    def sync(self, entries: list[Entry], log=None) -> dict[str, int]:
        from qdrant_client import models
        wanted = {e.key: e for e in entries}
        current = self.existing()
        todo = [e for e in wanted.values() if current.get(e.key) != e.hash]
        removed = [k for k in current if k not in wanted]
        points = []
        stage(f"context index: {len(todo)} new or changed of {len(wanted)} entries, {len(removed)} removed")
        ticker = Ticker("index entries", total=len(todo))
        for entry in todo:
            vec = self.vector(entry)
            ticker.tick()
            if vec is None:
                continue
            if self.dimension is None:
                self._ensure(len(vec))
            points.append(models.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, entry.key)),
                                             vector=vec.astype(float).tolist(), payload=asdict(entry)))
        ticker.done()
        if points:
            for start in range(0, len(points), 256):
                self.client.upsert(self.collection, points=points[start:start + 256])
        if removed and self.client.collection_exists(self.collection):
            ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, k)) for k in removed]
            self.client.delete(self.collection, points_selector=models.PointIdsList(points=ids))
        return {"entries": len(wanted), "updated": len(points), "removed": len(removed),
                "unchanged": len(wanted) - len(todo)}

    def search(self, vector: np.ndarray | None, limit: int, kinds: tuple[str, ...] | None = None,
               path: str | None = None) -> list[Hit]:
        from qdrant_client import models
        if vector is None or not self.client.collection_exists(self.collection):
            return []
        must = []
        if kinds:
            must.append(models.FieldCondition(key="kind", match=models.MatchAny(any=list(kinds))))
        if path:
            must.append(models.FieldCondition(key="path", match=models.MatchValue(value=path)))
        result = self.client.query_points(self.collection, query=vector.astype(float).tolist(), limit=limit,
                                          query_filter=models.Filter(must=must) if must else None,
                                          with_payload=True)
        return [Hit(Entry(**p.payload), float(p.score)) for p in result.points]

    def close(self) -> None:
        self.client.close()