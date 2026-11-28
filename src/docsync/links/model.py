from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

DOCSTRING = "docstring"
README = "readme_section"
API = "api_endpoint"

DOCUMENTS = "documents"
SPECIFIES = "specifies"
DESCRIBES = "describes"

@dataclass
class Fragment:
    id: str
    kind: str
    path: str
    title: str
    text: str
    start_line: int
    end_line: int
    entity: str | None = None
    level: int = 0
    method: str | None = None
    route: str | None = None
    operation_id: str | None = None
    code_spans: list[str] = field(default_factory=list)

@dataclass
class CodeNode:

    qualname: str
    kind: str
    path: str
    name: str

@dataclass
class Edge:
    type: str
    fragment: str
    entity: str
    weight: float | None
    basis: str

@dataclass
class Graph:
    fragments: dict[str, Fragment] = field(default_factory=dict)
    entities: dict[str, CodeNode] = field(default_factory=dict)
    edges: list[Edge] = field(default_factory=list)
    file_hashes: dict[str, str] = field(default_factory=dict)
    scores: dict[str, float] = field(default_factory=dict)

    def edges_to(self, qualname: str) -> list[Edge]:
        return [e for e in self.edges if e.entity == qualname]

    def edges_from(self, fragment_id: str) -> list[Edge]:
        return [e for e in self.edges if e.fragment == fragment_id]

    def fragments_of(self, qualname: str) -> list[Fragment]:
        return [self.fragments[e.fragment] for e in self.edges_to(qualname)]

    def to_dict(self) -> dict:
        return {"fragments": [asdict(f) for f in self.fragments.values()],

                "entities": [asdict(n) for n in self.entities.values()],
                "edges": [asdict(e) for e in self.edges],
                "file_hashes": self.file_hashes, "scores": self.scores}

    @classmethod
    def from_dict(cls, data: dict) -> Graph:
        return cls(fragments={f["id"]: Fragment(**f) for f in data["fragments"]},
                   entities={n["qualname"]: CodeNode(**n) for n in data["entities"]},
                   edges=[Edge(**e) for e in data["edges"]],
                   file_hashes=data.get("file_hashes", {}), scores=data.get("scores", {}))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Graph | None:
        if not Path(path).is_file():
            return None
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))