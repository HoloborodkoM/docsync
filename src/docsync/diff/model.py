from __future__ import annotations
from dataclasses import dataclass, field
from ..parsing import Entity, SkipFile

@dataclass
class FileVersion:
    old_path: str | None
    new_path: str | None
    old_source: bytes | None
    new_source: bytes | None

@dataclass
class EntityChange:
    event: str
    old: Entity | None
    new: Entity | None
    change_class: str | None = None
    sigma: int = 0
    trees_equal: bool = False
    similarity: float | None = None
    reasons: list[str] = field(default_factory=list)

    @property
    def qualname(self) -> str:
        return (self.new or self.old).qualname

    @property
    def kind(self) -> str:
        return (self.new or self.old).kind

@dataclass
class DiffResult:
    changes: list[EntityChange] = field(default_factory=list)
    skipped: list[SkipFile] = field(default_factory=list)

    def by_event(self, event: str) -> list[EntityChange]:
        return [c for c in self.changes if c.event == event]