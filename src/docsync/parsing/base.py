from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import PurePosixPath

from .model import Entity

class LanguageAdapter(ABC):
    name: str = ""
    extensions: tuple[str, ...] = ()

    @abstractmethod
    def parse_source(self, source: str | bytes, path: str) -> list[Entity]:
        ...

    @abstractmethod
    def module_qualname(self, path: str) -> str:
        ...

_REGISTRY: dict[str, type[LanguageAdapter]] = {}

def register(adapter_cls: type[LanguageAdapter]) -> type[LanguageAdapter]:
    _REGISTRY[adapter_cls.name] = adapter_cls
    return adapter_cls

def get_adapter(language: str) -> LanguageAdapter:
    if language not in _REGISTRY:
        raise ValueError(f"Language adapter '{language}' is not implemented. Available: {sorted(_REGISTRY)}")

    return _REGISTRY[language]()

def to_posix(path: str) -> str:
    return str(PurePosixPath(path.replace("\\", "/")))