from __future__ import annotations

import builtins
import keyword
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..diff.git_source import git
from ..links import Fragment, Graph
from ..parsing import Entity, ParseCache, parse_repository
from ..semantic.encoder import Encoder, unit
from .deps import Dependencies, build_dependencies, call_sites
from .external import external_doc
from .index import CODE, ContextIndex
from .tokens import TokenCounter

PRIORITIES = {1: "dependencies", 2: "usages", 3: "same document", 4: "motivation", 5: "external API"}

@dataclass
class Workspace:
    root: Path
    entities: list[Entity]
    by_qual: dict[str, Entity]
    deps: Dependencies
    symbols: set[str]
    commits: list[tuple[str, str]] = field(default_factory=list)
    pr_text: str = ""
    language: str = "python"

@dataclass
class Block:
    priority: int
    key: str
    title: str
    text: str
    rank: float
    tokens: int = 0

    def render(self) -> str:
        return f"[{PRIORITIES[self.priority]}] {self.title}\n{self.text}"

def code_symbols(entities: list[Entity], deps: Dependencies) -> set[str]:
    names = set(keyword.kwlist) | set(dir(builtins)) | {"self", "cls"}
    for e in entities:
        names.add(e.name)
        names.update(e.qualname.split("."))
        names.update(p.name for p in e.params)
    for imports in deps.imports.values():
        names.update(imports)
        for target in imports.values():
            names.update(target.split("."))
    return names

def git_commits(repo: str | Path, base: str, head: str | None) -> list[tuple[str, str]]:
    if head is None:
        return []
    raw = git(repo, "log", "--format=%H%x1f%B%x1e", f"{base}..{head}").decode("utf-8", errors="replace")
    commits = []
    for record in raw.split("\x1e"):
        if "\x1f" in record:
            sha, message = record.strip().split("\x1f", 1)
            commits.append((sha, message.strip()))
    return commits

def open_workspace(root: str | Path, config: dict, commits: list[tuple[str, str]] | None = None,
                   pr_text: str = "", cache: ParseCache | None = None) -> Workspace:
    entities, _ = parse_repository(root, config, cache)
    deps = build_dependencies(entities)
    return Workspace(Path(root), entities, {e.qualname: e for e in entities}, deps,
                     code_symbols(entities, deps), commits or [], pr_text, config.get("language", "python"))

def related(a: str, b: str) -> bool:
    return a == b or a.startswith(b + ".") or b.startswith(a + ".")

def summary(entity: Entity) -> str:
    return f"{entity.signature}\n{entity.docstring}" if entity.docstring else entity.code_text

def _cos(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return 0.0
    return float(np.dot(a, b))

def query_vector(encoder: Encoder, entities: list[Entity], fragment: Fragment) -> np.ndarray | None:
    parts = [v for v in [*(encoder.code(e.code_text) for e in entities), encoder.text(fragment.text)]
             if v is not None]
    return unit(np.sum(parts, axis=0)) if parts else None

def candidates(entities: list[Entity], fragment: Fragment, graph: Graph, ws: Workspace,
               index: ContextIndex | None, encoder: Encoder, settings: dict) -> list[Block]:
    query = query_vector(encoder, entities, fragment)
    targets = {e.qualname for e in entities}
    limit = int(settings.get("search_limit", 20))
    blocks: dict[str, Block] = {}

    def add(block: Block) -> None:
        old = blocks.get(block.key)
        if old is None or (block.priority, -block.rank) < (old.priority, -old.rank):
            blocks[block.key] = block

    for e in entities:
        for q in sorted(ws.deps.calls.get(e.qualname, ())):
            callee = ws.by_qual.get(q)
            if callee is None or q in targets:
                continue
            add(Block(1, f"code:{q}", f"called by {e.name}: {q}", summary(callee),
                      1 + _cos(query, encoder.code(callee.code_text))))
        for q in sorted(ws.deps.callers.get(e.qualname, ())):
            caller = ws.by_qual.get(q)
            if caller is None or q in targets:
                continue
            sites = call_sites(caller, e.name, int(settings.get("caller_lines", 1)))
            if sites:
                add(Block(2, f"usage:{q}:{e.qualname}", f"usage of {e.name} in {q}", "\n...\n".join(sites),
                          1 + _cos(query, encoder.code(caller.code_text))))
        for dotted in sorted(ws.deps.external.get(e.qualname, ())):
            doc = external_doc(dotted, ws.language)
            if doc:
                add(Block(5, f"external:{dotted}", f"external {dotted}", doc, 1.0))
    if index is not None:
        similar = [h for h in index.search(query, limit, kinds=(CODE,))
                   if h.entry.ref in ws.by_qual and not any(related(h.entry.ref, t) for t in targets)]
        for hit in similar[:int(settings.get("similar", 3))]:
            add(Block(1, hit.entry.key, f"similar code {hit.entry.ref}", summary(ws.by_qual[hit.entry.ref]),
                      hit.score))
        same = [h for h in index.search(query, limit, kinds=(fragment.kind,), path=fragment.path)
                if h.entry.ref != fragment.id]
        for hit in same[:int(settings.get("similar", 3))]:
            add(Block(3, f"doc:{hit.entry.ref}", f"same document: {hit.entry.title}", hit.entry.text, hit.score))
    siblings = sorted((f for f in graph.fragments.values() if f.path == fragment.path and f.id != fragment.id),
                      key=lambda f: f.start_line)
    before = [f for f in siblings if f.start_line < fragment.start_line][-int(settings.get("neighbors", 1)):]
    after = [f for f in siblings if f.start_line > fragment.start_line][:int(settings.get("neighbors", 1))]
    for f in [*before, *after]:
        add(Block(3, f"doc:{f.id}", f"same document: {f.title}", f.text, 1 + _cos(query, encoder.text(f.text))))
    for sha, message in ws.commits:
        add(Block(4, f"commit:{sha}", f"commit {sha[:10]}", message, 1.0))
    if ws.pr_text.strip():
        add(Block(4, "pr", "pull request description", ws.pr_text.strip(), 2.0))
    return sorted(blocks.values(), key=lambda b: (b.priority, -b.rank, b.key))

def context_budget(settings: dict, generator: dict, n_instr: int, n_target: int) -> int:
    window = int(generator.get("window", 32768))
    n_out = int(generator.get("max_tokens", 1024))
    free = window - n_instr - n_target - n_out
    cap = settings.get("max_tokens")
    return max(0, min(free, int(cap)) if cap is not None else free)

def fit(blocks: list[Block], budget: int, counter: TokenCounter) -> tuple[list[Block], list[Block]]:
    chosen, dropped, used = [], [], 0
    for block in blocks:
        block.tokens = counter.count(block.render())
        if used + block.tokens <= budget:
            chosen.append(block)
            used += block.tokens
        else:
            dropped.append(block)
    return chosen, dropped