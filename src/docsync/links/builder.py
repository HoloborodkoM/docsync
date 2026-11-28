from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path

from ..parsing import Entity, ParseCache, SkipFile, get_adapter, matches, to_posix
from ..progress import Ticker
from .markdown import split_sections
from .mentions import build_index, find_mentions
from .model import (API, DESCRIBES, DOCSTRING, DOCUMENTS, README, SPECIFIES, CodeNode, Edge,
                    Fragment, Graph)
from .openapi import parse_spec
from .routes import Route, route_fragment, routes_of

Scorer = Callable[[Entity, Fragment], float]
DESCRIBED_KINDS = ("module", "function", "class")

def scan(root: Path, include: list[str], exclude: list[str]) -> list[str]:
    found = []
    for file in sorted(root.rglob("*")):
        if not file.is_file():
            continue
        rel = to_posix(str(file.relative_to(root)))
        if matches(rel, include) and not matches(rel, exclude):
            found.append(rel)
    return found

def docstring_fragment(entity: Entity) -> Fragment | None:
    if not entity.docstring:
        return None
    start, end = entity.docstring_lines
    return Fragment(id=f"docstring:{entity.qualname}", kind=DOCSTRING, path=entity.path,

                    title=entity.qualname, text=entity.docstring, start_line=start,
                    end_line=end, entity=entity.qualname)

def collect(root: Path, config: dict, cache: ParseCache | None = None):
    adapter = get_adapter(config.get("language", "python"))
    exclude = config["files"]["exclude"]
    hashes, entities, skipped, fragments, routes = {}, [], [], {}, []
    for rel in scan(root, config["files"]["include"], exclude):
        if Path(rel).suffix not in adapter.extensions:
            continue
        data = (root / rel).read_bytes()
        hashes[rel] = hashlib.sha1(data).hexdigest()
        try:
            entities.extend(cache.parse(adapter, data, rel) if cache else adapter.parse_source(data, rel))
        except SkipFile as err:
            skipped.append(err)
    for entity in entities:
        fragment = docstring_fragment(entity)
        if fragment:
            fragments[fragment.id] = fragment
        routes.extend((route, entity) for route in routes_of(entity))
    for rel in scan(root, config["docs"]["openapi"], exclude):
        data = (root / rel).read_bytes()
        hashes[rel] = hashlib.sha1(data).hexdigest()
        for fragment in parse_spec(data.decode("utf-8", errors="replace"), rel):
            fragments[fragment.id] = fragment
    for route, entity in routes:
        fragment = route_fragment(route, entity)
        if fragment and fragment.id not in fragments:
            fragments[fragment.id] = fragment
    for rel in scan(root, config["docs"]["readme"], exclude):
        data = (root / rel).read_bytes()
        hashes[rel] = hashlib.sha1(data).hexdigest()
        for fragment in split_sections(data.decode("utf-8", errors="replace"), rel):
            fragments[fragment.id] = fragment
    if cache is not None:
        cache.save()
    return entities, fragments, [r for r, _ in routes], skipped, hashes

def file_fragments(rel: str, data: bytes, config: dict, cache: ParseCache | None = None) -> list[Fragment]:
    adapter = get_adapter(config.get("language", "python"))
    found: dict[str, Fragment] = {}
    if Path(rel).suffix in adapter.extensions and matches(rel, config["files"]["include"]):
        try:
            entities = cache.parse(adapter, data, rel) if cache else adapter.parse_source(data, rel)
        except SkipFile:
            entities = []
        for entity in entities:
            fragment = docstring_fragment(entity)
            if fragment:
                found[fragment.id] = fragment
            for route in routes_of(entity):
                fragment = route_fragment(route, entity)
                if fragment and fragment.id not in found:
                    found[fragment.id] = fragment
    text = data.decode("utf-8", errors="replace")
    if matches(rel, config["docs"]["openapi"]):
        found.update({f.id: f for f in parse_spec(text, rel)})
    if matches(rel, config["docs"]["readme"]):
        found.update({f.id: f for f in split_sections(text, rel)})
    return list(found.values())

def _handler(fragment: Fragment, routes: list[Route],
             functions: dict[str, list[str]]) -> tuple[str, str] | None:
    if fragment.entity:
        return fragment.entity, "route declaration arguments"
    if fragment.operation_id:
        for route in routes:
            if route.operation_id == fragment.operation_id:
                return route.handler, f"operationId={fragment.operation_id} (operation_id in route)"
        names = functions.get(fragment.operation_id, [])
        if len(names) == 1:
            return names[0], f"operationId={fragment.operation_id} (handler name)"
    for route in routes:
        if (route.method, route.route) == (fragment.method, fragment.route):
            return route.handler, f"path and method {fragment.method.upper()} {fragment.route}"
    return None

def link_explicit(graph: Graph, entities: list[Entity], routes: list[Route]) -> None:
    functions: dict[str, list[str]] = {}
    for e in entities:
        if e.kind == "function":
            functions.setdefault(e.name, []).append(e.qualname)
    for fragment in graph.fragments.values():
        if fragment.kind == DOCSTRING:
            graph.edges.append(Edge(DOCUMENTS, fragment.id, fragment.entity, 1.0,
                                    "docstring in entity tree"))
        elif fragment.kind == API:
            found = _handler(fragment, routes, functions)

            if found:
                graph.edges.append(Edge(SPECIFIES, fragment.id, found[0], 1.0, found[1]))

def link_implicit(graph: Graph, entities: list[Entity], scorer: Scorer | None,
                  tau_link: float | None, previous: Graph | None, only: set[str] | None = None) -> None:
    index = build_index(entities)
    kinds = {e.qualname: e.kind for e in entities}
    candidates = [e for e in entities if e.kind in DESCRIBED_KINDS]
    readme = [f for f in graph.fragments.values() if f.kind == README]
    ticker = Ticker("README sections linked", total=len(readme)) if scorer is not None else None
    for fragment in readme:
        if ticker is not None:
            ticker.tick()
        mentions = find_mentions(fragment, index, kinds)
        for entity in candidates:
            weight = None
            if scorer is not None and (only is None or entity.qualname in only):
                key = f"{fragment.id}||{entity.qualname}"
                if previous is not None and key in previous.scores and all(
                        previous.file_hashes.get(p) == graph.file_hashes.get(p)
                        for p in (fragment.path, entity.path)):
                    weight = previous.scores[key]
                else:
                    weight = round(max(0.0, float(scorer(entity, fragment))), 4)
                graph.scores[key] = weight
            if entity.qualname in mentions:
                basis = f"mention `{mentions[entity.qualname]}`"
            elif weight is not None and tau_link is not None and weight >= tau_link:
                basis = f"semantic similarity w={weight:.3f} >= tau_link={tau_link}"
            else:
                continue
            graph.edges.append(Edge(DESCRIBES, fragment.id, entity.qualname, weight, basis))
    if ticker is not None:
        ticker.done()

def build_graph(root: str | Path, config: dict, scorer: Scorer | None = None,
                previous: Graph | None = None, only: set[str] | None = None,
                cache: ParseCache | None = None) -> tuple[Graph, list[SkipFile]]:
    root = Path(root)
    entities, fragments, routes, skipped, hashes = collect(root, config, cache)
    graph = Graph(fragments=fragments, file_hashes=hashes,
                  entities={e.qualname: CodeNode(e.qualname, e.kind, e.path, e.name) for e in entities})
    link_explicit(graph, entities, routes)
    link_implicit(graph, entities, scorer, config["thresholds"].get("tau_link"), previous, only)
    graph.edges.sort(key=lambda e: (e.type, e.fragment, e.entity))
    return graph, skipped