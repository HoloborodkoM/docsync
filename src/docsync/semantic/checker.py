from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..diff import DiffResult, EntityChange, detect_git
from ..diff.git_source import git
from ..links import DOCUMENTS, Graph, build_graph
from ..parsing import repo_cache
from ..progress import stage
from .encoder import Encoder
from .lexical import lexical_sign
from .measures import link_weight
from .rule import Decision, Thresholds, analyze, deleted_decision, fast_decision

PAIR_EVENTS = ("changed", "renamed", "moved", "cosmetic")
DESCRIBED = ("function", "class")

@dataclass
class PairReport:
    entity_old: str
    entity_new: str
    event: str
    change_class: str | None
    fragment_id: str
    fragment_kind: str
    fragment_path: str
    edge_type: str
    basis: str
    decision: Decision

    def to_dict(self) -> dict:
        data = {k: v for k, v in self.__dict__.items() if k != "decision"}
        return data | self.decision.to_dict()

def worktree(repo: str | Path, rev: str, name: str) -> Path:
    repo = Path(repo).resolve()
    sha = git(repo, "rev-parse", "--verify", f"{rev}^{{commit}}").decode().strip()
    tree = repo / ".docsync" / name
    if (tree / ".git").exists():
        git(tree, "checkout", "-q", "--detach", sha, isolated=True)
    else:
        tree.parent.mkdir(parents=True, exist_ok=True)
        git(repo, "worktree", "prune", isolated=True)
        git(repo, "worktree", "add", "-q", "--detach", str(tree), sha, isolated=True)
    return tree

def base_tree(repo: str | Path, base: str) -> Path:
    return worktree(repo, base, "base")

def link_scorer(encoder: Encoder):
    def score(entity, fragment) -> float:
        return link_weight(encoder.code(entity.code_text), encoder.text(fragment.text))
    return score

def base_graph(repo: str | Path, base: str, config: dict, encoder: Encoder | None,
               only: set[str] | None = None) -> Graph:
    tree = base_tree(repo, base)
    cache = Path(repo).resolve() / ".docsync" / "graph-base.json"
    semantic = config.get("links", {}).get("semantic", True)
    use_scores = semantic and encoder is not None and config["thresholds"].get("tau_link") is not None
    graph, _ = build_graph(tree, config, scorer=link_scorer(encoder) if use_scores else None,
                           previous=Graph.load(cache) if use_scores else None, only=only,
                           cache=repo_cache(repo))
    if use_scores:
        graph.save(cache)
    return graph

def undocumented(result: DiffResult) -> list[str]:
    found = []
    for c in result.by_event("added"):
        e = c.new
        if e.kind in DESCRIBED and not e.docstring and not e.name.startswith("_"):
            found.append(e.qualname)
    return sorted(found)

def deleted_reports(change: EntityChange, graph: Graph) -> list[PairReport]:
    reports = []
    for edge in graph.edges_to(change.old.qualname):
        if edge.type == DOCUMENTS:
            continue
        fragment = graph.fragments[edge.fragment]
        reports.append(PairReport(change.old.qualname, change.old.qualname, "deleted", None, fragment.id,
                                  fragment.kind, fragment.path, edge.type, edge.basis,
                                  deleted_decision(change.old.name)))
    return reports

def check_pairs(repo: str | Path, base: str, head: str | None, staged: bool, config: dict,
                encoder: Encoder | None, th: Thresholds | None) -> tuple[list[PairReport], DiffResult, Graph | None]:
    fast = encoder is None
    stage(f"detecting changes {base} -> {head or ('staged' if staged else 'working tree')}"
          f"{' (fast mode: λ and σ only)' if fast else ''} ...")
    result = detect_git(repo, base, head, config, staged=staged)
    changes = [c for c in result.changes if c.event in PAIR_EVENTS]
    deleted = result.by_event("deleted")
    stage(f"{len(result.changes)} changed entities, {len(changes)} to check, {len(deleted)} deleted")
    if not changes and not deleted:
        return [], result, None
    stage("building the link graph of the base version ...")
    graph = base_graph(repo, base, config, encoder, {c.old.qualname for c in changes})
    stage(f"graph: {len(graph.fragments)} fragments, {len(graph.edges)} edges; applying the decision rule ...")
    reports = []
    for change in changes:
        for edge in graph.edges_to(change.old.qualname):
            fragment = graph.fragments[edge.fragment]
            lam, why = lexical_sign(change.old, change.new, fragment.text)
            if fast:
                decision = fast_decision(change.sigma, change.trees_equal, lam, why)
            else:
                decision = analyze(change.old.code_text, change.new.code_text, fragment.text,
                                   change.sigma, change.trees_equal, encoder, th, lam, why)
            reports.append(PairReport(change.old.qualname, change.new.qualname, change.event,
                                      change.change_class, fragment.id, fragment.kind, fragment.path,
                                      edge.type, edge.basis, decision))
    for change in deleted:
        reports.extend(deleted_reports(change, graph))
    reports.sort(key=lambda r: (-r.decision.d, r.entity_new, r.fragment_id))
    stage(f"{len(reports)} pairs checked, {sum(r.decision.d for r in reports)} need update")
    return reports, result, graph

def run_check(repo: str | Path, base: str, head: str | None, staged: bool, config: dict,
              encoder: Encoder | None, th: Thresholds | None) -> tuple[list[PairReport], DiffResult]:
    reports, result, _ = check_pairs(repo, base, head, staged, config, encoder, th)
    return reports, result