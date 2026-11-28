from __future__ import annotations

from pathlib import Path

from ..context import TokenCounter, open_workspace
from ..links import DOCSTRING, Fragment, build_graph
from ..parsing import Entity, matches, repo_cache
from ..progress import stage
from ..semantic.encoder import Encoder
from ..verify import verify_text
from .client import ChatClient
from .prompts import CodePair, TargetInput
from .propose import DRY_RUN, SKIPPED, Proposal, Run, complete, open_index, signature_of, with_context
from .styles import project_style

DEFAULT_EXCLUDE = ["tests/**", "**/tests/**", "test_*.py", "**/test_*.py", "conftest.py", "**/conftest.py"]

def targets(entities: list[Entity], config: dict, only: list[str] | None = None) -> list[Entity]:
    exclude = config.get("generation", {}).get("init_exclude", DEFAULT_EXCLUDE)
    found = []
    for e in entities:
        if e.kind not in ("function", "class") or e.docstring or e.name.startswith("_"):
            continue
        if matches(e.path, exclude):
            continue
        if only and not any(e.qualname == q or e.qualname.startswith(q + ".") or e.path == q for q in only):
            continue
        found.append(e)
    return sorted(found, key=lambda e: (e.path, e.start_line))

def draft_fragment(entity: Entity) -> Fragment:
    return Fragment(id=f"docstring:{entity.qualname}", kind=DOCSTRING, path=entity.path, title=entity.qualname,
                    text="", start_line=entity.start_line, end_line=entity.start_line - 1, entity=entity.qualname)

def initial(repo: str | Path, config: dict, encoder: Encoder, client: ChatClient, counter: TokenCounter,
            dry_run: bool = False, limit: int | None = None, only: list[str] | None = None, log=None) -> Run:
    """Scenario UC3: drafts of docstrings for entities without documentation (FR4.3)."""
    stage("parsing the repository for initial generation ...")
    ws = open_workspace(repo, config, cache=repo_cache(repo))
    graph, _ = build_graph(repo, config, cache=repo_cache(repo))
    found = targets(ws.entities, config, only)
    stage(f"{len(found)} entities without documentation")
    if limit is not None:
        found = found[:limit]
    if not found:
        return Run([], [])
    index, stats = None, {}
    if config.get("context", {}).get("enabled", True):
        index, stats = open_index(repo, ws, encoder, config, log)
    style = project_style(ws.entities)
    budget = config.get("generation", {}).get("token_limit")
    r_max = int(config.get("generation", {}).get("r_max", 2))
    proposals, spent = [], 0
    try:
        for number, entity in enumerate(found, 1):
            fragment = draft_fragment(entity)
            proposal = Proposal(fragment.id, DOCSTRING, entity.path, entity.start_line, entity.start_line - 1,
                                [entity.qualname], ["initial"], DRY_RUN, "", create=True)
            if budget is not None and spent >= int(budget):
                proposal.status = SKIPPED
                proposals.append(proposal)
                continue
            stage(f"{'building prompt' if dry_run else 'drafting'} {number}/{len(found)}: {entity.qualname}")
            signature = signature_of(entity.qualname, ws)
            t = TargetInput(DOCSTRING, "", [CodePair(entity.qualname, "", entity.code_text, signature)],
                            [f"{entity.qualname} has no docstring"], style)
            messages = with_context(proposal, t, [entity], fragment, graph, ws, index, encoder, counter, config)
            if dry_run:
                proposal.messages = messages
            else:
                complete(proposal, messages, DOCSTRING,
                         lambda text, fields: verify_text(text or "", "", ws.symbols, set(), signature),
                         client, r_max)
                spent += proposal.prompt_tokens + proposal.completion_tokens
            proposals.append(proposal)
    finally:
        if index is not None:
            index.close()
    return Run(proposals, [], stats)