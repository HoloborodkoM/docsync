from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..context import (ContextIndex, TokenCounter, Workspace, candidates, code_entries, commit_entries,
                       context_budget, fit, fragment_entries, git_commits, open_workspace)
from ..diff import EntityChange
from ..links import API, DOCSTRING, Fragment, Graph, build_graph
from ..parsing import repo_cache
from ..progress import stage
from ..semantic import PairReport, Thresholds, check_pairs, undocumented, worktree
from ..semantic.encoder import Encoder
from ..semantic.lexical import IGNORED, interface, mentioned
from ..update.state import AUTHORED, History, Rejected, digest, pair_key
from ..verify import verify_api, verify_text
from .client import ChatClient, GenerationError
from .prompts import CodePair, TargetInput, build_messages, fixed_parts, parse_response, retry_message
from .styles import project_style, style_for

OK = "ok"
UNRESOLVED = "unresolved"
FAILED = "failed"
SKIPPED = "skipped_budget"
DRY_RUN = "dry_run"
REJECTED = "rejected"
MANUAL = "manual"
DELETED_CODE = "# the entity was deleted in the new version"

@dataclass
class Group:
    fragment: Fragment
    reports: list[PairReport]
    edited: bool = False

    @property
    def lexical(self) -> bool:
        return any(r.decision.lam == 1 for r in self.reports)

    @property
    def max_delta_s(self) -> float:
        values = [r.decision.delta_s for r in self.reports if r.decision.delta_s is not None]
        return max(values) if values else float("-inf")

    @property
    def deleted_only(self) -> bool:
        return all(r.event == "deleted" for r in self.reports)

@dataclass
class Proposal:
    fragment_id: str
    kind: str
    path: str
    start_line: int
    end_line: int
    entities: list[str]
    channels: list[str]
    status: str
    old_text: str
    new_text: str | None = None
    fields: dict | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    attempts: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost: float = 0.0
    seconds: float = 0.0
    budget: int = 0
    context: list[str] = field(default_factory=list)
    context_tokens: int = 0
    dropped: int = 0
    origin: str | None = None
    keys: list[str] = field(default_factory=list)
    old_hash: str = ""
    create: bool = False
    raw: str | None = None
    messages: list[dict] | None = None

    def to_dict(self) -> dict:
        return asdict(self)

def group_targets(reports: list[PairReport], graph: Graph) -> list[Group]:
    by_fragment: dict[str, list[PairReport]] = defaultdict(list)
    for r in reports:
        if r.decision.d == 1:
            by_fragment[r.fragment_id].append(r)
    groups = [Group(graph.fragments[f], rs) for f, rs in by_fragment.items()]
    return sorted(groups, key=lambda g: (not g.lexical, -g.max_delta_s, g.fragment.id))

def locate(group: Group, graph: Graph) -> Fragment | None:
    fragment = group.fragment
    if fragment.kind == DOCSTRING:
        return graph.fragments.get(f"docstring:{group.reports[0].entity_new}")
    return graph.fragments.get(fragment.id)

def entity_of(change: EntityChange):
    return change.new if change.new is not None else change.old

def group_keys(group: Group, changes: dict[str, EntityChange]) -> list[str]:
    keys = []
    for r in group.reports:
        change = changes[r.entity_new]
        mark = "|deleted" if change.new is None else ""
        keys.append(pair_key(entity_of(change).fingerprint + mark, group.fragment.text))
    return sorted(set(keys))

def signature_of(qualname: str, ws: Workspace) -> list[str] | None:
    entity = ws.by_qual.get(qualname)
    if entity is None:
        return None
    if entity.kind == "class":
        init = ws.by_qual.get(f"{qualname}.__init__")
        return init.param_names if init else []
    return entity.param_names if entity.kind == "function" else None

def target_input(group: Group, changes: dict[str, EntityChange], ws: Workspace, th: Thresholds | None,
                 style: str) -> TargetInput:
    pairs, lines = [], []
    for r in group.reports:
        change = changes[r.entity_new]
        if change.new is None:
            pairs.append(CodePair(r.entity_new, change.old.code_text, DELETED_CODE, None))
            lines.append(f"{r.entity_new} was deleted: remove or rewrite the sentences that mention "
                         f"`{change.old.name}`")
            continue
        signature = signature_of(r.entity_new, ws) if group.fragment.kind == DOCSTRING else None
        pairs.append(CodePair(r.entity_new, change.old.code_text, change.new.code_text, signature))
        line = f"{r.entity_new} ({r.event}, {r.change_class or '-'} change): {r.decision.explain(th)}"
        if change.sigma and change.reasons:
            line += "; " + "; ".join(change.reasons[:2])
        lines.append(line)
    fragment = group.fragment
    return TargetInput(fragment.kind, fragment.text, pairs, lines,
                       style_for(fragment.text, style) if fragment.kind == DOCSTRING else "plain", fragment.route)

def verify(group: Group, t: TargetInput, text: str | None, fields: dict | None, changes: dict[str, EntityChange],
           ws: Workspace):
    stale, required = set(), set()
    words = mentioned(t.current_text)
    for r in group.reports:
        change = changes[r.entity_new]
        if change.new is None:
            stale |= interface(change.old) - ws.symbols
            continue
        stale |= interface(change.old) - interface(change.new)
        if (set(change.old.param_names) - IGNORED) & words:
            required |= set(change.new.param_names) - set(change.old.param_names) - IGNORED
    if t.kind == API:
        handler = ws.by_qual.get(group.reports[0].entity_new)
        params = handler.param_names if handler is not None else None
        return verify_api(fields or {}, t.current_text, ws.symbols, t.route, params, stale, required)
    signature = t.pairs[0].signature if len(t.pairs) == 1 else None
    return verify_text(text or "", t.current_text, ws.symbols, stale, signature, required, group.edited)

def new_proposal(fragment: Fragment, entities: list[str], channels: list[str], status: str) -> Proposal:
    return Proposal(fragment.id, fragment.kind, fragment.path, fragment.start_line, fragment.end_line, entities,
                    channels, status, fragment.text, old_hash=digest(fragment.text))

def complete(proposal: Proposal, messages: list[dict], kind: str, check, client: ChatClient, r_max: int) -> None:
    try:
        for attempt in range(r_max + 1):
            completion = client.complete(messages)
            proposal.attempts = attempt + 1
            proposal.prompt_tokens += completion.prompt_tokens
            proposal.completion_tokens += completion.completion_tokens
            proposal.cost += client.cost(completion)
            proposal.seconds += completion.seconds
            proposal.raw = completion.text
            text, fields, error = parse_response(kind, completion.text)
            if error:
                errors, warnings = [error], []
            else:
                result = check(text, fields)
                errors, warnings = result.errors, result.warnings
                proposal.new_text, proposal.fields = text, fields
            proposal.errors, proposal.warnings = errors, warnings
            if not errors:
                break
            messages = [*messages, {"role": "assistant", "content": completion.text}, retry_message(errors)]
        proposal.status = UNRESOLVED if proposal.errors else OK
    except GenerationError as err:
        proposal.status, proposal.errors = FAILED, [str(err)]
    proposal.cost = round(proposal.cost, 6)
    proposal.seconds = round(proposal.seconds, 3)

def with_context(proposal: Proposal, t: TargetInput, entities, fragment: Fragment, graph: Graph, ws: Workspace,
                 index: ContextIndex | None, encoder: Encoder, counter: TokenCounter, config: dict) -> list[dict]:
    settings = config.get("context", {})
    blocks = []
    if settings.get("enabled", True):
        instruction, target = fixed_parts(t)
        proposal.budget = context_budget(settings, config["models"]["generator"], counter.count(instruction),
                                         counter.count(target))
        found = candidates(entities, fragment, graph, ws, index, encoder, settings)
        blocks, dropped = fit(found, proposal.budget, counter)
        proposal.dropped = len(dropped)
    proposal.context = [f"{b.priority}:{b.title}" for b in blocks]
    proposal.context_tokens = sum(b.tokens for b in blocks)
    return build_messages(t, [b.render() for b in blocks])

def generate_group(group: Group, changes: dict[str, EntityChange], ws: Workspace, graph: Graph,
                   index: ContextIndex | None, encoder: Encoder, client: ChatClient, counter: TokenCounter,
                   config: dict, th: Thresholds | None, style: str, dry_run: bool = False) -> Proposal:
    fragment = group.fragment
    proposal = new_proposal(fragment, [r.entity_new for r in group.reports],
                            sorted({r.decision.channel for r in group.reports}), DRY_RUN)
    t = target_input(group, changes, ws, th, style)
    entities = [changes[r.entity_new].new for r in group.reports if changes[r.entity_new].new is not None]
    messages = with_context(proposal, t, entities, fragment, graph, ws, index, encoder, counter, config)
    if dry_run:
        proposal.messages = messages
        return proposal
    r_max = int(config.get("generation", {}).get("r_max", 2))
    complete(proposal, messages, t.kind, lambda text, fields: verify(group, t, text, fields, changes, ws),
             client, r_max)
    return proposal

@dataclass
class Run:
    proposals: list[Proposal]
    reports: list[PairReport]
    index: dict = field(default_factory=dict)
    undocumented: list[str] = field(default_factory=list)

    @property
    def totals(self) -> dict:
        count = {s: sum(p.status == s for p in self.proposals)
                 for s in (OK, UNRESOLVED, FAILED, SKIPPED, REJECTED, MANUAL)}
        return {"proposals": len(self.proposals), **count,
                "authored": sum(p.origin == AUTHORED for p in self.proposals),
                "prompt_tokens": sum(p.prompt_tokens for p in self.proposals),
                "completion_tokens": sum(p.completion_tokens for p in self.proposals),
                "cost": round(sum(p.cost for p in self.proposals), 6),
                "seconds": round(sum(p.seconds for p in self.proposals), 3),
                "undocumented": len(self.undocumented)}

def open_index(repo: str | Path, ws: Workspace, encoder: Encoder, config: dict,
               log=None) -> tuple[ContextIndex, dict]:
    folder = Path(repo).resolve() / config.get("context", {}).get("index", ".docsync/index")
    index = ContextIndex(folder, encoder)
    graph, _ = build_graph(ws.root, config, cache=repo_cache(repo))
    stats = index.sync(code_entries(ws.entities) + fragment_entries(graph) + commit_entries(ws.commits), log)
    return index, stats

def propose(repo: str | Path, base: str, head: str | None, staged: bool, config: dict, encoder: Encoder,
            th: Thresholds, client: ChatClient, counter: TokenCounter, dry_run: bool = False,
            pr_text: str = "", log=None, rejected: Rejected | None = None, history: bool = True) -> Run:
    reports, result, graph = check_pairs(repo, base, head, staged, config, encoder, th)
    missing = undocumented(result)
    groups = group_targets(reports, graph) if graph is not None else []
    if not groups:
        stage("nothing to update")
        return Run([], reports, undocumented=missing)
    stage(f"{len(groups)} fragments to update; parsing the new version ...")
    changes = {c.new.qualname: c for c in result.changes if c.new is not None}
    changes.update({c.old.qualname: c for c in result.by_event("deleted")})
    root = Path(repo) if head is None else worktree(repo, head, "head")
    ws = open_workspace(root, config, git_commits(repo, base, head), pr_text, cache=repo_cache(repo))
    new_graph, _ = build_graph(root, config, cache=repo_cache(repo))
    states = History(repo, head, config) if history else None
    rejected = rejected if rejected is not None else Rejected()
    index, stats = None, {}
    if config.get("context", {}).get("enabled", True):
        index, stats = open_index(repo, ws, encoder, config, log)
    style = project_style(ws.entities)
    limit = config.get("generation", {}).get("token_limit")
    proposals, spent = [], 0
    action = "building prompt" if dry_run else "generating"
    try:
        for number, group in enumerate(groups, 1):
            located = locate(group, new_graph)
            if located is not None:
                group = Group(located, group.reports, located.text != group.fragment.text)
            f = group.fragment
            entities = [r.entity_new for r in group.reports]
            channels = sorted({r.decision.channel for r in group.reports})
            keys = group_keys(group, changes)
            if located is None:
                proposal = new_proposal(f, entities, channels, MANUAL)
                proposal.errors = ["the fragment does not exist in the new version"]
            elif rejected.covers(keys):
                proposal = new_proposal(f, entities, channels, REJECTED)
            elif f.kind == API and group.deleted_only:
                proposal = new_proposal(f, entities, channels, MANUAL)
                proposal.errors = ["the handler was deleted: remove or reassign the operation manually"]
            elif limit is not None and spent >= int(limit):
                proposal = new_proposal(f, entities, channels, SKIPPED)
            else:
                stage(f"{action} {number}/{len(groups)}: {f.id}")
                proposal = generate_group(group, changes, ws, new_graph, index, encoder, client, counter, config,
                                          th, style, dry_run)
                spent += proposal.prompt_tokens + proposal.completion_tokens
            proposal.keys = keys
            proposal.origin = states.origin(f.path, f.start_line, f.end_line) if states and located else AUTHORED
            proposals.append(proposal)
    finally:
        if index is not None:
            index.close()
    return Run(proposals, reports, stats, missing)

def save_run(run: Run, path: str | Path, meta: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"meta": meta, "totals": run.totals, "index": run.index, "undocumented": run.undocumented,
            "proposals": [p.to_dict() for p in run.proposals]}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return path

def load_run(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))