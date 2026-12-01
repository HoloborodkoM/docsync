from __future__ import annotations

import re
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..context import open_workspace
from ..diff.git_source import changed_files, git, read_file
from ..links import API, DOCSTRING, README, SPECIFIES, Fragment, Graph, build_graph, file_fragments
from ..links.routes import routes_of
from ..parsing import Entity, repo_cache
from ..progress import stage
from ..semantic.checker import worktree
from .symbols import documented_params, text_symbols
from .verifier import known

ERROR = "error"
WARNING = "warning"
PATH_PARAM = re.compile(r"{(\w+)}")
API_PARAM = re.compile(r"^parameter (\w+):", re.M)
RTYPE = re.compile(r"^\s*:rtype:\s*(.+?)\s*$", re.M)
GOOGLE_RETURNS = re.compile(r"^(\s*)Returns\s*:\s*\n\s+([\w\[\], .|'\"]+?)\s*:", re.M)
NUMPY_RETURNS = re.compile(r"^\s*Returns\s*\n\s*-{3,}\s*\n\s*([\w\[\], .|'\"]+?)\s*(?:\n|$)", re.M)

@dataclass
class DocIssue:
    level: str
    check: str
    fragment_id: str
    path: str
    line: int
    message: str
    entity: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

@dataclass
class DocsReport:
    changed: list[str] = field(default_factory=list)
    issues: list[DocIssue] = field(default_factory=list)

    @property
    def errors(self) -> list[DocIssue]:
        return [i for i in self.issues if i.level == ERROR]

    @property
    def warnings(self) -> list[DocIssue]:
        return [i for i in self.issues if i.level == WARNING]

def new_root(repo: str | Path, head: str | None, staged: bool) -> Path:
    repo = Path(repo).resolve()
    if head is not None:
        return worktree(repo, head, "head")
    if not staged:
        return repo
    target = repo / ".docsync" / "staged"
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    git(repo, "checkout-index", "--all", "--force", f"--prefix={target.as_posix()}/")
    return target

def old_fragments(repo: str | Path, base: str, paths: list[str], config: dict) -> dict[str, Fragment]:
    found = {}
    for path in paths:
        try:
            data = read_file(repo, path, base)
        except Exception:
            continue
        found.update({f.id: f for f in file_fragments(path, data, config, repo_cache(repo))})
    return found

def type_name(text: str) -> str:
    return re.sub(r"[\s'\"]", "", text).split(".")[-1].lower()

def documented_return(text: str) -> str | None:
    for pattern in (RTYPE, NUMPY_RETURNS):
        m = pattern.search(text or "")
        if m:
            return m.group(1)
    m = GOOGLE_RETURNS.search(text or "")
    return m.group(2) if m else None

def signature(entity: Entity, by_qual: dict[str, Entity]) -> list[str] | None:
    if entity.kind == "function":
        return entity.param_names
    if entity.kind == "class":
        init = by_qual.get(f"{entity.qualname}.__init__")
        return init.param_names if init else []
    return None

def check_symbols(fragment: Fragment, old: Fragment | None, symbols: set[str], issue) -> None:
    label = "readme mentions" if fragment.kind == README else "symbols"
    before = set(text_symbols(old.text)) if old else set()
    for name in text_symbols(fragment.text):
        if known(name, symbols):
            continue
        if name in before:
            issue(WARNING, label, f"`{name}` is not defined in the code (already in the previous text)")
        else:
            issue(ERROR, label, f"`{name}` is not defined in the code")

def check_docstring(fragment: Fragment, entity: Entity, by_qual: dict[str, Entity], issue) -> None:
    params = signature(entity, by_qual)
    if params is not None:
        documented = documented_params(fragment.text)
        for name in documented:
            if name not in params:
                issue(ERROR, "parameters", f"parameter `{name}` is documented but absent from the signature")
        if documented:
            for name in params:
                if name not in documented:
                    issue(WARNING, "parameters", f"parameter `{name}` is not documented")
    written = documented_return(fragment.text)
    if written and entity.returns and type_name(written) != type_name(entity.returns):
        issue(WARNING, "return type", f"documented return type `{written.strip()}` differs from the "
                                      f"annotation `{entity.returns}`")

def check_api(fragment: Fragment, graph: Graph, by_qual: dict[str, Entity], issue) -> None:
    handlers = [e.entity for e in graph.edges_from(fragment.id) if e.type == SPECIFIES]
    if not handlers:
        issue(ERROR, "api operation", f"no handler in the code for {fragment.method.upper()} {fragment.route}")
        return
    handler = by_qual.get(handlers[0])
    if handler is None:
        return
    routes = {(r.method, r.route) for r in routes_of(handler)}
    if routes and (fragment.method, fragment.route) not in routes:
        declared = ", ".join(f"{m.upper()} {r}" for m, r in sorted(routes))
        issue(ERROR, "api operation", f"the handler {handler.qualname} is declared as {declared}")
    allowed = set(handler.param_names)
    for name in PATH_PARAM.findall(fragment.route or ""):
        if name not in allowed:
            issue(ERROR, "api operation", f"path parameter `{name}` is not a parameter of {handler.qualname}")
    for name in API_PARAM.findall(fragment.text):
        if name not in allowed and name not in PATH_PARAM.findall(fragment.route or ""):
            issue(ERROR, "api operation", f"parameter `{name}` does not exist in {handler.qualname}")

def check_documentation(repo: str | Path, base: str, head: str | None, staged: bool, config: dict) -> DocsReport:
    stage(f"detecting changed documentation {base} -> {head or ('staged' if staged else 'working tree')} ...")
    paths = sorted({new for _, new in changed_files(repo, base, head, staged) if new})
    report = DocsReport()
    if not paths:
        return report
    root = new_root(repo, head, staged)
    current: dict[str, Fragment] = {}
    for path in paths:
        file = root / path
        if file.is_file():
            current.update({f.id: f for f in file_fragments(path, file.read_bytes(), config, repo_cache(repo))})
    before = old_fragments(repo, base, paths, config)
    old_texts = {f.text for f in before.values()}
    changed = [f for f in current.values()
               if (f.id in before and before[f.id].text != f.text) or (f.id not in before and f.text not in old_texts)]
    report.changed = sorted(f.id for f in changed)
    if not changed:
        stage("no documentation fragments changed")
        return report
    stage(f"{len(changed)} changed fragments; building the link graph of the new version ...")
    ws = open_workspace(root, config, cache=repo_cache(repo))
    graph, _ = build_graph(root, config, cache=repo_cache(repo))
    for fragment in sorted(changed, key=lambda f: (f.path, f.start_line)):
        fragment = graph.fragments.get(fragment.id, fragment)

        def issue(level, check, message, f=fragment):
            report.issues.append(DocIssue(level, check, f.id, f.path, f.start_line, message, f.entity))

        check_symbols(fragment, before.get(fragment.id), ws.symbols, issue)
        if fragment.kind == DOCSTRING and fragment.entity in ws.by_qual:
            check_docstring(fragment, ws.by_qual[fragment.entity], ws.by_qual, issue)
        elif fragment.kind == API:
            check_api(fragment, graph, ws.by_qual, issue)
    stage(f"{len(report.errors)} errors, {len(report.warnings)} warnings")
    return report