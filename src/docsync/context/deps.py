from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

from ..parsing import Entity

FROM_IMPORT = re.compile(r"^from\s+(\.*[\w.]*)\s+import\s+\(?([^)#]+)\)?")
PLAIN_IMPORT = re.compile(r"^import\s+([^#]+)")
CALLABLE = ("function", "class")

@dataclass
class Dependencies:
    calls: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    callers: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    external: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    imports: dict[str, dict[str, str]] = field(default_factory=dict)

def _absolute(module: str, target: str, is_package: bool) -> str:
    dots = len(target) - len(target.lstrip("."))
    if not dots:
        return target
    parts = module.split(".")
    base = parts if is_package else parts[:-1]
    base = base[:len(base) - (dots - 1)] if dots > 1 else base
    rest = target[dots:]
    return ".".join([*base, rest] if rest else base)

def file_imports(module: Entity) -> dict[str, str]:
    is_package = module.path.endswith("__init__.py")
    found: dict[str, str] = {}
    for line in module.code_text.splitlines():
        if line[:1].isspace():
            continue
        m = FROM_IMPORT.match(line)
        if m:
            source = _absolute(module.qualname, m.group(1), is_package)
            for item in m.group(2).split(","):
                name, _, alias = item.strip().partition(" as ")
                if name and name != "*":
                    found[(alias or name).strip()] = f"{source}.{name.strip()}"
            continue
        m = PLAIN_IMPORT.match(line)
        if m:
            for item in m.group(1).split(","):
                name, _, alias = item.strip().partition(" as ")
                if alias:
                    found[alias.strip()] = name.strip()
                elif name:
                    found[name.split(".")[0]] = name.split(".")[0]
    return found

def call_chains(entity: Entity) -> list[tuple[str, ...]]:
    toks = entity.tokens
    chains = []
    for i in range(len(toks) - 1):
        kind, value = toks[i]
        if kind != "identifier" or toks[i + 1][1] != "(":
            continue
        if i > 0 and toks[i - 1][1] in ("def", "class"):
            continue
        chain, j = [value], i
        while j >= 2 and toks[j - 1][1] == "." and toks[j - 2][0] == "identifier":
            chain.insert(0, toks[j - 2][1])
            j -= 2
        chains.append(tuple(chain))
    return chains

def build_dependencies(entities: list[Entity]) -> Dependencies:
    deps = Dependencies()
    by_name: dict[str, list[str]] = defaultdict(list)
    modules = {e.path: e for e in entities if e.kind == "module"}
    known = {e.qualname for e in entities}
    for e in entities:
        if e.kind in CALLABLE:
            by_name[e.name].append(e.qualname)
    for path, module in modules.items():
        deps.imports[path] = file_imports(module)
    for e in entities:
        if e.kind != "function":
            continue
        imports = deps.imports.get(e.path, {})
        for chain in call_chains(e):
            head, name = chain[0], chain[-1]
            target = imports.get(head)
            if target is not None:
                dotted = ".".join([target, *chain[1:]])
                if dotted in known:
                    targets = [dotted]
                elif dotted.split(".")[0] in {q.split(".")[0] for q in known}:
                    targets = [q for q in by_name.get(name, []) if q.startswith(target)]
                else:
                    deps.external[e.qualname].add(dotted)
                    continue
            else:
                targets = by_name.get(name, [])
                if len(targets) > 3:
                    continue
            for t in targets:
                if t != e.qualname:
                    deps.calls[e.qualname].add(t)
                    deps.callers[t].add(e.qualname)
    return deps

def call_sites(caller: Entity, callee_name: str, around: int = 1) -> list[str]:
    lines = caller.code_text.splitlines()
    pattern = re.compile(rf"(?<![\w]){re.escape(callee_name)}\s*\(")
    sites = []
    for i, line in enumerate(lines):
        if pattern.search(line) and not line.lstrip().startswith(("def ", "class ", "async def ")):
            sites.append("\n".join(lines[max(0, i - around):i + around + 1]))
    return sites