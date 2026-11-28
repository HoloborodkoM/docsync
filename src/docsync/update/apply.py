from __future__ import annotations

import ast
import difflib
import json
import re
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from ..diff.git_source import git
from ..links import API, DOCSTRING, README, Fragment, build_graph
from ..links.openapi import normalize_route
from ..parsing import Entity, parse_repository, repo_cache
from .state import AUTHORED, digest

OPENING = re.compile(r"^(\s*)([rRuU]{0,2})(\"\"\"|'''|\"|')")
DEFAULT_TRAILER = "Co-authored-by: docsync <docsync@users.noreply.github.com>"

class Manual(Exception):
    """The proposal cannot be applied automatically and is left to the developer."""
@dataclass
class ApplyResult:
    applied: list[str] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)
    files: dict[str, tuple[str, str]] = field(default_factory=dict)

    def patch(self) -> str:
        return "".join(unified(path, old, new) for path, (old, new) in sorted(self.files.items()))

def read_source(path: Path) -> tuple[str, str]:
    raw = path.read_bytes()
    eol = "\r\n" if b"\r\n" in raw else "\n"
    return raw.decode("utf-8").replace("\r\n", "\n"), eol

def write_source(path: Path, text: str, eol: str) -> None:
    with open(path, "w", encoding="utf-8", newline=eol) as fh:
        fh.write(text)

def unified(path: str, old: str, new: str) -> str:
    lines = difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True),
                                 f"a/{path}", f"b/{path}")
    return "".join(line if line.endswith("\n") else line + "\n" for line in lines)

def changed_region(old: str, new: str) -> tuple[int, int, list[str]] | None:
    a, b = old.splitlines(), new.splitlines()
    ops = [op for op in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if op[0] != "equal"]
    if not ops:
        return None
    i1, i2, j1, j2 = ops[0][1], ops[-1][2], ops[0][3], ops[-1][4]
    if i1 == i2:
        if i1 > 0:
            i1, j1 = i1 - 1, j1 - 1
        else:
            i2, j2 = i2 + 1, j2 + 1
    return i1 + 1, i2, b[j1:j2]

def render_docstring(text: str, indent: str, prefix: str = "", quote: str = '"""') -> list[str]:
    body = (text or "").strip("\n").replace(quote, "\\" + quote[0] + quote[1:])
    if "\\" in body and "r" not in prefix.lower():
        prefix = "r" + prefix

    lines = body.splitlines() or [""]
    if len(lines) == 1:
        return [f"{indent}{prefix}{quote}{lines[0]}{quote}"]
    rest = [f"{indent}{line}" if line.strip() else "" for line in lines[1:]]
    return [f"{indent}{prefix}{quote}{lines[0]}", *rest, f"{indent}{quote}"]

def replace_lines(text: str, start: int, end: int, new_lines: list[str]) -> str:
    lines = text.splitlines()
    tail = "\n" if text.endswith("\n") or not text else ""
    lines[start - 1:end] = new_lines
    return "\n".join(lines) + tail

def docstring_edit(text: str, fragment: Fragment, new_text: str) -> str:
    lines = text.splitlines()
    first = lines[fragment.start_line - 1]
    m = OPENING.match(first)
    if not m:
        raise Manual("the docstring does not start its own line")
    indent, prefix, quote = m.group(1), m.group(2), m.group(3)
    if not lines[fragment.end_line - 1].rstrip().endswith(quote):
        raise Manual("code follows the closing quotes of the docstring")
    if len(quote) == 1:
        quote = '"""'
    return replace_lines(text, fragment.start_line, fragment.end_line, render_docstring(new_text, indent, prefix, quote))

def body_start(text: str, entity: Entity) -> tuple[int, str]:
    lines = text.splitlines()
    block = "\n".join(lines[entity.start_line - 1:entity.end_line])
    tree = ast.parse(textwrap.dedent(block))
    node = tree.body[0]
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) or not node.body:
        raise Manual("the entity is not a function or a class")

    first = node.body[0]
    line_no = entity.start_line + first.lineno - 1
    if line_no == entity.start_line + node.lineno - 1:
        raise Manual("the body is on the same line as the definition")
    target = lines[line_no - 1]
    return line_no, target[:len(target) - len(target.lstrip())]

def docstring_insert(text: str, entity: Entity, new_text: str) -> str:
    if entity.docstring:
        raise Manual("the entity already has a docstring")
    line_no, indent = body_start(text, entity)
    lines = text.splitlines()
    lines[line_no - 1:line_no - 1] = render_docstring(new_text, indent)
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")

def readme_edit(text: str, fragment: Fragment, new_text: str) -> str:
    lines = text.splitlines()
    old = lines[fragment.start_line - 1:fragment.end_line]
    lead = len(old) - len(list(dropwhile_blank(old)))
    trail = len(old) - len(list(dropwhile_blank(reversed(old))))
    body = (new_text or "").strip("\n").splitlines()
    return replace_lines(text, fragment.start_line, fragment.end_line, [""] * lead + body + [""] * trail)

def dropwhile_blank(lines):
    started = False
    for line in lines:
        if started or line.strip():
            started = True
            yield line

def _scalar(value) -> str:
    return json.dumps(str(value), ensure_ascii=False)


def _set_key(text: str, node: yaml.MappingNode, key: str, value, edits: list) -> None:
    for k, v in node.value:
        if k.value == key:
            if not isinstance(v, yaml.ScalarNode):
                raise Manual(f"`{key}` is not a plain value")
            edits.append((v.start_mark.index, v.end_mark.index, _scalar(value)))
            return
    if node.flow_style or not node.value:
        raise Manual(f"cannot insert `{key}` into a flow mapping")
    column = node.value[0][0].start_mark.column
    line = " " * column + f"{key}: {_scalar(value)}\n"
    anchors = [v for k, v in node.value if k.value == "summary"] + [node.value[0][1]]
    for v in anchors:
        if isinstance(v, yaml.ScalarNode) and v.start_mark.line == v.end_mark.line:
            cut = text.find("\n", v.end_mark.index)
            cut = len(text) if cut < 0 else cut + 1
            edits.append((cut, cut, line if text[cut - 1:cut] == "\n" else "\n" + line))
            return
    raise Manual(f"cannot find where to insert `{key}`")

def _operation(root, route: str, method: str):
    if not isinstance(root, yaml.MappingNode):
        return None
    for key, value in root.value:
        if key.value != "paths" or not isinstance(value, yaml.MappingNode):
            continue
        for path_key, item in value.value:
            if normalize_route(path_key.value) != route or not isinstance(item, yaml.MappingNode):
                continue
            for method_key, op in item.value:
                if method_key.value.lower() == method and isinstance(op, yaml.MappingNode):

                    return op
    return None

def yaml_edit(text: str, route: str, method: str, fields: dict) -> str:
    op = _operation(yaml.compose(text), route, method)
    if op is None:
        raise Manual(f"operation {method.upper()} {route} is not found in the specification")
    edits: list[tuple[int, int, str]] = []
    for key in ("summary", "description"):
        if fields.get(key):
            _set_key(text, op, key, fields[key], edits)
    children = {k.value: v for k, v in op.value}
    for name, desc in (fields.get("parameters") or {}).items():
        items = children.get("parameters")
        found = [p for p in (items.value if isinstance(items, yaml.SequenceNode) else [])
                 if isinstance(p, yaml.MappingNode) and any(k.value == "name" and v.value == name for k, v in p.value)]
        if not found:
            raise Manual(f"parameter `{name}` is not declared in the specification")
        _set_key(text, found[0], "description", desc, edits)
    for code, desc in (fields.get("responses") or {}).items():
        responses = children.get("responses")
        found = [v for k, v in (responses.value if isinstance(responses, yaml.MappingNode) else [])
                 if str(k.value) == str(code) and isinstance(v, yaml.MappingNode)]
        if not found:
            raise Manual(f"response `{code}` is not declared in the specification")
        _set_key(text, found[0], "description", desc, edits)
    for start, end, value in sorted(edits, key=lambda e: (e[0], e[1]), reverse=True):
        text = text[:start] + value + text[end:]
    return text

def json_edit(text: str, route: str, method: str, fields: dict) -> str:
    spec = json.loads(text)

    op = None
    for key, item in (spec.get("paths") or {}).items():
        if normalize_route(key) == route and isinstance(item, dict):
            op = item.get(method)
    if not isinstance(op, dict):
        raise Manual(f"operation {method.upper()} {route} is not found in the specification")
    for key in ("summary", "description"):
        if fields.get(key):
            op[key] = fields[key]
    for name, desc in (fields.get("parameters") or {}).items():
        found = [p for p in op.get("parameters") or [] if isinstance(p, dict) and p.get("name") == name]
        if not found:
            raise Manual(f"parameter `{name}` is not declared in the specification")
        found[0]["description"] = desc
    for code, desc in (fields.get("responses") or {}).items():
        resp = (op.get("responses") or {}).get(str(code))
        if not isinstance(resp, dict):
            raise Manual(f"response `{code}` is not declared in the specification")
        resp["description"] = desc
    return json.dumps(spec, ensure_ascii=False, indent=2) + ("\n" if text.endswith("\n") else "")

def route_edit(text: str, fragment: Fragment, fields: dict) -> str:
    if fields.get("parameters") or fields.get("responses"):
        raise Manual("parameters and responses of a route declaration are edited manually")
    lines = text.splitlines()
    line = lines[fragment.start_line - 1]
    for key in ("summary", "description"):
        if not fields.get(key):
            continue
        pattern = re.compile(rf"(\b{key}\s*=\s*)([\"'])(.*?)(?<!\\)\2")
        if not pattern.search(line):
            raise Manual(f"`{key}` is not on the decorator line")

        value = json.dumps(str(fields[key]), ensure_ascii=False)
        line = pattern.sub(lambda m: m.group(1) + value, line, count=1)
    return replace_lines(text, fragment.start_line, fragment.start_line, [line])

def api_edit(text: str, fragment: Fragment, fields: dict) -> str:
    if fragment.entity:
        return route_edit(text, fragment, fields)
    if fragment.path.endswith(".json"):
        return json_edit(text, fragment.route, fragment.method, fields)
    return yaml_edit(text, fragment.route, fragment.method, fields)

def apply_one(text: str, proposal: dict, fragment: Fragment | None, entity: Entity | None) -> str:
    if proposal.get("create"):
        if entity is None:
            raise Manual("the entity no longer exists")
        return docstring_insert(text, entity, proposal["new_text"])
    if fragment is None:
        raise Manual("the fragment no longer exists")
    if digest(fragment.text) != proposal.get("old_hash", digest(proposal["old_text"])):
        raise Manual("the fragment text changed after the proposal was made; run propose again")
    if fragment.kind == DOCSTRING:
        return docstring_edit(text, fragment, proposal["new_text"])
    if fragment.kind == README:
        return readme_edit(text, fragment, proposal["new_text"])
    if fragment.kind == API:
        return api_edit(text, fragment, proposal.get("fields") or {})
    raise Manual(f"unknown fragment kind {fragment.kind}")

def selected(proposals: list[dict], only: list[str] | None, include_authored: bool) -> tuple[list[dict], list]:
    chosen, skipped = [], []
    wanted = set(only or [])
    for p in proposals:

        pid = p["fragment_id"]
        if wanted and pid not in wanted:
            continue
        if p["status"] not in ("ok", "unresolved") or (p.get("new_text") is None and p.get("fields") is None):
            skipped.append((pid, f"status {p['status']}"))
        elif p["status"] == "unresolved" and not wanted:
            skipped.append((pid, "verifier errors remain; apply it explicitly with --only"))
        elif p.get("origin") == AUTHORED and not (wanted or include_authored):
            skipped.append((pid, "authored fragment: confirm it explicitly with --only (rule 1 of 2.5.3)"))
        else:
            chosen.append(p)
    return chosen, skipped

def prepare(root: str | Path, config: dict, cache_repo: str | Path | None = None):
    cache = repo_cache(cache_repo or root)
    graph, _ = build_graph(root, config, cache=cache)
    entities = {e.qualname: e for e in parse_repository(root, config, cache=cache)[0]}
    return graph, entities

def apply_proposals(root: str | Path, proposals: list[dict], config: dict, only: list[str] | None = None,
                    include_authored: bool = False, write: bool = True, prepared=None) -> ApplyResult:
    root = Path(root)
    result = ApplyResult()
    chosen, result.skipped = selected(proposals, only, include_authored)
    if not chosen:
        return result
    graph, entities = prepared or prepare(root, config)
    texts: dict[str, str] = {}
    originals: dict[str, tuple[str, str]] = {}
    order = sorted(chosen, key=lambda p: (p["path"], -p["start_line"]))
    for p in order:
        path = p["path"]

        if path not in texts:
            originals[path] = read_source(root / path)
            texts[path] = originals[path][0]
        fragment = graph.fragments.get(p["fragment_id"])
        entity = entities.get(p["entities"][0]) if p.get("entities") else None
        try:
            changed = apply_one(texts[path], p, fragment, entity)
            if changed == texts[path]:
                result.skipped.append((p["fragment_id"], "no change needed: the fragment is already up to date"))
                continue
            texts[path] = changed
            result.applied.append(p["fragment_id"])
        except (Manual, yaml.YAMLError, json.JSONDecodeError, SyntaxError, IndexError) as err:
            result.skipped.append((p["fragment_id"], str(err)))
    for path, new in texts.items():
        old, eol = originals[path]
        if new != old:
            result.files[path] = (old, new)
            if write:
                write_source(root / path, new, eol)
    return result

def commit(root: str | Path, result: ApplyResult, config: dict) -> str | None:
    if not result.files:
        return None
    trailer = config.get("updates", {}).get("trailer", DEFAULT_TRAILER)
    git(root, "add", "--", *result.files)
    body = "\n".join(f"- {f}" for f in result.applied)
    git(root, "commit", "-q", "-m", f"docs: apply docsync proposals\n\n{body}\n\n{trailer}")
    return git(root, "rev-parse", "HEAD").decode().strip()