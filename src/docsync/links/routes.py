from __future__ import annotations

import ast
from dataclasses import dataclass

from ..parsing import Entity
from .model import API, Fragment
from .openapi import METHODS, normalize_route

@dataclass
class Route:
    method: str
    route: str
    handler: str
    operation_id: str | None
    summary: str | None
    description: str | None
    line: int

def _const(node) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None

def _methods(call: ast.Call, attr: str) -> list[str]:
    if attr in METHODS:
        return [attr]
    for kw in call.keywords:
        if kw.arg == "methods" and isinstance(kw.value, (ast.List, ast.Tuple)):
            return [m.lower() for m in (_const(v) for v in kw.value.elts) if m]
    return ["get"]


def routes_of(entity: Entity) -> list[Route]:
    if entity.kind != "function":
        return []
    func = None
    for code in (entity.code_text, entity.code_text + "\n    pass"):
        try:
            func = ast.parse(code).body[0]
            break
        except (SyntaxError, IndexError):
            continue
    if func is None:
        return []
    found = []
    for dec in getattr(func, "decorator_list", []):
        if not isinstance(dec, ast.Call) or not isinstance(dec.func, ast.Attribute):
            continue
        attr = dec.func.attr
        if attr not in METHODS and attr not in ("route", "api_route"):
            continue
        path = _const(dec.args[0]) if dec.args else None
        kw = {k.arg: _const(k.value) for k in dec.keywords if k.arg}
        path = path or kw.get("path")
        if path is None:
            continue
        for method in _methods(dec, attr):
            found.append(Route(method=method, route=normalize_route(path), handler=entity.qualname,
                               operation_id=kw.get("operation_id") or kw.get("endpoint"),
                               summary=kw.get("summary"), description=kw.get("description"),
                               line=entity.start_line + dec.lineno - 1))
    return found

def route_fragment(route: Route, entity: Entity) -> Fragment | None:

    parts = [p.strip() for p in (route.summary, route.description) if p]
    if not parts:
        return None
    text = "\n".join([f"{route.method.upper()} {route.route}"] + parts)
    return Fragment(id=f"api:{route.method.upper()} {route.route}", kind=API, path=entity.path,
                    title=f"{route.method.upper()} {route.route}", text=text,
                    start_line=route.line, end_line=route.line, entity=entity.qualname,
                    method=route.method, route=route.route, operation_id=route.operation_id)