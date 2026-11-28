from __future__ import annotations

import re

import yaml

from .model import API, Fragment

METHODS = ("get", "put", "post", "delete", "patch", "head", "options", "trace")

def normalize_route(route: str) -> str:
    route = re.sub(r"<(?:[^:>]+:)?([^>]+)>", r"{\1}", route.strip())
    return "/" + route.strip("/")

def operation_text(method: str, route: str, op: dict) -> str:
    lines = [f"{method.upper()} {route}"]
    for key in ("summary", "description"):
        if op.get(key):
            lines.append(str(op[key]).strip())
    for param in op.get("parameters") or []:
        if isinstance(param, dict) and param.get("name"):
            lines.append(f"parameter {param['name']}: {str(param.get('description', '')).strip()}")
    body = op.get("requestBody")
    if isinstance(body, dict) and body.get("description"):
        lines.append(f"request body: {str(body['description']).strip()}")
    for code, resp in (op.get("responses") or {}).items():
        if isinstance(resp, dict) and resp.get("description"):
            lines.append(f"response {code}: {str(resp['description']).strip()}")
    return "\n".join(lines)

def _line_index(text: str) -> dict[tuple[str, str], tuple[int, int]]:
    try:

        root = yaml.compose(text)
    except yaml.YAMLError:
        return {}
    index = {}
    if not isinstance(root, yaml.MappingNode):
        return index
    for key, value in root.value:
        if key.value != "paths" or not isinstance(value, yaml.MappingNode):
            continue
        for path_key, path_node in value.value:
            if not isinstance(path_node, yaml.MappingNode):
                continue
            for method_key, op_node in path_node.value:
                index[(path_key.value, method_key.value.lower())] = (
                    method_key.start_mark.line + 1, op_node.end_mark.line + 1)
    return index

def parse_spec(text: str, path: str) -> list[Fragment]:
    try:
        spec = yaml.safe_load(text)
    except yaml.YAMLError:
        return []
    if not isinstance(spec, dict) or not isinstance(spec.get("paths"), dict):
        return []
    lines = _line_index(text)
    fragments = []
    for route, item in spec["paths"].items():
        if not isinstance(item, dict):
            continue
        for method in METHODS:
            op = item.get(method)
            if not isinstance(op, dict):

                continue
            start, end = lines.get((route, method), (0, 0))
            fragments.append(Fragment(
                id=f"api:{method.upper()} {normalize_route(route)}", kind=API, path=path,
                title=f"{method.upper()} {route}", text=operation_text(method, route, op),
                start_line=start, end_line=end, method=method, route=normalize_route(route),
                operation_id=op.get("operationId")))
    return fragments