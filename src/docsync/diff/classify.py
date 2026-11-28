from __future__ import annotations

import ast

from ..parsing import Entity

def compact(text: str) -> str:
    return "".join(text.split())

def signature_changed(old: Entity, new: Entity) -> bool:
    return compact(old.signature) != compact(new.signature)

def local_names(entity: Entity) -> set[str]:
    if entity.kind != "function":
        return set()
    try:
        tree = ast.parse(entity.code_text)
    except SyntaxError:
        return set()
    func = tree.body[0]
    params = {a.arg for a in ast.walk(func.args) if isinstance(a, ast.arg)}
    names = set()
    for node in ast.walk(func):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.add(node.name)
    return names - params

def renamed_locals(old: Entity, new: Entity) -> dict[str, str] | None:
    if len(old.tokens) != len(new.tokens):
        return None

    mapping: dict[str, str] = {}
    for (t1, v1), (t2, v2) in zip(old.tokens, new.tokens):
        if t1 != t2 or (v1 != v2 and t1 != "identifier"):
            return None
        if v1 != v2:
            mapping[v1] = v2
    if not mapping or len(set(mapping.values())) != len(mapping):
        return None
    reverse = {v: k for k, v in mapping.items()}
    for (t1, v1), (_, v2) in zip(old.tokens, new.tokens):
        if t1 == "identifier" and (mapping.get(v1, v2) != v2 or reverse.get(v2, v1) != v1):
            return None
    old_locals, new_locals = local_names(old), local_names(new)
    if not set(mapping) <= old_locals or not set(mapping.values()) <= new_locals:
        return None
    return mapping

def change_class(old: Entity, new: Entity) -> str:
    if signature_changed(old, new):
        return "signature"
    if old.fingerprint == new.fingerprint or renamed_locals(old, new) is not None:
        return "cosmetic"
    return "body"