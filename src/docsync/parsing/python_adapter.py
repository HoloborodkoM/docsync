from __future__ import annotations

import ast
import inspect
import textwrap

import tree_sitter_python as tsp
from tree_sitter import Language, Node, Parser

from .base import LanguageAdapter, register, to_posix
from .model import Entity, Param, SkipFile

PY_LANGUAGE = Language(tsp.language(), "python")

DEF_TYPES = ("function_definition", "class_definition")
NESTED_BLOCKS = ("if_statement", "try_statement", "with_statement", "block", "else_clause",
                 "elif_clause", "except_clause", "finally_clause")

def node_text(node: Node | None, src: bytes) -> str:
    if node is None:
        return ""
    return src[node.start_byte:node.end_byte].decode("utf-8", errors="replace")

def find_docstring(block: Node | None) -> Node | None:
    if block is None:
        return None
    for child in block.named_children:
        if child.type == "comment":
            continue
        if child.type == "expression_statement" and child.named_child_count == 1 \
                and child.named_children[0].type in ("string", "concatenated_string"):
            return child
        return None
    return None

def docstring_value(node: Node, src: bytes) -> str:
    raw = node_text(node, src).strip()
    try:
        value = ast.literal_eval(raw)
        if isinstance(value, bytes):
            value = value.decode("utf-8", errors="replace")
    except (ValueError, SyntaxError):
        value = raw.strip("\"'")
    return inspect.cleandoc(str(value))

class PythonAdapter(LanguageAdapter):
    name = "python"
    extensions = (".py",)

    def __init__(self) -> None:
        self._parser = Parser()
        self._parser.set_language(PY_LANGUAGE)

    def module_qualname(self, path: str) -> str:
        parts = to_posix(path).split("/")
        if len(parts) > 1 and parts[0] in ("src", "lib"):
            parts = parts[1:]
        if parts[-1].endswith(".py"):
            parts[-1] = parts[-1][:-3]
        if parts[-1] == "__init__" and len(parts) > 1:

            parts = parts[:-1]
        return ".".join(p for p in parts if p)

    def parse_tree(self, source: str | bytes):
        src = source.encode("utf-8") if isinstance(source, str) else source
        return self._parser.parse(src), src

    def parse_source(self, source: str | bytes, path: str) -> list[Entity]:
        tree, src = self.parse_tree(source)
        root = tree.root_node
        if root.has_error:
            raise SkipFile(path, "syntax error (ERROR node), file skipped")
        path = to_posix(path)
        module = self.module_qualname(path)
        entities = [self._module_entity(root, src, path, module)]
        self._walk(root, src, path, module, in_class=False, out=entities)
        return entities

    def _walk(self, node: Node, src: bytes, path: str, parent: str,
              in_class: bool, out: list[Entity]) -> None:
        for child in node.named_children:
            definition = child
            if child.type == "decorated_definition":
                definition = child.child_by_field_name("definition")
            if definition is None or definition.type not in DEF_TYPES:
                if child.type in NESTED_BLOCKS:
                    self._walk(child, src, path, parent, in_class, out)
                continue
            entity = self._definition_entity(child, definition, src, path, parent, in_class)
            out.append(entity)
            body = definition.child_by_field_name("body")
            if body is not None:

                self._walk(body, src, path, entity.qualname,
                           definition.type == "class_definition", out)

    def _module_entity(self, root: Node, src: bytes, path: str, module: str) -> Entity:
        entity = Entity(qualname=module, name=module.rsplit(".", 1)[-1], kind="module",
                        path=path, start_line=1, end_line=root.end_point[0] + 1,
                        start_byte=0, end_byte=len(src))
        self._normalize(entity, root, find_docstring(root), src)
        return entity

    def _definition_entity(self, outer: Node, definition: Node, src: bytes, path: str,
                           parent: str, in_class: bool) -> Entity:
        name = node_text(definition.child_by_field_name("name"), src)
        kind = "function" if definition.type == "function_definition" else "class"
        body = definition.child_by_field_name("body")
        entity = Entity(qualname=f"{parent}.{name}", name=name, kind=kind, path=path,
                        start_line=outer.start_point[0] + 1, end_line=outer.end_point[0] + 1,
                        start_byte=outer.start_byte, end_byte=outer.end_byte,
                        parent=parent, is_method=(kind == "function" and in_class))
        header_end = body.start_byte if body is not None else outer.end_byte
        entity.signature = " ".join(src[outer.start_byte:header_end].decode("utf-8").split())
        if kind == "function":
            entity.params = self._params(definition.child_by_field_name("parameters"), src)
            ret = definition.child_by_field_name("return_type")
            entity.returns = node_text(ret, src) if ret is not None else None
        self._normalize(entity, outer, find_docstring(body), src)
        return entity

    def _params(self, params: Node | None, src: bytes) -> list[Param]:
        result: list[Param] = []
        for p in (params.named_children if params is not None else []):
            if p.type == "identifier":

                result.append(Param(node_text(p, src)))
            elif p.type in ("default_parameter", "typed_default_parameter"):
                ann, val = p.child_by_field_name("type"), p.child_by_field_name("value")
                result.append(Param(node_text(p.child_by_field_name("name"), src),
                                    annotation=node_text(ann, src) if ann else None,
                                    default=node_text(val, src) if val else None))
            elif p.type == "typed_parameter":
                inner, ann = p.named_children[0], p.child_by_field_name("type")
                param = self._splat(inner, src) or Param(node_text(inner, src))
                param.annotation = node_text(ann, src) if ann else None
                result.append(param)
            elif p.type in ("list_splat_pattern", "dictionary_splat_pattern"):
                result.append(self._splat(p, src))
        return result

    @staticmethod
    def _splat(node: Node, src: bytes) -> Param | None:
        if node.type == "list_splat_pattern":
            return Param(node_text(node, src).lstrip("*"), kind="var_positional")
        if node.type == "dictionary_splat_pattern":
            return Param(node_text(node, src).lstrip("*"), kind="var_keyword")
        return None

    def _normalize(self, entity: Entity, node: Node, doc: Node | None, src: bytes) -> None:
        skip = self._comment_ranges(node)
        if doc is not None:
            entity.docstring = docstring_value(doc, src)
            entity.docstring_lines = (doc.start_point[0] + 1, doc.end_point[0] + 1)
            skip.append((doc.start_byte, doc.end_byte))
        entity.code_text = self._text_without(src, node.start_byte, node.end_byte, skip)
        entity.tokens = tuple(self._leaves(node, src, doc))

    @staticmethod
    def _comment_ranges(node: Node) -> list[tuple[int, int]]:
        ranges, stack = [], [node]
        while stack:
            current = stack.pop()
            if current.type == "comment":
                ranges.append((current.start_byte, current.end_byte))
            else:
                stack.extend(current.children)
        return ranges

    @staticmethod
    def _text_without(src: bytes, start: int, end: int, skip: list[tuple[int, int]]) -> str:
        pieces, pos = [], start
        for s, e in sorted(skip):
            if s >= pos and e <= end:
                pieces.append(src[pos:s])
                pos = e
        pieces.append(src[pos:end])
        line_start = src.rfind(b"\n", 0, start) + 1
        indent = src[line_start:start].decode("utf-8")
        text = b"".join(pieces).decode("utf-8", errors="replace")
        if not indent.strip():
            text = indent + text
        lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
        return textwrap.dedent("\n".join(lines))

    @staticmethod
    def _leaves(node: Node, src: bytes, doc: Node | None):
        stack = [node]
        while stack:
            current = stack.pop()

            if current.type == "comment":
                continue
            if doc is not None and current.start_byte == doc.start_byte \
                    and current.end_byte == doc.end_byte and current.type == doc.type:
                continue
            if current.child_count == 0:
                yield current.type, node_text(current, src)
            else:
                stack.extend(reversed(current.children))

register(PythonAdapter)