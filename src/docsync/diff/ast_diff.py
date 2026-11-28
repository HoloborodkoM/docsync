from __future__ import annotations

from dataclasses import dataclass, field

import code_tokenize.parsers as ct_parsers
from code_diff.ast import ASTNode, parse_ast
from code_diff.gumtree import compute_chawathe_edit_script, gumtree_editmap, gumtree_isomap
from code_diff.gumtree.ops import Delete, Insert, Move, Update
from code_diff.gumtree.utils import postorder_traversal
from tree_sitter import Parser

from ..parsing.python_adapter import PY_LANGUAGE

_original_loader = ct_parsers.load_language

def _load_language(lang: str):
    if lang == "python":
        return PY_LANGUAGE
    return _original_loader(lang)

ct_parsers.load_language = _load_language

LITERALS = {"integer", "float", "string", "true", "false", "none"}
CONTENT_LEAVES = LITERALS | {"identifier"}
OPERATOR_PARENTS = {"binary_operator", "comparison_operator", "boolean_operator",
                    "unary_operator", "not_operator", "augmented_assignment"}
OPERATORS = {"+", "-", "*", "/", "//", "%", "**", "@", "<<", ">>", "&", "|", "^", "~",
             "<", ">", "<=", ">=", "==", "!=", "in", "not", "is", "and", "or",
             "+=", "-=", "*=", "/=", "//=", "%=", "**=", "@=", "<<=", ">>=", "&=", "|=", "^="}
CONDITION_OWNERS = {"if_statement", "elif_clause", "while_statement", "for_statement"}
NOT_CONDITION = {"block", "else_clause", "elif_clause", "except_clause", "finally_clause"}
RETURN_OWNERS = {"return_statement", "yield"}
HEADER_PARTS = {"parameters", "lambda_parameters", "decorator", "type"}
DEFINITIONS = {"function_definition", "class_definition"}

@dataclass
class AstDiff:
    similarity: float
    operations: list = field(default_factory=list)
    sigma: int = 0
    reasons: list[str] = field(default_factory=list)

_skeleton_parser = Parser()
_skeleton_parser.set_language(PY_LANGUAGE)

def skeleton(code: str) -> str:
    src = code.encode("utf-8")
    tree = _skeleton_parser.parse(src)
    bodies, stack = [], [tree.root_node]
    while stack:
        node = stack.pop()
        if node.type == "function_definition":
            body = node.child_by_field_name("body")
            if body is not None:
                bodies.append((body.start_byte, body.end_byte))
                continue
        stack.extend(node.children)
    for start, end in sorted(bodies, reverse=True):
        src = src[:start] + b"..." + src[end:]
    return src.decode("utf-8", errors="replace")

def parse(code: str):
    return parse_ast(code, lang="python")

def _mapping(src, dst):
    min_height = 1
    isomap = gumtree_isomap(src, dst, min_height)
    while len(isomap) == 0 and min_height > 0:
        min_height -= 1
        isomap = gumtree_isomap(src, dst, min_height)
    return gumtree_editmap(isomap, src, dst, 100, 0.5)

def _content_leaves(tree, ignore: set[str]) -> list:
    return [n for n in postorder_traversal(tree)
            if not n.children and n.type in CONTENT_LEAVES and n.text not in ignore]

def similarity(src, dst, mapping, ignore: set[str]) -> float:
    left, right = _content_leaves(src, ignore), _content_leaves(dst, ignore)
    if not left or not right:
        return 0.0
    right_ids = {id(n) for n in right}
    left_ids = {id(n) for n in left}
    same = sum(1 for s, t in mapping
               if id(s) in left_ids and id(t) in right_ids and s.type == t.type and s.text == t.text)
    return 2 * same / (len(left) + len(right))

def compare(old_code: str, new_code: str, ignore: set[str] | None = None,
            with_script: bool = True, own_level: int = 1) -> AstDiff:
    src, dst = parse(old_code or "pass"), parse(new_code or "pass")
    mapping = _mapping(src, dst)
    result = AstDiff(similarity=similarity(src, dst, mapping, ignore or set()))
    if with_script:
        result.operations = list(compute_chawathe_edit_script(mapping, src, dst))
        result.sigma, result.reasons = structural_sign(result.operations, own_level)
    return result

def _chain_existing(node) -> list[tuple[str, bool, object]]:
    chain = []
    while node is not None:
        chain.append((node.type, True, node))
        node = node.parent
    return chain

def _chain(node, inserted_parent: dict) -> list[tuple[str, bool, object]]:
    chain = []
    while node is not None and not isinstance(node, ASTNode):
        chain.append((node.type, False, node))
        node = inserted_parent.get(node.node_id)
    return chain + _chain_existing(node)

def _operation_chain(op, inserted_parent: dict):
    if isinstance(op, Insert):
        return [(op.node[0], False, None)] + _chain(op.target_node, inserted_parent)
    if isinstance(op, Move):
        return [(op.node.type, True, op.node)] + _chain(op.target_node, inserted_parent)
    return _chain_existing(op.target_node)

def _is_operator_change(op, chain, deleted: set[int]) -> bool:
    if isinstance(op, Move) or len(chain) < 2:
        return False
    parent_type, parent_existing, parent = chain[1]
    return (chain[0][0] in OPERATORS and parent_type in OPERATOR_PARENTS
            and parent_existing and id(parent) not in deleted)

def _owner_below(chain, owners: set[str], deleted: set[int]):
    if chain[0][0] in LITERALS:
        return None
    for i in range(1, len(chain)):
        node_type, existing, node = chain[i]
        if node_type == "argument_list":
            return None
        if node_type in owners:
            if not existing or id(node) in deleted:
                return None
            return node_type, chain[i - 1][0]
    return None

def _describe(op) -> str:
    if isinstance(op, Update):
        return f"Update {op.target_node.type} '{op.target_node.text}' -> '{op.value}'"
    if isinstance(op, Insert):
        text = f" '{op.node[1]}'" if op.node[1] is not None else ""
        return f"Insert {op.node[0]}{text}"
    if isinstance(op, Move):
        return f"Move {op.node.type}"
    text = f" '{op.target_node.text}'" if op.target_node.text is not None else ""
    return f"Delete {op.target_node.type}{text}"

def structural_sign(operations: list, own_level: int = 1) -> tuple[int, list[str]]:
    inserted_parent = {op.insert_id: op.target_node for op in operations if isinstance(op, Insert)}
    deleted = {id(op.target_node) for op in operations if isinstance(op, Delete)}
    reasons = []
    for op in operations:
        chain = _operation_chain(op, inserted_parent)
        if any(t in HEADER_PARTS for t, _, _ in chain):
            continue
        if sum(1 for t, _, _ in chain if t in DEFINITIONS) > own_level:
            continue
        owner = _owner_below(chain, CONDITION_OWNERS, deleted)
        if owner and owner[1] not in NOT_CONDITION:
            reasons.append(f"row 3 (condition of {owner[0]}): {_describe(op)}")
        elif _owner_below(chain, RETURN_OWNERS, deleted):
            reasons.append(f"row 4 (return/yield): {_describe(op)}")
        elif _is_operator_change(op, chain, deleted):
            reasons.append(f"row 2 (operator): {_describe(op)}")
    return (1 if reasons else 0), reasons