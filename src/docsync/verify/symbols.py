from __future__ import annotations

import re

FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
INLINE = re.compile(r"``([^`]+)``|`([^`\n]+)`")
SPAN_NAME = re.compile(r"^@?([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*(?:\(.*\))?$")
CALL = re.compile(r"(?<![\w.])([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*\(")
FROM_IMPORT = re.compile(r"^\s*from\s+[\w.]+\s+import\s+\(?([\w, ]+)\)?")
DEFINED = [re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+(\w+)"),
           re.compile(r"^\s*([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s*(?::[^=]+)?=(?!=)"),
           re.compile(r"\bas\s+(\w+)"),
           re.compile(r"\bfor\s+([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s+in\b"),
           re.compile(r"^\s*import\s+([\w.]+)")]
REST_PARAM = re.compile(r"^\s*:param\s+(?:[^:]*\s)?\*{0,2}(\w+)\s*:", re.M)
GOOGLE_HEAD = re.compile(r"^(\s*)(Args|Arguments|Parameters|Keyword Args|Keyword Arguments|Other Parameters)\s*:\s*$")
GOOGLE_ITEM = re.compile(r"^\s*\*{0,2}(\w+)\s*(?:\([^)]*\))?\s*:")
NUMPY_ITEM = re.compile(r"^\*{0,2}(\w+)\s*(?::.*)?$")

def split_code(text: str) -> tuple[str, list[str]]:
    prose, blocks, current, fence = [], [], [], None
    for line in (text or "").splitlines():
        m = FENCE.match(line)
        if m:
            if fence is None:
                fence, current = m.group(1)[0], []
            elif m.group(1)[0] == fence:
                blocks.append("\n".join(current))
                fence = None
            continue
        if fence is not None:
            current.append(line)
        elif line.lstrip().startswith(">>> ") or line.lstrip().startswith("... "):
            blocks.append(line.lstrip()[4:])
        else:
            prose.append(line)
    if fence is not None and current:
        blocks.append("\n".join(current))
    return "\n".join(prose), blocks

def code_names(block: str) -> list[str]:
    defined: set[str] = set()
    for line in block.splitlines():
        for pattern in DEFINED:
            for m in pattern.finditer(line):
                defined.update(n.strip() for n in m.group(1).split(","))
    names = []
    for line in block.splitlines():
        m = FROM_IMPORT.match(line)
        if m:
            names.extend(n.strip().split(" as ")[0] for n in m.group(1).split(",") if n.strip())
            continue
        for m in CALL.finditer(line):
            chain = m.group(1).split(".")
            if chain[0] in defined:
                if len(chain) > 1:
                    names.append(chain[-1])
                continue
            names.append(m.group(1))
    return names

def text_symbols(text: str) -> list[str]:
    prose, blocks = split_code(text)
    found = []
    for m in INLINE.finditer(prose):
        span = (m.group(1) or m.group(2)).strip()
        name = SPAN_NAME.match(span)
        if name:
            found.append(name.group(1))
    for block in blocks:
        found.extend(code_names(block))
    return list(dict.fromkeys(found))

def documented_params(text: str) -> list[str]:
    names = REST_PARAM.findall(text or "")
    lines = (text or "").splitlines()
    i = 0
    while i < len(lines):
        head = GOOGLE_HEAD.match(lines[i])
        if head:
            base = len(head.group(1))
            i += 1
            while i < len(lines) and (not lines[i].strip() or len(lines[i]) - len(lines[i].lstrip()) > base):
                item = GOOGLE_ITEM.match(lines[i])
                if item and len(lines[i]) - len(lines[i].lstrip()) <= base + 4:
                    names.append(item.group(1))
                i += 1
            continue
        if lines[i].strip() == "Parameters" and i + 1 < len(lines) and set(lines[i + 1].strip()) == {"-"}:
            indent = len(lines[i]) - len(lines[i].lstrip())
            i += 2
            while i < len(lines):
                line = lines[i]
                if i + 1 < len(lines) and line.strip() and set(lines[i + 1].strip()) == {"-"}:
                    break
                if line.strip() and len(line) - len(line.lstrip()) == indent:
                    item = NUMPY_ITEM.match(line.strip())
                    if item:
                        names.extend(n.strip().lstrip("*") for n in line.split(":")[0].split(","))
                i += 1
            continue
        i += 1
    return list(dict.fromkeys(n for n in names if n))

def mentions(text: str, name: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text or "") is not None