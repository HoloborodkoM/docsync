from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from ..links import API, DOCSTRING, README
from .styles import STYLES

SYSTEM = ("You maintain software documentation. You update one documentation fragment so that it matches "
          "the new version of the code. You change only the statements affected by the change and keep "
          "all other text verbatim.")

SYSTEM_CREATE = ("You maintain software documentation. You write documentation for code that has none, describing "
                 "only what the code actually does.")

UNITS = {DOCSTRING: "docstring", README: "README section", API: "descriptive fields of the API operation"}
TEXT_RE = re.compile(r"<<<(?!CURRENT|JSON)(?:TEXT)?[ \t]*\n?(.*?)(?:\n?[ \t]*TEXT>>>|\n[ \t]*>>>[ \t]*(?=\n|\Z)|\Z)", re.S)
QUOTED_RE = re.compile(r'[rRuU]?("""|\'\'\')\n?(.*?)\n?[ \t]*\1', re.S)
FENCE_RE = re.compile(r"^```[\w-]*[ \t]*\n(.*?)\n?```$", re.S)
JSON_RE = re.compile(r"<<<JSON[ \t]*\n(.*?)\n?[ \t]*JSON>>>", re.S)

@dataclass
class CodePair:
    qualname: str
    old_code: str
    new_code: str
    signature: list[str] | None = None

@dataclass
class TargetInput:
    kind: str
    current_text: str
    pairs: list[CodePair]
    discrepancy: list[str] = field(default_factory=list)
    style: str = "plain"
    route: str | None = None

def _code(text: str) -> str:
    return f"```python\n{text}\n```"

def creating(t: TargetInput) -> bool:
    return not (t.current_text or "").strip()

def task_block(t: TargetInput) -> str:
    if creating(t):
        return (f"TASK: Write a {UNITS[t.kind]} for the code below (initial generation). "
                "Describe what the code does, its parameters and its result; do not invent behaviour.")
    return (f"TASK: Update the {UNITS[t.kind]} so that it matches the new version of the code. "
            "Change only the statements affected by the change.")

def input_block(t: TargetInput) -> str:
    parts = ["INPUT"]
    for pair in t.pairs:
        if pair.old_code:
            parts.append(f"Old code of {pair.qualname}:\n{_code(pair.old_code)}")
            parts.append(f"New code of {pair.qualname}:\n{_code(pair.new_code)}")
        else:
            parts.append(f"Code of {pair.qualname}:\n{_code(pair.new_code)}")
    if not creating(t):
        parts.append(f"Current text:\n<<<CURRENT\n{t.current_text}\nCURRENT>>>")
    if t.discrepancy:
        parts.append("Detected discrepancy:\n" + "\n".join(f"- {line}" for line in t.discrepancy))
    return "\n\n".join(parts)

def constraints_block(t: TargetInput) -> str:
    rules = ["Mention only symbols and parameters that exist in the new code."]
    if creating(t):
        rules.append("Write in the natural language of the other documentation in the context; use English if there is none.")
    else:
        rules += ["Keep unchanged sentences verbatim.", "Write in the same natural language as the current text."]
    if t.kind == DOCSTRING:
        rules.append(f"Keep the docstring style: {STYLES.get(t.style, t.style)}.")
        params = [p for pair in t.pairs for p in (pair.signature or [])]
        if params:
            rules.append("Document parameters only from the new signature: " + ", ".join(params) + ".")
    elif t.kind == README:
        rules.append("Keep the heading line and the Markdown structure of the section; do not touch other sections.")
    else:
        rules.append("Do not change the path, the HTTP method or schemas"
                     + (f" ({t.route})." if t.route else "."))
    return "CONSTRAINTS:\n" + "\n".join(f"- {r}" for r in rules)

def format_block(t: TargetInput) -> str:
    if t.kind == API:
        return ("RESPONSE FORMAT: return only a JSON object between the lines <<<JSON and JSON>>> with the keys "
                "summary, description, parameters (parameter name -> description) and responses "
                "(status code -> description); omit keys that do not change.")
    if t.kind == DOCSTRING:
        what = "the docstring content without quotes and without indentation"
    else:
        what = "the whole section including its heading"
    return f"RESPONSE FORMAT: return only {what} between the lines <<<TEXT and TEXT>>>."

def context_block(rendered: list[str]) -> str:
    if not rendered:
        return "CONTEXT: none."
    return "CONTEXT (ordered by priority):\n\n" + "\n\n".join(rendered)

def build_messages(t: TargetInput, rendered_context: list[str]) -> list[dict]:
    head = "\n\n".join([task_block(t), input_block(t)])
    tail = "\n\n".join([constraints_block(t), format_block(t)])
    user = "\n\n".join([head, context_block(rendered_context), tail])
    return [{"role": "system", "content": system_for(t)}, {"role": "user", "content": user}]

def system_for(t: TargetInput) -> str:
    return SYSTEM_CREATE if creating(t) else SYSTEM

def fixed_parts(t: TargetInput) -> tuple[str, str]:
    instruction = "\n\n".join([system_for(t), task_block(t), constraints_block(t), format_block(t)])
    return instruction, input_block(t)

def retry_message(errors: list[str]) -> dict:
    lines = "\n".join(f"- {e}" for e in errors)
    return {"role": "user", "content": f"The verifier found problems in your answer:\n{lines}\n"
                                        "Fix them and return the full answer again in the same format."}

def parse_response(kind: str, raw: str) -> tuple[str | None, dict | None, str | None]:
    if kind == API:
        m = JSON_RE.search(raw or "")
        if not m:
            return None, None, "response format: the JSON block between <<<JSON and JSON>>> is missing"
        try:
            fields = json.loads(m.group(1))
        except json.JSONDecodeError as err:
            return None, None, f"response format: invalid JSON ({err.msg})"
        if not isinstance(fields, dict):
            return None, None, "response format: a JSON object is expected"
        return None, fields, None
    m = TEXT_RE.search(raw or "")
    text = m.group(1) if m else None
    if text is None and kind == DOCSTRING:
        quoted = QUOTED_RE.search(raw or "")
        text = quoted.group(2) if quoted else None
    if text is not None:
        text = clean_text(text, kind)
    if not text:
        return None, None, "response format: the text between <<<TEXT and TEXT>>> is missing"
    return text, None, None

def clean_text(text: str, kind: str) -> str:
    text = text.strip("\n").strip()
    fence = FENCE_RE.match(text)
    if fence:
        text = fence.group(1).strip()
    if kind == DOCSTRING:
        quoted = QUOTED_RE.fullmatch(text)
        if quoted:
            text = quoted.group(2).strip()
    return text