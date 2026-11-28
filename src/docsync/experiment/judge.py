from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path

from ..generation.client import ChatClient, GenerationError
from ..progress import Ticker, stage
from .b3 import raw_diff
from .data import Target, append_jsonl, read_jsonl

CRITERIA = ("correspondence", "completeness", "clarity")
SYSTEM = ("You are a strict reviewer of software documentation. You grade documentation texts against the code "
          "they describe, following the rubric exactly.")
RUBRIC = ("Rubric, each criterion from 1 (worst) to 5 (best):\n"
          "- correspondence: every statement agrees with the new code; nothing refers to removed or non-existent "
          "names;\n"
          "- completeness: the behaviour changed by the code change is described;\n"
          "- clarity: the text is clear and well formed for its kind of documentation.\n"
          "Judge the content, not the length.")
OBJECT = re.compile(r"\{.*\}", re.S)

def candidate_text(item: dict | None) -> str:
    if not item:
        return ""
    if item.get("new_text") is not None:
        return item["new_text"]
    return json.dumps(item.get("fields") or {}, ensure_ascii=False)

def order_of(key: str, seed: int) -> bool:
    """Random but reproducible order of the two candidates (position bias, 2.2.3.4)."""
    digest = int(hashlib.sha1(f"{seed}:{key}".encode()).hexdigest()[:8], 16)
    return random.Random(digest).random() < 0.5

def judge_messages(target: Target, first: str, second: str) -> list[dict]:
    diffs = "\n\n".join(f"Change of {p.entity_new}:\n```diff\n{raw_diff(p)}\n```" for p in target.pairs)
    user = (f"{RUBRIC}\n\nCode change (docstrings are hidden):\n{diffs}\n\n"
            f"Documentation before the change ({target.first.fragment_kind}):\n<<<OLD\n{target.first.fragment_text}\nOLD>>>\n\n"
            f"Candidate A:\n<<<A\n{first}\nA>>>\n\nCandidate B:\n<<<B\n{second}\nB>>>\n\n"
            'Return only JSON: {"A": {"correspondence": n, "completeness": n, "clarity": n}, '
            '"B": {"correspondence": n, "completeness": n, "clarity": n}}')
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]

def parse_grades(text: str) -> dict | None:
    m = OBJECT.search(text or "")
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
        return {side: {c: int(data[side][c]) for c in CRITERIA} for side in ("A", "B")}
    except (ValueError, KeyError, TypeError):
        return None

def run_judge(targets: list[Target], with_ctx: dict, without_ctx: dict, client: ChatClient, path: Path,
              seed: int, limit: int | None = None) -> dict[str, dict]:
    """LLM-as-a-Judge on positive fragments: the two configurations of the system in random order."""
    done = read_jsonl(path)
    todo = [t for t in targets if t.key not in done and t.key in with_ctx and t.key in without_ctx]
    if limit is not None:
        todo = todo[:limit]
    stage(f"judge: {len(done)} judged, {len(todo)} to judge with {client.model}")
    ticker = Ticker("judged fragments", total=len(todo))
    for target in todo:
        swap = order_of(target.key, seed)
        texts = {"ctx": candidate_text(with_ctx[target.key]), "noctx": candidate_text(without_ctx[target.key])}
        sides = ("noctx", "ctx") if swap else ("ctx", "noctx")
        grades = None
        for _ in range(2):
            try:
                c = client.complete(judge_messages(target, texts[sides[0]], texts[sides[1]]))
            except GenerationError as err:
                stage(f"judge failed for {target.key}: {err}; run the command again to retry")
                ticker.done()
                return done
            grades = parse_grades(c.text)
            if grades:
                break
        if grades is None:
            stage(f"judge returned no valid JSON for {target.key}; it is skipped")
            continue
        item = {"key": target.key, sides[0]: grades["A"], sides[1]: grades["B"], "order": list(sides),
                "prompt_tokens": c.prompt_tokens, "completion_tokens": c.completion_tokens,
                "cost": round(client.cost(c), 8)}
        append_jsonl(path, item)
        done[item["key"]] = item
        ticker.tick()
    ticker.done()
    return done