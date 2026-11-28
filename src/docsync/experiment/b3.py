from __future__ import annotations

import difflib
import re

from ..generation.client import ChatClient, GenerationError
from ..progress import Ticker, stage
from .data import Pair, append_jsonl, read_jsonl

SYSTEM = ("You review changes in a software repository. You decide whether a documentation fragment must be "
          "updated after a code change.")
ANSWER = re.compile(r"\b(YES|NO)\b", re.I)

def raw_diff(pair: Pair) -> str:
    lines = difflib.unified_diff(pair.old_code.splitlines(), pair.new_code.splitlines(), "old", "new", lineterm="")
    return "\n".join(lines)

def b3_messages(pair: Pair) -> list[dict]:
    user = (f"Code change of {pair.entity_new} (unified diff; docstrings are hidden):\n```diff\n{raw_diff(pair)}\n```\n\n"
            f"Documentation fragment ({pair.fragment_kind}, {pair.fragment_id}):\n<<<DOC\n{pair.fragment_text}\nDOC>>>\n\n"
            "Must this fragment be updated so that it stays consistent with the new code? "
            "Answer with one word: YES or NO.")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]

def parse_answer(text: str) -> int | None:
    m = ANSWER.search(text or "")
    return None if m is None else int(m.group(1).upper() == "YES")

def run_b3(pairs: list[Pair], client: ChatClient, path, limit: int | None = None) -> dict[str, dict]:
    """Baseline B3 (table 2.6): the language model decides from the raw diff."""
    done = read_jsonl(path)
    todo = [p for p in pairs if str(p.order) not in done]
    if limit is not None:
        todo = todo[:limit]
    stage(f"B3: {len(done)} pairs already decided, {len(todo)} to ask {client.model}")
    ticker = Ticker("B3 decisions", total=len(todo))
    for pair in todo:
        try:
            c = client.complete(b3_messages(pair))
            item = {"key": str(pair.order), "answer": parse_answer(c.text), "raw": c.text.strip()[:200],
                    "prompt_tokens": c.prompt_tokens, "completion_tokens": c.completion_tokens,
                    "cost": round(client.cost(c), 8), "seconds": c.seconds}
        except GenerationError as err:
            stage(f"B3 failed for pair {pair.order}: {err}; run the command again to retry")
            break
        append_jsonl(path, item)
        done[item["key"]] = item
        ticker.tick()
    ticker.done()
    return done