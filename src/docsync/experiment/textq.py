from __future__ import annotations

import math
import re
from collections import Counter
from ..progress import stage

TOKEN = re.compile(r"\w+|[^\w\s]")

def tokens(text: str) -> list[str]:
    return TOKEN.findall((text or "").lower())

def bleu(candidate: str, reference: str, n: int = 4) -> float:
    """Sentence BLEU-4 with add-one smoothing of higher orders (auxiliary metric, 2.2.3.4)."""
    c, r = tokens(candidate), tokens(reference)
    if not c or not r:
        return 0.0
    logs = []
    for k in range(1, n + 1):
        cand = Counter(tuple(c[i:i + k]) for i in range(len(c) - k + 1))
        ref = Counter(tuple(r[i:i + k]) for i in range(len(r) - k + 1))
        match = sum(min(v, ref[g]) for g, v in cand.items())
        total = max(sum(cand.values()), 0)
        if k == 1 and match == 0:
            return 0.0
        logs.append(math.log((match + (k > 1)) / (total + (k > 1))) if total else math.log(1e-9))
    penalty = 1.0 if len(c) > len(r) else math.exp(1 - len(r) / len(c))
    return penalty * math.exp(sum(logs) / n)

def rouge_l(candidate: str, reference: str) -> float:
    """ROUGE-L F-measure on the longest common subsequence of tokens."""
    c, r = tokens(candidate), tokens(reference)
    if not c or not r:

        return 0.0
    prev = [0] * (len(r) + 1)
    for a in c:
        cur = [0]
        for j, b in enumerate(r, 1):
            cur.append(prev[j - 1] + 1 if a == b else max(prev[j], cur[j - 1]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    p, rec = lcs / len(c), lcs / len(r)
    return 2 * p * rec / (p + rec)

def bertscore(candidates: list[str], references: list[str], model: str, batch_size: int = 8,
              layers: int | None = 17) -> list[float]:
    """F_BERT of formulas (2.7)-(2.9); the bert-score package is installed with the experiment extra."""
    if not candidates:
        return []
    try:
        from bert_score import score
    except ImportError as err:
        raise SystemExit('bert-score is not installed; run pip install -e ".[experiment]"') from err
    stage(f"BERTScore with {model} on {len(candidates)} texts (the first run downloads the model) ...")
    _, _, f = score(candidates, references, model_type=model, num_layers=layers, batch_size=batch_size, verbose=True)
    return [float(x) for x in f]