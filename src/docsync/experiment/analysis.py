from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..semantic import Thresholds, scores
from ..semantic.calibrate import predict
from .data import GROUPS, Pair, Target, targets_of, units_of
from .decide import ABLATIONS, SYSTEM, apply_rule, columns
from .judge import CRITERIA, candidate_text
from .stats import boot_f1_diff, boot_mean_diff, boot_reduction, interval, level, mcnemar, resample
from .textq import bertscore, bleu, rouge_l

COMPARED = ("B1", "B2", "B3", SYSTEM)

def _score_dict(pred: np.ndarray, y: np.ndarray) -> dict:
    s = scores(pred, y)
    return {"P": s.precision, "R": s.recall, "F1": s.f1, "FPR": s.fpr, "TP": s.tp, "FP": s.fp, "FN": s.fn, "TN": s.tn}

def group_scores(pred: np.ndarray, y: np.ndarray, groups: np.ndarray) -> dict:
    found = {}
    for g in GROUPS:
        mask = groups == g
        if not mask.any():
            found[g] = None
        elif g in ("(a)", "(c)"):
            found[g] = {"metric": "recall", "value": float(pred[mask & y].mean()) if (mask & y).any() else None,
                        "hits": int(pred[mask & y].sum()), "n": int((mask & y).sum())}
        else:
            found[g] = {"metric": "FPR", "value": float(pred[mask & ~y].mean()) if (mask & ~y).any() else None,
                        "hits": int(pred[mask & ~y].sum()), "n": int((mask & ~y).sum())}

    return found

def detection(pairs: list[Pair], d: dict[str, np.ndarray], boot: int, seed: int) -> dict:
    """Hypothesis H1 (table 2.8): five checks, Bonferroni level 99%."""
    y = np.array([p.label == 1 for p in pairs])
    groups = np.array([p.group for p in pairs])
    conf = level(5)
    idx = resample(len(pairs), boot, seed)
    table = {k: _score_dict(v, y) for k, v in d.items()}
    by_group = {k: group_scores(d[k], y, groups) for k in (*COMPARED, *ABLATIONS)}
    kinds = np.array([p.fragment_kind for p in pairs])
    by_kind = {kind: {k: _score_dict(d[k][kinds == kind], y[kinds == kind]) | {"n": int((kinds == kind).sum())}
                      for k in COMPARED} for kind in sorted(set(kinds.tolist()))}
    diffs = {k: interval(boot_f1_diff(d[SYSTEM], d[k], y, idx), conf) for k in ("B1", "B2", "B3")}
    ablations = {k: interval(boot_f1_diff(d[SYSTEM], d[k], y, idx), 0.95) for k in ABLATIONS}
    mc = {}
    for g in ("(b)", "(c)"):
        mask = groups == g
        mc[g] = mcnemar((d[SYSTEM] == y)[mask], (d["B1"] == y)[mask])
    rec_c = (by_group[SYSTEM]["(c)"] or {}).get("value"), (by_group["B1"]["(c)"] or {}).get("value")
    fpr_b = (by_group[SYSTEM]["(b)"] or {}).get("value"), (by_group["B1"]["(b)"] or {}).get("value")
    checks = {f"F1 system - {k} lower bound > 0": bool(diffs[k][0] > 0) for k in ("B1", "B2", "B3")}
    checks["recall (c) system > B1"] = bool(None not in rec_c and rec_c[0] > rec_c[1])
    checks["FPR (b) system < B1"] = bool(None not in fpr_b and fpr_b[0] < fpr_b[1])
    return {"n": len(pairs), "positives": int(y.sum()), "level": conf, "table": table, "groups": by_group, "kinds": by_kind, "ablation_diff": ablations,
            "f1_diff": diffs, "mcnemar": mc, "checks": checks, "verdict": verdict(checks)}

def verdict(checks: dict) -> str:
    passed = sum(bool(v) for v in checks.values())
    return "confirmed" if passed == len(checks) else ("partially confirmed" if passed else "not confirmed")

def proposed(targets: list[Target], d: dict[str, np.ndarray], position: dict[int, int]) -> dict[str, np.ndarray]:
    return {k: np.array([any(v[position[p.order]] for p in t.pairs) for t in targets]) for k, v in d.items()}

def per_unit(targets: list[Target], units: list[str], values: np.ndarray) -> np.ndarray:
    """Attributes every per-fragment value to the changed entities of that fragment in equal shares."""

    where = {u: i for i, u in enumerate(units)}
    result = np.zeros(len(units))
    for t, v in zip(targets, values):
        share = v / len(t.units)
        for u in t.units:
            result[where[u]] += share
    return result

def efficiency(pairs: list[Pair], targets: list[Target], prop: dict[str, np.ndarray], gen: dict[str, dict],
               b3: dict[str, dict], recall: float, delta: float, boot: int, seed: int) -> dict:
    """Hypothesis H2: W (2.12), C (2.11), tokens and time; four reductions (2.13) at the 98.75% level."""
    units = units_of(pairs)
    where = {u: i for i, u in enumerate(units)}
    item = [gen.get(t.key) or {} for t in targets]
    cost = np.array([x.get("cost", 0.0) for x in item])
    tokens = np.array([x.get("prompt_tokens", 0) + x.get("completion_tokens", 0) for x in item], dtype=float)
    seconds = np.array([x.get("seconds", 0.0) for x in item])
    b3_cost, b3_tokens, b3_seconds = np.zeros(len(units)), np.zeros(len(units)), np.zeros(len(units))
    for p in pairs:
        x = b3.get(str(p.order)) or {}
        b3_cost[where[p.unit]] += x.get("cost", 0.0)
        b3_tokens[where[p.unit]] += x.get("prompt_tokens", 0) + x.get("completion_tokens", 0)
        b3_seconds[where[p.unit]] += x.get("seconds", 0.0)
    w, c, tok, sec, rows = {}, {}, {}, {}, {}
    missing = {}
    for k in COMPARED:
        mask = prop[k].astype(float)
        w[k] = per_unit(targets, units, mask)
        c[k] = per_unit(targets, units, cost * mask) + (b3_cost if k == "B3" else 0)
        tok[k] = per_unit(targets, units, tokens * mask) + (b3_tokens if k == "B3" else 0)
        sec[k] = per_unit(targets, units, seconds * mask) + (b3_seconds if k == "B3" else 0)
        missing[k] = int(sum(1 for t, m in zip(targets, prop[k]) if m and t.key not in gen))

        rows[k] = {"proposals": int(prop[k].sum()), "W": 100 * float(w[k].sum()) / len(units),
                   "tokens": int(tok[k].sum()), "cost": float(c[k].sum()), "seconds": float(sec[k].sum()),
                   "missing_generations": missing[k]}
    conf = level(4)
    idx = resample(len(units), boot, seed + 1)
    reductions = {}
    for metric, values in (("W", w), ("C", c)):
        for k in ("B2", "B3"):
            point = (values[k].sum() - values[SYSTEM].sum()) / values[k].sum() * 100 if values[k].sum() else float("nan")
            reductions[f"{metric} vs {k}"] = {"theta": float(point),
                                              "interval": interval(boot_reduction(values[SYSTEM], values[k], idx), conf)}
    checks = {f"θ_{name} lower bound > 0": bool(r["interval"][0] > 0) for name, r in reductions.items()}
    checks[f"recall of the system >= 1 - δ ({1 - delta:.2f})"] = bool(recall >= 1 - delta)
    return {"units": len(units), "fragments": len(targets), "level": conf, "table": rows, "reductions": reductions,
            "checks": checks, "verdict": verdict(checks), "embedding_cost": 0.0}

def acceptable(t: Target, gen: dict, judged: dict, use_judge: bool) -> bool:
    """c(e) of formula (2.14) for a regenerated fragment: verifier without errors; for ℓ = 1 the text must change
    and, when the judge is reliable, get correspondence 4-5."""
    item = gen.get(t.key)
    if not item or item.get("status") != "ok":
        return False
    if t.label == 0:
        return True
    if " ".join(candidate_text(item).split()) == " ".join(t.first.fragment_text.split()):
        return False
    if use_judge:
        grade = (judged.get(t.key) or {}).get("ctx")
        return bool(grade) and grade["correspondence"] >= 4
    return True

def actuality(pairs: list[Pair], targets: list[Target], prop: dict[str, np.ndarray], gen: dict, judged: dict,

              use_judge: bool, delta: float, boot: int, seed: int) -> dict:
    """Hypothesis H3: A (2.14) per changed entity, three checks at the 98.33% level."""
    units = units_of(pairs)
    where = {u: i for i, u in enumerate(units)}
    target_of = {}
    for i, t in enumerate(targets):
        for p in t.pairs:
            target_of[p.order] = i
    ok = [acceptable(t, gen, judged, use_judge) for t in targets]
    values = {}
    for k in ("B0", *COMPARED):
        good = np.ones(len(units), dtype=bool)
        for p in pairs:
            i = target_of[p.order]
            consistent = ok[i] if prop[k][i] else p.label == 0
            good[where[p.unit]] &= consistent
        values[k] = good.astype(float)
    conf = level(3)
    idx = resample(len(units), boot, seed + 2)
    diffs = {k: interval(boot_mean_diff(values[SYSTEM], values[k], idx), conf) for k in ("B0", "B1", "B2")}
    checks = {"A system - B0 lower bound > 0": bool(diffs["B0"][0] > 0),
              "A system - B1 lower bound > 0": bool(diffs["B1"][0] > 0),
              f"A system - B2 lower bound > -δ ({-delta:.2f})": bool(diffs["B2"][0] > -delta)}
    return {"units": len(units), "level": conf, "judge_used": use_judge,
            "A": {k: float(v.mean()) for k, v in values.items()}, "diff": diffs, "checks": checks,
            "verdict": verdict(checks)}

def text_quality(targets: list[Target], with_ctx: dict, without_ctx: dict, judged: dict, prop: dict,
                 model: str | None, layers: int = 17) -> dict:
    both = [t for t in targets if t.label == 1 and t.key in with_ctx and t.key in without_ctx]
    positive = [t for t in both if t.reference]
    result = {"positives": len(both), "references": len(positive)}
    for name, source in (("with context", with_ctx), ("without context (no RAG)", without_ctx)):
        cands = [candidate_text(source[t.key]) for t in positive]
        refs = [t.reference for t in positive]
        same = [source[t.key] for t in both]
        row = {"BLEU": float(np.mean([bleu(c, r) for c, r in zip(cands, refs)])) if cands else None,
               "ROUGE-L": float(np.mean([rouge_l(c, r) for c, r in zip(cands, refs)])) if cands else None,
               "BERTScore F": float(np.mean(bertscore(cands, refs, model, layers=layers))) if cands and model else None}
        key = "ctx" if source is with_ctx else "noctx"
        grades = [j[key] for j in judged.values() if key in j]
        for c in CRITERIA:
            row[f"judge {c}"] = float(np.mean([g[c] for g in grades])) if grades else None
        statuses = [x.get("status") for x in same]
        row["ok share"] = statuses.count("ok") / len(statuses) if statuses else None
        row["PA"] = _mean([x.get("pa") for x in same])
        row["HR"] = _mean([x.get("hr") for x in same])
        result[name] = row
    result["by approach"] = {}
    for k in COMPARED:
        made = [with_ctx[t.key] for t, m in zip(targets, prop[k]) if m and t.key in with_ctx]
        result["by approach"][k] = {"PA": _mean([x.get("pa") for x in made]), "HR": _mean([x.get("hr") for x in made])}
    return result

def _mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None

def analyse(test: list[Pair], d: dict[str, np.ndarray], b3: dict, with_ctx: dict, without_ctx: dict, judged: dict,
            judge_check: dict | None, delta: float, boot: int, seed: int, bert_model: str | None,
            bert_layers: int = 17, hr_base: dict | None = None) -> dict:
    targets = targets_of(test)
    position = {p.order: i for i, p in enumerate(test)}
    prop = proposed(targets, d, position)
    h1 = detection(test, d, boot, seed)

    use_judge = bool(judge_check and judge_check.get("reliable"))
    answered = sum(1 for x in b3.values() if x.get("answer") is not None)
    return {"pairs": len(test), "fragments": len(targets), "b3_answered": answered, "H1": h1,
            "H2": efficiency(test, targets, prop, with_ctx, b3, h1["table"][SYSTEM]["R"], delta, boot, seed),
            "H3": actuality(test, targets, prop, with_ctx, judged, use_judge, delta, boot, seed),
            "text": text_quality(targets, with_ctx, without_ctx, judged, prop, bert_model, bert_layers),
            "judge_check": judge_check, "hr_baseline": hr_base}

def _points(pairs: list[Pair], c: dict) -> dict:
    return {"delta": [round(float(v), 6) for v in c["delta"]], "delta_s": [round(float(v), 6) for v in c["delta_s"]],
            "sigma": [int(v) for v in c["sigma"]], "lam": [bool(v) for v in c["lam"]],
            "unchanged": [bool(v) for v in c["unchanged"]], "label": [p.label for p in pairs],
            "group": [p.group for p in pairs]}

def _confusion(pred: np.ndarray, y: np.ndarray) -> list[list[int]]:
    return [[int((pred & y).sum()), int((~pred & y).sum())], [int((pred & ~y).sum()), int((~pred & ~y).sum())]]

def plot_data(test: list[Pair], cal: list[Pair], th: Thresholds, d: dict[str, np.ndarray], steps: int = 41) -> dict:
    """Data of the additional figures: measures of both splits, confusion matrices, F1 by repository and the F1
    surface of the rule over (τΔ, τS) on the calibration split with the frozen τσ."""
    c_test, c_cal = columns(test), columns(cal)
    y_test, y_cal = c_test["labels"], c_cal["labels"]
    repos = sorted({p.repo for p in test})
    by_repo = {}
    for repo in repos:
        mask = np.array([p.repo == repo for p in test])
        by_repo[repo] = {"n": int(mask.sum()), "positives": int(y_test[mask].sum()),
                         **{k: scores(d[k][mask], y_test[mask]).f1 for k in COMPARED}}
    live = ~c_cal["unchanged"]
    top_d = float(np.quantile(c_cal["delta"][live], 0.98)) if live.any() else 1.0
    top_s = float(np.quantile(c_cal["delta_s"][live], 0.98)) if live.any() else 1.0
    grid_d = [top_d * i / (steps - 1) for i in range(steps)]
    grid_s = [top_s * i / (steps - 1) for i in range(steps)]
    surface = [[scores(predict(c_cal["delta"], c_cal["delta_s"], c_cal["sigma"], c_cal["unchanged"], td, ts,
                               th.tau_sigma, True, c_cal["lam"]), y_cal).f1 for td in grid_d] for ts in grid_s]
    factors = [round(0.5 + 0.05 * i, 2) for i in range(21)]
    sensitivity = {"factor": factors, "cal": [], "test": []}
    for k in factors:
        for split, c, y in (("cal", c_cal, y_cal), ("test", c_test, y_test)):
            pred = predict(c["delta"], c["delta_s"], c["sigma"], c["unchanged"], th.tau_delta * k, th.tau_s * k,
                           th.tau_sigma * k, True, c["lam"])
            sensitivity[split].append(scores(pred, y).f1)
    return {"test": _points(test, c_test), "cal": _points(cal, c_cal), "sensitivity": sensitivity,
            "thresholds": {"tau_delta": th.tau_delta, "tau_s": th.tau_s, "tau_sigma": th.tau_sigma},
            "confusion": {"cal": _confusion(apply_rule(c_cal, th), y_cal), "test": _confusion(d[SYSTEM], y_test)},
            "repos": by_repo, "surface": {"tau_delta": grid_d, "tau_s": grid_s, "f1": surface}}

def save_json(result: dict, path: Path) -> Path:
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return path