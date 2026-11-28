from __future__ import annotations

import numpy as np

from ..semantic import Thresholds, fit_rule, predict
from .data import Pair

SYSTEM = "system"
APPROACHES = ("B0", "B1", "B2", "B3", SYSTEM)
ABLATIONS = ("without structural sign", "without lexical sign", "without AST-diff", "lexical sign only")

def columns(pairs: list[Pair], line_based: bool = False) -> dict:
    """Features of the rule; line_based replaces AST-diff by a line comparison (ablation of table 2.9)."""
    f = [p.features for p in pairs]
    unchanged = np.array([r["unchanged"] == "1" for r in f])
    sigma = np.array([int(r["sigma"]) for r in f])
    if line_based:
        old = [[ln.strip() for ln in p.old_code.splitlines() if ln.strip()] for p in pairs]
        new = [[ln.strip() for ln in p.new_code.splitlines() if ln.strip()] for p in pairs]
        unchanged = np.array([a == b for a, b in zip(old, new)])
        sigma = (~unchanged).astype(int)
    lam = np.array([r.get("lam") == "1" for r in f]) & ~unchanged
    return {"delta": np.array([float(r["delta"]) for r in f]), "delta_s": np.array([float(r["delta_s"]) for r in f]),
            "sigma": sigma, "unchanged": unchanged, "lam": lam, "labels": np.array([p.label == 1 for p in pairs]),
            "folds": np.array([p.repo for p in pairs])}

def apply_rule(c: dict, th: Thresholds, lexical: bool = True, structural: bool = True) -> np.ndarray:
    return predict(c["delta"], c["delta_s"], c["sigma"], c["unchanged"], th.tau_delta, th.tau_s, th.tau_sigma,
                   structural, c["lam"] if lexical else None)

def refit(cal: dict, lexical: bool, structural: bool) -> Thresholds:
    fit = fit_rule(cal["delta"], cal["delta_s"], cal["sigma"], cal["labels"], cal["folds"], cal["unchanged"],
                   structural, cal["lam"] if lexical else None)
    return Thresholds(fit.tau_delta, fit.tau_s, fit.tau_sigma)

def decisions(test: list[Pair], cal: list[Pair], th: Thresholds, b3: dict[str, dict]) -> dict[str, np.ndarray]:
    """d_k(e, f) for every approach of table 2.6 and every ablation; thresholds of the system are the frozen ones."""
    c = columns(test)
    result = {"B0": np.zeros(len(test), dtype=bool),
              "B1": np.array([p.change_class == "signature" for p in test]),
              "B2": np.ones(len(test), dtype=bool),
              "B3": np.array([bool((b3.get(str(p.order)) or {}).get("answer")) for p in test]),
              SYSTEM: apply_rule(c, th)}
    cal_c, cal_line = columns(cal), columns(cal, line_based=True)
    result["without structural sign"] = apply_rule(c, refit(cal_c, True, False), structural=False)
    result["without lexical sign"] = apply_rule(c, refit(cal_c, False, True), lexical=False)
    result["without AST-diff"] = apply_rule(columns(test, line_based=True), refit(cal_line, True, True))
    result["lexical sign only"] = c["lam"]
    return result

def refit_matches(cal: list[Pair], th: Thresholds) -> bool:
    again = refit(columns(cal), True, True)
    return all(abs(a - b) < 1e-5 for a, b in ((again.tau_delta, th.tau_delta), (again.tau_s, th.tau_s),
                                                (again.tau_sigma, th.tau_sigma)))