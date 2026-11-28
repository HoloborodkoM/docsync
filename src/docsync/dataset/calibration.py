from __future__ import annotations

from datetime import date

import numpy as np

from ..config import save_thresholds
from ..semantic import Encoder, Scores, fit_link, fit_rule, scores
from .features import features_path, read_features
from .spec import DatasetSpec

VARIANTS = (("lexical + main + structural", True, True), ("lexical + main", True, False),
            ("main + structural", False, True), ("main", False, False))

def _fmt(s: Scores) -> str:
    return (f"P={s.precision:.3f} R={s.recall:.3f} F1={s.f1:.3f} FPR={s.fpr:.3f} "
            f"(TP={s.tp} FP={s.fp} FN={s.fn} TN={s.tn})")

def _columns(pairs: list[dict]) -> dict:
    return {"delta": [float(r["delta"]) for r in pairs], "delta_s": [float(r["delta_s"]) for r in pairs],
            "sigma": [int(r["sigma"]) for r in pairs], "labels": [r["label"] == "1" for r in pairs],
            "folds": [r["repo"] for r in pairs], "unchanged": [r["unchanged"] == "1" for r in pairs]}

def calibrate(spec: DatasetSpec, encoder: Encoder, structural: bool = True, lexical: bool = True,
              save: bool = False, log=print) -> dict:
    links = [r for r in read_features(features_path(spec, encoder, "links")) if r["split"] == "cal"]
    link = fit_link([float(r["w"]) for r in links], [r["mention"] == "1" for r in links],
                    [r["link"] == "1" for r in links])
    log(f"step 1: tau_link on {len(links)} labeled link candidates (cal)")
    log(f"  tau_link = {link.tau_link:.4f}")
    log(f"  mention or w >= tau_link: {_fmt(link.scores)}")
    log(f"  mention only:             {_fmt(link.mention_only)}")

    log(f"  w only (best threshold):  {_fmt(link.semantic_only)}")
    pairs = [r for r in read_features(features_path(spec, encoder, "pairs")) if r["split"] == "cal"]
    cols = _columns(pairs)
    lam = np.array([r.get("lam") == "1" for r in pairs]) & ~np.array(cols["unchanged"])
    log(f"\nstep 2: Θ = (τΔ, τS, τσ) on {len(pairs)} labeled pairs (cal)")
    log(f"  {'lexical only (no thresholds)':<30} {_fmt(scores(lam, cols['labels']))}")
    fits = {}
    for name, use_lex, use_struct in VARIANTS:
        fit = fit_rule(**cols, structural=use_struct, forced=lam if use_lex else None)
        fits[(use_lex, use_struct)] = fit
        log(f"  {name:<30} {_fmt(fit.pooled)}  mean F1={fit.f1_folds:.3f}")
    fit = fits[(lexical, structural)]
    chosen = next(name for name, a, b in VARIANTS if (a, b) == (lexical, structural))
    log(f"\nchosen rule: {chosen}")
    log(f"  candidates searched: {fit.searched}")
    log(f"  τΔ = {fit.tau_delta:.6f}   τS = {fit.tau_s:.6f}   τσ = {fit.tau_sigma:.6f}")
    log(f"  mean F1 over repositories = {fit.f1_folds:.3f}; decisions d=1: {fit.predicted}")
    log(f"  pooled cal: {_fmt(fit.pooled)}")
    for repo, s in fit.per_fold.items():
        log(f"  {repo:<16} {_fmt(s)}")
    result = {"encoder": encoder.name, "revision": encoder.revision, "date": date.today().isoformat(),
              "cal_pairs": len(pairs), "cal_links": len(links),
              "f1_folds": round(fit.f1_folds, 4), "f1_pooled": round(fit.pooled.f1, 4),
              "rule": {"lexical": lexical, "structural": structural},
              "thresholds": {"tau_link": round(link.tau_link, 6), "tau_delta": round(fit.tau_delta, 7),
                             "tau_s": round(fit.tau_s, 7), "tau_sigma": round(fit.tau_sigma, 7)}}
    if save:
        log(f"\nsaved {save_thresholds(result)}")
    return result