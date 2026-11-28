from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

@dataclass
class Scores:
    tp: int
    fp: int
    fn: int
    tn: int

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        return 2 * self.tp / (2 * self.tp + self.fp + self.fn) if self.tp else 0.0

    @property
    def fpr(self) -> float:
        return self.fp / (self.fp + self.tn) if self.fp + self.tn else 0.0

def scores(predicted, labels) -> Scores:
    p, y = np.asarray(predicted, dtype=bool), np.asarray(labels, dtype=bool)
    return Scores(int((p & y).sum()), int((p & ~y).sum()), int((~p & y).sum()), int((~p & ~y).sum()))

def candidates(values) -> np.ndarray:
    v = np.unique(np.round(np.asarray(values, dtype=float), 6))
    if v.size == 0:
        return np.array([0.0])
    mids = (v[:-1] + v[1:]) / 2
    return np.round(np.concatenate(([v[0] - 1e-6], mids, [v[-1] + 1e-6])), 7)

@dataclass
class RuleFit:
    tau_delta: float
    tau_s: float
    tau_sigma: float
    f1_folds: float
    predicted: int
    pooled: Scores
    per_fold: dict[str, Scores] = field(default_factory=dict)
    searched: int = 0

def predict(delta, delta_s, sigma, unchanged, tau_delta, tau_s, tau_sigma, structural=True,
            forced=None) -> np.ndarray:
    delta, delta_s = np.asarray(delta), np.asarray(delta_s)
    main = (delta > tau_delta) & (delta_s > tau_s)
    struct = (np.asarray(sigma) == 1) & (delta_s > tau_sigma) if structural else np.zeros_like(main)
    extra = np.zeros_like(main) if forced is None else np.asarray(forced, dtype=bool)
    return (main | struct | extra) & ~np.asarray(unchanged, dtype=bool)

def fit_rule(delta, delta_s, sigma, labels, folds, unchanged=None, structural=True, forced=None) -> RuleFit:
    delta = np.round(np.asarray(delta, dtype=float), 6)
    delta_s = np.round(np.asarray(delta_s, dtype=float), 6)
    sigma = np.asarray(sigma, dtype=int)
    y = np.asarray(labels, dtype=bool)
    folds = np.asarray(folds)
    unchanged = np.zeros(y.size, dtype=bool) if unchanged is None else np.asarray(unchanged, dtype=bool)
    live = ~unchanged
    fixed = live & (np.zeros(y.size, dtype=bool) if forced is None else np.asarray(forced, dtype=bool))
    names = [f for f in sorted(set(folds.tolist())) if (y & (folds == f)).any()]
    onehot = np.array([folds == f for f in names])
    positives = (onehot & y).sum(axis=1)
    order = np.argsort(-delta, kind="stable")
    sorted_delta = delta[order]
    cand_delta = candidates(delta[live])
    above = np.searchsorted(-sorted_delta, -cand_delta, side="left")
    best_key, best = None, None
    searched = 0
    for tau_s in candidates(delta_s[live]):
        in_s = live & (delta_s > tau_s)
        if structural:
            sig_values = [c for c in candidates(delta_s[live & (sigma == 1)]) if 0 <= c <= tau_s]
            if tau_s >= 0:
                sig_values.append(float(tau_s))
            if not sig_values:
                continue
        else:
            sig_values = [float(tau_s)]
        for tau_sigma in sorted(set(sig_values)):
            b = fixed | (live & (sigma == 1) & (delta_s > tau_sigma)) if structural else fixed
            a = in_s & ~b
            tp_b = (onehot & (b & y)).sum(axis=1)
            fp_b = (onehot & (b & ~y)).sum(axis=1)
            tp_a = np.concatenate((np.zeros((len(names), 1), int), np.cumsum(onehot[:, order] & (a & y)[order], axis=1)), axis=1)
            fp_a = np.concatenate((np.zeros((len(names), 1), int), np.cumsum(onehot[:, order] & (a & ~y)[order], axis=1)), axis=1)
            tp = tp_b[:, None] + tp_a[:, above]
            fp = fp_b[:, None] + fp_a[:, above]
            fn = positives[:, None] - tp
            with np.errstate(invalid="ignore", divide="ignore"):
                f1 = np.where(tp > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
            mean_f1 = f1.mean(axis=0) if len(names) else np.zeros(cand_delta.size)
            total_pred = b.sum() + np.concatenate(([0], np.cumsum(a[order])))[above]
            searched += cand_delta.size
            rounded = np.round(mean_f1, 9)
            i = int(np.lexsort((cand_delta, -total_pred, rounded))[-1])
            key = (float(rounded[i]), -int(total_pred[i]), float(cand_delta[i]), float(tau_s), float(tau_sigma))
            if best_key is None or key > best_key:
                best_key, best = key, (float(cand_delta[i]), float(tau_s), float(tau_sigma))
    tau_delta, tau_s, tau_sigma = best
    pred = predict(delta, delta_s, sigma, unchanged, tau_delta, tau_s, tau_sigma, structural, fixed)
    per_fold = {f: scores(pred[folds == f], y[folds == f]) for f in sorted(set(folds.tolist()))}
    return RuleFit(tau_delta, tau_s, tau_sigma, best_key[0], int(pred.sum()), scores(pred, y), per_fold, searched)

@dataclass
class LinkFit:
    tau_link: float
    scores: Scores
    mention_only: Scores
    semantic_only: Scores

def fit_link(weights, mention, labels) -> LinkFit:
    w = np.round(np.asarray(weights, dtype=float), 6)
    m = np.asarray(mention, dtype=bool)
    y = np.asarray(labels, dtype=bool)
    best_key, best = None, None
    for tau in candidates(np.concatenate((w[~m], [0.0, 1.0]))):
        if not 0 <= tau <= 1:
            continue
        s = scores(m | (w >= tau), y)
        key = (round(s.f1, 9), float(tau))
        if best_key is None or key > best_key:
            best_key, best = key, float(tau)
    if best is None:
        best = 1.0
    sem = max(((round(scores(w >= t, y).f1, 9), float(t)) for t in candidates(w) if 0 <= t <= 1), default=(0.0, 1.0))
    return LinkFit(best, scores(m | (w >= best), y), scores(m, y), scores(w >= sem[1], y))