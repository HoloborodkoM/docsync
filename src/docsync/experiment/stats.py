from __future__ import annotations

import math

import numpy as np

ALPHA = 0.05

def level(checks: int, alpha: float = ALPHA) -> float:
    """Confidence level 1 - α/m with the Bonferroni correction (2.2.3.6)."""
    return 1 - alpha / checks

def resample(n: int, boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(boot, n), dtype=np.int32)

def interval(values: np.ndarray, conf: float) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan")
    tail = (1 - conf) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail])
    return float(low), float(high)

def f1_counts(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tp > 0, 2 * tp / (2 * tp + fp + fn), 0.0)

def boot_f1_diff(pred_a: np.ndarray, pred_b: np.ndarray, y: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Formula (2.15) for F1: the same resampled pairs for both approaches."""
    def f1(pred):
        tp = (pred & y).astype(np.int32)[idx].sum(axis=1)

        fp = (pred & ~y).astype(np.int32)[idx].sum(axis=1)
        fn = (~pred & y).astype(np.int32)[idx].sum(axis=1)
        return f1_counts(tp, fp, fn)
    return f1(pred_a) - f1(pred_b)

def boot_reduction(sys_values: np.ndarray, other: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Formula (2.13) θ = (m_k - m_sys) / m_k * 100 on resampled units."""
    s = sys_values[idx].sum(axis=1)
    k = other[idx].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(k > 0, (k - s) / k * 100, np.nan)

def boot_mean_diff(a: np.ndarray, b: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return a[idx].mean(axis=1) - b[idx].mean(axis=1)

def mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """Exact two-sided McNemar test on discordant pairs."""
    a_only = int((correct_a & ~correct_b).sum())
    b_only = int((~correct_a & correct_b).sum())
    n = a_only + b_only
    if n == 0:
        return {"a_only": 0, "b_only": 0, "p": 1.0}
    k = min(a_only, b_only)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n * 2
    return {"a_only": a_only, "b_only": b_only, "p": min(1.0, p)}

def ranks(values) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="stable")
    result = np.empty(values.size)
    i = 0
    while i < values.size:

        j = i
        while j + 1 < values.size and values[order[j + 1]] == values[order[i]]:
            j += 1
        result[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return result

def spearman(x, y) -> float:
    if len(x) < 2:
        return float("nan")
    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])