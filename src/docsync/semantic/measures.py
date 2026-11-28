from __future__ import annotations

import numpy as np

def cosine(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return 0.0
    return float(np.clip(np.dot(a, b), -1.0, 1.0))

def change_measure(old: np.ndarray | None, new: np.ndarray | None) -> float:
    return 1.0 - cosine(old, new)

def consistency(code: np.ndarray | None, text: np.ndarray | None) -> float:
    return cosine(code, text)

def consistency_drop(s_old: float, s_new: float) -> float:
    return s_old - s_new

def link_weight(code: np.ndarray | None, text: np.ndarray | None) -> float:
    return max(0.0, consistency(code, text))