from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .encoder import Encoder
from .measures import change_measure, consistency, consistency_drop

LEXICAL = "lexical"
MAIN = "main"
STRUCTURAL = "structural"
NONE = "none"
UNCHANGED = "unchanged"
DELETED = "deleted"
SIGMA_ONLY = "sigma_only"

class NotCalibrated(Exception):
    pass

@dataclass
class Thresholds:
    tau_delta: float
    tau_s: float
    tau_sigma: float
    tau_link: float | None = None
    lexical: bool = True
    structural: bool = True

    def __post_init__(self):
        if not 0 <= self.tau_sigma <= self.tau_s:
            raise ValueError(f"expected 0 <= tau_sigma <= tau_s, got tau_sigma={self.tau_sigma}, tau_s={self.tau_s}")

    @classmethod
    def from_config(cls, config: dict) -> Thresholds:
        t = config.get("thresholds", {})

        missing = [k for k in ("tau_delta", "tau_s", "tau_sigma") if t.get(k) is None]
        if missing:
            raise NotCalibrated(f"thresholds {', '.join(missing)} are not set; run docsync calibrate")
        rule = config.get("rule", {})
        return cls(float(t["tau_delta"]), float(t["tau_s"]), float(t["tau_sigma"]),
                   None if t.get("tau_link") is None else float(t["tau_link"]),
                   bool(rule.get("lexical", True)), bool(rule.get("structural", True)))

@dataclass
class Decision:
    d: int
    channel: str
    delta: float
    s_old: float | None
    s_new: float | None
    delta_s: float | None
    sigma: int
    lam: int = 0
    lexical_reasons: list[str] = field(default_factory=list)

    def explain(self, th: Thresholds | None) -> str:
        if self.channel == UNCHANGED:
            return "normalized trees are equal"
        if self.channel == DELETED:
            return "entity was deleted: " + "; ".join(self.lexical_reasons)
        if self.channel == SIGMA_ONLY:
            return "σ=1 (fast mode, ΔS is not computed): review the fragment"
        if self.channel == LEXICAL:
            return "λ=1: " + "; ".join(self.lexical_reasons)
        if th is None:
            return f"λ={self.lam}, σ={self.sigma} (fast mode)"
        if self.channel == MAIN:
            return f"Δ={self.delta:.4f} > τΔ={th.tau_delta:.4f} and ΔS={self.delta_s:.4f} > τS={th.tau_s:.4f}"
        if self.channel == STRUCTURAL:
            return f"σ=1 and ΔS={self.delta_s:.4f} > τσ={th.tau_sigma:.4f}"
        return (f"λ={self.lam}, Δ={self.delta:.4f} (τΔ={th.tau_delta:.4f}), ΔS={self.delta_s:.4f} "
                f"(τS={th.tau_s:.4f}, τσ={th.tau_sigma:.4f}), σ={self.sigma}")

    def to_dict(self) -> dict:
        return asdict(self)

def decide(delta: float, delta_s: float, sigma: int, lam: int, th: Thresholds) -> tuple[int, str]:
    if th.lexical and lam == 1:
        return 1, LEXICAL
    if delta > th.tau_delta and delta_s > th.tau_s:
        return 1, MAIN
    if th.structural and sigma == 1 and delta_s > th.tau_sigma:
        return 1, STRUCTURAL
    return 0, NONE

def measure(old_code: str, new_code: str, fragment_text: str, encoder: Encoder) -> tuple[float, float, float, float]:
    v_old, v_new, v_doc = encoder.code(old_code), encoder.code(new_code), encoder.text(fragment_text)
    delta = change_measure(v_old, v_new)
    s_old, s_new = consistency(v_old, v_doc), consistency(v_new, v_doc)
    return delta, s_old, s_new, consistency_drop(s_old, s_new)

def fast_decision(sigma: int, trees_equal: bool, lam: int, lexical_reasons: list[str]) -> Decision:
    if trees_equal:
        return Decision(0, UNCHANGED, 0.0, None, None, None, sigma)
    if lam == 1:
        return Decision(1, LEXICAL, 0.0, None, None, None, sigma, lam, list(lexical_reasons))
    return Decision(0, SIGMA_ONLY if sigma else NONE, 0.0, None, None, None, sigma)

def deleted_decision(name: str) -> Decision:
    return Decision(1, DELETED, 1.0, None, None, None, 1, 1, [f"stale reference: `{name}`"])

def analyze(old_code: str, new_code: str, fragment_text: str, sigma: int, trees_equal: bool,
            encoder: Encoder, th: Thresholds, lam: int = 0, lexical_reasons: list[str] | None = None) -> Decision:
    if trees_equal:
        return Decision(0, UNCHANGED, 0.0, None, None, None, sigma)
    delta, s_old, s_new, delta_s = (round(x, 6) for x in measure(old_code, new_code, fragment_text, encoder))
    d, channel = decide(delta, delta_s, sigma, lam, th)
    return Decision(d, channel, delta, s_old, s_new, delta_s, sigma, lam, list(lexical_reasons or []))