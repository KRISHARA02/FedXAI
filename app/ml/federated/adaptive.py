"""FedXAI-Adaptive: per-hospital proximal strength mu_k,t from three heterogeneity signals.

Server side only. Everything here is computed from what sites already send: their weight
updates (delta_w), their training-sample and converter counts, and the harmonisation moment
sums. No new data leaves a hospital. See docs/algorithms/FedXAI_Adaptive.md.

    D_k = ||dW_k - dW|| / (||dW|| + eps)                drift of site k from the aggregate update
    C_k = 1 - cos(dW_k, dW)                             update-direction difference
    H_k = JS(P_k || P)                                  data heterogeneity (labels + feature moments)
    Q_k = alpha * D~ + beta * H~ + gamma * C~           each signal squashed to [0, 1]
    Qbar_k,t = lam * Q_k,t + (1 - lam) * Qbar_k,t-1     EMA (first round: Qbar = Q)
    mu_k,t+1 = clip(mu_min + (mu_max - mu_min) * Qbar, mu_min, mu_max)
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

EPS = 1e-12


def _flat(delta: dict) -> np.ndarray:
    return np.concatenate([np.asarray(delta[k], float).ravel() for k in sorted(delta)])


def drift(dw_k: np.ndarray, dw: np.ndarray) -> float:
    return float(np.linalg.norm(dw_k - dw) / (np.linalg.norm(dw) + EPS))


def direction(dw_k: np.ndarray, dw: np.ndarray) -> float:
    cos = float(dw_k @ dw / (np.linalg.norm(dw_k) * np.linalg.norm(dw) + EPS))
    return 1.0 - cos


def js(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence, base 2, so it lies in [0, 1]."""
    p, q = np.asarray(p, float) / max(np.sum(p), EPS), np.asarray(q, float) / max(np.sum(q), EPS)
    m = (p + q) / 2
    kl = lambda a, b: float(np.sum(np.where(a > 0, a * np.log2((a + EPS) / (b + EPS)), 0.0)))  # noqa: E731
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


_GRID = np.linspace(-6, 6, 241)


def _gauss(mean: float, var: float) -> np.ndarray:
    return np.exp(-0.5 * (_GRID - mean) ** 2 / max(var, 1e-6))


def heterogeneity(moments: Dict[str, dict], label_counts: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, float]:
    """H_k per site: mean JS of each harmonised feature's Gaussian (from the moment sums) against the pooled
    one, averaged with the JS of the site's label distribution against the pooled labels when given.
    ponytail: Gaussian per feature on a fixed z grid; histogram sums if a feature is strongly non-normal."""
    sites = list(moments)
    features = list(next(iter(moments.values())))
    out = {s: [] for s in sites}
    for f in features:
        n = np.array([moments[s][f]["n"] for s in sites])
        if (n < 2).any():
            continue
        s1 = np.array([moments[s][f]["sum"] for s in sites]); s2 = np.array([moments[s][f]["sum_sq"] for s in sites])
        mean, var = s1 / n, s2 / n - (s1 / n) ** 2
        pm, pv = s1.sum() / n.sum(), s2.sum() / n.sum() - (s1.sum() / n.sum()) ** 2
        scale = np.sqrt(max(pv, 1e-12))  # put every feature on the pooled z scale
        ref = _gauss(0.0, 1.0)
        for i, s in enumerate(sites):
            out[s].append(js(_gauss((mean[i] - pm) / scale, var[i] / scale ** 2), ref))
    h = {s: float(np.mean(v)) if v else 0.0 for s, v in out.items()}
    if label_counts:
        pooled = sum(np.asarray(c, float) for c in label_counts.values())
        h = {s: 0.5 * h[s] + 0.5 * js(label_counts[s], pooled) for s in sites}
    return h


@dataclass
class ControllerConfig:
    alpha: float = 0.4  # drift
    beta: float = 0.4   # data heterogeneity
    gamma: float = 0.2  # direction
    lam: float = 0.3    # EMA weight of the newest round; 1.0 = no smoothing
    mu_min: float = 0.001
    mu_max: float = 0.1


def squash(d: float, h: float, c: float) -> tuple:
    """Signals to [0, 1]: drift is unbounded -> tanh; JS (base 2) -> sqrt (JS distance); 1 - cos in [0, 2] -> /2."""
    return float(np.tanh(d)), float(np.sqrt(max(h, 0.0))), float(np.clip(c / 2, 0.0, 1.0))


class AdaptiveController:
    """Holds Qbar per site between rounds and turns each round's updates into next round's mu per site."""

    def __init__(self, cfg: ControllerConfig, site_ids: List[str], h: Optional[Dict[str, float]] = None):
        self.cfg = cfg
        self.h = h or {s: 0.0 for s in site_ids}
        self.q_bar: Dict[str, float] = {}
        self.mu = {s: cfg.mu_min for s in site_ids}  # round 1: no history yet, most local freedom

    def mu_for(self, q_bar: float) -> float:
        c = self.cfg
        return float(np.clip(c.mu_min + (c.mu_max - c.mu_min) * q_bar, c.mu_min, c.mu_max))

    def update(self, updates: List[dict]) -> Dict[str, dict]:
        """updates: the round's model_update payloads. Returns per-site signals, Q, Qbar and the next mu."""
        total = sum(u["num_samples"] for u in updates)
        flats = {u["site_id"]: _flat(u["delta_weights"]) for u in updates}
        dw = sum(flats[u["site_id"]] * (u["num_samples"] / total) for u in updates)
        c, out = self.cfg, {}
        for s, dw_k in flats.items():
            raw = {"drift": drift(dw_k, dw), "heterogeneity": self.h.get(s, 0.0), "direction": direction(dw_k, dw)}
            d_n, h_n, c_n = squash(raw["drift"], raw["heterogeneity"], raw["direction"])
            q = c.alpha * d_n + c.beta * h_n + c.gamma * c_n
            q = q / max(c.alpha + c.beta + c.gamma, EPS)  # weights need not sum to 1 in ablations
            q_bar = q if s not in self.q_bar else c.lam * q + (1 - c.lam) * self.q_bar[s]
            self.q_bar[s] = q_bar
            mu_used = self.mu[s]
            self.mu[s] = self.mu_for(q_bar)
            out[s] = {**{k: round(v, 5) for k, v in raw.items()}, "q": round(q, 5), "q_bar": round(q_bar, 5),
                      "mu_used": mu_used, "mu_next": round(self.mu[s], 5)}
        return out


if __name__ == "__main__":  # self-check
    a, b = np.array([1.0, 0.0]), np.array([1.0, 0.0])
    assert drift(a, b) == 0 and abs(direction(a, b)) < 1e-9
    assert abs(direction(np.array([-1.0, 0]), b) - 2) < 1e-9
    assert js([1, 0], [1, 0]) == 0 and abs(js([1, 0], [0, 1]) - 1) < 1e-9
    ctl = AdaptiveController(ControllerConfig(), ["x", "y"])
    ups = [{"site_id": "x", "num_samples": 10, "delta_weights": {"w": np.array([1e9, 0])}},
           {"site_id": "y", "num_samples": 10, "delta_weights": {"w": np.array([-1e9, 1])}}]
    for _ in range(3):
        info = ctl.update(ups)
    assert all(ControllerConfig.mu_min <= v["mu_next"] <= ControllerConfig.mu_max for v in info.values())
    print("ok")
