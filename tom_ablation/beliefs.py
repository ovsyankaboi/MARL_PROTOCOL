from __future__ import annotations
import numpy as np
from dataclasses import dataclass

@dataclass
class BayesBeliefConfig:
    num_types: int = 4
    eps: float = 0.05  # mismatch probability mass

class BayesBelief:
    """Belief over partner type_id, updated from observed partner action.
    Likelihood model: high prob for the action predicted under type, small for others.
    """
    def __init__(self, cfg: BayesBeliefConfig, action_dim: int = 5):
        self.cfg = cfg
        self.action_dim = action_dim
        self.reset()

    def reset(self):
        self.b = np.ones(self.cfg.num_types, dtype=np.float32) / self.cfg.num_types
        return self.b.copy()

    def clamp_uniform(self):
        self.b[:] = 1.0 / self.cfg.num_types
        return self.b.copy()

    def update(self, a_obs: int, predict_action_fn, state: dict):
        # predict_action_fn(type_id, state) -> action int
        eps = self.cfg.eps
        A = self.action_dim
        like = np.empty(self.cfg.num_types, dtype=np.float32)
        for k in range(self.cfg.num_types):
            a_hat = int(predict_action_fn(k, state))
            if a_obs == a_hat:
                like[k] = 1.0 - eps
            else:
                like[k] = eps / max(1, (A - 1))
        self.b = self.b * like
        s = float(self.b.sum())
        if s <= 0:
            self.b[:] = 1.0 / self.cfg.num_types
        else:
            self.b /= s
        return self.b.copy()

def belief_entropy(b: np.ndarray) -> float:
    b = np.asarray(b, dtype=np.float64)
    b = np.clip(b, 1e-12, 1.0)
    return float(-(b * np.log(b)).sum())

def kl_div(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    p = np.clip(p, 1e-12, 1.0)
    q = np.clip(q, 1e-12, 1.0)
    return float((p * (np.log(p) - np.log(q))).sum())
