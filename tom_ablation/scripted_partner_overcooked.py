from __future__ import annotations

import numpy as np

from .utils import A_UP, A_LEFT, A_DOWN, A_RIGHT, A_STAY, step_pos, clip_pos, manhattan

TIE_ORDER = [A_UP, A_LEFT, A_DOWN, A_RIGHT, A_STAY]


class ScriptedPartnerOvercooked:
    def __init__(self, W: int, H: int, ing, pot, serve, num_types: int = 4, seed: int = 0):
        self.W = int(W)
        self.H = int(H)
        self.ing = np.array(ing, dtype=np.int32)
        self.pot = np.array(pot, dtype=np.int32)
        self.serve = np.array(serve, dtype=np.int32)
        self.num_types = num_types
        self.rng = np.random.RandomState(seed)
        self.type_id = 0

    @property
    def partner_type(self) -> int:
        return int(self.type_id)

    @partner_type.setter
    def partner_type(self, v: int):
        self.type_id = int(v)

    def reset(self):
        self.type_id = int(self.rng.randint(0, self.num_types))
        return self.type_id

    def _target_for_type(self, type_id: int, state: dict):
        # 0: pot, 1: serve, 2: center->pot, 3: center->serve
        W = int(state.get("W", self.W))
        H = int(state.get("H", self.H))
        pot = state.get("pot", self.pot)
        serve = state.get("serve", self.serve)
        center = np.array([W // 2, H // 2], dtype=np.int32)
        t = int(type_id) % 4
        if t == 0:
            return pot
        if t == 1:
            return serve
        if t == 2:
            return center if manhattan(state["p2"], center) > 1 else pot
        return center if manhattan(state["p2"], center) > 1 else serve

    def predict_action_for_type(self, type_id: int, state: dict):
        p2 = state["p2"]
        W, H = state["W"], state["H"]
        target = self._target_for_type(type_id, state)
        return _greedy_step(p2, target, W, H)

    def act(self, state: dict):
        p2 = state["p2"]
        W = state.get("W", self.W)
        H = state.get("H", self.H)
        target = self._target_for_type(self.type_id, state)
        return _greedy_step(p2, target, W, H)


def _greedy_step(pos, target, W, H):
    best = None
    best_d = 10**9
    for a in TIE_ORDER:
        nxt = clip_pos(step_pos(pos, a), W, H)
        d = manhattan(nxt, target)
        if d < best_d:
            best_d = d
            best = a
    return best if best is not None else A_STAY
