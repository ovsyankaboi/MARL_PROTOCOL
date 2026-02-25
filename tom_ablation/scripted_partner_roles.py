from __future__ import annotations
import numpy as np
from .utils import A_UP, A_LEFT, A_DOWN, A_RIGHT, A_STAY, step_pos, clip_pos, manhattan

ROLE_OFFSETS = {
    0: (0, -1),  # North of prey
    1: (0, +1),  # South
    2: (-1, 0),  # West
    3: (+1, 0),  # East
}

# Complement role (opposite side): used for trap capture rule
COMPLEMENT = {0: 1, 1: 0, 2: 3, 3: 2}

TIE_ORDER = [A_UP, A_LEFT, A_DOWN, A_RIGHT, A_STAY]  # deterministic tie-break

class ScriptedPartnerRoles:
    def __init__(self, W: int | None = None, H: int | None = None, num_types: int = 4, seed: int = 0):
        self.W = W
        self.H = H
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

    @staticmethod
    def role_target_for_type(type_id: int, prey: tuple[int,int], W: int, H: int):
        ox, oy = ROLE_OFFSETS[int(type_id) % 4]
        return clip_pos((prey[0] + ox, prey[1] + oy), W, H)

    @staticmethod
    def complement_type(type_id: int) -> int:
        return COMPLEMENT[int(type_id) % 4]

    def role_target(self, prey: tuple[int,int], W: int | None = None, H: int | None = None):
        W = self.W if W is None else W
        H = self.H if H is None else H
        if W is None or H is None:
            raise ValueError("W/H required for role_target")
        return self.role_target_for_type(self.type_id, prey, W, H)

    def predict_action_for_type(self, type_id: int, state: dict):
        prey = state["prey"]
        p2 = state["p2"]
        W, H = state["W"], state["H"]
        target = self.role_target_for_type(type_id, prey, W, H)
        return _greedy_step(p2, target, W, H)

    def act(self, state: dict):
        prey = state["prey"]
        p2 = state["p2"]
        W = self.W if self.W is not None else state["W"]
        H = self.H if self.H is not None else state["H"]
        target = self.role_target(prey, W=W, H=H)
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
