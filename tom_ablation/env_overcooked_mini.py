from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .utils import step_pos, clip_pos, manhattan


@dataclass
class EnvConfig:
    W: int = 7
    H: int = 7
    R: int = 2
    t_max: int = 80
    step_penalty: float = -0.001
    capture_reward: float = 2.0
    opp_penalty: float = 0.0
    seed: int = 0
    prefill_pot: bool = True
    start_with_dish: bool = True

    # True  => strict cooperation required at delivery
    # False => any delivery succeeds
    trap_reward: bool = True


class OvercookedMiniEnv:
    """Minimal Overcooked-style env with strict vs simple cooperation.

    Entities: ingredient station, pot, serve.
    Agents can carry: none / ingredient / dish.
    Strict: delivery success only if the other agent is at the pot.
    Simple: any delivery succeeds.
    """

    def __init__(self, cfg: EnvConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)

        self.partner_type = 0

        self.t = 0
        self.p1 = np.array([0, 0], dtype=np.int32)
        self.p2 = np.array([0, 0], dtype=np.int32)

        # stations (fixed by grid size)
        self.ing = np.array([1, 1], dtype=np.int32)
        self.pot = np.array([self.cfg.W - 2, 1], dtype=np.int32)
        self.serve = np.array([self.cfg.W - 2, self.cfg.H - 2], dtype=np.int32)

        self.inv1 = 0  # 0 none, 1 ingredient, 2 dish
        self.inv2 = 0
        self.pot_state = 0  # 0 empty, 1 ready

    def seed(self, seed: int):
        self.rng = np.random.default_rng(seed)

    def set_partner_type(self, t: int):
        self.partner_type = int(t)

    def reset(self):
        self.t = 0
        self.p1 = np.array([1, self.cfg.H - 2], dtype=np.int32)
        self.p2 = np.array([self.cfg.W - 2, self.cfg.H - 2], dtype=np.int32)
        self.inv1 = 0
        self.inv2 = 0
        if bool(getattr(self.cfg, "start_with_dish", False)):
            holder = int(self.rng.integers(0, 2))
            if holder == 0:
                self.inv1 = 2
            else:
                self.inv2 = 2
            self.pot_state = 0
        else:
            self.pot_state = 1 if bool(getattr(self.cfg, "prefill_pot", False)) else 0
        return self._obs()

    def state_dict(self):
        return dict(
            W=self.cfg.W, H=self.cfg.H,
            p1=self.p1.copy(), p2=self.p2.copy(),
            ing=self.ing.copy(), pot=self.pot.copy(), serve=self.serve.copy(),
            inv1=int(self.inv1), inv2=int(self.inv2),
            pot_state=int(self.pot_state),
        )

    def _obs_patch(self, center):
        W, H, R = self.cfg.W, self.cfg.H, self.cfg.R
        x, y = int(center[0]), int(center[1])

        # 3 channels: p1, p2, stations (ing+pot+serve)
        patch = np.zeros((3, 2 * R + 1, 2 * R + 1), dtype=np.float32)
        for dx in range(-R, R + 1):
            for dy in range(-R, R + 1):
                gx = np.clip(x + dx, 0, W - 1)
                gy = np.clip(y + dy, 0, H - 1)
                lx, ly = dx + R, dy + R
                if gx == self.p1[0] and gy == self.p1[1]:
                    patch[0, ly, lx] = 1.0
                if gx == self.p2[0] and gy == self.p2[1]:
                    patch[1, ly, lx] = 1.0
                if (gx == self.ing[0] and gy == self.ing[1]) or \
                   (gx == self.pot[0] and gy == self.pot[1]) or \
                   (gx == self.serve[0] and gy == self.serve[1]):
                    patch[2, ly, lx] = 1.0
        return patch

    def _obs(self):
        return self._obs_patch(self.p1), self._obs_patch(self.p2)

    def _handle_interactions(self):
        # agent1
        if self.inv1 == 0 and np.array_equal(self.p1, self.ing):
            self.inv1 = 1
        if self.inv1 == 1 and np.array_equal(self.p1, self.pot) and self.pot_state == 0:
            self.inv1 = 0
            self.pot_state = 1
        if self.inv1 == 0 and np.array_equal(self.p1, self.pot) and self.pot_state == 1:
            self.inv1 = 2
            self.pot_state = 0

        # agent2
        if self.inv2 == 0 and np.array_equal(self.p2, self.ing):
            self.inv2 = 1
        if self.inv2 == 1 and np.array_equal(self.p2, self.pot) and self.pot_state == 0:
            self.inv2 = 0
            self.pot_state = 1
        if self.inv2 == 0 and np.array_equal(self.p2, self.pot) and self.pot_state == 1:
            self.inv2 = 2
            self.pot_state = 0

    def _success(self):
        if bool(getattr(self.cfg, "trap_reward", True)):
            # strict: delivery only if other agent is at pot
            if self.inv1 == 2 and np.array_equal(self.p1, self.serve) and np.array_equal(self.p2, self.pot):
                return True
            if self.inv2 == 2 and np.array_equal(self.p2, self.serve) and np.array_equal(self.p1, self.pot):
                return True
            return False
        # simple: any agent reaches serve (no coordination requirement)
        return np.array_equal(self.p1, self.serve) or np.array_equal(self.p2, self.serve)

    def _both_close(self) -> bool:
        return manhattan(self.p1, self.serve) <= 1 and manhattan(self.p2, self.serve) <= 1

    def step(self, a1: int, a2: int):
        self.t += 1

        self.p1 = step_pos(self.p1, a1, self.cfg.W, self.cfg.H)
        self.p2 = step_pos(self.p2, a2, self.cfg.W, self.cfg.H)

        self._handle_interactions()

        success = self._success()
        done = bool(success or self.t >= self.cfg.t_max)

        reward = float(self.cfg.step_penalty)
        if success:
            reward += float(self.cfg.capture_reward)
        elif bool(getattr(self.cfg, "trap_reward", True)) and float(getattr(self.cfg, "opp_penalty", 0.0)) > 0.0:
            if self._both_close():
                reward -= float(self.cfg.opp_penalty)

        info = dict(success=bool(success), partner_type=int(self.partner_type))
        return self._obs(), reward, done, info
