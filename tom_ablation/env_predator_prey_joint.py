from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .utils import step_pos, clip_pos, manhattan
from .scripted_partner_roles import ScriptedPartnerRoles

@dataclass
class EnvConfig:
    W: int = 7
    H: int = 7
    R: int = 2              # observation radius (patch size = 2R+1)
    t_max: int = 80
    step_penalty: float = -0.001
    capture_reward: float = 2.0
    opp_penalty: float = 0.0  # extra penalty when agents are close but not opposite (strict only)
    seed: int = 0

    # True  => "trap capture" (структурная координация через противоположные клетки)
    # False => "simple" захват (достаточно, что любой хищник рядом с добычей)
    trap_reward: bool = True


class PredatorPreyJointEnv:
    """Two predators vs one prey.

    Two regimes:
      - trap_reward=True: success if agent2 is on its role cell (or on the prey),
        AND agent1 is on the opposite cell. This is the "structural coordination" regime.
      - trap_reward=False: success if any predator is within Manhattan distance <= 1
        from the prey (no coordination requirement).
    """

    def __init__(self, cfg: EnvConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)

        self.partner = ScriptedPartnerRoles(self.cfg.W, self.cfg.H, num_types=4)
        self.partner_type = 0

        self.t = 0
        self.p1 = np.array([0, 0], dtype=np.int32)
        self.p2 = np.array([0, 0], dtype=np.int32)
        self.prey = np.array([0, 0], dtype=np.int32)

    def seed(self, seed: int):
        self.rng = np.random.default_rng(seed)

    def set_partner_type(self, t: int):
        self.partner_type = int(t)
        self.partner.partner_type = int(t)

    def reset(self):
        self.t = 0
        self.p1 = np.array([1, 1], dtype=np.int32)
        self.p2 = np.array([self.cfg.W - 2, self.cfg.H - 2], dtype=np.int32)
        self.prey = np.array(
            [self.rng.integers(1, self.cfg.W - 1), self.rng.integers(1, self.cfg.H - 1)],
            dtype=np.int32
        )
        return self._obs()

    def state_dict(self):
        return dict(
            W=self.cfg.W, H=self.cfg.H,
            p1=self.p1.copy(), p2=self.p2.copy(), prey=self.prey.copy()
        )

    def _obs_patch(self, center):
        W, H, R = self.cfg.W, self.cfg.H, self.cfg.R
        x, y = int(center[0]), int(center[1])

        # 3 channels: p1, p2, prey (local patch)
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
                if gx == self.prey[0] and gy == self.prey[1]:
                    patch[2, ly, lx] = 1.0
        return patch

    def _obs(self):
        # symmetric obs: each agent sees patch centered on itself
        return self._obs_patch(self.p1), self._obs_patch(self.p2)

    def _success(self):
        # --- regime 1: structural trap capture ---
        if bool(getattr(self.cfg, "trap_reward", True)):
            prey = self.prey

            # role cell for agent2 and opposite cell for agent1
            if self.partner_type == 0:  # N
                a2_tgt = (prey[0], prey[1] - 1)
                a1_tgt = (prey[0], prey[1] + 1)
            elif self.partner_type == 1:  # S
                a2_tgt = (prey[0], prey[1] + 1)
                a1_tgt = (prey[0], prey[1] - 1)
            elif self.partner_type == 2:  # W
                a2_tgt = (prey[0] - 1, prey[1])
                a1_tgt = (prey[0] + 1, prey[1])
            else:  # E
                a2_tgt = (prey[0] + 1, prey[1])
                a1_tgt = (prey[0] - 1, prey[1])

            a2_tgt = clip_pos(np.array(a2_tgt), self.cfg.W, self.cfg.H)
            a1_tgt = clip_pos(np.array(a1_tgt), self.cfg.W, self.cfg.H)

            on_prey_2 = (self.p2[0] == prey[0] and self.p2[1] == prey[1])
            on_role_2 = (self.p2[0] == a2_tgt[0] and self.p2[1] == a2_tgt[1])
            on_opp_1 = (self.p1[0] == a1_tgt[0] and self.p1[1] == a1_tgt[1])
            return on_opp_1 and (on_role_2 or on_prey_2)

        # --- regime 2: simple capture (no coordination) ---
        prey = self.prey
        d1 = manhattan(self.p1, prey)
        d2 = manhattan(self.p2, prey)
        return d1 <= 1 or d2 <= 1

    def _both_close(self) -> bool:
        prey = self.prey
        return manhattan(self.p1, prey) <= 1 and manhattan(self.p2, prey) <= 1

    def step(self, a1: int, a2: int):
        self.t += 1

        # move predators
        self.p1 = step_pos(self.p1, a1, self.cfg.W, self.cfg.H)
        self.p2 = step_pos(self.p2, a2, self.cfg.W, self.cfg.H)

        success = self._success()
        done = bool(success or self.t >= self.cfg.t_max)

        reward = float(self.cfg.step_penalty)
        if success:
            reward += float(self.cfg.capture_reward)
        elif bool(getattr(self.cfg, "trap_reward", True)) and float(getattr(self.cfg, "opp_penalty", 0.0)) > 0.0:
            if self._both_close():
                reward -= float(self.cfg.opp_penalty)

        # move prey (simple random walk away-ish)
        if not success:
            # crude: move to increase distance from nearest predator, else random
            d1 = manhattan(self.prey, self.p1)
            d2 = manhattan(self.prey, self.p2)
            nearest = self.p1 if d1 <= d2 else self.p2

            best = self.prey.copy()
            best_d = manhattan(best, nearest)
            for a in range(5):
                cand = step_pos(self.prey.copy(), a, self.cfg.W, self.cfg.H)
                d = manhattan(cand, nearest)
                if d > best_d:
                    best_d = d
                    best = cand
            if self.rng.random() < 0.8:
                self.prey = best
            else:
                self.prey = step_pos(self.prey, int(self.rng.integers(0, 5)), self.cfg.W, self.cfg.H)

        info = dict(success=bool(success), partner_type=int(self.partner_type))
        return self._obs(), reward, done, info
