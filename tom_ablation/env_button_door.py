from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .utils import step_pos, manhattan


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

    # True  => strict cooperation (button+goal together)
    # False => goal alone is enough
    trap_reward: bool = True


class ButtonDoorEnv:
    """Button-door coordination task.

    Strict: success only if one agent is on button and the other on goal.
    Simple: success if any agent reaches goal.
    """

    def __init__(self, cfg: EnvConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)

        self.partner_type = 0

        self.t = 0
        self.p1 = np.array([0, 0], dtype=np.int32)
        self.p2 = np.array([0, 0], dtype=np.int32)

        self.button = np.array([1, self.cfg.H - 2], dtype=np.int32)
        self.goal = np.array([self.cfg.W - 2, 1], dtype=np.int32)
        self.door = np.array([self.cfg.W // 2, self.cfg.H // 2], dtype=np.int32)

    def seed(self, seed: int):
        self.rng = np.random.default_rng(seed)

    def set_partner_type(self, t: int):
        self.partner_type = int(t)

    def reset(self):
        self.t = 0
        self.p1 = np.array([1, 1], dtype=np.int32)
        self.p2 = np.array([self.cfg.W - 2, self.cfg.H - 2], dtype=np.int32)
        return self._obs()

    def state_dict(self):
        return dict(
            W=self.cfg.W, H=self.cfg.H,
            p1=self.p1.copy(), p2=self.p2.copy(),
            button=self.button.copy(), goal=self.goal.copy(), door=self.door.copy()
        )

    def _obs_patch(self, center):
        W, H, R = self.cfg.W, self.cfg.H, self.cfg.R
        x, y = int(center[0]), int(center[1])

        # 3 channels: p1, p2, special tiles (button+goal+door)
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
                if (gx == self.button[0] and gy == self.button[1]) or \
                   (gx == self.goal[0] and gy == self.goal[1]) or \
                   (gx == self.door[0] and gy == self.door[1]):
                    patch[2, ly, lx] = 1.0
        return patch

    def _obs(self):
        return self._obs_patch(self.p1), self._obs_patch(self.p2)

    def _success(self):
        if bool(getattr(self.cfg, "trap_reward", True)):
            # strict: one on button, other on goal
            if np.array_equal(self.p1, self.button) and np.array_equal(self.p2, self.goal):
                return True
            if np.array_equal(self.p2, self.button) and np.array_equal(self.p1, self.goal):
                return True
            return False
        # simple: any agent reaches goal
        return np.array_equal(self.p1, self.goal) or np.array_equal(self.p2, self.goal)

    def _both_close(self) -> bool:
        return manhattan(self.p1, self.goal) <= 1 and manhattan(self.p2, self.goal) <= 1

    def _wrong_goal(self) -> bool:
        on_goal_1 = np.array_equal(self.p1, self.goal)
        on_goal_2 = np.array_equal(self.p2, self.goal)
        on_button_1 = np.array_equal(self.p1, self.button)
        on_button_2 = np.array_equal(self.p2, self.button)
        # goal reached without complementary button occupancy
        if on_goal_1 and not on_button_2:
            return True
        if on_goal_2 and not on_button_1:
            return True
        return False

    def step(self, a1: int, a2: int):
        self.t += 1

        self.p1 = step_pos(self.p1, a1, self.cfg.W, self.cfg.H)
        self.p2 = step_pos(self.p2, a2, self.cfg.W, self.cfg.H)

        success = self._success()
        done = bool(success or self.t >= self.cfg.t_max)

        reward = float(self.cfg.step_penalty)
        if success:
            reward += float(self.cfg.capture_reward)
        elif bool(getattr(self.cfg, "trap_reward", True)) and float(getattr(self.cfg, "opp_penalty", 0.0)) > 0.0:
            if self._both_close() or self._wrong_goal():
                reward -= float(self.cfg.opp_penalty)

        info = dict(success=bool(success), partner_type=int(self.partner_type))
        return self._obs(), reward, done, info
