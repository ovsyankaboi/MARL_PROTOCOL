from __future__ import annotations

from typing import Literal

from .env_predator_prey_joint import PredatorPreyJointEnv, EnvConfig as PPConfig
from .env_overcooked_mini import OvercookedMiniEnv, EnvConfig as OCConfig
from .env_button_door import ButtonDoorEnv, EnvConfig as BDConfig

from .scripted_partner_roles import ScriptedPartnerRoles
from .scripted_partner_overcooked import ScriptedPartnerOvercooked
from .scripted_partner_button_door import ScriptedPartnerButtonDoor

EnvName = Literal["predator", "overcooked", "button"]


def make_env(env_name: str, *, W: int, H: int, R: int, t_max: int, trap_reward: bool,
             opp_penalty: float = 0.0, seed: int = 0):
    if env_name == "predator":
        return PredatorPreyJointEnv(PPConfig(W=W, H=H, R=R, t_max=t_max,
                                             trap_reward=bool(trap_reward),
                                             opp_penalty=float(opp_penalty), seed=seed))
    if env_name == "overcooked":
        return OvercookedMiniEnv(OCConfig(W=W, H=H, R=R, t_max=t_max,
                                          trap_reward=bool(trap_reward),
                                          opp_penalty=float(opp_penalty), seed=seed))
    if env_name == "button":
        return ButtonDoorEnv(BDConfig(W=W, H=H, R=R, t_max=t_max,
                                      trap_reward=bool(trap_reward),
                                      opp_penalty=float(opp_penalty), seed=seed))
    raise ValueError(f"Unknown env_name: {env_name}")


def make_partner_model(env_name: str, env, num_types: int = 4, seed: int = 0):
    if env_name == "predator":
        return ScriptedPartnerRoles(env.cfg.W, env.cfg.H, num_types=num_types, seed=seed)
    if env_name == "overcooked":
        return ScriptedPartnerOvercooked(env.cfg.W, env.cfg.H, env.ing, env.pot, env.serve,
                                         num_types=num_types, seed=seed)
    if env_name == "button":
        return ScriptedPartnerButtonDoor(env.cfg.W, env.cfg.H, env.button, env.goal, env.door,
                                         num_types=num_types, seed=seed)
    raise ValueError(f"Unknown env_name: {env_name}")


def strict_pair_rate(env_name: str, state: dict) -> int:
    if env_name == "predator":
        prey = state["prey"]
        p1 = state["p1"]
        p2 = state["p2"]

        def side_of(pos):
            dx = int(pos[0]) - int(prey[0])
            dy = int(pos[1]) - int(prey[1])
            if abs(dx) + abs(dy) != 1:
                return None
            if dx == 0 and dy == -1:
                return 0  # N
            if dx == 0 and dy == 1:
                return 1  # S
            if dx == -1 and dy == 0:
                return 2  # W
            if dx == 1 and dy == 0:
                return 3  # E
            return None

        s1 = side_of(p1)
        s2 = side_of(p2)
        if s1 is None or s2 is None:
            return 0
        return 1 if ((s1 == 0 and s2 == 1) or (s1 == 1 and s2 == 0) or (s1 == 2 and s2 == 3) or (s1 == 3 and s2 == 2)) else 0

    if env_name == "overcooked":
        p1 = state["p1"]
        p2 = state["p2"]
        pot = state["pot"]
        serve = state["serve"]
        return 1 if ((p1 == pot).all() and (p2 == serve).all()) or ((p2 == pot).all() and (p1 == serve).all()) else 0

    if env_name == "button":
        p1 = state["p1"]
        p2 = state["p2"]
        button = state["button"]
        goal = state["goal"]
        return 1 if ((p1 == button).all() and (p2 == goal).all()) or ((p2 == button).all() and (p1 == goal).all()) else 0

    return 0
