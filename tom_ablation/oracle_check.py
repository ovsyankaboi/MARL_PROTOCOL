from __future__ import annotations

import argparse
import numpy as np

from .env_predator_prey_joint import PredatorPreyJointEnv, EnvConfig
from .scripted_partner_roles import ScriptedPartnerRoles
from .beliefs import BayesBelief, BayesBeliefConfig
from .utils import A_UP, A_LEFT, A_DOWN, A_RIGHT, A_STAY, step_pos, clip_pos, manhattan

ACTIONS = [A_UP, A_LEFT, A_DOWN, A_RIGHT, A_STAY]


def greedy_to(pos, target, W, H):
    best_a, best_d = A_STAY, 10**9
    for a in ACTIONS:
        nxt = clip_pos(step_pos(pos, a), W, H)
        d = manhattan(nxt, target)
        if d < best_d:
            best_d, best_a = d, a
    return best_a


def run(mode: str, episodes: int, W: int, H: int, R: int, t_max: int, seed: int, eps: float):
    cfg = EnvConfig(W=W, H=H, R=R, t_max=t_max, seed=seed)
    env = PredatorPreyJointEnv(cfg)
    partner = ScriptedPartnerRoles(W, H, num_types=4, seed=seed + 123)

    belief = BayesBelief(BayesBeliefConfig(num_types=4, eps=eps))

    succ = 0
    for _ in range(episodes):
        true_type = partner.reset()
        env.set_partner_type(true_type)
        env.reset()

        belief.reset()
        if mode == "clamp":
            belief.clamp_uniform()

        done = False
        info = {"success": False}
        while not done:
            state = env.state_dict()

            # Partner acts (scripted) based on its hidden type
            a2 = partner.act(state)

            if mode == "oracle":
                # Agent1 uses the TRUE partner type
                k_partner = true_type
            elif mode == "belief":
                # Bayesian update: likelihood uses partner's action predictor under each type
                belief.update(a2, partner.predict_action_for_type, state)
                k_partner = int(np.argmax(belief.b))
            elif mode == "clamp":
                # Uniform belief -> argmax picks 0 deterministically (fixed baseline)
                k_partner = int(np.argmax(belief.b))
            else:
                raise ValueError(f"Unknown mode: {mode}")

            # Agent1 should stand on the opposite side of the prey w.r.t partner role
            comp = ScriptedPartnerRoles.complement_type(k_partner)
            tgt1 = ScriptedPartnerRoles.role_target_for_type(comp, state["prey"], state["W"], state["H"])
            a1 = greedy_to(state["p1"], tgt1, state["W"], state["H"])

            (_, _), _r, done, info = env.step(a1, a2)

        succ += 1 if info.get("success", False) else 0

    return succ / episodes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--W", type=int, default=7)
    ap.add_argument("--H", type=int, default=7)
    ap.add_argument("--R", type=int, default=1)
    ap.add_argument("--t_max", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eps", type=float, default=0.05)
    args = ap.parse_args()

    for m in ["clamp", "belief", "oracle"]:
        s = run(m, episodes=args.episodes, W=args.W, H=args.H, R=args.R, t_max=args.t_max, seed=args.seed, eps=args.eps)
        print(m, s)


if __name__ == "__main__":
    main()
