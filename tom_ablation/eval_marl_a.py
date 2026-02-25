# ruff: noqa
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import torch
from torch.distributions import Categorical

from .env_factory import make_env, make_partner_model, strict_pair_rate
from .nets import PolicyValueNet
from .beliefs import BayesBelief, BayesBeliefConfig
from .learned_belief import BeliefRNN, build_belief_features, belief_input_dim, probs_from_logits
from .metrics import summarize_episode, mutual_info_discrete


def one_hot(k: int, idx: int) -> np.ndarray:
    v = np.zeros((k,), dtype=np.float32)
    v[int(idx)] = 1.0
    return v


def mean_dict(dicts: List[Dict[str, Any]]) -> Dict[str, float]:
    if not dicts:
        return {}
    keys = sorted({k for d in dicts for k in d.keys()})
    out = {}
    for k in keys:
        vals = [d[k] for d in dicts if k in d and d[k] is not None and not (isinstance(d[k], float) and np.isnan(d[k]))]
        if vals:
            out[k] = float(np.mean(vals))
    return out


@torch.no_grad()
def run_eval(*, env_name: str, env, net1, net2, partner_model, device,
             episodes: int, num_types: int, clamp_belief: bool, seed: int,
             belief_mode: str, belief_loss: str, belief_net):
    rng = np.random.default_rng(seed)
    bcfg = BayesBeliefConfig(num_types=num_types, eps=1e-6) if belief_mode == "bayes" else None

    ep_succ, ep_rsum, diag_list = [], [], []
    opp_count = 0
    total_steps = 0
    type_steps, act_steps = [], []

    for _ in range(episodes):
        true_type = int(rng.integers(0, num_types))
        env.set_partner_type(true_type)

        belief = BayesBelief(bcfg, action_dim=5) if belief_mode == "bayes" else None

        (obs1, obs2) = env.reset()
        h1, h2, hb = None, None, None
        done = False

        beliefs, a2s = [], []
        rsum, succ = 0.0, 0.0

        while not done:
            state = env.state_dict()
            opp_count += strict_pair_rate(env_name, state)
            total_steps += 1

            # agent2 (type-conditioned)
            ob2 = torch.from_numpy(obs2[None, ...]).to(device)
            tp2 = torch.from_numpy(one_hot(num_types, true_type)[None, :]).to(device)
            logits2, _, h2 = net2(ob2, tp2, h2)
            a2 = int(Categorical(logits=logits2).sample().item())
            type_steps.append(true_type)
            act_steps.append(a2)

            if clamp_belief:
                b = np.ones((num_types,), dtype=np.float32) / float(num_types)
            elif belief_mode == "bayes":
                belief.update(a2, partner_model.predict_action_for_type, state)
                b = belief.b.copy()
            else:
                x_b = build_belief_features(a2, partner_model, state, num_types=num_types, action_dim=5)
                xb_t = torch.from_numpy(x_b[None, :]).to(device)
                logits_b, hb = belief_net(xb_t, hb)
                b_t = probs_from_logits(logits_b, belief_loss)
                b = b_t.squeeze(0).cpu().numpy().astype(np.float32, copy=False)

            beliefs.append(b.copy())
            a2s.append(a2)

            # agent1 (belief-conditioned)
            ob1 = torch.from_numpy(obs1[None, ...]).to(device)
            bt = torch.from_numpy(b[None, :]).to(device)
            logits1, _, h1 = net1(ob1, bt, h1)
            a1 = int(Categorical(logits=logits1).sample().item())

            (obs1, obs2), r, done, info = env.step(a1, a2)
            rsum += float(r)
            if info.get("success", False):
                succ = 1.0

        ep_succ.append(succ)
        ep_rsum.append(rsum)
        diag_list.append(summarize_episode(beliefs, a2s, true_type, action_dim=5))

    return {
        "success": float(np.mean(ep_succ)),
        "reward_sum": float(np.mean(ep_rsum)),
        **mean_dict(diag_list),
        "opposite_rate": float(opp_count / max(total_steps, 1)),
        "mi_type_vs_act": float(mutual_info_discrete(np.asarray(type_steps, dtype=np.int64),
                                                     np.asarray(act_steps, dtype=np.int64))) if total_steps > 0 else 0.0,
        "episodes": int(episodes),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--env", type=str, default="predator", choices=["predator", "overcooked", "button"])
    ap.add_argument("--episodes", type=int, default=5000)
    ap.add_argument("--num_types", type=int, default=4)
    ap.add_argument("--W", type=int, default=7)
    ap.add_argument("--H", type=int, default=7)
    ap.add_argument("--R", type=int, default=1)
    ap.add_argument("--t_max", type=int, default=80)
    ap.add_argument("--trap_reward", type=int, default=1)
    ap.add_argument("--opp_penalty", type=float, default=0.0)
    ap.add_argument("--belief_mode", type=str, default="", choices=["", "bayes", "learned"])
    ap.add_argument("--belief_loss", type=str, default="", choices=["", "ce", "edl"])
    ap.add_argument("--belief_hidden", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_json", type=str, default="")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    env = make_env(args.env, W=args.W, H=args.H, R=args.R, t_max=args.t_max,
                   trap_reward=bool(args.trap_reward), opp_penalty=args.opp_penalty, seed=args.seed)
    env.seed(args.seed)

    net1 = PolicyValueNet(num_types=args.num_types, action_dim=5, hidden=128).to(device)
    net2 = PolicyValueNet(num_types=args.num_types, action_dim=5, hidden=128).to(device)

    ck = torch.load(args.ckpt, map_location=device)
    if "agent1" not in ck or "agent2" not in ck:
        raise SystemExit("Unexpected ckpt format (expected keys: agent1, agent2).")
    cfg = ck.get("cfg", {})

    belief_mode = args.belief_mode or str(cfg.get("belief_mode", "bayes"))
    belief_loss = args.belief_loss or str(cfg.get("belief_loss", "ce"))
    if belief_mode not in {"bayes", "learned"}:
        raise SystemExit(f"Unknown belief_mode in args/ckpt: {belief_mode}")
    if belief_loss not in {"ce", "edl"}:
        raise SystemExit(f"Unknown belief_loss in args/ckpt: {belief_loss}")
    belief_hidden = int(args.belief_hidden if args.belief_hidden > 0 else cfg.get("belief_hidden", 64))

    net1.load_state_dict(ck["agent1"], strict=True)
    net2.load_state_dict(ck["agent2"], strict=True)
    net1.eval()
    net2.eval()

    belief_net = None
    if belief_mode == "learned":
        in_dim = belief_input_dim(args.num_types, action_dim=5)
        belief_net = BeliefRNN(input_dim=in_dim, num_types=args.num_types, hidden=belief_hidden).to(device)
        if "belief_head" not in ck:
            raise SystemExit("belief_mode=learned but checkpoint has no belief_head.")
        belief_net.load_state_dict(ck["belief_head"], strict=True)
        belief_net.eval()

    partner_model = make_partner_model(args.env, env, num_types=args.num_types, seed=args.seed + 1)

    normal = run_eval(env_name=args.env, env=env, net1=net1, net2=net2,
                      partner_model=partner_model, device=device,
                      episodes=args.episodes, num_types=args.num_types, clamp_belief=False, seed=args.seed,
                      belief_mode=belief_mode, belief_loss=belief_loss, belief_net=belief_net)
    clamp = run_eval(env_name=args.env, env=env, net1=net1, net2=net2,
                     partner_model=partner_model, device=device,
                     episodes=args.episodes, num_types=args.num_types, clamp_belief=True, seed=args.seed + 123,
                     belief_mode=belief_mode, belief_loss=belief_loss, belief_net=belief_net)

    out = {
        "belief_mode": belief_mode,
        "belief_loss": belief_loss,
        "normal": normal,
        "clamp": clamp,
        "delta_success": float(normal["success"] - clamp["success"]),
        "delta_reward": float(normal["reward_sum"] - clamp["reward_sum"]),
        "episodes": int(args.episodes),
    }

    print(json.dumps(out, indent=2, ensure_ascii=False))
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print("Saved:", args.out_json)


if __name__ == "__main__":
    main()
