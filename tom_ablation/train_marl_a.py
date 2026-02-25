# ruff: noqa
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from .env_factory import make_env, make_partner_model
from .nets import PolicyValueNet
from .beliefs import BayesBelief, BayesBeliefConfig
from .edl import evidential_mse_loss
from .learned_belief import BeliefRNN, build_belief_features, belief_input_dim, probs_from_logits
from .metrics import summarize_episode
from .utils import set_seed, ensure_dir


def one_hot(k: int, idx: int) -> np.ndarray:
    v = np.zeros((k,), dtype=np.float32)
    v[int(idx)] = 1.0
    return v


def discounted_returns(rs: List[float], gamma: float) -> np.ndarray:
    G = 0.0
    out = np.zeros((len(rs),), dtype=np.float32)
    for i in range(len(rs) - 1, -1, -1):
        G = float(rs[i]) + gamma * G
        out[i] = G
    return out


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


def run_episode(
    env,
    *,
    partner_model,
    net1,
    net2,
    bc_net2,
    belief_net,
    belief_mode: str,
    belief_loss: str,
    belief_anneal_updates: int,
    belief_edl_kl_coef: float,
    belief_epoch_idx: int,
    device,
    num_types: int,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    true_type = int(rng.integers(0, num_types))
    env.set_partner_type(true_type)

    belief = None
    if belief_mode == "bayes":
        bcfg = BayesBeliefConfig(num_types=num_types, eps=1e-6)
        belief = BayesBelief(bcfg, action_dim=5)

    (obs1, obs2) = env.reset()
    h1, h2, hb = None, None, None
    done = False

    traj = {
        "logp1": [], "v1": [], "ent1": [], "a1": [],
        "logp2": [], "v2": [], "ent2": [], "a2": [],
        "kl2": [],
        "r": [],
        "beliefs": [],
        "belief_loss_terms": [],
        "true_type": true_type,
        "success": 0.0,
        "reward_sum": 0.0,
    }

    while not done:
        state = env.state_dict()

        # agent2 acts (conditioned on TRUE TYPE via one-hot)
        ob2 = torch.from_numpy(obs2[None, ...]).to(device)
        tp2 = torch.from_numpy(one_hot(num_types, true_type)[None, :]).to(device)
        logits2, v2, h2 = net2(ob2, tp2, h2)
        dist2 = Categorical(logits=logits2)
        a2 = int(dist2.sample().item())
        logp2 = dist2.log_prob(torch.tensor(a2, device=device))
        ent2 = dist2.entropy()

        if bc_net2 is not None:
            with torch.no_grad():
                bc_logits2, _, _ = bc_net2(ob2, tp2, None)
            logp = torch.log_softmax(logits2, dim=-1)
            logq = torch.log_softmax(bc_logits2, dim=-1)
            p = torch.softmax(logits2, dim=-1)
            kl2 = (p * (logp - logq)).sum(dim=-1)
        else:
            kl2 = None

        # agent1 updates belief from observed a2
        if belief_mode == "bayes":
            belief.update(a2, partner_model.predict_action_for_type, state)
            b = belief.b.copy()
        else:
            x_b = build_belief_features(a2, partner_model, state, num_types=num_types, action_dim=5)
            xb_t = torch.from_numpy(x_b[None, :]).to(device)
            logits_b, hb = belief_net(xb_t, hb)
            b_t = probs_from_logits(logits_b, belief_loss)
            target_t = torch.tensor([true_type], dtype=torch.long, device=device)
            if belief_loss == "ce":
                b_loss = F.cross_entropy(logits_b, target_t)
            else:
                b_loss = evidential_mse_loss(
                    logits_b,
                    target_t,
                    epoch_idx=belief_epoch_idx,
                    anneal_epochs=belief_anneal_updates,
                    kl_coef=belief_edl_kl_coef,
                )
            traj["belief_loss_terms"].append(b_loss)
            b = b_t.squeeze(0).detach().cpu().numpy().astype(np.float32, copy=False)

        traj["beliefs"].append(b.copy())
        traj["a2"].append(a2)
        traj["logp2"].append(logp2)
        traj["v2"].append(v2.squeeze(-1))
        traj["ent2"].append(ent2)
        if kl2 is not None:
            traj["kl2"].append(kl2.squeeze(-1))

        # agent1 acts conditioned on belief
        ob1 = torch.from_numpy(obs1[None, ...]).to(device)
        bt = torch.from_numpy(b[None, :]).to(device)
        logits1, v1, h1 = net1(ob1, bt, h1)
        dist1 = Categorical(logits=logits1)
        a1 = int(dist1.sample().item())
        logp1 = dist1.log_prob(torch.tensor(a1, device=device))
        ent1 = dist1.entropy()

        traj["a1"].append(a1)
        traj["logp1"].append(logp1)
        traj["v1"].append(v1.squeeze(-1))
        traj["ent1"].append(ent1)

        (obs1, obs2), r, done, info = env.step(a1, a2)

        traj["r"].append(float(r))
        traj["reward_sum"] += float(r)
        if info.get("success", False):
            traj["success"] = 1.0

    return traj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--env", type=str, default="predator", choices=["predator", "overcooked", "button"])
    ap.add_argument("--steps", type=int, default=400_000)
    ap.add_argument("--episodes_per_update", type=int, default=20)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--vf_coef", type=float, default=0.5)
    ap.add_argument("--ent_coef", type=float, default=0.01)
    ap.add_argument("--num_types", type=int, default=4)
    ap.add_argument("--W", type=int, default=7)
    ap.add_argument("--H", type=int, default=7)
    ap.add_argument("--R", type=int, default=1)
    ap.add_argument("--t_max", type=int, default=80)
    ap.add_argument("--trap_reward", type=int, default=1)
    ap.add_argument("--opp_penalty", type=float, default=0.0)
    ap.add_argument("--opp_penalty_start", type=float, default=0.0)
    ap.add_argument("--opp_penalty_end", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init_agent1_ckpt", type=str, default="")
    ap.add_argument("--init_agent2_ckpt", type=str, default="")
    ap.add_argument("--init_marl_ckpt", type=str, default="")
    ap.add_argument("--resume_env_steps", action="store_true")
    ap.add_argument("--bc_agent2_ckpt", type=str, default="")
    ap.add_argument("--bc_kl_coef", type=float, default=0.0)
    ap.add_argument("--freeze_agent2_steps", type=int, default=0)
    ap.add_argument("--belief_mode", type=str, default="bayes", choices=["bayes", "learned"])
    ap.add_argument("--belief_loss", type=str, default="ce", choices=["ce", "edl"])
    ap.add_argument("--belief_coef", type=float, default=1.0)
    ap.add_argument("--belief_hidden", type=int, default=64)
    ap.add_argument("--belief_anneal_updates", type=int, default=200)
    ap.add_argument("--belief_edl_kl_coef", type=float, default=1.0)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"])
    args = ap.parse_args()

    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("Requested --device=cuda but CUDA is not available.")
        device = "cuda"
    elif args.device == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise SystemExit("Requested --device=mps but MPS is not available.")
        device = "mps"
    else:
        device = "cpu"
    print("Using device:", device)

    env = make_env(args.env, W=args.W, H=args.H, R=args.R, t_max=args.t_max,
                   trap_reward=bool(args.trap_reward), opp_penalty=args.opp_penalty, seed=args.seed)
    env.seed(args.seed)

    net1 = PolicyValueNet(num_types=args.num_types, action_dim=5, hidden=128).to(device)
    net2 = PolicyValueNet(num_types=args.num_types, action_dim=5, hidden=128).to(device)
    belief_net = None
    if args.belief_mode == "learned":
        in_dim = belief_input_dim(args.num_types, action_dim=5)
        belief_net = BeliefRNN(input_dim=in_dim, num_types=args.num_types, hidden=args.belief_hidden).to(device)
    partner_model = make_partner_model(args.env, env, num_types=args.num_types, seed=args.seed + 1)

    bc_net2 = None
    if args.bc_kl_coef > 0.0:
        bc_path = args.bc_agent2_ckpt or args.init_agent2_ckpt
        if not bc_path:
            raise SystemExit("bc_kl_coef > 0 requires --bc_agent2_ckpt or --init_agent2_ckpt.")
        bc_net2 = PolicyValueNet(num_types=args.num_types, action_dim=5, hidden=128).to(device)
        ck = torch.load(bc_path, map_location=device)
        bc_net2.load_state_dict(ck["state_dict"], strict=True)
        bc_net2.eval()
        print("Loaded bc_agent2_ckpt for KL:", bc_path)

    init_marl_env_steps = None
    if args.init_marl_ckpt:
        ck = torch.load(args.init_marl_ckpt, map_location=device)
        if "agent1" not in ck or "agent2" not in ck:
            raise SystemExit("Unexpected MARL ckpt format (expected keys: agent1, agent2).")
        net1.load_state_dict(ck["agent1"], strict=True)
        net2.load_state_dict(ck["agent2"], strict=True)
        if args.belief_mode == "learned":
            if "belief_head" in ck:
                belief_net.load_state_dict(ck["belief_head"], strict=True)
            else:
                print("Warning: belief_mode=learned but belief_head missing in init_marl_ckpt; using fresh belief head.")
        if args.resume_env_steps:
            if "env_steps" in ck:
                init_marl_env_steps = int(ck["env_steps"])
            else:
                print("Warning: resume_env_steps requested but env_steps missing in ckpt.")
        print("Loaded init_marl_ckpt:", args.init_marl_ckpt)

    if args.init_agent1_ckpt:
        ck = torch.load(args.init_agent1_ckpt, map_location=device)
        net1.load_state_dict(ck["state_dict"], strict=True)
        print("Loaded init_agent1_ckpt:", args.init_agent1_ckpt)

    if args.init_agent2_ckpt:
        ck = torch.load(args.init_agent2_ckpt, map_location=device)
        net2.load_state_dict(ck["state_dict"], strict=True)
        print("Loaded init_agent2_ckpt:", args.init_agent2_ckpt)

    train_params = list(net1.parameters()) + list(net2.parameters())
    if belief_net is not None:
        train_params += list(belief_net.parameters())
    opt = torch.optim.Adam(train_params, lr=args.lr)

    log_path = out_dir / "train_log.jsonl"
    log_mode = "a" if args.resume_env_steps and log_path.exists() else "w"
    f_log = log_path.open(log_mode, encoding="utf-8")

    env_steps = 0
    if init_marl_env_steps is not None:
        env_steps = init_marl_env_steps
    upd = 0
    agent2_frozen = False
    if args.freeze_agent2_steps > 0 and env_steps < args.freeze_agent2_steps:
        agent2_frozen = True
        for p in net2.parameters():
            p.requires_grad = False

    while env_steps < args.steps:
        upd += 1

        if args.opp_penalty_end != args.opp_penalty_start:
            frac = min(1.0, env_steps / max(1, args.steps))
            env.cfg.opp_penalty = float(args.opp_penalty_start + frac * (args.opp_penalty_end - args.opp_penalty_start))
        else:
            env.cfg.opp_penalty = float(args.opp_penalty)

        if agent2_frozen and env_steps >= args.freeze_agent2_steps:
            for p in net2.parameters():
                p.requires_grad = True
            agent2_frozen = False

        eps = [run_episode(env, partner_model=partner_model, net1=net1, net2=net2, bc_net2=bc_net2,
                           belief_net=belief_net, belief_mode=args.belief_mode, belief_loss=args.belief_loss,
                           belief_anneal_updates=args.belief_anneal_updates,
                           belief_edl_kl_coef=args.belief_edl_kl_coef, belief_epoch_idx=upd,
                           device=device, num_types=args.num_types, rng=rng)
               for _ in range(args.episodes_per_update)]
        env_steps += int(sum(len(ep["r"]) for ep in eps))

        # belief diags (то, что тебе нужно для кривых: entropy, KL, MI, ...)
        diag_list = [summarize_episode(ep["beliefs"], ep["a2"], ep["true_type"], action_dim=5) for ep in eps]
        diags = mean_dict(diag_list)

        # tensors for A2C
        all_ret, all_logp1, all_v1, all_ent1, all_logp2, all_v2, all_ent2, all_kl2, all_bloss = [], [], [], [], [], [], [], [], []
        for ep in eps:
            ret = discounted_returns(ep["r"], args.gamma)
            all_ret.append(ret)
            all_logp1.append(torch.stack(ep["logp1"]))
            all_v1.append(torch.stack(ep["v1"]))
            all_ent1.append(torch.stack(ep["ent1"]))
            all_logp2.append(torch.stack(ep["logp2"]))
            all_v2.append(torch.stack(ep["v2"]))
            all_ent2.append(torch.stack(ep["ent2"]))
            if ep["kl2"]:
                all_kl2.append(torch.stack(ep["kl2"]))
            if ep["belief_loss_terms"]:
                all_bloss.append(torch.stack(ep["belief_loss_terms"]))

        ret = torch.from_numpy(np.concatenate(all_ret)).to(device)
        logp1 = torch.cat(all_logp1)
        v1 = torch.cat(all_v1)
        ent1 = torch.cat(all_ent1)
        logp2 = torch.cat(all_logp2)
        v2 = torch.cat(all_v2)
        ent2 = torch.cat(all_ent2)
        if all_kl2:
            kl2 = torch.cat(all_kl2)
            kl2_mean = kl2.mean()
        else:
            kl2_mean = torch.tensor(0.0, device=device)
        if all_bloss:
            belief_sup_loss = torch.cat(all_bloss).mean()
        else:
            belief_sup_loss = torch.tensor(0.0, device=device)

        adv1 = ret - v1.detach()
        adv2 = ret - v2.detach()

        pi_loss1 = -(logp1 * adv1).mean()
        v_loss1 = F.mse_loss(v1, ret)
        pi_loss2 = -(logp2 * adv2).mean()
        v_loss2 = F.mse_loss(v2, ret)

        ent_mean = 0.5 * (ent1.mean() + ent2.mean())
        loss = (pi_loss1 + pi_loss2) + args.vf_coef * (v_loss1 + v_loss2) - args.ent_coef * ent_mean
        if args.bc_kl_coef > 0.0:
            loss = loss + args.bc_kl_coef * kl2_mean
        if args.belief_mode == "learned":
            loss = loss + args.belief_coef * belief_sup_loss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        opt.step()

        row = {
            "update": upd,
            "env_steps": env_steps,
            "loss": float(loss.item()),
            "pi_loss1": float(pi_loss1.item()),
            "v_loss1": float(v_loss1.item()),
            "pi_loss2": float(pi_loss2.item()),
            "v_loss2": float(v_loss2.item()),
            "entropy_mean": float(ent_mean.item()),
            "bc_kl": float(kl2_mean.item()),
            "belief_sup_loss": float(belief_sup_loss.item()),
            "opp_penalty": float(env.cfg.opp_penalty),
            "agent2_frozen": int(agent2_frozen),
            "success": float(np.mean([ep["success"] for ep in eps])),
            "reward_sum": float(np.mean([ep["reward_sum"] for ep in eps])),
        }
        for k in ["belief_entropy", "kl_within", "mi_belief_vs_act", "posterior_true", "time_to_0p9", "acc"]:
            if k in diags:
                row[k] = float(diags[k])

        f_log.write(json.dumps(row, ensure_ascii=False) + "\n")
        f_log.flush()

        if upd % 25 == 0:
            print(row)
            ckpt = {"agent1": net1.state_dict(), "agent2": net2.state_dict(), "cfg": vars(args), "env_steps": env_steps}
            if belief_net is not None:
                ckpt["belief_head"] = belief_net.state_dict()
            torch.save(ckpt, out_dir / "marl_latest.pt")

    ckpt = {"agent1": net1.state_dict(), "agent2": net2.state_dict(), "cfg": vars(args), "env_steps": env_steps}
    if belief_net is not None:
        ckpt["belief_head"] = belief_net.state_dict()
    torch.save(ckpt, out_dir / "marl_latest.pt")
    f_log.close()
    print("Done. Wrote", log_path, "and", out_dir / "marl_latest.pt")


if __name__ == "__main__":
    main()
