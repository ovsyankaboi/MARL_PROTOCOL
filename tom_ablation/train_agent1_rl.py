from __future__ import annotations
import argparse, json, os
import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions.categorical import Categorical

from .utils import set_seed
from .env_predator_prey_joint import PredatorPreyJointEnv, EnvConfig
from .scripted_partner_roles import ScriptedPartnerRoles
from .beliefs import BayesBelief, BayesBeliefConfig
from .nets import PolicyValueNet

def run_episode(env, partner, belief, net, device, clamp: bool = False):
    obs1, obs2 = env.reset()
    true_type = partner.reset()
    env.set_partner_type(true_type)
    belief.reset()
    if clamp:
        belief.clamp_uniform()

    h = torch.zeros(1, 1, 128, device=device)
    done = False
    ep = {"logp": [], "v": [], "r": [], "ent": [], "success": 0}
    while not done:
        state = env.state_dict()
        a2 = partner.act(state)
        if not clamp:
            b = belief.update(a2, partner.predict_action_for_type, state)
        else:
            b = belief.b.copy()

        obs_t = torch.tensor(obs1, dtype=torch.float32, device=device).unsqueeze(0)
        b_t = torch.tensor(b, dtype=torch.float32, device=device).unsqueeze(0)

        logits, value, h = net(obs_t, b_t, h)
        dist = Categorical(logits=logits)
        a1 = int(dist.sample().item())

        (obs1_next, obs2_next), r, done, info = env.step(a1, a2)

        ep["logp"].append(dist.log_prob(torch.tensor(a1, device=device)))
        ep["v"].append(value)
        ep["r"].append(torch.tensor(r, device=device))
        ep["ent"].append(dist.entropy())
        if info.get("success", False):
            ep["success"] = 1

        obs1, obs2 = obs1_next, obs2_next

    return ep

def compute_returns(rewards, gamma=0.99):
    rets = []
    G = torch.zeros((), device=rewards[0].device)
    for r in reversed(rewards):
        G = r + gamma * G
        rets.append(G)
    rets.reverse()
    return torch.stack(rets)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--W", type=int, default=7)
    ap.add_argument("--H", type=int, default=7)
    ap.add_argument("--R", type=int, default=2)
    ap.add_argument("--t_max", type=int, default=80)
    ap.add_argument("--step_penalty", type=float, default=-0.001)
    ap.add_argument("--capture_reward", type=float, default=2.0)
    ap.add_argument("--num_types", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=20000, help="approx env steps")
    ap.add_argument("--episodes_per_update", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--ent_coef", type=float, default=0.01)
    ap.add_argument("--vf_coef", type=float, default=0.5)
    ap.add_argument("--out_dir", type=str, default="runs/agent1_rl")
    ap.add_argument("--init_ckpt", type=str, default="")

    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = PredatorPreyJointEnv(EnvConfig(W=args.W, H=args.H, R=args.R, t_max=args.t_max, step_penalty=args.step_penalty, capture_reward=args.capture_reward, seed=args.seed))
    partner = ScriptedPartnerRoles(W=args.W, H=args.H, num_types=args.num_types, seed=args.seed+1)
    belief = BayesBelief(BayesBeliefConfig(num_types=args.num_types, eps=0.05), action_dim=5)

    net = PolicyValueNet(num_types=args.num_types, action_dim=5, hidden=128).to(device)
    if args.init_ckpt:
        ckpt = torch.load(args.init_ckpt, map_location=device)
        net.load_state_dict(ckpt["state_dict"], strict=True)
        print("Loaded init_ckpt:", args.init_ckpt)

    opt = torch.optim.Adam(net.parameters(), lr=args.lr)

    total_steps = 0
    update = 0
    log_path = os.path.join(args.out_dir, "train_log.jsonl")
    with open(log_path, "w", encoding="utf-8") as f:
        while total_steps < args.steps:
            update += 1
            eps = [run_episode(env, partner, belief, net, device, clamp=False) for _ in range(args.episodes_per_update)]
            # Flatten
            all_logp = torch.cat([torch.stack(ep["logp"]) for ep in eps])
            all_v = torch.cat([torch.stack(ep["v"]) for ep in eps])
            all_ent = torch.cat([torch.stack(ep["ent"]) for ep in eps])
            all_ret = torch.cat([compute_returns(ep["r"], gamma=args.gamma) for ep in eps])

            adv = (all_ret - all_v.detach())
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            pi_loss = -(all_logp * adv).mean()
            v_loss = F.mse_loss(all_v.squeeze(-1), all_ret)
            ent = all_ent.mean()

            loss = pi_loss + args.vf_coef * v_loss - args.ent_coef * ent

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()

            # bookkeeping
            steps_here = int(sum(len(ep["r"]) for ep in eps))
            total_steps += steps_here
            success = float(np.mean([ep["success"] for ep in eps]))
            reward_mean = float(np.mean([float(torch.stack(ep["r"]).sum().item()) for ep in eps]))
            row = {
                "update": update,
                "total_steps": total_steps,
                "steps_in_update": steps_here,
                "loss": float(loss.item()),
                "pi_loss": float(pi_loss.item()),
                "v_loss": float(v_loss.item()),
                "entropy": float(ent.item()),
                "success_rate": success,
                "reward_mean": reward_mean,
            }
            f.write(json.dumps(row) + "\n")
            f.flush()

            if update % 25 == 0:
                ckpt = os.path.join(args.out_dir, "agent1_latest.pt")
                torch.save({"net": net.state_dict(), "args": vars(args)}, ckpt)

    ckpt = os.path.join(args.out_dir, "agent1_latest.pt")
    torch.save({"net": net.state_dict(), "args": vars(args)}, ckpt)
    print(f"Done. Wrote {log_path} and {ckpt}")

if __name__ == "__main__":
    main()
