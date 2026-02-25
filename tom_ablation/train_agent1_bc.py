# tom_ablation/train_agent1_bc.py
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from .env_predator_prey_joint import PredatorPreyJointEnv, EnvConfig
from .scripted_partner_roles import ScriptedPartnerRoles
from .beliefs import BayesBelief, BayesBeliefConfig
from .edl import evidential_mse_loss
from .nets import PolicyValueNet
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


@torch.no_grad()
def eval_policy(net, cfg, episodes, eps_bayes, device):
    env = PredatorPreyJointEnv(cfg)
    partner = ScriptedPartnerRoles(cfg.W, cfg.H, num_types=4, seed=cfg.seed + 123)
    belief = BayesBelief(BayesBeliefConfig(num_types=4, eps=eps_bayes))

    net.eval()
    succ = 0
    for _ in range(episodes):
        true_type = partner.reset()
        env.set_partner_type(true_type)
        obs1, obs2 = env.reset()
        belief.reset()

        done = False
        info = {"success": False}
        h = torch.zeros(1, 1, 128, device=device)

        while not done:
            state = env.state_dict()
            a2 = partner.act(state)
            belief.update(a2, partner.predict_action_for_type, state)

            obs_t = torch.from_numpy(obs1).unsqueeze(0).to(device)      # (1,3,S,S)
            b_t = torch.from_numpy(belief.b).unsqueeze(0).to(device)    # (1,K)
            logits, value, h = net(obs_t, b_t, h)
            a1 = int(torch.argmax(logits, dim=-1).item())

            (obs1, obs2), r, done, info = env.step(a1, a2)

        succ += 1 if info.get("success", False) else 0

    return succ / episodes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default="runs/agent1_bc")
    ap.add_argument("--episodes_collect", type=int, default=5000)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--loss_type", type=str, default="ce", choices=["ce", "edl"])
    ap.add_argument("--edl_anneal_epochs", type=int, default=10)
    ap.add_argument("--edl_kl_coef", type=float, default=1.0)
    ap.add_argument("--teacher", choices=["belief", "oracle"], default="belief")
    ap.add_argument("--eps_bayes", type=float, default=0.05)

    ap.add_argument("--W", type=int, default=7)
    ap.add_argument("--H", type=int, default=7)
    ap.add_argument("--R", type=int, default=1)
    ap.add_argument("--t_max", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--eval_episodes", type=int, default=500)
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = EnvConfig(W=args.W, H=args.H, R=args.R, t_max=args.t_max, seed=args.seed)

    env = PredatorPreyJointEnv(cfg)
    partner = ScriptedPartnerRoles(cfg.W, cfg.H, num_types=4, seed=cfg.seed + 123)
    belief = BayesBelief(BayesBeliefConfig(num_types=4, eps=args.eps_bayes))

    obs_list = []
    b_list = []
    y_list = []

    # ---- data collection from teacher ----
    for _ep in range(args.episodes_collect):
        true_type = partner.reset()
        env.set_partner_type(true_type)
        obs1, obs2 = env.reset()
        belief.reset()

        done = False
        while not done:
            state = env.state_dict()
            a2 = partner.act(state)
            belief.update(a2, partner.predict_action_for_type, state)

            if args.teacher == "oracle":
                k_partner = true_type
            else:
                k_partner = int(np.argmax(belief.b))

            comp = ScriptedPartnerRoles.complement_type(k_partner)
            tgt1 = ScriptedPartnerRoles.role_target_for_type(comp, state["prey"], state["W"], state["H"])
            a1_teacher = greedy_to(state["p1"], tgt1, state["W"], state["H"])

            obs_list.append(obs1.astype(np.float32))
            b_list.append(belief.b.astype(np.float32))
            y_list.append(a1_teacher)

            (obs1, obs2), r, done, info = env.step(a1_teacher, a2)

    obs = torch.from_numpy(np.stack(obs_list))  # (N,3,S,S)
    bel = torch.from_numpy(np.stack(b_list))    # (N,K)
    y = torch.from_numpy(np.array(y_list, dtype=np.int64))

    ds = TensorDataset(obs, bel, y)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True)

    device = torch.device(args.device)
    net = PolicyValueNet(num_types=4).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)

    log = []
    for epoch in range(1, args.epochs + 1):
        net.train()
        total = 0.0
        n = 0

        for ob, b, target in dl:
            ob = ob.to(device)
            b = b.to(device)
            target = target.to(device)

            h0 = torch.zeros(1, ob.shape[0], 128, device=device)
            logits, value, h1 = net(ob, b, h0)
            if args.loss_type == "ce":
                loss = F.cross_entropy(logits, target)
            else:
                loss = evidential_mse_loss(
                    logits,
                    target,
                    epoch_idx=epoch,
                    anneal_epochs=args.edl_anneal_epochs,
                    kl_coef=args.edl_kl_coef,
                )

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()

            total += float(loss.item()) * ob.shape[0]
            n += ob.shape[0]

        avg_loss = total / max(1, n)

        succ = eval_policy(net, cfg, args.eval_episodes, args.eps_bayes, device)
        rec = {"epoch": epoch, "loss": avg_loss, "eval_success": succ}
        log.append(rec)
        print(json.dumps(rec))

        torch.save({"state_dict": net.state_dict(), "cfg": vars(args)}, out_dir / "bc_latest.pt")

    (out_dir / "bc_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print("Saved:", out_dir / "bc_latest.pt")


if __name__ == "__main__":
    main()
