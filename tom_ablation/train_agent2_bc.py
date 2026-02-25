# ruff: noqa
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .env_factory import make_env, make_partner_model
from .edl import evidential_mse_loss
from .nets import PolicyValueNet
from .utils import set_seed, ensure_dir


def one_hot(k: int, idx: int) -> np.ndarray:
    v = np.zeros((k,), dtype=np.float32)
    v[int(idx)] = 1.0
    return v


def collect_dataset(*, env_name: str, episodes: int, num_types: int, W: int, H: int, R: int, t_max: int,
                    trap_reward: int, seed: int = 0):
    """
    BC для агента-2:
      teacher = ScriptedPartnerRoles (роль N/S/W/E).
      входы net2: obs2 + one-hot(true_type)  (используем "belief-вход" сети как role-вход).
      цель: action_teacher.
    """
    rng = np.random.default_rng(seed)
    env = make_env(env_name, W=W, H=H, R=R, t_max=t_max, trap_reward=bool(trap_reward), opp_penalty=0.0, seed=seed)
    teacher = make_partner_model(env_name, env, num_types=num_types, seed=seed + 1)

    obs_buf, type_buf, act_buf = [], [], []

    for _ in range(episodes):
        true_type = int(rng.integers(0, num_types))
        env.set_partner_type(true_type)
        teacher.partner_type = true_type

        (obs1, obs2) = env.reset()
        done = False

        while not done:
            state = env.state_dict()
            a2 = teacher.act(state)

            # чтобы собрать разные состояния — агент1 в сборе данных случайный
            a1 = int(rng.integers(0, 5))

            obs_buf.append(obs2.copy())
            type_buf.append(one_hot(num_types, true_type))
            act_buf.append(int(a2))

            (obs1, obs2), r, done, info = env.step(a1, a2)

    X_obs = np.stack(obs_buf).astype(np.float32)   # [N, C, H, W]
    X_type = np.stack(type_buf).astype(np.float32) # [N, K]
    y = np.array(act_buf, dtype=np.int64)          # [N]
    return X_obs, X_type, y


@torch.no_grad()
def eval_action_acc(net: PolicyValueNet, X_obs: np.ndarray, X_type: np.ndarray, y: np.ndarray, device: str, batch: int = 512) -> float:
    net.eval()
    n = len(y)
    corr = 0
    for i in range(0, n, batch):
        ob = torch.from_numpy(X_obs[i:i+batch]).to(device)
        tp = torch.from_numpy(X_type[i:i+batch]).to(device)
        logits, _, _ = net(ob, tp, None)
        pred = logits.argmax(dim=-1).cpu().numpy()
        corr += int((pred == y[i:i+batch]).sum())
    return corr / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--env", type=str, default="predator", choices=["predator", "overcooked", "button"])
    ap.add_argument("--episodes_collect", type=int, default=8000)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--loss_type", type=str, default="ce", choices=["ce", "edl"])
    ap.add_argument("--edl_anneal_epochs", type=int, default=10)
    ap.add_argument("--edl_kl_coef", type=float, default=1.0)
    ap.add_argument("--num_types", type=int, default=4)
    ap.add_argument("--W", type=int, default=7)
    ap.add_argument("--H", type=int, default=7)
    ap.add_argument("--R", type=int, default=1)
    ap.add_argument("--t_max", type=int, default=80)
    ap.add_argument("--trap_reward", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)

    # оставил флаг, потому что ты уже запускал с ним; он просто не нужен (teacher всегда scripted)
    ap.add_argument("--teacher_script", type=int, default=1)

    args = ap.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[agent2_bc] collect episodes={args.episodes_collect}  R={args.R} t_max={args.t_max} trap_reward={args.trap_reward}")
    X_obs, X_type, y = collect_dataset(
        env_name=args.env,
        episodes=args.episodes_collect,
        num_types=args.num_types,
        W=args.W,
        H=args.H,
        R=args.R,
        t_max=args.t_max,
        trap_reward=args.trap_reward,
        seed=args.seed,
    )
    print(f"[agent2_bc] dataset steps: {X_obs.shape[0]}")

    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(len(y))
    X_obs, X_type, y = X_obs[idx], X_type[idx], y[idx]

    n_val = max(int(0.1 * len(y)), 1)
    Xo_tr, Xo_va = X_obs[:-n_val], X_obs[-n_val:]
    Xt_tr, Xt_va = X_type[:-n_val], X_type[-n_val:]
    y_tr, y_va = y[:-n_val], y[-n_val:]

    ds = TensorDataset(torch.from_numpy(Xo_tr), torch.from_numpy(Xt_tr), torch.from_numpy(y_tr))
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True)

    net = PolicyValueNet(num_types=args.num_types, action_dim=5, hidden=128).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)

    for ep in range(1, args.epochs + 1):
        net.train()
        losses = []
        for ob, tp, yy in dl:
            ob = ob.to(device)
            tp = tp.to(device)
            yy = yy.to(device)

            logits, _, _ = net(ob, tp, None)
            if args.loss_type == "ce":
                loss = F.cross_entropy(logits, yy)
            else:
                loss = evidential_mse_loss(
                    logits,
                    yy,
                    epoch_idx=ep,
                    anneal_epochs=args.edl_anneal_epochs,
                    kl_coef=args.edl_kl_coef,
                )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()

            losses.append(float(loss.item()))

        acc = eval_action_acc(net, Xo_va, Xt_va, y_va, device=device)
        print({"epoch": ep, "loss": float(np.mean(losses)), "val_action_acc": float(acc)})

    torch.save({"state_dict": net.state_dict(), "cfg": vars(args)}, out_dir / "bc_latest.pt")
    print("Saved:", out_dir / "bc_latest.pt")


if __name__ == "__main__":
    main()
