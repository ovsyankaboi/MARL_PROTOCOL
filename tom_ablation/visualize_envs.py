from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from .env_factory import make_env, make_partner_model
from .utils import ensure_dir


Action = int


def _base_axes(ax, W: int, H: int):
    ax.set_xlim(-0.5, W - 0.5)
    ax.set_ylim(H - 0.5, -0.5)
    ax.set_xticks(np.arange(W))
    ax.set_yticks(np.arange(H))
    ax.grid(True, linewidth=0.8, alpha=0.35)
    ax.set_aspect("equal")


def _scatter(ax, pos, *, marker: str, color: str, size: int = 180):
    x, y = int(pos[0]), int(pos[1])
    ax.scatter([x], [y], s=size, marker=marker, color=color, edgecolors="black", linewidths=0.6, zorder=3)


def _draw_state(ax, env_name: str, state: Dict):
    W, H = int(state["W"]), int(state["H"])
    _base_axes(ax, W, H)

    # Shared entities.
    _scatter(ax, state["p1"], marker="o", color="#1f77b4")
    _scatter(ax, state["p2"], marker="s", color="#ff7f0e")

    if env_name == "predator":
        _scatter(ax, state["prey"], marker="X", color="#d62728", size=220)
    elif env_name == "button":
        _scatter(ax, state["button"], marker="P", color="#2ca02c", size=220)
        _scatter(ax, state["goal"], marker="*", color="#9467bd", size=260)
        _scatter(ax, state["door"], marker="D", color="#8c564b", size=170)
    elif env_name == "overcooked":
        _scatter(ax, state["ing"], marker="^", color="#2ca02c", size=210)
        _scatter(ax, state["pot"], marker="H", color="#9467bd", size=210)
        _scatter(ax, state["serve"], marker="*", color="#d62728", size=260)
        inv1 = int(state.get("inv1", 0))
        inv2 = int(state.get("inv2", 0))
        pot_state = int(state.get("pot_state", 0))
        ax.text(
            0.02,
            0.98,
            f"inv1={inv1}, inv2={inv2}, pot={pot_state}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8, linewidth=0.0),
        )


def _legend_handles(env_name: str) -> List[Line2D]:
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#1f77b4", markeredgecolor="black", markersize=9, label="agent1"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#ff7f0e", markeredgecolor="black", markersize=9, label="agent2"),
    ]
    if env_name == "predator":
        handles.append(Line2D([0], [0], marker="X", color="w", markerfacecolor="#d62728", markeredgecolor="black", markersize=9, label="prey"))
    elif env_name == "button":
        handles.extend(
            [
                Line2D([0], [0], marker="P", color="w", markerfacecolor="#2ca02c", markeredgecolor="black", markersize=9, label="button"),
                Line2D([0], [0], marker="*", color="w", markerfacecolor="#9467bd", markeredgecolor="black", markersize=11, label="goal"),
                Line2D([0], [0], marker="D", color="w", markerfacecolor="#8c564b", markeredgecolor="black", markersize=8, label="door"),
            ]
        )
    elif env_name == "overcooked":
        handles.extend(
            [
                Line2D([0], [0], marker="^", color="w", markerfacecolor="#2ca02c", markeredgecolor="black", markersize=9, label="ingredient"),
                Line2D([0], [0], marker="H", color="w", markerfacecolor="#9467bd", markeredgecolor="black", markersize=9, label="pot"),
                Line2D([0], [0], marker="*", color="w", markerfacecolor="#d62728", markeredgecolor="black", markersize=11, label="serve"),
            ]
        )
    return handles


def _rollout_states(
    env_name: str,
    *,
    W: int,
    H: int,
    R: int,
    t_max: int,
    trap_reward: bool,
    opp_penalty: float,
    seed: int,
    steps: int,
) -> Tuple[List[Dict], int]:
    rng = np.random.default_rng(seed)
    env = make_env(
        env_name,
        W=W,
        H=H,
        R=R,
        t_max=t_max,
        trap_reward=bool(trap_reward),
        opp_penalty=float(opp_penalty),
        seed=seed,
    )
    num_types = 2 if env_name == "overcooked" else 4
    partner = make_partner_model(env_name, env, num_types=num_types, seed=seed + 1)

    partner_type = int(rng.integers(0, num_types))
    env.set_partner_type(partner_type)
    if hasattr(partner, "partner_type"):
        partner.partner_type = partner_type

    env.reset()
    states: List[Dict] = [env.state_dict()]
    done = False

    for _ in range(steps):
        if done:
            break
        state = env.state_dict()
        a1: Action = int(rng.integers(0, 5))
        a2: Action = int(partner.act(state))
        _, _, done, _ = env.step(a1, a2)
        states.append(env.state_dict())
    return states, partner_type


def _save_rollout_png(env_name: str, states: List[Dict], partner_type: int, trap_reward: bool, out_path: Path):
    n = len(states)
    fig, axes = plt.subplots(1, n, figsize=(max(8.0, 2.6 * n), 3.6))
    if n == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        _draw_state(ax, env_name, states[i])
        ax.set_title(f"t={i}", fontsize=10)

    mode = "strict" if trap_reward else "simple"
    fig.suptitle(f"{env_name} rollout ({mode}), partner_type={partner_type}", fontsize=13)
    fig.legend(handles=_legend_handles(env_name), loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _save_initial_grid(all_states: Dict[str, Dict], out_path: Path):
    names = list(all_states.keys())
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4.0))
    if len(names) == 1:
        axes = [axes]

    for ax, env_name in zip(axes, names):
        _draw_state(ax, env_name, all_states[env_name])
        ax.set_title(env_name, fontsize=12)

    fig.suptitle("Initial state of all environments", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default="plots/env_viz")
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--W", type=int, default=7)
    ap.add_argument("--H", type=int, default=7)
    ap.add_argument("--R", type=int, default=1)
    ap.add_argument("--t_max", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trap_reward", type=int, default=1, help="1=strict, 0=simple")
    ap.add_argument("--opp_penalty", type=float, default=0.0)
    args = ap.parse_args()

    out_dir = ensure_dir(args.out_dir)
    env_names = ["predator", "button", "overcooked"]
    initial_states: Dict[str, Dict] = {}
    mode = "strict" if int(args.trap_reward) == 1 else "simple"

    for idx, env_name in enumerate(env_names):
        states, partner_type = _rollout_states(
            env_name,
            W=args.W,
            H=args.H,
            R=args.R,
            t_max=args.t_max,
            trap_reward=bool(args.trap_reward),
            opp_penalty=float(args.opp_penalty),
            seed=args.seed + idx,
            steps=args.steps,
        )
        initial_states[env_name] = states[0]
        out_path = out_dir / f"{env_name}_{mode}_rollout.png"
        _save_rollout_png(env_name, states, partner_type, bool(args.trap_reward), out_path)
        print(f"saved: {out_path}")

    all_path = out_dir / f"all_envs_{mode}_initial.png"
    _save_initial_grid(initial_states, all_path)
    print(f"saved: {all_path}")


if __name__ == "__main__":
    main()
