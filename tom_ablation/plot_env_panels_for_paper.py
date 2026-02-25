from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .env_factory import make_env


ENV_ORDER = ["predator", "button", "overcooked"]
ENV_LABEL = {
    "predator": "Predator-Prey",
    "button": "Button-Door",
    "overcooked": "Overcooked-mini",
}

COLOR = {
    "agent1": "#4E79A7",
    "agent2": "#F28E2B",
    "prey": "#E15759",
    "button": "#59A14F",
    "goal": "#B07AA1",
    "door": "#9C755F",
    "ingredient": "#59A14F",
    "pot": "#B07AA1",
    "serve": "#E15759",
}


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _setup_grid(ax, W: int, H: int) -> None:
    ax.set_xlim(-0.5, W - 0.5)
    ax.set_ylim(H - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(W))
    ax.set_yticks(np.arange(H))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.tick_params(length=0)
    ax.grid(True, color="#CFCFCF", linewidth=0.8, alpha=0.9)


def _scatter(ax, pos, marker: str, color: str, size: int = 210) -> None:
    x, y = int(pos[0]), int(pos[1])
    ax.scatter(
        [x],
        [y],
        s=size,
        marker=marker,
        color=color,
        edgecolors="black",
        linewidths=0.8,
        zorder=3,
    )


def _label_with_arrow(ax, pos, text: str, W: int, H: int, offset: Tuple[float, float] | None = None) -> None:
    x, y = float(pos[0]), float(pos[1])
    if offset is None:
        dx = 0.85 if x < (W / 2.0) else -1.45
        dy = -0.75 if y > (H / 2.0) else 0.90
    else:
        dx, dy = float(offset[0]), float(offset[1])
    tx = np.clip(x + dx, -0.35, W - 0.7)
    ty = np.clip(y + dy, -0.25, H - 0.75)
    ax.annotate(
        text,
        xy=(x, y),
        xytext=(tx, ty),
        textcoords="data",
        fontsize=9,
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#B5B5B5", alpha=0.95),
        arrowprops=dict(arrowstyle="-", color="#4A4A4A", linewidth=1.0),
        zorder=4,
    )


def _draw_env(ax, env_name: str, state: Dict, labels: Iterable[Tuple[str, np.ndarray, Tuple[float, float] | None]]) -> None:
    W, H = int(state["W"]), int(state["H"])
    _setup_grid(ax, W, H)

    _scatter(ax, state["p1"], marker="o", color=COLOR["agent1"])
    _scatter(ax, state["p2"], marker="s", color=COLOR["agent2"])

    if env_name == "predator":
        _scatter(ax, state["prey"], marker="X", color=COLOR["prey"], size=250)
    elif env_name == "button":
        _scatter(ax, state["button"], marker="P", color=COLOR["button"], size=240)
        _scatter(ax, state["goal"], marker="*", color=COLOR["goal"], size=300)
        _scatter(ax, state["door"], marker="D", color=COLOR["door"], size=200)
    elif env_name == "overcooked":
        _scatter(ax, state["ing"], marker="^", color=COLOR["ingredient"], size=230)
        _scatter(ax, state["pot"], marker="H", color=COLOR["pot"], size=240)
        _scatter(ax, state["serve"], marker="*", color=COLOR["serve"], size=300)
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
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#B5B5B5", alpha=0.95),
        )

    for text, pos, offset in labels:
        _label_with_arrow(ax, pos, text, W, H, offset=offset)


def _initial_states(seed: int) -> Dict[str, Dict]:
    cfg = {
        "predator": dict(W=5, H=5, R=1, t_max=120),
        "button": dict(W=7, H=7, R=1, t_max=120),
        "overcooked": dict(W=7, H=7, R=1, t_max=120),
    }
    out: Dict[str, Dict] = {}
    for i, env_name in enumerate(ENV_ORDER):
        env = make_env(env_name, trap_reward=True, opp_penalty=0.0, seed=seed + i, **cfg[env_name])
        env.seed(seed + i)
        if hasattr(env, "set_partner_type"):
            env.set_partner_type(0)
        env.reset()
        out[env_name] = env.state_dict()
    return out


def _strict_success_states(seed: int) -> Dict[str, Dict]:
    states = _initial_states(seed)

    # Predator strict: A2 on role cell (north), A1 on opposite cell (south).
    p = states["predator"]
    p["prey"] = np.array([2, 2], dtype=np.int32)
    p["p2"] = np.array([2, 1], dtype=np.int32)
    p["p1"] = np.array([2, 3], dtype=np.int32)

    # Button strict: one agent on button, the other on goal.
    b = states["button"]
    b["p1"] = b["button"].copy()
    b["p2"] = b["goal"].copy()

    # Overcooked strict: dish at serve and partner at pot.
    o = states["overcooked"]
    o["p1"] = o["serve"].copy()
    o["p2"] = o["pot"].copy()
    o["inv1"] = 2
    o["inv2"] = 0
    o["pot_state"] = 0

    return states


def _plot_initial_annotated(states: Dict[str, Dict], out_png: Path, out_pdf: Path) -> None:
    oc = states["overcooked"]
    if np.array_equal(oc["p2"], oc["serve"]):
        overcooked_labels = [
            ("agent 1", oc["p1"], (0.9, -0.8)),
            ("agent 2 + serve", oc["p2"], (-2.2, -0.8)),
            ("ingredient", oc["ing"], (0.9, 0.9)),
            ("pot", oc["pot"], (-1.6, 0.9)),
        ]
    else:
        overcooked_labels = [
            ("agent 1", oc["p1"], (0.9, -0.8)),
            ("agent 2", oc["p2"], (-2.2, -0.8)),
            ("ingredient", oc["ing"], (0.9, 0.9)),
            ("pot", oc["pot"], (-1.6, 0.9)),
            ("serve", oc["serve"], (-1.5, -0.1)),
        ]

    labels = {
        "predator": [
            ("agent 1", states["predator"]["p1"], None),
            ("agent 2", states["predator"]["p2"], None),
            ("prey", states["predator"]["prey"], None),
        ],
        "button": [
            ("agent 1", states["button"]["p1"], None),
            ("agent 2", states["button"]["p2"], None),
            ("button tile", states["button"]["button"], None),
            ("goal tile", states["button"]["goal"], None),
            ("door tile", states["button"]["door"], None),
        ],
        "overcooked": overcooked_labels,
    }

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.6))
    for ax, env_name in zip(axes, ENV_ORDER):
        _draw_env(ax, env_name, states[env_name], labels[env_name])
        ax.set_title(ENV_LABEL[env_name])

    fig.suptitle("Environment entities and landmarks", y=1.03, fontsize=14)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def _plot_strict_schemas(states: Dict[str, Dict], out_png: Path, out_pdf: Path) -> None:
    labels = {
        "predator": [
            ("prey", states["predator"]["prey"], None),
            ("agent 2 (role cell)", states["predator"]["p2"], None),
            ("agent 1 (opposite cell)", states["predator"]["p1"], None),
        ],
        "button": [
            ("button occupied", states["button"]["p1"], None),
            ("goal occupied", states["button"]["p2"], None),
            ("door", states["button"]["door"], None),
        ],
        "overcooked": [
            ("agent 1 at serve (dish)", states["overcooked"]["p1"], (-1.6, -0.8)),
            ("agent 2 at pot", states["overcooked"]["p2"], (-1.6, 0.9)),
            ("ingredient", states["overcooked"]["ing"], (0.9, 0.9)),
        ],
    }

    rule_text = {
        "predator": "Strict success: structural trap\n(A1 opposite to prey wrt A2).",
        "button": "Strict success: one agent on button,\nthe other on goal.",
        "overcooked": "Strict success: dish delivered at serve\nwhile partner occupies pot.",
    }

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.9))
    for ax, env_name in zip(axes, ENV_ORDER):
        _draw_env(ax, env_name, states[env_name], labels[env_name])
        ax.set_title(ENV_LABEL[env_name])
        ax.text(
            0.5,
            -0.20,
            rule_text[env_name],
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=8.7,
        )

    fig.suptitle("Strict-cooperation success schemas", y=1.04, fontsize=14)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default="plots/env_panels_paper")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _setup_style()

    init_states = _initial_states(seed=int(args.seed))
    strict_states = _strict_success_states(seed=int(args.seed))

    p1_png = out_dir / "env_entities_annotated.png"
    p1_pdf = out_dir / "env_entities_annotated.pdf"
    p2_png = out_dir / "env_strict_success_schemas.png"
    p2_pdf = out_dir / "env_strict_success_schemas.pdf"

    _plot_initial_annotated(init_states, p1_png, p1_pdf)
    _plot_strict_schemas(strict_states, p2_png, p2_pdf)

    print("Saved:", p1_png)
    print("Saved:", p1_pdf)
    print("Saved:", p2_png)
    print("Saved:", p2_pdf)


if __name__ == "__main__":
    main()
