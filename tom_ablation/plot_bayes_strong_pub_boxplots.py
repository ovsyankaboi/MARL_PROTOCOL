from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


ENV_ORDER = ["predator", "button", "overcooked"]
ENV_LABEL = {
    "predator": "Predator-Prey",
    "button": "Button-Door",
    "overcooked": "Overcooked-mini",
}
ENV_COLOR = {
    "predator": "#4E79A7",
    "button": "#F28E2B",
    "overcooked": "#59A14F",
}
MODE_ORDER = ["simple", "strict"]
MODE_LABEL = {"simple": "Simple cooperation", "strict": "Strict cooperation"}


def load_rows(seed_csv: Path) -> list[dict]:
    rows: list[dict] = []
    with seed_csv.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(
                {
                    "seed": int(r["seed"]),
                    "env": r["env"],
                    "mode": r["mode"],
                    "delta_success": float(r["delta_success"]),
                    "normal_success": float(r["normal_success"]),
                    "clamp_success": float(r["clamp_success"]),
                }
            )
    if not rows:
        raise SystemExit(f"No rows in {seed_csv}")
    return rows


def apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.2,
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "savefig.dpi": 300,
        }
    )


def _boxplot_style(bp, color: str, alpha: float, hatch: str = "") -> None:
    for patch in bp["boxes"]:
        patch.set_facecolor(color)
        patch.set_edgecolor(color)
        patch.set_alpha(alpha)
        patch.set_hatch(hatch)
        patch.set_linewidth(1.0)
    for median in bp["medians"]:
        median.set_color("black")
        median.set_linewidth(1.25)
    for whisk in bp["whiskers"] + bp["caps"]:
        whisk.set_color(color)
        whisk.set_linewidth(1.0)
    for mean in bp["means"]:
        mean.set_marker("D")
        mean.set_markerfacecolor("white")
        mean.set_markeredgecolor("black")
        mean.set_markersize(4.5)


def _seed_jitter(ax, x: float, ys: list[float], color: str) -> None:
    if not ys:
        return
    offsets = np.linspace(-0.06, 0.06, num=len(ys))
    xs = [x + float(dx) for dx in offsets]
    ax.scatter(xs, ys, s=20, color=color, alpha=0.9, edgecolors="white", linewidths=0.4, zorder=3)


def plot_delta_success(rows: list[dict], out_png: Path, out_pdf: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), sharey=True)

    yvals = [r["delta_success"] for r in rows]
    ymin = min(yvals) - 0.02
    ymax = max(yvals) + 0.02

    for ax, mode in zip(axes, MODE_ORDER):
        data_by_env: dict[str, list[float]] = defaultdict(list)
        for r in rows:
            if r["mode"] == mode:
                data_by_env[r["env"]].append(r["delta_success"])

        positions = np.arange(1, len(ENV_ORDER) + 1)
        for pos, env in zip(positions, ENV_ORDER):
            ys = data_by_env[env]
            bp = ax.boxplot(
                [ys],
                positions=[float(pos)],
                widths=0.55,
                patch_artist=True,
                showmeans=True,
                whis=(0, 100),
            )
            _boxplot_style(bp, ENV_COLOR[env], alpha=0.4)
            _seed_jitter(ax, float(pos), ys, ENV_COLOR[env])

        ax.set_xticks(positions, [ENV_LABEL[e] for e in ENV_ORDER])
        ax.set_title(MODE_LABEL[mode])
        ax.axhline(0.0, color="#666666", linestyle="--", linewidth=1.0, zorder=0)
        ax.set_ylim(ymin, ymax)
        ax.set_axisbelow(True)

    axes[0].set_ylabel(r"$\Delta$Success (normal - clamp)")
    handles = [Patch(facecolor=ENV_COLOR[e], edgecolor=ENV_COLOR[e], alpha=0.4, label=ENV_LABEL[e]) for e in ENV_ORDER]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle("Bayesian belief: Delta-success distribution across 5 seeds", y=1.08)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def plot_success_conditions(rows: list[dict], out_png: Path, out_pdf: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3), sharey=True)

    for ax, mode in zip(axes, MODE_ORDER):
        xs = np.arange(1, len(ENV_ORDER) + 1)
        width = 0.28
        for i, env in enumerate(ENV_ORDER):
            env_rows = [r for r in rows if r["mode"] == mode and r["env"] == env]
            normal = [r["normal_success"] for r in env_rows]
            clamp = [r["clamp_success"] for r in env_rows]

            x_norm = float(xs[i] - width / 2)
            x_clmp = float(xs[i] + width / 2)

            bp_n = ax.boxplot(
                [normal],
                positions=[x_norm],
                widths=0.23,
                patch_artist=True,
                showmeans=True,
                whis=(0, 100),
            )
            _boxplot_style(bp_n, ENV_COLOR[env], alpha=0.55)
            _seed_jitter(ax, x_norm, normal, ENV_COLOR[env])

            bp_c = ax.boxplot(
                [clamp],
                positions=[x_clmp],
                widths=0.23,
                patch_artist=True,
                showmeans=True,
                whis=(0, 100),
            )
            _boxplot_style(bp_c, ENV_COLOR[env], alpha=0.25, hatch="///")
            _seed_jitter(ax, x_clmp, clamp, ENV_COLOR[env])

        ax.set_xticks(xs, [ENV_LABEL[e] for e in ENV_ORDER])
        ax.set_title(MODE_LABEL[mode])
        ax.set_ylim(0.0, 1.02)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("Success rate")
    cond_handles = [
        Patch(facecolor="#666666", edgecolor="#666666", alpha=0.55, label="normal"),
        Patch(facecolor="#666666", edgecolor="#666666", alpha=0.25, hatch="///", label="clamp"),
        Line2D([0], [0], marker="D", color="black", markerfacecolor="white", linestyle="None", markersize=5, label="mean"),
    ]
    fig.legend(handles=cond_handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle("Bayesian belief: success distributions (normal vs clamp)", y=1.08)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed_csv", type=str, default="runs/bayes_strong_400k_5seed/seed_results.csv")
    ap.add_argument("--out_dir", type=str, default="plots/bayes_strong_400k_5seed")
    args = ap.parse_args()

    seed_csv = Path(args.seed_csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    apply_pub_style()
    rows = load_rows(seed_csv)

    p1_png = out_dir / "delta_success_boxplot_pub.png"
    p1_pdf = out_dir / "delta_success_boxplot_pub.pdf"
    p2_png = out_dir / "success_normal_vs_clamp_boxplot_pub.png"
    p2_pdf = out_dir / "success_normal_vs_clamp_boxplot_pub.pdf"

    plot_delta_success(rows, p1_png, p1_pdf)
    plot_success_conditions(rows, p2_png, p2_pdf)

    print("Saved:", p1_png)
    print("Saved:", p1_pdf)
    print("Saved:", p2_png)
    print("Saved:", p2_pdf)


if __name__ == "__main__":
    main()
