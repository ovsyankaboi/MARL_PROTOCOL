from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ENV_ORDER = ["predator", "button", "overcooked"]
MODE_ORDER = ["simple", "strict"]
VARIANT_ORDER = ["bayes", "learned_ce", "learned_edl"]
VARIANT_COLORS = {
    "bayes": "#4C78A8",
    "learned_ce": "#F58518",
    "learned_edl": "#54A24B",
}


def load_rows(seed_csv: str) -> list[dict]:
    rows: list[dict] = []
    with open(seed_csv, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(
                {
                    "seed": int(r["seed"]),
                    "env": r["env"],
                    "mode": r["coop_mode"],
                    "variant": r["variant"],
                    "delta_success": float(r["delta_success"]),
                }
            )
    return rows


def add_points(ax, xs: list[float], ys: list[float], color: str) -> None:
    # deterministic tiny spread so the 3 seeds are readable
    offsets = [-0.08, 0.0, 0.08]
    pts_x = [x + offsets[i % len(offsets)] for i, x in enumerate(xs)]
    ax.scatter(pts_x, ys, s=18, alpha=0.8, color=color, edgecolors="white", linewidths=0.3, zorder=3)


def plot_bayes_env_mode(rows: list[dict], out_png: str) -> None:
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in rows:
        if r["variant"] == "bayes":
            grouped[(r["env"], r["mode"])].append(r["delta_success"])

    order = [(e, m) for e in ENV_ORDER for m in MODE_ORDER if (e, m) in grouped]
    labels = [f"{e}\n{m}" for e, m in order]
    data = [grouped[k] for k in order]

    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    bp = ax.boxplot(data, tick_labels=labels, showmeans=True, patch_artist=True)
    for patch in bp["boxes"]:
        patch.set_facecolor(VARIANT_COLORS["bayes"])
        patch.set_alpha(0.45)
    for i, ys in enumerate(data, start=1):
        add_points(ax, [float(i)] * len(ys), ys, VARIANT_COLORS["bayes"])
    ax.axhline(0.0, color="gray", linestyle="--", linewidth=1)
    ax.set_title("Bayes belief (non-neural): Delta success by environment/mode")
    ax.set_ylabel("Delta success (normal - clamp)")
    ax.set_xlabel("Environment and cooperation mode")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def plot_per_cell_variant_compare(rows: list[dict], out_png: str) -> None:
    grouped: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for r in rows:
        grouped[(r["env"], r["mode"], r["variant"])].append(r["delta_success"])

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharey=True)
    for i, env in enumerate(ENV_ORDER):
        for j, mode in enumerate(MODE_ORDER):
            ax = axes[j][i]
            data = []
            labels = []
            colors = []
            for v in VARIANT_ORDER:
                key = (env, mode, v)
                if key in grouped:
                    data.append(grouped[key])
                    labels.append(v.replace("_", "\n"))
                    colors.append(VARIANT_COLORS[v])
            if not data:
                ax.set_visible(False)
                continue
            bp = ax.boxplot(data, tick_labels=labels, showmeans=True, patch_artist=True)
            for patch, color in zip(bp["boxes"], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.45)
            for x, ys, color in zip(range(1, len(data) + 1), data, colors):
                add_points(ax, [float(x)] * len(ys), ys, color)
            ax.axhline(0.0, color="gray", linestyle="--", linewidth=1)
            ax.grid(axis="y", alpha=0.2)
            ax.set_title(f"{env} / {mode}")
            if i == 0:
                ax.set_ylabel("Delta success")
    fig.suptitle("Bayes vs learned CE vs learned EDL (3 seeds per box)", y=1.02)
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def plot_global_variant(rows: list[dict], out_png: str) -> None:
    grouped: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        grouped[r["variant"]].append(r["delta_success"])

    order = [v for v in VARIANT_ORDER if v in grouped]
    data = [grouped[v] for v in order]
    labels = [v.replace("_", "\n") for v in order]

    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    bp = ax.boxplot(data, tick_labels=labels, showmeans=True, patch_artist=True)
    for patch, v in zip(bp["boxes"], order):
        patch.set_facecolor(VARIANT_COLORS[v])
        patch.set_alpha(0.45)
    for x, ys, v in zip(range(1, len(data) + 1), data, order):
        add_points(ax, [float(x)] * len(ys), ys, VARIANT_COLORS[v])
    ax.axhline(0.0, color="gray", linestyle="--", linewidth=1)
    ax.set_title("Global delta-success distribution by belief variant")
    ax.set_ylabel("Delta success (all env/mode cells pooled)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed_csv", type=str, default="runs/fair_compare_100k/seed_results.csv")
    ap.add_argument("--out_dir", type=str, default="plots")
    args = ap.parse_args()

    rows = load_rows(args.seed_csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    p1 = str(out_dir / "boxplot_bayes_env_mode.png")
    p2 = str(out_dir / "boxplot_variant_per_env_mode.png")
    p3 = str(out_dir / "boxplot_variant_global.png")

    plot_bayes_env_mode(rows, p1)
    plot_per_cell_variant_compare(rows, p2)
    plot_global_variant(rows, p3)

    print("Saved:", p1)
    print("Saved:", p2)
    print("Saved:", p3)


if __name__ == "__main__":
    main()
