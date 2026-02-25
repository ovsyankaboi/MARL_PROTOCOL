from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


ENV_ORDER = ["predator", "button", "overcooked"]
ENV_LABEL = {"predator": "Predator-Prey", "button": "Button-Door", "overcooked": "Overcooked"}
ENV_COLOR = {"predator": "#1f77b4", "button": "#ff7f0e", "overcooked": "#2ca02c"}
MODE_ORDER = ["simple", "strict"]
KIND_ORDER = [("normal", "success_normal"), ("clamp", "success_clamp")]


def read_rows(seed_csv: str, variant: str) -> list[dict]:
    out: list[dict] = []
    with open(seed_csv, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            if r["variant"] != variant:
                continue
            out.append(
                {
                    "env": r["env"],
                    "mode": r["coop_mode"],
                    "success_normal": float(r["success_normal"]),
                    "success_clamp": float(r["success_clamp"]),
                }
            )
    if not out:
        raise SystemExit(f"No rows for variant='{variant}' in {seed_csv}")
    return out


def make_mode_plot(rows: list[dict], mode: str, out_png: str) -> None:
    # data[(env, kind)] -> [values by seed]
    data: dict[tuple[str, str], list[float]] = {}
    for env in ENV_ORDER:
        for kind, col in KIND_ORDER:
            vals = [r[col] for r in rows if r["mode"] == mode and r["env"] == env]
            if vals:
                data[(env, kind)] = vals

    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    centers = {"normal": 1.0, "clamp": 2.0}
    offsets = {"predator": -0.25, "button": 0.0, "overcooked": 0.25}
    box_w = 0.18

    # deterministic tiny spread for points
    jitter = [-0.03, 0.0, 0.03, -0.015, 0.015]

    for env in ENV_ORDER:
        for kind, _ in KIND_ORDER:
            key = (env, kind)
            if key not in data:
                continue
            x = centers[kind] + offsets[env]
            vals = data[key]
            bp = ax.boxplot(
                [vals],
                positions=[x],
                widths=box_w,
                patch_artist=True,
                showmeans=True,
                whis=(0, 100),
            )
            for b in bp["boxes"]:
                b.set_facecolor(ENV_COLOR[env])
                b.set_alpha(0.45)
            for m in bp["medians"]:
                m.set_color("black")
                m.set_linewidth(1.2)
            for w in bp["whiskers"] + bp["caps"]:
                w.set_color(ENV_COLOR[env])
            for mean in bp["means"]:
                mean.set_marker("D")
                mean.set_markerfacecolor("white")
                mean.set_markeredgecolor("black")
                mean.set_markersize(4)

            xs = [x + jitter[i % len(jitter)] for i in range(len(vals))]
            ax.scatter(xs, vals, s=20, color=ENV_COLOR[env], alpha=0.85, edgecolors="white", linewidths=0.3, zorder=3)

    ax.set_xticks([1.0, 2.0], ["normal", "clamp"])
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("success")
    ax.set_title(f"{mode.capitalize()} success (normal vs clamp) — box plot across seeds")
    ax.grid(axis="y", alpha=0.22)
    legend = [Patch(facecolor=ENV_COLOR[e], alpha=0.45, label=ENV_LABEL[e]) for e in ENV_ORDER]
    ax.legend(handles=legend, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed_csv", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="plots")
    ap.add_argument("--variant", type=str, default="bayes")
    args = ap.parse_args()

    rows = read_rows(args.seed_csv, args.variant)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for mode in MODE_ORDER:
        out_png = out_dir / f"{mode}_success_boxplot_{args.variant}.png"
        make_mode_plot(rows, mode, str(out_png))
        print("Saved:", out_png)


if __name__ == "__main__":
    main()
