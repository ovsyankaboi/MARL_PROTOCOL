from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_variants(raw: str) -> list[str]:
    vals = [x.strip() for x in raw.split(",") if x.strip()]
    if not vals:
        raise SystemExit("Empty --variants. Example: --variants bayes")
    return vals


def make_label(env: str, mode: str, variant: str, many_variants: bool) -> str:
    if many_variants:
        return f"{env}\n{mode}\n{variant}"
    return f"{env}\n{mode}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed_csv", type=str, required=True)
    ap.add_argument("--out_png", type=str, required=True)
    ap.add_argument("--metric", type=str, default="delta_success")
    ap.add_argument("--variants", type=str, default="bayes")
    ap.add_argument("--title", type=str, default="")
    ap.add_argument("--ylabel", type=str, default="")
    args = ap.parse_args()

    variants = parse_variants(args.variants)
    many_variants = len(variants) > 1

    grouped: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    with open(args.seed_csv, encoding="utf-8") as f:
        r = csv.DictReader(f)
        if args.metric not in r.fieldnames:
            raise SystemExit(f"Metric '{args.metric}' not found in {args.seed_csv}.")
        for row in r:
            if row["variant"] not in variants:
                continue
            grouped[(row["env"], row["coop_mode"], row["variant"])].append(float(row[args.metric]))

    env_order = ["predator", "button", "overcooked"]
    mode_order = ["simple", "strict"]
    order: list[tuple[str, str, str]] = []
    for env in env_order:
        for mode in mode_order:
            for v in variants:
                key = (env, mode, v)
                if key in grouped:
                    order.append(key)
    if not order:
        raise SystemExit("No matching rows for selected variants.")

    labels = [make_label(env, mode, v, many_variants) for env, mode, v in order]
    data = [grouped[k] for k in order]

    Path(args.out_png).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(8.0, 1.2 * len(labels)), 5.0))
    bp = ax.boxplot(data, tick_labels=labels, showmeans=True, patch_artist=True)

    colors = {
        "bayes": "#4C78A8",
        "learned_ce": "#F58518",
        "learned_edl": "#54A24B",
    }
    for patch, (_, _, variant) in zip(bp["boxes"], order):
        patch.set_facecolor(colors.get(variant, "#888888"))
        patch.set_alpha(0.5)

    ax.axhline(0.0, color="gray", linestyle="--", linewidth=1)
    ax.set_ylabel(args.ylabel or args.metric)
    if args.title:
        ax.set_title(args.title)
    else:
        ax.set_title(f"Box plot for {args.metric}")
    ax.set_xlabel("Environment and cooperation mode")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(args.out_png, dpi=170)
    print("Saved:", args.out_png)


if __name__ == "__main__":
    main()
