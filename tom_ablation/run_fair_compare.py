from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
from pathlib import Path

VARIANT_MAP = {
    "bayes": ("bayes", "ce", "bayes"),
    "learned_ce": ("learned", "ce", "learned_ce"),
    "learned_edl": ("learned", "edl", "learned_edl"),
}

DEFAULT_VARIANT_ORDER = ["bayes", "learned_ce", "learned_edl"]


def run_cmd(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def to_md_table(rows: list[dict]) -> str:
    head = (
        "| env | coop_mode | variant | n_seeds | delta_success_mean | delta_success_std | "
        "success_normal_mean | success_clamp_mean |\n"
    )
    sep = "|---|---|---|---|---|---|---|---|\n"
    body = []
    for r in rows:
        body.append(
            f"| {r['env']} | {r['coop_mode']} | {r['variant']} | {r['n_seeds']} | "
            f"{r['delta_success_mean']:.4f} | {r['delta_success_std']:.4f} | "
            f"{r['success_normal_mean']:.4f} | {r['success_clamp_mean']:.4f} |"
        )
    return head + sep + "\n".join(body) + "\n"


def parse_variants(raw: str) -> list[tuple[str, str, str]]:
    text = raw.strip().lower()
    if text in {"", "all"}:
        names = DEFAULT_VARIANT_ORDER
    else:
        names = [x.strip() for x in text.split(",") if x.strip()]
    bad = [x for x in names if x not in VARIANT_MAP]
    if bad:
        raise SystemExit(f"Unknown --variants: {bad}. Valid: {', '.join(DEFAULT_VARIANT_ORDER)}")
    return [VARIANT_MAP[n] for n in names]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", type=str, default="runs/fair_compare_100k")
    ap.add_argument("--protocol", type=str, choices=["fair", "legacy"], default="fair")
    ap.add_argument("--variants", type=str, default="all")
    ap.add_argument("--steps", type=int, default=-1)
    ap.add_argument("--steps_simple", type=int, default=-1)
    ap.add_argument("--steps_strict", type=int, default=-1)
    ap.add_argument("--freeze_ratio", type=float, default=0.3)
    ap.add_argument("--episodes_eval", type=int, default=2000)
    ap.add_argument("--seeds", type=str, default="0")
    ap.add_argument("--strict_warm_start", action="store_true")
    ap.add_argument("--no_strict_warm_start", action="store_true")
    ap.add_argument("--strict_resume_env_steps", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    py = os.path.join(".venv", "bin", "python")
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    if args.steps > 0:
        base_steps = int(args.steps)
    else:
        # Defaults when --steps is not explicitly set.
        base_steps = 400_000 if args.protocol == "legacy" else 100_000
    steps_simple = int(args.steps_simple if args.steps_simple > 0 else base_steps)
    steps_strict = int(args.steps_strict if args.steps_strict > 0 else base_steps)
    steps_by_mode = {"simple": steps_simple, "strict": steps_strict}
    variants = parse_variants(args.variants)

    if args.strict_warm_start and args.no_strict_warm_start:
        raise SystemExit("Use only one of --strict_warm_start or --no_strict_warm_start.")
    if args.strict_warm_start:
        strict_warm_start = True
    elif args.no_strict_warm_start:
        strict_warm_start = False
    else:
        strict_warm_start = args.protocol == "legacy"

    env_cfg = {
        "predator": {"W": 5, "H": 5, "R": 1, "t_max": 120, "bc": "runs/agent2_bc_w5/bc_latest.pt"},
        "button": {"W": 7, "H": 7, "R": 1, "t_max": 120, "bc": "runs/agent2_bc_btn/bc_latest.pt"},
        "overcooked": {"W": 7, "H": 7, "R": 1, "t_max": 120, "bc": "runs/agent2_bc_oc/bc_latest.pt"},
    }
    mode_cfg = [
        ("simple", {"trap_reward": 0, "opp_end": 0.0}),
        ("strict", {"trap_reward": 1, "opp_end": 0.1}),
    ]

    seed_rows: list[dict] = []

    for seed in seeds:
        for env, ec in env_cfg.items():
            for mode, mc in mode_cfg:
                for belief_mode, belief_loss, tag in variants:
                    run_dir = out_root / f"{env}_{mode}_{tag}_s{seed}"
                    run_dir.mkdir(parents=True, exist_ok=True)
                    ckpt = run_dir / "marl_latest.pt"
                    out_json = run_dir / "eval.json"
                    mode_steps = int(steps_by_mode[mode])
                    freeze_steps = int(args.freeze_ratio * mode_steps)

                    if args.force or not ckpt.exists():
                        train_cmd = [
                            py,
                            "-m",
                            "tom_ablation.train_marl_a",
                            "--out_dir",
                            str(run_dir),
                            "--env",
                            env,
                            "--steps",
                            str(mode_steps),
                            "--episodes_per_update",
                            "20",
                            "--trap_reward",
                            str(mc["trap_reward"]),
                            "--opp_penalty",
                            "0",
                            "--opp_penalty_start",
                            "0",
                            "--opp_penalty_end",
                            str(mc["opp_end"]),
                            "--seed",
                            str(seed),
                            "--W",
                            str(ec["W"]),
                            "--H",
                            str(ec["H"]),
                            "--R",
                            str(ec["R"]),
                            "--t_max",
                            str(ec["t_max"]),
                            "--init_agent2_ckpt",
                            ec["bc"],
                            "--bc_agent2_ckpt",
                            ec["bc"],
                            "--bc_kl_coef",
                            "0.3",
                            "--freeze_agent2_steps",
                            str(freeze_steps),
                            "--belief_mode",
                            belief_mode,
                            "--belief_loss",
                            belief_loss,
                        ]
                        if mode == "strict" and strict_warm_start:
                            init_ckpt = out_root / f"{env}_simple_{tag}_s{seed}" / "marl_latest.pt"
                            if init_ckpt.exists():
                                train_cmd.extend(["--init_marl_ckpt", str(init_ckpt)])
                                if args.strict_resume_env_steps:
                                    train_cmd.append("--resume_env_steps")
                            else:
                                print(f"Warm start skip (missing simple ckpt): {init_ckpt}", flush=True)
                        run_cmd(train_cmd)
                    else:
                        print(f"Skip train, ckpt exists: {ckpt}", flush=True)

                    if args.force or not out_json.exists():
                        eval_cmd = [
                            py,
                            "-m",
                            "tom_ablation.eval_marl_a",
                            "--ckpt",
                            str(ckpt),
                            "--env",
                            env,
                            "--episodes",
                            str(args.episodes_eval),
                            "--seed",
                            str(seed),
                            "--trap_reward",
                            str(mc["trap_reward"]),
                            "--opp_penalty",
                            str(mc["opp_end"]),
                            "--W",
                            str(ec["W"]),
                            "--H",
                            str(ec["H"]),
                            "--R",
                            str(ec["R"]),
                            "--t_max",
                            str(ec["t_max"]),
                            "--out_json",
                            str(out_json),
                        ]
                        run_cmd(eval_cmd)
                    else:
                        print(f"Skip eval, file exists: {out_json}", flush=True)

                    ev = json.loads(out_json.read_text(encoding="utf-8"))
                    seed_rows.append(
                        {
                            "seed": seed,
                            "env": env,
                            "coop_mode": mode,
                            "variant": tag,
                            "belief_mode": ev.get("belief_mode", belief_mode),
                            "belief_loss": ev.get("belief_loss", belief_loss),
                            "success_normal": float(ev["normal"]["success"]),
                            "success_clamp": float(ev["clamp"]["success"]),
                            "delta_success": float(ev["delta_success"]),
                            "reward_normal": float(ev["normal"]["reward_sum"]),
                            "reward_clamp": float(ev["clamp"]["reward_sum"]),
                            "delta_reward": float(ev["delta_reward"]),
                        }
                    )

    seed_csv = out_root / "seed_results.csv"
    with seed_csv.open("w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(
            f,
            fieldnames=[
                "seed",
                "env",
                "coop_mode",
                "variant",
                "belief_mode",
                "belief_loss",
                "success_normal",
                "success_clamp",
                "delta_success",
                "reward_normal",
                "reward_clamp",
                "delta_reward",
            ],
        )
        wr.writeheader()
        wr.writerows(seed_rows)

    groups: dict[tuple[str, str, str], list[dict]] = {}
    for r in seed_rows:
        key = (r["env"], r["coop_mode"], r["variant"])
        groups.setdefault(key, []).append(r)

    summary_rows: list[dict] = []
    for (env, mode, tag), rows in sorted(groups.items()):
        ds = [x["delta_success"] for x in rows]
        sn = [x["success_normal"] for x in rows]
        sc = [x["success_clamp"] for x in rows]
        summary_rows.append(
            {
                "env": env,
                "coop_mode": mode,
                "variant": tag,
                "n_seeds": len(rows),
                "delta_success_mean": statistics.fmean(ds),
                "delta_success_std": statistics.pstdev(ds) if len(ds) > 1 else 0.0,
                "success_normal_mean": statistics.fmean(sn),
                "success_clamp_mean": statistics.fmean(sc),
            }
        )

    summary_csv = out_root / "summary.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(
            f,
            fieldnames=[
                "env",
                "coop_mode",
                "variant",
                "n_seeds",
                "delta_success_mean",
                "delta_success_std",
                "success_normal_mean",
                "success_clamp_mean",
            ],
        )
        wr.writeheader()
        wr.writerows(summary_rows)

    summary_md = out_root / "summary.md"
    summary_md.write_text(to_md_table(summary_rows), encoding="utf-8")

    print("Saved:", seed_csv)
    print("Saved:", summary_csv)
    print("Saved:", summary_md)


if __name__ == "__main__":
    main()
