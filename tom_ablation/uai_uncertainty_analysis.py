from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from torch.distributions import Categorical

from .beliefs import BayesBelief, BayesBeliefConfig, belief_entropy
from .env_factory import make_env, make_partner_model
from .learned_belief import BeliefRNN, belief_input_dim, build_belief_features, probs_from_logits
from .metrics import summarize_episode
from .nets import PolicyValueNet


ROOT = Path(__file__).resolve().parents[1]
BAYES_ROOT = ROOT / "runs" / "bayes_strong_400k_5seed"
LEARNED_ROOT = ROOT / "runs" / "learned_ce_edl_strong_400k_5seed"
OUT_RUN = ROOT / "runs" / "uai_uncertainty_5seed"
OUT_PLOT = ROOT / "plots" / "uai_uncertainty_5seed"

METHOD_MAP = {"bayes": "Bayes", "learned_ce": "CE", "learned_edl": "EDL"}
ENV_LABEL = {"predator": "Predator-Prey", "button": "Button-Door", "overcooked": "Overcooked-mini"}
METHOD_COLOR = {"Bayes": "#4C78A8", "CE": "#F58518", "EDL": "#54A24B"}
MODE_ORDER = ["simple", "strict"]


@dataclass
class RunSpec:
    env: str
    mode: str
    variant: str
    seed: int
    method: str
    ckpt: Path


def _discover_specs() -> List[RunSpec]:
    pat = re.compile(r"^(predator|button|overcooked)_(simple|strict)_(bayes|learned_ce|learned_edl)_s(\d+)$")
    specs: List[RunSpec] = []
    for root in [BAYES_ROOT, LEARNED_ROOT]:
        if not root.exists():
            continue
        for p in sorted(root.iterdir()):
            if not p.is_dir():
                continue
            m = pat.match(p.name)
            if not m:
                continue
            env, mode, variant, seed_s = m.groups()
            specs.append(
                RunSpec(
                    env=env,
                    mode=mode,
                    variant=variant,
                    seed=int(seed_s),
                    method=METHOD_MAP[variant],
                    ckpt=p / "marl_latest.pt",
                )
            )
    specs = sorted(specs, key=lambda x: (x.env, x.mode, x.method, x.seed))
    return specs


def _one_hot(k: int, idx: int) -> np.ndarray:
    v = np.zeros((k,), dtype=np.float32)
    v[int(idx)] = 1.0
    return v


def _confidence_bins(conf: np.ndarray, corr: np.ndarray, n_bins: int = 10) -> Tuple[pd.DataFrame, float]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    n = max(len(conf), 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        if not np.any(mask):
            rows.append({"bin": i, "bin_lo": lo, "bin_hi": hi, "confidence": np.nan, "accuracy": np.nan, "count": 0})
            continue
        c = conf[mask]
        y = corr[mask]
        c_mean = float(np.mean(c))
        a_mean = float(np.mean(y))
        cnt = int(mask.sum())
        ece += abs(a_mean - c_mean) * (cnt / n)
        rows.append({"bin": i, "bin_lo": lo, "bin_hi": hi, "confidence": c_mean, "accuracy": a_mean, "count": cnt})
    return pd.DataFrame(rows), float(ece)


@torch.no_grad()
def _eval_with_trace(
    *,
    spec: RunSpec,
    episodes: int,
    noise_p: float,
    scenario: str,
    base_seed: int,
) -> Tuple[List[Dict], List[Dict]]:
    ck = torch.load(spec.ckpt, map_location="cpu")
    cfg = ck.get("cfg", {})
    num_types = int(cfg.get("num_types", 4))
    W = int(cfg.get("W", 7))
    H = int(cfg.get("H", 7))
    R = int(cfg.get("R", 1))
    t_max = int(cfg.get("t_max", 120))
    trap_reward = bool(cfg.get("trap_reward", 1))
    opp_penalty = float(cfg.get("opp_penalty", 0.0))
    belief_mode = str(cfg.get("belief_mode", "bayes"))
    belief_loss = str(cfg.get("belief_loss", "ce"))
    belief_hidden = int(cfg.get("belief_hidden", 64))
    device = "cpu"

    env = make_env(spec.env, W=W, H=H, R=R, t_max=t_max, trap_reward=trap_reward, opp_penalty=opp_penalty, seed=base_seed + spec.seed)
    env.seed(base_seed + spec.seed)
    partner_model = make_partner_model(spec.env, env, num_types=num_types, seed=base_seed + 10 + spec.seed)

    net1 = PolicyValueNet(num_types=num_types, action_dim=5, hidden=128).to(device)
    net2 = PolicyValueNet(num_types=num_types, action_dim=5, hidden=128).to(device)
    net1.load_state_dict(ck["agent1"], strict=True)
    net2.load_state_dict(ck["agent2"], strict=True)
    net1.eval()
    net2.eval()

    belief_net = None
    if belief_mode == "learned":
        in_dim = belief_input_dim(num_types, action_dim=5)
        belief_net = BeliefRNN(input_dim=in_dim, num_types=num_types, hidden=belief_hidden).to(device)
        belief_net.load_state_dict(ck["belief_head"], strict=True)
        belief_net.eval()

    rng = np.random.default_rng(base_seed + 1000 + spec.seed)
    step_rows: List[Dict] = []
    ep_rows: List[Dict] = []

    for ep in range(episodes):
        true_type = int(rng.integers(0, num_types))
        env.set_partner_type(true_type)
        obs1, obs2 = env.reset()
        h1 = h2 = hb = None
        done = False
        ep_reward = 0.0
        success = 0.0
        beliefs: List[np.ndarray] = []
        a2s: List[int] = []
        step_idx = 0
        belief = BayesBelief(BayesBeliefConfig(num_types=num_types, eps=1e-6), action_dim=5) if belief_mode == "bayes" else None

        while not done:
            step_idx += 1
            state = env.state_dict()

            # agent2 action (with optional OOD perturbation)
            ob2 = torch.from_numpy(obs2[None, ...]).to(device)
            tp2 = torch.from_numpy(_one_hot(num_types, true_type)[None, :]).to(device)
            logits2, _, h2 = net2(ob2, tp2, h2)
            a2 = int(Categorical(logits=logits2).sample().item())
            if noise_p > 0.0 and rng.random() < noise_p:
                a2 = int(rng.integers(0, 5))

            if belief_mode == "bayes":
                belief.update(a2, partner_model.predict_action_for_type, state)
                b = belief.b.copy()
            else:
                x_b = build_belief_features(a2, partner_model, state, num_types=num_types, action_dim=5)
                xb_t = torch.from_numpy(x_b[None, :]).to(device)
                logits_b, hb = belief_net(xb_t, hb)
                b = probs_from_logits(logits_b, belief_loss).squeeze(0).cpu().numpy().astype(np.float32, copy=False)

            beliefs.append(b.copy())
            a2s.append(a2)
            conf = float(np.max(b))
            pred = int(np.argmax(b))
            corr = int(pred == true_type)
            ent = float(belief_entropy(b))

            step_rows.append(
                {
                    "method": spec.method,
                    "env": spec.env,
                    "mode": spec.mode,
                    "seed": spec.seed,
                    "scenario": scenario,
                    "episode": ep,
                    "step": step_idx,
                    "confidence": conf,
                    "correct": corr,
                    "entropy": ent,
                    "true_type": true_type,
                }
            )

            # agent1 action
            ob1 = torch.from_numpy(obs1[None, ...]).to(device)
            bt = torch.from_numpy(b[None, :]).to(device)
            logits1, _, h1 = net1(ob1, bt, h1)
            a1 = int(Categorical(logits=logits1).sample().item())

            (obs1, obs2), r, done, info = env.step(a1, a2)
            ep_reward += float(r)
            if info.get("success", False):
                success = 1.0

        diag = summarize_episode(beliefs, a2s, true_type, action_dim=5)
        ep_rows.append(
            {
                "method": spec.method,
                "env": spec.env,
                "mode": spec.mode,
                "seed": spec.seed,
                "scenario": scenario,
                "episode": ep,
                "success": success,
                "reward_sum": ep_reward,
                "episode_length": int(step_idx),
                "t_max": int(t_max),
                "belief_entropy": float(diag.get("belief_entropy", np.nan)),
                "mi_belief_vs_act": float(diag.get("mi_belief_vs_act", np.nan)),
                "posterior_true": float(diag.get("posterior_true", np.nan)),
                "time_to_0p9": float(diag.get("time_to_0p9", np.nan)),
            }
        )
    return step_rows, ep_rows


def _plot_reliability(step_df: pd.DataFrame, ece_df: pd.DataFrame, out_png: Path) -> None:
    sns.set_theme(style="whitegrid", context="talk", font="DejaVu Serif")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)
    for i, mode in enumerate(MODE_ORDER):
        ax = axes[i]
        ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1.2, label="perfect calibration")
        for method in ["Bayes", "CE", "EDL"]:
            sub = step_df[(step_df["scenario"] == "id") & (step_df["mode"] == mode) & (step_df["method"] == method)]
            conf = sub["confidence"].to_numpy(dtype=np.float64)
            corr = sub["correct"].to_numpy(dtype=np.float64)
            bins, _ = _confidence_bins(conf, corr, n_bins=10)
            bins = bins[bins["count"] > 0]
            ece = float(
                ece_df[
                    (ece_df["scenario"] == "id") & (ece_df["mode"] == mode) & (ece_df["method"] == method)
                ]["ece"].iloc[0]
            )
            ax.plot(
                bins["confidence"],
                bins["accuracy"],
                marker="o",
                linewidth=2.0,
                markersize=5,
                color=METHOD_COLOR[method],
                label=f"{method} (ECE={ece:.3f})",
            )
        ax.set_title(f"{mode.capitalize()} cooperation")
        ax.set_xlabel("Predicted confidence")
        if i == 0:
            ax.set_ylabel("Empirical accuracy")
        ax.set_xlim(0, 1.0)
        ax.set_ylim(0, 1.0)
        ax.legend(loc="lower right", fontsize=10, frameon=True)
    fig.suptitle("Reliability diagrams (ID): calibration of partner-type belief", y=1.04, fontsize=18)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_ood(ep_df: pd.DataFrame, out_png: Path) -> pd.DataFrame:
    strict = ep_df[ep_df["mode"] == "strict"].copy()
    g = strict.groupby(["method", "scenario"], as_index=False).agg(
        success=("success", "mean"), entropy=("belief_entropy", "mean")
    )
    rows = []
    for method in ["Bayes", "CE", "EDL"]:
        sid = float(g[(g["method"] == method) & (g["scenario"] == "id")]["success"].iloc[0])
        sod = float(g[(g["method"] == method) & (g["scenario"] == "ood")]["success"].iloc[0])
        eid = float(g[(g["method"] == method) & (g["scenario"] == "id")]["entropy"].iloc[0])
        eod = float(g[(g["method"] == method) & (g["scenario"] == "ood")]["entropy"].iloc[0])
        rows.append(
            {
                "method": method,
                "success_id": sid,
                "success_ood": sod,
                "success_drop": sid - sod,
                "entropy_id": eid,
                "entropy_ood": eod,
                "entropy_increase": eod - eid,
            }
        )
    out = pd.DataFrame(rows)

    sns.set_theme(style="whitegrid", context="talk", font="DejaVu Serif")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    x = np.arange(3)
    w = 0.36
    methods = ["Bayes", "CE", "EDL"]

    axes[0].bar(x - w / 2, [out[out["method"] == m]["success_id"].iloc[0] for m in methods], width=w, label="ID", color="#4C78A8")
    axes[0].bar(x + w / 2, [out[out["method"] == m]["success_ood"].iloc[0] for m in methods], width=w, label="OOD (noise)", color="#E45756")
    axes[0].set_xticks(x, methods)
    axes[0].set_ylabel("Success")
    axes[0].set_title("Strict: success under ID vs OOD")
    axes[0].legend(frameon=True)

    axes[1].bar(x - w / 2, [out[out["method"] == m]["entropy_id"].iloc[0] for m in methods], width=w, label="ID", color="#72B7B2")
    axes[1].bar(x + w / 2, [out[out["method"] == m]["entropy_ood"].iloc[0] for m in methods], width=w, label="OOD (noise)", color="#F58518")
    axes[1].set_xticks(x, methods)
    axes[1].set_ylabel("Belief entropy")
    axes[1].set_title("Strict: uncertainty under ID vs OOD")
    axes[1].legend(frameon=True)

    fig.suptitle("OOD stress test (noisy partner actions): robustness and uncertainty response", y=1.04, fontsize=18)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_mi_reward(ep_df: pd.DataFrame, out_png: Path) -> pd.DataFrame:
    id_df = ep_df[ep_df["scenario"] == "id"].copy()
    sns.set_theme(style="whitegrid", context="talk", font="DejaVu Serif")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=False)
    rows = []
    for i, mode in enumerate(MODE_ORDER):
        ax = axes[i]
        sub = id_df[id_df["mode"] == mode]
        sns.scatterplot(
            data=sub,
            x="mi_belief_vs_act",
            y="reward_sum",
            hue="method",
            palette=METHOD_COLOR,
            alpha=0.28,
            s=22,
            linewidth=0,
            ax=ax,
        )
        for method in ["Bayes", "CE", "EDL"]:
            msub = sub[sub["method"] == method]
            if len(msub) > 4:
                x = msub["mi_belief_vs_act"].to_numpy(dtype=np.float64)
                y = msub["reward_sum"].to_numpy(dtype=np.float64)
                coef = np.polyfit(x, y, deg=1)
                xline = np.linspace(max(0.0, x.min()), x.max(), 60)
                yline = coef[0] * xline + coef[1]
                ax.plot(xline, yline, color=METHOD_COLOR[method], linewidth=2.2)
            if len(msub) > 1:
                corr = np.corrcoef(msub["mi_belief_vs_act"], msub["reward_sum"])[0, 1]
                rows.append({"mode": mode, "method": method, "pearson_r": float(corr), "n_episodes": int(len(msub))})
        ax.set_title(f"{mode.capitalize()} cooperation")
        ax.set_xlabel("Mutual information MI(belief, a2)")
        ax.set_ylabel("Episode reward")
        ax.legend(loc="best", frameon=True, fontsize=10)
    fig.suptitle("Information vs success: episode reward as a function of MI(belief, a2)", y=1.04, fontsize=18)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return pd.DataFrame(rows)


def _plot_entropy_decay(step_df: pd.DataFrame, out_png: Path, max_step: int = 40) -> pd.DataFrame:
    id_df = step_df[(step_df["scenario"] == "id") & (step_df["step"] <= max_step)].copy()
    agg = (
        id_df.groupby(["method", "mode", "step"], as_index=False)
        .agg(mean_entropy=("entropy", "mean"), sem_entropy=("entropy", "sem"), n=("entropy", "count"))
        .sort_values(["mode", "method", "step"])
    )
    sns.set_theme(style="whitegrid", context="talk", font="DejaVu Serif")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    for i, mode in enumerate(MODE_ORDER):
        ax = axes[i]
        for method in ["Bayes", "CE", "EDL"]:
            sub = agg[(agg["mode"] == mode) & (agg["method"] == method)]
            ax.plot(sub["step"], sub["mean_entropy"], color=METHOD_COLOR[method], linewidth=2.4, label=method)
            if len(sub):
                y1 = sub["mean_entropy"] - sub["sem_entropy"].fillna(0.0)
                y2 = sub["mean_entropy"] + sub["sem_entropy"].fillna(0.0)
                ax.fill_between(sub["step"], y1, y2, color=METHOD_COLOR[method], alpha=0.15, linewidth=0)
        ax.set_title(f"{mode.capitalize()} cooperation")
        ax.set_xlabel("Step in episode")
        if i == 0:
            ax.set_ylabel("Belief entropy")
        ax.legend(loc="upper right", frameon=True, fontsize=10)
    fig.suptitle("How fast uncertainty shrinks: entropy decay of belief under ID", y=1.04, fontsize=18)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return agg


def _plot_active_sensing_proxy(ep_df: pd.DataFrame, out_png: Path) -> pd.DataFrame:
    id_df = ep_df[ep_df["scenario"] == "id"].copy()
    tdf = id_df[np.isfinite(id_df["time_to_0p9"])].copy()
    summary = (
        tdf.groupby(["method", "mode"], as_index=False)
        .agg(time_to_0p9_mean=("time_to_0p9", "mean"), time_to_0p9_std=("time_to_0p9", "std"), n=("time_to_0p9", "count"))
        .sort_values(["mode", "method"])
    )
    sns.set_theme(style="whitegrid", context="talk", font="DejaVu Serif")
    fig, ax = plt.subplots(1, 1, figsize=(10, 5.8))
    sns.barplot(
        data=summary,
        x="method",
        y="time_to_0p9_mean",
        hue="mode",
        order=["Bayes", "CE", "EDL"],
        hue_order=MODE_ORDER,
        palette={"simple": "#72B7B2", "strict": "#E45756"},
        ax=ax,
    )
    ax.set_ylabel("Mean time-to-0.9 posterior (steps)")
    ax.set_xlabel("Belief method")
    ax.set_title("Active-sensing proxy: how quickly belief reaches high confidence")
    ax.legend(title="Mode", frameon=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return summary


def _plot_reward_vs_episode_axis(
    ep_df: pd.DataFrame,
    *,
    x_col: str,
    x_label: str,
    title: str,
    out_png: Path,
) -> pd.DataFrame:
    id_df = ep_df[ep_df["scenario"] == "id"].copy()
    env_order = ["predator", "button", "overcooked"]
    mode_order = ["simple", "strict"]
    method_order = ["Bayes", "CE", "EDL"]

    agg = (
        id_df.groupby(["env", "mode", "method", x_col], as_index=False)
        .agg(
            reward_mean=("reward_sum", "mean"),
            reward_sem=("reward_sum", "sem"),
            n=("reward_sum", "count"),
        )
        .sort_values(["env", "mode", "method", x_col])
        .reset_index(drop=True)
    )

    sns.set_theme(style="whitegrid", context="talk", font="DejaVu Serif")
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharey=True)

    for r, mode in enumerate(mode_order):
        for c, env in enumerate(env_order):
            ax = axes[r, c]
            sub = agg[(agg["mode"] == mode) & (agg["env"] == env)]
            raw = id_df[(id_df["mode"] == mode) & (id_df["env"] == env)]

            for method in method_order:
                rsub = raw[raw["method"] == method]
                if len(rsub):
                    ax.scatter(
                        rsub[x_col],
                        rsub["reward_sum"],
                        s=14,
                        alpha=0.15,
                        color=METHOD_COLOR[method],
                        edgecolors="none",
                    )

                msub = sub[sub["method"] == method]
                if not len(msub):
                    continue
                ax.plot(
                    msub[x_col],
                    msub["reward_mean"],
                    color=METHOD_COLOR[method],
                    linewidth=2.2,
                    marker="o",
                    markersize=3.5,
                    label=method,
                )
                if msub["reward_sem"].notna().any():
                    y1 = msub["reward_mean"] - msub["reward_sem"].fillna(0.0)
                    y2 = msub["reward_mean"] + msub["reward_sem"].fillna(0.0)
                    ax.fill_between(msub[x_col], y1, y2, color=METHOD_COLOR[method], alpha=0.12, linewidth=0)

            ax.set_title(f"{ENV_LABEL[env]} / {mode.capitalize()}")
            ax.set_xlabel(x_label)
            if c == 0:
                ax.set_ylabel("Episode reward")
            if r == 0:
                ax.legend(loc="best", frameon=True, fontsize=10)

    fig.suptitle(title, y=0.98, fontsize=18)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return agg


def _ece_table(step_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scenario in ["id", "ood"]:
        for mode in MODE_ORDER:
            for method in ["Bayes", "CE", "EDL"]:
                sub = step_df[
                    (step_df["scenario"] == scenario) & (step_df["mode"] == mode) & (step_df["method"] == method)
                ]
                conf = sub["confidence"].to_numpy(dtype=np.float64)
                corr = sub["correct"].to_numpy(dtype=np.float64)
                _, ece = _confidence_bins(conf, corr, n_bins=10)
                rows.append(
                    {
                        "scenario": scenario,
                        "mode": mode,
                        "method": method,
                        "ece": float(ece),
                        "n_steps": int(len(sub)),
                        "mean_confidence": float(np.mean(conf)) if len(conf) else np.nan,
                        "mean_accuracy": float(np.mean(corr)) if len(corr) else np.nan,
                    }
                )
    return pd.DataFrame(rows).sort_values(["scenario", "mode", "method"]).reset_index(drop=True)


def _load_cached_metrics() -> pd.DataFrame:
    rows = []
    pat = re.compile(r"^(predator|button|overcooked)_(simple|strict)_(bayes|learned_ce|learned_edl)_s(\d+)$")
    for root in [BAYES_ROOT, LEARNED_ROOT]:
        if not root.exists():
            continue
        for d in sorted(root.iterdir()):
            if not d.is_dir():
                continue
            m = pat.match(d.name)
            if not m:
                continue
            env, mode, variant, seed_s = m.groups()
            p = d / "eval.json"
            if not p.exists():
                continue
            data = json.loads(p.read_text(encoding="utf-8"))
            normal = data.get("normal", {})
            rows.append(
                {
                    "env": env,
                    "mode": mode,
                    "method": METHOD_MAP[variant],
                    "seed": int(seed_s),
                    "success": float(normal.get("success", np.nan)),
                    "reward_sum": float(normal.get("reward_sum", np.nan)),
                    "mi_belief_vs_act": float(normal.get("mi_belief_vs_act", np.nan)),
                    "belief_entropy": float(normal.get("belief_entropy", np.nan)),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=80, help="Episodes per checkpoint per scenario (ID and OOD).")
    ap.add_argument("--noise_p", type=float, default=0.30, help="Probability of randomizing partner action in OOD.")
    ap.add_argument("--base_seed", type=int, default=2026)
    ap.add_argument("--force", action="store_true", help="Recompute even if cached CSV files exist.")
    args = ap.parse_args()

    OUT_RUN.mkdir(parents=True, exist_ok=True)
    OUT_PLOT.mkdir(parents=True, exist_ok=True)

    step_csv = OUT_RUN / "step_records.csv"
    ep_csv = OUT_RUN / "episode_records.csv"

    if step_csv.exists() and ep_csv.exists() and (not args.force):
        step_df = pd.read_csv(step_csv)
        ep_df = pd.read_csv(ep_csv)
        if "episode_length" not in ep_df.columns or "t_max" not in ep_df.columns:
            print("Cached episode CSV is outdated; recomputing to add episode length fields.")
            args.force = True
        else:
            print(f"Loaded cached records: {step_csv} and {ep_csv}")
    if args.force or (not step_csv.exists()) or (not ep_csv.exists()):
        specs = _discover_specs()
        print(f"Found {len(specs)} checkpoints")
        all_step: List[Dict] = []
        all_ep: List[Dict] = []
        total = len(specs)
        for i, spec in enumerate(specs, start=1):
            print(f"[{i:03d}/{total}] {spec.env}/{spec.mode}/{spec.method}/seed{spec.seed} ...")
            s_id, e_id = _eval_with_trace(spec=spec, episodes=args.episodes, noise_p=0.0, scenario="id", base_seed=args.base_seed)
            s_ood, e_ood = _eval_with_trace(spec=spec, episodes=args.episodes, noise_p=args.noise_p, scenario="ood", base_seed=args.base_seed + 777)
            all_step.extend(s_id)
            all_step.extend(s_ood)
            all_ep.extend(e_id)
            all_ep.extend(e_ood)
        step_df = pd.DataFrame(all_step)
        ep_df = pd.DataFrame(all_ep)
        step_df.to_csv(step_csv, index=False)
        ep_df.to_csv(ep_csv, index=False)
        print(f"Saved records: {step_csv} and {ep_csv}")

    ece_df = _ece_table(step_df)
    ece_csv = OUT_RUN / "ece_summary.csv"
    ece_df.to_csv(ece_csv, index=False)

    # Plots and summaries
    rel_png = OUT_PLOT / "reliability_diagram_simple_strict.png"
    _plot_reliability(step_df, ece_df, rel_png)

    ood_png = OUT_PLOT / "ood_id_vs_noise_strict.png"
    ood_df = _plot_ood(ep_df, ood_png)
    ood_csv = OUT_RUN / "ood_summary_strict.csv"
    ood_df.to_csv(ood_csv, index=False)

    mi_png = OUT_PLOT / "mi_vs_reward_episode_scatter.png"
    mi_corr_df = _plot_mi_reward(ep_df, mi_png)
    mi_corr_csv = OUT_RUN / "mi_reward_correlations.csv"
    mi_corr_df.to_csv(mi_corr_csv, index=False)

    ent_png = OUT_PLOT / "belief_entropy_decay_id.png"
    ent_df = _plot_entropy_decay(step_df, ent_png, max_step=40)
    ent_csv = OUT_RUN / "entropy_decay_id.csv"
    ent_df.to_csv(ent_csv, index=False)

    act_png = OUT_PLOT / "active_sensing_proxy_time_to_0p9.png"
    act_df = _plot_active_sensing_proxy(ep_df, act_png)
    act_csv = OUT_RUN / "active_sensing_proxy.csv"
    act_df.to_csv(act_csv, index=False)

    ep_df["remaining_horizon"] = (ep_df["t_max"] - ep_df["episode_length"]).astype(int)

    len_png = OUT_PLOT / "reward_vs_episode_length_id.png"
    len_df = _plot_reward_vs_episode_axis(
        ep_df,
        x_col="episode_length",
        x_label="Episode length (steps)",
        title="Episode reward as a function of episode length (ID)",
        out_png=len_png,
    )
    len_csv = OUT_RUN / "reward_vs_episode_length_id.csv"
    len_df.to_csv(len_csv, index=False)

    slack_png = OUT_PLOT / "reward_vs_remaining_horizon_id.png"
    slack_df = _plot_reward_vs_episode_axis(
        ep_df,
        x_col="remaining_horizon",
        x_label="Remaining horizon: t_max - episode_length",
        title="Episode reward as a function of remaining horizon (ID)",
        out_png=slack_png,
    )
    slack_csv = OUT_RUN / "reward_vs_remaining_horizon_id.csv"
    slack_df.to_csv(slack_csv, index=False)

    # Also keep a compact base-metrics table from cached 2000-episode evals
    base_df = _load_cached_metrics()
    base_csv = OUT_RUN / "base_normal_metrics_2000ep.csv"
    base_df.to_csv(base_csv, index=False)

    print("Wrote outputs:")
    for p in [
        ece_csv,
        ood_csv,
        mi_corr_csv,
        ent_csv,
        act_csv,
        len_csv,
        slack_csv,
        base_csv,
        rel_png,
        ood_png,
        mi_png,
        ent_png,
        act_png,
        len_png,
        slack_png,
    ]:
        print("-", p)


if __name__ == "__main__":
    main()
