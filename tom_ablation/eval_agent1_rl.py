from __future__ import annotations
import argparse, json
import numpy as np
import torch
from torch.distributions.categorical import Categorical

from .utils import set_seed
from .env_predator_prey_joint import PredatorPreyJointEnv, EnvConfig
from .scripted_partner_roles import ScriptedPartnerRoles
from .beliefs import BayesBelief, BayesBeliefConfig, belief_entropy, kl_div
from .nets import PolicyValueNet
from .metrics import mutual_info_discrete, variation_of_information_from_counts


def run_episode(env, partner, belief, net, device, clamp: bool = False):
    obs1, obs2 = env.reset()
    true_type = int(partner.reset())
    env.set_partner_type(true_type)

    belief.reset()
    if clamp:
        belief.clamp_uniform()

    h = torch.zeros(1, 1, 128, device=device)
    done = False

    beliefs = []
    acts = []
    pred_types_steps = []
    reward_sum = 0.0

    while not done:
        state = env.state_dict()

        a2 = int(partner.act(state))
        acts.append(a2)

        if not clamp:
            b = belief.update(a2, partner.predict_action_for_type, state)
        else:
            b = belief.b.copy()

        beliefs.append(b.copy())
        pred_types_steps.append(int(np.argmax(b)))

        obs_t = torch.tensor(obs1, dtype=torch.float32, device=device).unsqueeze(0)
        b_t = torch.tensor(b, dtype=torch.float32, device=device).unsqueeze(0)

        logits, value, h = net(obs_t, b_t, h)
        a1 = int(Categorical(logits=logits).sample().item())

        (obs1_next, obs2_next), r, done, info = env.step(a1, a2)
        reward_sum += float(r)
        obs1, obs2 = obs1_next, obs2_next

    success = 1.0 if info.get("success", False) else 0.0

    # per-episode diagnostics (same as before)
    ent = float(np.mean([belief_entropy(b) for b in beliefs])) if beliefs else 0.0
    kls = [kl_div(beliefs[t], beliefs[t - 1]) for t in range(1, len(beliefs))]
    kl_within = float(np.mean(kls)) if kls else 0.0
    mi = mutual_info_discrete([int(np.argmax(b)) for b in beliefs], acts) if acts else 0.0
    posterior_true = float(np.mean([b[true_type] for b in beliefs])) if beliefs else 0.0

    t90 = float("nan")
    for i, b in enumerate(beliefs, start=1):
        if b[true_type] >= 0.9:
            t90 = i
            break

    acc = 1.0 if (pred_types_steps and pred_types_steps[-1] == true_type) else 0.0

    rec = {
        "success": success,
        "reward_sum": reward_sum,
        "belief_entropy": ent,
        "kl_within": kl_within,
        "mi_belief_vs_act": mi,
        "posterior_true": posterior_true,
        "time_to_0p9": t90,
        "acc": acc,
    }

    pred_final = int(pred_types_steps[-1]) if pred_types_steps else 0
    return rec, true_type, pred_types_steps, pred_final


def agg_mean(recs):
    keys = list(recs[0].keys())
    out = {}
    for k in keys:
        vals = np.array([r[k] for r in recs], dtype=np.float64)
        out[k] = float(np.nanmean(vals)) if vals.size else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--W", type=int, default=7)
    ap.add_argument("--H", type=int, default=7)
    ap.add_argument("--R", type=int, default=2)
    ap.add_argument("--t_max", type=int, default=80)
    ap.add_argument("--step_penalty", type=float, default=-0.001)
    ap.add_argument("--capture_reward", type=float, default=2.0)
    ap.add_argument("--num_types", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_json", type=str, default="")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = PredatorPreyJointEnv(
        EnvConfig(
            W=args.W, H=args.H, R=args.R, t_max=args.t_max,
            step_penalty=args.step_penalty, capture_reward=args.capture_reward,
            seed=args.seed
        )
    )

    partner = ScriptedPartnerRoles(W=args.W, H=args.H, num_types=args.num_types, seed=args.seed + 1)
    belief = BayesBelief(BayesBeliefConfig(num_types=args.num_types, eps=0.05), action_dim=5)

    net = PolicyValueNet(num_types=args.num_types, action_dim=5, hidden=128).to(device)
    ckpt = torch.load(args.ckpt, map_location=device)
    net.load_state_dict(ckpt["net"])
    net.eval()

    def eval_condition(clamp: bool):
        recs = []
        # counts[true_type, pred_type]
        counts_steps = np.zeros((args.num_types, args.num_types), dtype=np.int64)
        counts_final = np.zeros((args.num_types, args.num_types), dtype=np.int64)

        for _ in range(args.episodes):
            rec, true_type, pred_steps, pred_final = run_episode(env, partner, belief, net, device, clamp=clamp)
            recs.append(rec)

            # step-level pairs
            for y in pred_steps:
                counts_steps[true_type, int(y)] += 1

            # final prediction per episode
            counts_final[true_type, int(pred_final)] += 1

        out = agg_mean(recs)

        vi_steps = variation_of_information_from_counts(counts_steps)
        vi_final = variation_of_information_from_counts(counts_final)

        # keep everything flat for easy logs
        out.update({
            "vi_steps": vi_steps["vi"],
            "vi_steps_norm_joint": vi_steps["vi_norm_joint"],
            "vi_steps_dprime": vi_steps["vi_dprime"],
            "vi_final": vi_final["vi"],
            "vi_final_norm_joint": vi_final["vi_norm_joint"],
            "vi_final_dprime": vi_final["vi_dprime"],
            "confusion_steps": counts_steps.tolist(),
            "confusion_final": counts_final.tolist(),
        })
        return out

    normal = eval_condition(clamp=False)
    clamp  = eval_condition(clamp=True)

    res = {
        "normal": normal,
        "clamp": clamp,
        "delta_reward": normal["reward_sum"] - clamp["reward_sum"],
        "delta_success": normal["success"] - clamp["success"],
        "episodes": args.episodes
    }

    s = json.dumps(res, indent=2)
    print(s)

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            f.write(s + "\n")


if __name__ == "__main__":
    main()
