from __future__ import annotations
import numpy as np
from .beliefs import belief_entropy, kl_div

def mutual_info_discrete(xs, ys):
    # xs, ys: lists of ints
    xs = np.asarray(xs, dtype=np.int64)
    ys = np.asarray(ys, dtype=np.int64)
    assert xs.shape == ys.shape
    n = xs.size
    if n == 0:
        return 0.0
    x_vals = np.unique(xs)
    y_vals = np.unique(ys)
    px = {x: (xs==x).mean() for x in x_vals}
    py = {y: (ys==y).mean() for y in y_vals}
    mi = 0.0
    for x in x_vals:
        for y in y_vals:
            pxy = ((xs==x) & (ys==y)).mean()
            if pxy > 0:
                mi += pxy * (np.log(pxy) - np.log(px[x]) - np.log(py[y]))
    return float(mi)

def summarize_episode(beliefs, partner_actions, true_type, action_dim=5):
    # beliefs: list of np arrays length K
    # partner_actions: list of ints
    K = beliefs[0].shape[0] if beliefs else 0
    ent = float(np.mean([belief_entropy(b) for b in beliefs])) if beliefs else 0.0
    # KL within
    kls=[]
    for t in range(1, len(beliefs)):
        kls.append(kl_div(beliefs[t], beliefs[t-1]))
    kl_within = float(np.mean(kls)) if kls else 0.0
    # MI between argmax belief and partner action
    b_argmax = [int(np.argmax(b)) for b in beliefs]
    mi = mutual_info_discrete(b_argmax, partner_actions) if partner_actions else 0.0
    # posterior_true avg
    posterior_true = float(np.mean([b[int(true_type)] for b in beliefs])) if beliefs else 0.0
    # time to 0.9
    t90 = None
    for i, b in enumerate(beliefs, start=1):
        if b[int(true_type)] >= 0.9:
            t90 = i
            break
    if t90 is None:
        t90 = float("nan")
    # acc at end
    acc = 1.0 if int(np.argmax(beliefs[-1])) == int(true_type) else 0.0 if beliefs else 0.0
    return {
        "belief_entropy": ent,
        "kl_within": kl_within,
        "mi_belief_vs_act": mi,
        "posterior_true": posterior_true,
        "time_to_0p9": t90,
        "acc": acc,
    }
# --- VI (Variation of Information) utilities ---------------------------------
def _entropy_from_probs(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64).reshape(-1)
    p = p[p > 0]
    if p.size == 0:
        return 0.0
    return float(-(p * np.log(p)).sum())

def variation_of_information_from_counts(counts: np.ndarray) -> dict:
    """
    VI(X,Y) = H(X,Y) - I(X;Y) = H(X)+H(Y)-2I(X;Y).
    Input: counts[true_x, pred_y] >= 0
    Returns in nats + normalized variants from the screenshot.
    """
    counts = np.asarray(counts, dtype=np.float64)
    n = float(counts.sum())
    if n <= 0:
        return {
            "hx": 0.0, "hy": 0.0, "hxy": 0.0,
            "mi": 0.0, "vi": 0.0,
            "vi_norm_joint": 0.0,        # D = VI/H(X,Y)  (Rajski distance)
            "vi_dprime": 0.0,            # D' = 1 - I/max(Hx,Hy)
        }

    pxy = counts / n
    px = pxy.sum(axis=1)         # shape [Kx]
    py = pxy.sum(axis=0)         # shape [Ky]

    hx = _entropy_from_probs(px)
    hy = _entropy_from_probs(py)
    hxy = _entropy_from_probs(pxy)

    # Mutual information I(X;Y)
    # MI = sum pxy * log(pxy/(px*py))
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = px[:, None] * py[None, :]
        mask = pxy > 0
        mi = float((pxy[mask] * (np.log(pxy[mask]) - np.log(denom[mask]))).sum())

    vi = float(hxy - mi)  # equals H(X)+H(Y)-2I

    vi_norm_joint = float(vi / hxy) if hxy > 0 else 0.0
    m = max(hx, hy)
    vi_dprime = float(1.0 - (mi / m)) if m > 0 else 0.0

    return {
        "hx": hx, "hy": hy, "hxy": hxy,
        "mi": mi,
        "vi": vi,
        "vi_norm_joint": vi_norm_joint,
        "vi_dprime": vi_dprime,
    }
