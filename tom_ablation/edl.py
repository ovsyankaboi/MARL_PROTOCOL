from __future__ import annotations

import torch
import torch.nn.functional as F


def one_hot_labels(target: torch.Tensor, num_classes: int) -> torch.Tensor:
    return F.one_hot(target, num_classes=num_classes).to(dtype=torch.float32)


def kl_dirichlet_to_uniform(alpha: torch.Tensor) -> torch.Tensor:
    """KL[Dir(alpha) || Dir(1)] for each sample.

    alpha shape: [B, K], alpha > 0
    returns: [B]
    """
    k = alpha.size(-1)
    s = torch.sum(alpha, dim=-1, keepdim=True)

    log_term = torch.lgamma(s) - torch.sum(torch.lgamma(alpha), dim=-1, keepdim=True) - torch.lgamma(
        torch.tensor(float(k), device=alpha.device, dtype=alpha.dtype)
    )
    digamma_term = torch.sum((alpha - 1.0) * (torch.digamma(alpha) - torch.digamma(s)), dim=-1, keepdim=True)
    return (log_term + digamma_term).squeeze(-1)


def evidential_mse_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    epoch_idx: int,
    anneal_epochs: int = 10,
    kl_coef: float = 1.0,
) -> torch.Tensor:
    """EDL loss from Sensoy et al. (NeurIPS 2018), Eq. (5) + annealed KL regularizer.

    - evidence: softplus(logits)
    - alpha: evidence + 1
    - data term: sum_j (y_j - alpha_j / S)^2 + alpha_j(S-alpha_j)/(S^2(S+1))
    - regularizer: KL[Dir(alpha_tilde) || Dir(1)], alpha_tilde = y + (1-y) * alpha
    """
    num_classes = logits.size(-1)
    y = one_hot_labels(target, num_classes=num_classes)

    evidence = F.softplus(logits)
    alpha = evidence + 1.0
    s = torch.sum(alpha, dim=-1, keepdim=True)
    p_mean = alpha / s

    err = torch.sum((y - p_mean) ** 2, dim=-1)
    var = torch.sum(alpha * (s - alpha) / (s * s * (s + 1.0)), dim=-1)
    data_term = err + var

    alpha_tilde = y + (1.0 - y) * alpha
    kl = kl_dirichlet_to_uniform(alpha_tilde)

    anneal = min(1.0, float(epoch_idx) / float(max(1, anneal_epochs)))
    return torch.mean(data_term + (kl_coef * anneal) * kl)

