from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class BeliefRNN(nn.Module):
    """Sequence model that maps partner-behavior evidence to type logits."""

    def __init__(self, input_dim: int, num_types: int, hidden: int = 64):
        super().__init__()
        self.fc = nn.Linear(input_dim, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, num_types)

    def forward(self, x: torch.Tensor, h):
        z = torch.tanh(self.fc(x))
        z = z.unsqueeze(1)  # [B,1,H]
        z, h2 = self.gru(z, h)
        logits = self.out(z.squeeze(1))
        return logits, h2


def belief_input_dim(num_types: int, action_dim: int = 5) -> int:
    # observed action one-hot + per-type predicted-action one-hot + match flags
    return action_dim + (num_types * action_dim) + num_types


def build_belief_features(
    a_obs: int,
    partner_model,
    state: dict,
    *,
    num_types: int,
    action_dim: int = 5,
) -> np.ndarray:
    a_obs = int(a_obs)
    a_oh = np.zeros((action_dim,), dtype=np.float32)
    if 0 <= a_obs < action_dim:
        a_oh[a_obs] = 1.0

    pred = np.zeros((num_types, action_dim), dtype=np.float32)
    match = np.zeros((num_types,), dtype=np.float32)
    for k in range(num_types):
        a_hat = int(partner_model.predict_action_for_type(k, state))
        if 0 <= a_hat < action_dim:
            pred[k, a_hat] = 1.0
        if a_hat == a_obs:
            match[k] = 1.0

    return np.concatenate([a_oh, pred.reshape(-1), match], axis=0)


def probs_from_logits(logits: torch.Tensor, loss_type: str) -> torch.Tensor:
    if loss_type == "ce":
        return torch.softmax(logits, dim=-1)
    if loss_type == "edl":
        evidence = F.softplus(logits)
        alpha = evidence + 1.0
        return alpha / torch.sum(alpha, dim=-1, keepdim=True)
    raise ValueError(f"Unknown loss_type: {loss_type}")

