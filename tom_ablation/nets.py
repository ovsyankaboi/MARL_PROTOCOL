from __future__ import annotations
import torch
import torch.nn as nn

class PolicyValueNet(nn.Module):
    def __init__(self, num_types: int, action_dim: int = 5, hidden: int = 128):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((3, 3)),
            nn.Flatten(),
        )
        cnn_dim = 32 * 3 * 3
        self.fc = nn.Linear(cnn_dim + num_types, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.pi = nn.Linear(hidden, action_dim)
        self.v = nn.Linear(hidden, 1)

    def forward(self, obs, belief, h):
        z = self.cnn(obs)
        x = torch.cat([z, belief], dim=-1)
        x = torch.tanh(self.fc(x))
        x = x.unsqueeze(1)  # (B,1,H)
        out, h2 = self.gru(x, h)
        out = out.squeeze(1)
        logits = self.pi(out)
        value = self.v(out).squeeze(-1)
        return logits, value, h2
