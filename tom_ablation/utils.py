from __future__ import annotations

from pathlib import Path
import random
import numpy as np
import torch

# --- Action ids (canonical) ---
UP, DOWN, LEFT, RIGHT, STAY = 0, 1, 2, 3, 4

# --- Backward-compat aliases (older code expects A_*) ---
A_UP, A_DOWN, A_LEFT, A_RIGHT, A_STAY = UP, DOWN, LEFT, RIGHT, STAY

ACTION_NAMES = {UP: "U", DOWN: "D", LEFT: "L", RIGHT: "R", STAY: "S"}

def ensure_dir(path) -> Path:
    """Create directory (parents=True) and return Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p

def set_seed(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def step_pos(pos, a: int, W: int | None = None, H: int | None = None):
    x, y = pos
    if a == UP:
        y -= 1
    elif a == DOWN:
        y += 1
    elif a == LEFT:
        x -= 1
    elif a == RIGHT:
        x += 1
    if W is not None and H is not None:
        x = max(0, min(W - 1, x))
        y = max(0, min(H - 1, y))
    if isinstance(pos, np.ndarray):
        return np.array([x, y], dtype=pos.dtype)
    return (x, y)

def clip_pos(pos, W: int, H: int):
    x, y = pos
    x = int(np.clip(x, 0, W - 1))
    y = int(np.clip(y, 0, H - 1))
    return (x, y)

def manhattan(a, b) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])
