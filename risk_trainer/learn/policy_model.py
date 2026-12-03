"""Training the style network.  Needs PyTorch (`pip install -e .[learn]`);
using a trained one (learn/policy.py) does not.

    net, history = train(x, target, rows_train, rows_check)
    to_policy(net, styles, meta).save("models/policy.npz")

`x` are positions as feature rows (learn/decisions.features) and `target`
each table style's log-chance of the rest of the turn the search played from
there (learn/decisions.rest_of_turn).  The network gives a weight to every
style, and is trained so that the styles that reproduce the search's moves
carry the weight: the loss for a row is minus the log of the weighted sum of
the styles' chances of those moves.
"""
from __future__ import annotations

import math
import time
from typing import Callable, Optional

import numpy as np
import torch
from torch import nn

from .encoding import FEATURES
from .policy import Policy


class StyleNet(nn.Module):
    """Feature rows in, one score per table style out."""

    def __init__(self, styles: int, features: int = FEATURES, hidden: int = 64, layers: int = 2):
        super().__init__()
        blocks: list[nn.Module] = []
        width = features
        for _ in range(layers):
            blocks += [nn.Linear(width, hidden), nn.ReLU()]
            width = hidden
        self.body = nn.Sequential(*blocks)
        self.head = nn.Linear(width, styles)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))


def loss_of(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Minus the log-chance of the search's moves under the network's mix of
    styles, averaged over the rows."""
    return -torch.logsumexp(torch.log_softmax(logits, dim=1) + target, dim=1).mean()


def to_policy(net: StyleNet, styles: np.ndarray, meta: Optional[dict] = None) -> Policy:
    layers = [m for m in list(net.body) + [net.head] if isinstance(m, nn.Linear)]
    weights = [(m.weight.detach().cpu().numpy(), m.bias.detach().cpu().numpy()) for m in layers]
    return Policy(weights, styles, meta)


def train(x: np.ndarray, target: np.ndarray, rows_train: np.ndarray, rows_check: np.ndarray,
          epochs: int = 20, hidden: int = 64, layers: int = 2, batch_size: int = 2048,
          lr: float = 2e-3, weight_decay: float = 1e-4, seed: int = 0, threads: int = 2,
          log: Callable[[str], None] = print) -> tuple[StyleNet, list[dict]]:
    """Train a style network; returns it (the version that did best on the
    checking rows) and the loss after each pass."""
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, threads))
    xt = torch.from_numpy(np.ascontiguousarray(x, np.float32))
    tt = torch.from_numpy(np.ascontiguousarray(target, np.float32))
    train_rows = torch.from_numpy(np.asarray(rows_train, np.int64))
    check_rows = torch.from_numpy(np.asarray(rows_check, np.int64))
    net = StyleNet(target.shape[1], x.shape[1], hidden, layers)
    steps = max(1, epochs * math.ceil(len(train_rows) / batch_size))
    optim = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    plan = torch.optim.lr_scheduler.OneCycleLR(optim, max_lr=lr, total_steps=steps)
    history: list[dict] = []
    best, best_state = float("inf"), None
    started = time.perf_counter()
    done = 0
    for epoch in range(1, epochs + 1):
        net.train()
        order = train_rows[torch.randperm(len(train_rows))]
        total, seen = 0.0, 0
        for i in range(0, len(order), batch_size):
            rows = order[i: i + batch_size]
            loss = loss_of(net(xt[rows]), tt[rows])
            optim.zero_grad()
            loss.backward()
            optim.step()
            if done < steps - 1:
                plan.step()
            done += 1
            total += float(loss.detach()) * len(rows)
            seen += len(rows)
        check = evaluate(net, xt, tt, check_rows)
        history.append({"epoch": epoch, "train": total / max(1, seen), "check": check})
        if check < best:
            best = check
            best_state = {name: value.clone() for name, value in net.state_dict().items()}
        log(f"  pass {epoch}/{epochs}: training loss {total / max(1, seen):.4f}, "
            f"checking loss {check:.4f}  ({time.perf_counter() - started:.0f}s)")
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return net, history


def evaluate(net: StyleNet, xt, tt, rows, batch_size: int = 8192) -> float:
    """The loss over the given rows (tensors, or arrays that become them)."""
    if not torch.is_tensor(xt):
        xt = torch.from_numpy(np.ascontiguousarray(xt, np.float32))
        tt = torch.from_numpy(np.ascontiguousarray(tt, np.float32))
    rows = torch.as_tensor(np.asarray(rows, np.int64)) if not torch.is_tensor(rows) else rows
    if len(rows) == 0:
        return float("nan")
    net.eval()
    total = 0.0
    with torch.no_grad():
        for i in range(0, len(rows), batch_size):
            part = rows[i: i + batch_size]
            total += float(loss_of(net(xt[part]), tt[part])) * len(part)
    return total / len(rows)


def fixed_loss(target: np.ndarray, rows: np.ndarray, weights: Optional[np.ndarray] = None) -> float:
    """The loss of always giving the same weights to the styles (default: the
    same weight to each): what the network has to beat."""
    t = np.asarray(target[rows], np.float64)
    k = t.shape[1]
    logw = np.full(k, -math.log(k)) if weights is None else np.log(np.maximum(weights, 1e-300))
    z = t + logw
    top = z.max(axis=1, keepdims=True)
    return float(-(top[:, 0] + np.log(np.exp(z - top).sum(axis=1))).mean())


# --- learning from measured style values (learn/style_values.py) ----------------------

VALUE_SCALE = 20.0      # advantages are a few hundredths; the network learns them times this


def advantages(q: np.ndarray) -> np.ndarray:
    """Each style's measured chance of winning, less the row's average: what
    choosing that style is worth compared with choosing at random."""
    q = np.asarray(q, np.float32)
    return q - q.mean(axis=1, keepdims=True)


def train_values(x: np.ndarray, q: np.ndarray, rows_train: np.ndarray, rows_check: np.ndarray,
                 epochs: int = 30, hidden: int = 64, layers: int = 2, batch_size: int = 1024,
                 lr: float = 2e-3, weight_decay: float = 1e-3, seed: int = 0, threads: int = 2,
                 log: Callable[[str], None] = print) -> tuple[StyleNet, list[dict]]:
    """Train a style network to predict each style's advantage (see
    ``advantages``) from the position; its top-scoring style is then the one
    expected to win most.  Returns the network that did best on the checking
    rows and the loss after each pass (mean squared error, in scaled units)."""
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, threads))
    xt = torch.from_numpy(np.ascontiguousarray(x, np.float32))
    tt = torch.from_numpy(advantages(q) * VALUE_SCALE)
    train_rows = torch.from_numpy(np.asarray(rows_train, np.int64))
    check_rows = torch.from_numpy(np.asarray(rows_check, np.int64))
    net = StyleNet(q.shape[1], x.shape[1], hidden, layers)
    steps = max(1, epochs * math.ceil(len(train_rows) / batch_size))
    optim = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    plan = torch.optim.lr_scheduler.OneCycleLR(optim, max_lr=lr, total_steps=steps)
    mse = nn.MSELoss()
    history: list[dict] = []
    best, best_state = float("inf"), None
    done = 0
    for epoch in range(1, epochs + 1):
        net.train()
        order = train_rows[torch.randperm(len(train_rows))]
        total, seen = 0.0, 0
        for i in range(0, len(order), batch_size):
            rows = order[i: i + batch_size]
            loss = mse(net(xt[rows]), tt[rows])
            optim.zero_grad()
            loss.backward()
            optim.step()
            if done < steps - 1:
                plan.step()
            done += 1
            total += float(loss.detach()) * len(rows)
            seen += len(rows)
        net.eval()
        with torch.no_grad():
            check = float(mse(net(xt[check_rows]), tt[check_rows])) if len(check_rows) else 0.0
        history.append({"epoch": epoch, "train": total / max(1, seen), "check": check})
        if check < best:
            best = check
            best_state = {name: value.clone() for name, value in net.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            log(f"  pass {epoch}/{epochs}: training error {total / max(1, seen):.4f}, "
                f"checking error {check:.4f}")
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return net, history
