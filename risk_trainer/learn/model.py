"""The value network and its training loop.  This is the only module in the
project that needs PyTorch (`pip install -e .[learn]`).

    from risk_trainer.learn import Dataset
    from risk_trainer.learn.model import train, evaluate

    net, history = train(Dataset("training_data"), epochs=6)
    report = evaluate(net, Dataset("training_data"))
    to_value(net, meta).save()            # one file, usable without PyTorch

The network is a small stack of fully connected layers.  It reads one
position (see encoding.py) from one player's point of view and gives a score
for each of the six seats; turned into chances over the seats still in the
game, that is its estimate of who will win.  It is trained to put the most
chance on whoever actually won, over positions from many finished games.
"""
from __future__ import annotations

import math
import time
from typing import Callable, Optional, Sequence

import numpy as np
import torch
from torch import nn

from .dataset import Dataset
from .selfplay import SOURCE_NAMES
from .encoding import FEATURES, LAYOUT, SEATS, Encoder
from .value import ALIVE, Value

_OFF = -1e9
ARMY_SHARE = 3          # index of "share of all armies" within a seat's features


class ValueNet(nn.Module):
    """Feature rows in, one score per relative seat out."""

    def __init__(self, features: int = FEATURES, hidden: int = 256, layers: int = 2):
        super().__init__()
        self.features, self.hidden, self.layers = features, hidden, layers
        blocks: list[nn.Module] = []
        width = features
        for _ in range(layers):
            blocks += [nn.Linear(width, hidden), nn.ReLU()]
            width = hidden
        self.body = nn.Sequential(*blocks)
        self.head = nn.Linear(width, SEATS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Scores (logits) by seat, with empty and eliminated seats ruled out."""
        return self.head(self.body(x)).masked_fill(~_alive(x), _OFF)


def _seats(x: torch.Tensor) -> torch.Tensor:
    return x[:, LAYOUT["seats"]].reshape(len(x), SEATS, -1)


def _alive(x: torch.Tensor) -> torch.Tensor:
    return _seats(x)[:, :, ALIVE] > 0.5


def to_value(net: ValueNet, meta: Optional[dict] = None) -> Value:
    """The trained network as plain arrays (see value.py)."""
    layers = [m for m in list(net.body) + [net.head] if isinstance(m, nn.Linear)]
    weights = [(m.weight.detach().cpu().numpy(), m.bias.detach().cpu().numpy()) for m in layers]
    return Value(weights, meta)


def train(
    data: Dataset,
    epochs: int = 6,
    hidden: int = 256,
    layers: int = 2,
    batch_size: int = 4096,
    lr: float = 2e-3,
    seed: int = 0,
    threads: Optional[int] = None,
    log: Callable[[str], None] = print,
    validation: float = 0.1,
    styles: bool = False,
    style_mask: float = 0.25,
    thinks: bool = False,
    boost: Sequence[int] = (),
    boost_share: float = 0.25,
    pools: Sequence[tuple[np.ndarray, np.ndarray, float]] = (),
) -> tuple[ValueNet, list[dict]]:
    """Train a fresh network on the dataset's training games.  Returns the
    network and one record per epoch (training loss, validation results,
    seconds).  `styles` trains the version 2 layout, which is also told every
    seat's persona dials; `style_mask` is how often a seat's style is hidden
    during training so the network copes with players it knows nothing about.
    `thinks` trains version 3, which is also told which seats look ahead.

    `boost` names sources (see selfplay.SOURCE_*) that are few but matter, such
    as games with look-ahead players: their rows are kept in memory and make up
    `boost_share` of every batch, drawn at random, instead of being the tiny
    share their numbers would give them.

    `pools` are further sets of rows that are not in the dataset at all, each
    given as (features, win, share): `share` of every batch is drawn at random
    from that set as well.  This is how the handful of hand-played games gets
    a say (see learn/hand_games.py)."""
    if threads:
        torch.set_num_threads(int(threads))
    torch.manual_seed(seed)
    encoder = Encoder(styles=styles, thinks=thinks)
    net = ValueNet(encoder.size, hidden, layers)
    optimiser = torch.optim.Adam(net.parameters(), lr=lr)
    boost = tuple(int(s) for s in boost)
    usual = [s for s in SOURCE_NAMES if s not in boost] if boost else None
    drawn: list[tuple[torch.Tensor, torch.Tensor, float]] = []   # rows, win, share of a batch
    if boost:                                   # the boosted rows, with and without styles hidden
        parts = [batch for mask in (0.0, style_mask) for batch in data.batches(
            "train", 65536, validation=validation, seed=seed, encoder=encoder,
            sources=boost, style_mask=mask)]
        if parts:
            pool_x = torch.from_numpy(np.concatenate([p[0] for p in parts]))
            pool_win = torch.from_numpy(np.concatenate([p[1] for p in parts]))
            drawn.append((pool_x, pool_win, float(boost_share)))
            log(f"  {len(pool_x) // 2:,} boosted rows make up {boost_share:.0%} of every batch")
    for x, win, share in pools:
        if len(x) and share > 0:
            if x.shape[1] != encoder.size:
                raise ValueError("a pool's rows are for a different layout than the network's")
            drawn.append((torch.from_numpy(np.ascontiguousarray(x, np.float32)),
                          torch.from_numpy(np.ascontiguousarray(win, np.float32)), float(share)))
    outside = sum(share for _, _, share in drawn)       # share of a batch not from the dataset
    if outside >= 1.0:
        raise ValueError("the boosted shares must leave room for the ordinary games")
    draw = torch.Generator().manual_seed(seed)
    main = batch_size if not drawn else max(1, round(batch_size * (1.0 - outside)))
    rows = data.count("train", validation=validation, sources=usual)
    batch_size = main
    # Every file of games ends on a short batch, so the number of steps is only
    # known roughly in advance: plan for a few more and never step past the plan.
    planned = epochs * (math.ceil(rows / batch_size) + len(data.shards)) + 8
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=lr, total_steps=planned)
    stepped = 0
    history: list[dict] = []
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        net.train()
        total = seen = 0.0
        for x, win, _ in data.batches("train", batch_size, validation=validation,
                                      seed=seed + epoch, encoder=encoder,
                                      style_mask=style_mask, sources=usual):
            x_t, win_t = torch.from_numpy(x), torch.from_numpy(win)
            for pool_x, pool_win, share in drawn:
                extra = max(1, round(len(x) * share / (1.0 - outside)))
                pick = torch.randint(len(pool_x), (extra,), generator=draw)
                x_t = torch.cat([x_t, pool_x[pick]])
                win_t = torch.cat([win_t, pool_win[pick]])
            loss = -(win_t * torch.log_softmax(net(x_t), dim=1)).sum(dim=1).mean()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            stepped += 1
            if stepped < planned:
                schedule.step()
            total += float(loss.detach()) * len(x)
            seen += len(x)
        result = evaluate(net, data, validation=validation, encoder=encoder, bins=0)
        result.update(epoch=epoch, train_loss=total / max(1.0, seen),
                      seconds=time.perf_counter() - started)
        history.append(result)
        left = (epochs - epoch) * result["seconds"] / epoch
        log(f"  epoch {epoch}/{epochs}: training loss {result['train_loss']:.4f}, "
            f"validation loss {result['loss']:.4f}, picks the winner {result['accuracy']:.1%}"
            + (f"  (about {left:.0f}s left)" if epoch < epochs else ""))
    return net, history


@torch.no_grad()
def evaluate(net: ValueNet, data: Dataset, part: str = "validation", validation: float = 0.1,
             encoder: Optional[Encoder] = None, bins: int = 10, batch_size: int = 16384,
             style_mask: float = 0.0, sources: Optional[Sequence[int]] = None) -> dict:
    """How well the network predicts winners on games it was not trained on,
    next to two yardsticks: every surviving player equally likely, and chances
    in proportion to armies on the board.

    loss       average of -log(chance given to the actual winner); lower is better
    accuracy   how often its favourite went on to win
    calibration (if bins > 0)  for "my own chance": per band of predicted
               chance, the average prediction, how often I really won, and rows
    """
    net.eval()
    if encoder is None:
        encoder = next(e for e in (Encoder.version_of(v) for v in (1, 2, 3))
                       if e.size == net.features)
    sums = {"loss": 0.0, "accuracy": 0.0, "even_loss": 0.0, "armies_loss": 0.0,
            "armies_accuracy": 0.0}
    rows = 0
    said = np.zeros(max(bins, 1))
    won = np.zeros(max(bins, 1))
    count = np.zeros(max(bins, 1))
    for x, win, _ in data.batches(part, batch_size, validation=validation, shuffle=False,
                                  encoder=encoder, style_mask=style_mask, sources=sources):
        x_t, win_t = torch.from_numpy(x), torch.from_numpy(win)
        logp = torch.log_softmax(net(x_t), dim=1)
        winner = win_t.argmax(dim=1)
        alive = _alive(x_t)
        sums["loss"] += float(-(win_t * logp).sum())
        sums["accuracy"] += float((logp.argmax(dim=1) == winner).sum())
        sums["even_loss"] += float(torch.log(alive.sum(dim=1).float()).sum())
        share = _seats(x_t)[:, :, ARMY_SHARE].clamp_min(1e-6) * alive
        share = share / share.sum(dim=1, keepdim=True)
        sums["armies_loss"] += float(-(win_t * torch.log(share.clamp_min(1e-9))).sum())
        sums["armies_accuracy"] += float((share.argmax(dim=1) == winner).sum())
        if bins:
            mine = logp[:, 0].exp().numpy()
            band = np.minimum((mine * bins).astype(int), bins - 1)
            np.add.at(said, band, mine)
            np.add.at(won, band, win[:, 0])
            np.add.at(count, band, 1)
        rows += len(x)
    out = {name: total / max(1, rows) for name, total in sums.items()}
    out["rows"] = rows
    if bins:
        out["calibration"] = [
            {"predicted": float(said[i] / count[i]), "actual": float(won[i] / count[i]),
             "rows": int(count[i])}
            for i in range(bins) if count[i] > 0]
    return out
