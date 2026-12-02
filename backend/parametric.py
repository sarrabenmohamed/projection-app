"""Parametric UMAP: a neural network f(vector) -> 2D/3D position trained with
UMAP's loss on a fitted fuzzy graph (Sainburg, McInnes & Gentner 2021).

Unlike a plain UMAP fit, the result is a function, so unseen vectors (a new
language, a sentence's tokens) are placed with one forward pass and nothing
that is already placed moves. The price is that the function only knows what
it was trained on: in our measurements a language it never saw is mapped
smoothly but not faithfully (about as well as a linear map).

umap-learn's own ParametricUMAP needs TensorFlow, which this project does
not install (it did not even import next to PyTorch here), so this is a small
PyTorch re-implementation of the same idea. On 14 FLORES languages with a
held-out one it matched umap-learn's ParametricUMAP: neighbour overlap on the
unseen language 0.06-0.08 for both, about half the training time."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

MAX_LAYERS = 6
MAX_WIDTH = 4096
FINE_TUNE_STEPS = 1500
FINE_TUNE_KEEP_WEIGHT = 1.0
FINE_TUNE_LEARNING_RATE = 3e-4  # gentler than the first training, so old points are not shaken loose
LOSS_CURVE_POINTS = 60
_EPSILON = 1e-4  # keeps log() and the distance power finite


def _torch():
    try:
        import torch
    except ImportError as e:
        raise ValueError("Parametric UMAP needs PyTorch (pip install torch)") from e
    return torch


@dataclass(frozen=True)
class NetworkSettings:
    """What defines the network and how it is trained (`key` is what a kept
    network must match to answer a request)."""
    hidden: tuple = (256, 256)
    steps: int = 4000
    learning_rate: float = 1e-3
    batch_size: int = 512

    @property
    def key(self) -> tuple:
        return (self.hidden, self.steps, self.learning_rate, self.batch_size)

    @property
    def hidden_text(self) -> str:
        return ",".join(str(h) for h in self.hidden)

    @classmethod
    def parse(
        cls, hidden: Optional[str] = None, steps: Optional[int] = None, learning_rate: Optional[float] = None,
        batch_size: Optional[int] = None,
    ) -> "NetworkSettings":
        """Settings from user input; anything left out takes its default.
        `hidden` is comma-separated layer widths, e.g. "256,256"; empty is a
        linear map. Raises ValueError for anything out of range."""
        defaults = cls()
        widths = defaults.hidden
        if hidden is not None:
            try:
                widths = tuple(int(part) for part in hidden.replace(" ", "").split(",") if part)
            except ValueError:
                raise ValueError(f'hidden layers must be comma-separated whole numbers like "256,256", got {hidden!r}') from None
            if len(widths) > MAX_LAYERS:
                raise ValueError(f"at most {MAX_LAYERS} hidden layers")
            if any(not 1 <= w <= MAX_WIDTH for w in widths):
                raise ValueError(f"hidden layer widths must be between 1 and {MAX_WIDTH}")
        return cls(
            hidden=widths,
            steps=defaults.steps if steps is None else steps,
            learning_rate=defaults.learning_rate if learning_rate is None else learning_rate,
            batch_size=defaults.batch_size if batch_size is None else batch_size,
        )


class ParametricNetwork:
    """Trains on construction; `transform` then maps any vectors of the same
    dimension. `training` describes the training run."""

    def __init__(self, vectors: np.ndarray, n_components: int, settings: NetworkSettings, graph, a: float, b: float, seed: int = 0):
        torch = _torch()
        vectors = np.asarray(vectors, dtype=np.float32)
        self.n_components = n_components
        self.settings = settings
        self._mean = vectors.mean(axis=0)
        self._std = vectors.std(axis=0) + 1e-6
        self._seed = seed
        self._rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self._net = _build(vectors.shape[1], settings.hidden, n_components)
        self.n_parameters = sum(p.numel() for p in self._net.parameters())
        self.training: dict = {}
        self._train(vectors, graph, a, b, settings.steps, settings.learning_rate, kind="trained")

    def fine_tune(
        self, vectors: np.ndarray, graph, a: float, b: float, keep: np.ndarray, keep_positions: np.ndarray,
        steps: int = FINE_TUNE_STEPS, keep_weight: float = FINE_TUNE_KEEP_WEIGHT,
    ) -> None:
        """Continues training the same weights on the neighbour graph of
        `vectors` (old and new points together). `keep` are the rows of `vectors`
        that were already placed, at `keep_positions`; a penalty of `keep_weight`
        times their squared displacement stops the new training from moving them."""
        torch = _torch()
        self._train(
            np.asarray(vectors, dtype=np.float32), graph, a, b, steps, FINE_TUNE_LEARNING_RATE, kind="fine-tuned",
            keep=(torch.from_numpy(np.asarray(keep)).long(), torch.from_numpy(np.asarray(keep_positions, dtype=np.float32)), keep_weight),
        )

    def transform(self, vectors: np.ndarray) -> np.ndarray:
        torch = _torch()
        vectors = np.asarray(vectors, dtype=np.float32)
        self._net.eval()
        out = []
        with torch.no_grad():
            for start in range(0, len(vectors), 4096):
                out.append(self._net(self._input(vectors[start:start + 4096])).numpy())
        return np.concatenate(out) if out else np.zeros((0, self.n_components), dtype=np.float32)

    def _input(self, vectors: np.ndarray):
        torch = _torch()
        return torch.from_numpy(((vectors - self._mean) / self._std).astype(np.float32))

    def _train(self, vectors: np.ndarray, graph, a: float, b: float, steps: int, learning_rate: float, kind: str, keep=None) -> None:
        torch = _torch()
        graph = graph.tocoo()
        if graph.nnz == 0:
            raise ValueError("the neighbour graph has no edges, so there is nothing to train on")
        heads, tails = graph.row, graph.col
        cdf = np.cumsum(graph.data / graph.data.sum())
        batch, negatives, n = self.settings.batch_size, 5, len(vectors)
        X = self._input(vectors)
        optimiser = torch.optim.AdamW(self._net.parameters(), lr=learning_rate)
        log_every = -(-steps // LOSS_CURVE_POINTS)
        losses, running = [], []
        started = time.time()
        self._net.train()

        def similarity(squared_distance):  # UMAP's low-dimensional membership curve
            return 1.0 / (1.0 + a * (squared_distance + _EPSILON).pow(b))

        for step in range(steps):
            edges = np.minimum(np.searchsorted(cdf, self._rng.random(batch)), graph.nnz - 1)
            head, tail = torch.from_numpy(heads[edges]).long(), torch.from_numpy(tails[edges]).long()
            random_rows = torch.from_numpy(self._rng.integers(0, n, batch * negatives)).long()
            y = self._net(torch.cat([X[head], X[tail], X[random_rows]]))
            y_head, y_tail, y_random = y[:batch], y[batch:2 * batch], y[2 * batch:]
            attraction = -torch.log(similarity(((y_head - y_tail) ** 2).sum(1)).clamp_min(_EPSILON)).mean()
            repulsion = -torch.log((1 - similarity(((y_head.repeat_interleave(negatives, 0) - y_random) ** 2).sum(1))).clamp_min(_EPSILON)).mean()
            loss = attraction + repulsion
            if keep is not None:
                rows, positions, weight = keep
                chosen = torch.from_numpy(self._rng.integers(0, len(rows), batch)).long()
                loss = loss + weight * ((self._net(X[rows[chosen]]) - positions[chosen]) ** 2).sum(1).mean()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            running.append(float(loss.detach()))
            if (step + 1) % log_every == 0:
                losses.append(round(float(np.mean(running)), 4))
                running = []
        self._net.eval()
        self.training = {
            "kind": kind, "steps": steps, "seconds": round(time.time() - started, 2),
            "final_loss": losses[-1] if losses else None, "losses": losses,
            "n_parameters": self.n_parameters, "hidden": self.settings.hidden_text,
        }


def _build(n_inputs: int, hidden: tuple, n_outputs: int):
    torch = _torch()
    layers, width = [], n_inputs
    for h in hidden:
        layers += [torch.nn.Linear(width, h), torch.nn.ReLU()]
        width = h
    return torch.nn.Sequential(*layers, torch.nn.Linear(width, n_outputs))
