"""Vectorised per-arc FIFO queues driven by Poisson background arrivals.

Model (one tick, all arcs at once):
    q <- min(B, max(0, q + A - c)),   A ~ Poisson(lambda)
Arrivals that do not fit in the buffer are counted as background drops.

This treats every arc as an independent discrete-time queue fed by Poisson
arrivals whose rate is the background load routed over that arc (Kleinrock's
independence approximation). It is validated against the closed-form M/D/1
queue (single link) and against an explicit packet-level reference simulator
(``few.env.reference_sim``) in ``scripts/validate_sim.py``.
"""
from __future__ import annotations

import numpy as np


class ArrivalStream:
    """Background arrivals generated in fixed-size chunks of ticks.

    Arrivals at tick t depend only on the seed and t, never on how many ticks a
    caller consumes at once. This is what makes common random numbers hold across
    policies whose packets take different hop times.
    """

    def __init__(self, rates: np.ndarray, seed: int | np.random.SeedSequence, chunk: int = 256):
        self.rates = np.asarray(rates, dtype=float)
        self.rng = np.random.default_rng(seed)
        self.chunk = chunk
        self._buf = np.empty((0, self.rates.size), dtype=np.int64)
        self._pos = 0
        self.tick = 0

    def next(self, k: int) -> np.ndarray:
        """Return arrivals for the next ``k`` ticks as an int array [k, A]."""
        out = []
        while k > 0:
            if self._pos >= self._buf.shape[0]:
                self._buf = self.rng.poisson(self.rates, size=(self.chunk, self.rates.size))
                self._pos = 0
            take = min(k, self._buf.shape[0] - self._pos)
            out.append(self._buf[self._pos:self._pos + take])
            self._pos += take
            k -= take
            self.tick += take
        return np.concatenate(out) if len(out) > 1 else out[0]


class QueueState:
    """Queue lengths of all arcs plus running statistics."""

    def __init__(self, capacity: np.ndarray, buffer: np.ndarray, util_window: int = 50):
        self.c = np.asarray(capacity, dtype=np.int64)
        self.B = np.asarray(buffer, dtype=np.int64)
        self.q = np.zeros_like(self.c)
        self.drops = np.zeros_like(self.c)
        self.served = np.zeros_like(self.c)
        self.ticks = 0
        self.alpha = 2.0 / (util_window + 1.0)  # EMA weight equivalent to a window of util_window ticks
        self.util_ema = np.zeros(self.c.shape, dtype=float)

    def reset(self) -> None:
        self.q[:] = 0
        self.drops[:] = 0
        self.served[:] = 0
        self.ticks = 0
        self.util_ema[:] = 0.0

    def advance(self, arrivals: np.ndarray, alive: np.ndarray | None = None) -> None:
        """Apply ``arrivals`` [k, A] tick by tick."""
        for a in arrivals:
            x = self.q + a
            s = np.minimum(x, self.c)
            x = x - s
            over = np.maximum(x - self.B, 0)
            self.q = x - over
            self.drops += over
            self.served += s
            self.util_ema += self.alpha * (s / self.c - self.util_ema)
            self.ticks += 1
        if alive is not None:
            self.q[~alive] = 0

    def mean_util(self, alive: np.ndarray | None = None) -> float:
        """Mean over (alive) arcs of the EMA link utilisation."""
        u = self.util_ema if alive is None else self.util_ema[alive]
        return float(u.mean()) if u.size else 0.0


def hop_ticks(q: int, a: int, c: int, latency: int) -> int:
    """Ticks from reaching a link to reaching the next node.

    Timing rule (shared with the reference simulator): a packet that reaches a link
    during tick t joins behind the ``q`` packets left at the end of tick t-1 and
    behind the ``a`` arrivals of tick t. It is served in tick t + (q + a) // c and
    arrives at the next node ``latency`` ticks later (``latency`` >= 1).
    The packet's own service slot is ignored (one packet in a background stream).
    """
    return (q + a) // c + latency
