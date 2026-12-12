"""Cross-check: the fast queue model and the packet-level reference simulator agree on a toy network."""
from __future__ import annotations

import numpy as np

from few.env.network import arrival_rates
from few.env.queues import ArrivalStream, QueueState
from few.env.reference_sim import run_reference, static_paths


def test_reference_and_fast_queues_agree(ring6_inst):
    inst = ring6_inst
    alive = np.ones(inst.num_arcs, dtype=bool)
    lam, info = arrival_rates(inst, alive, 0.7)
    paths = static_paths(inst, alive)
    probe = [paths[(0, 2)], paths[(1, 4)]]
    ticks, warmup = 20_000, 500
    ref = run_reference(inst, info["scale"], probe, ticks, warmup, seed=1, probe_every=20)

    qs = QueueState(inst.capacity, inst.buffer)
    stream = ArrivalStream(lam, seed=2)
    qs.advance(stream.next(warmup))
    qsum = np.zeros(inst.num_arcs)
    for _ in range(ticks // 1000):
        for row in stream.next(1000):
            qs.advance(row[None, :])
            qsum += qs.q
    fast_q = qsum / ticks

    assert ref["drops"].sum() <= 10          # buffer 16: rare overflow is expected at load 0.7
    assert np.corrcoef(ref["mean_queue"], fast_q)[0, 1] > 0.95
    # Known bias of the independence (Kleinrock) approximation: traffic leaving an upstream
    # link is smoother than Poisson, so the fast model OVER-estimates downstream queues.
    # Measured on this toy at max-util 0.7: network mean +16%, worst arc about 2x
    # (small absolute values). We pin the direction and an upper bound on the size.
    assert 0.0 <= fast_q.mean() / ref["mean_queue"].mean() - 1 < 0.30
    assert (fast_q >= 0.8 * ref["mean_queue"] - 0.005).all()
    # weightless probes: delay is at least the static latency of the path
    for p, d in zip(probe, ref["probe_delays"]):
        assert len(d) > 0 and d.min() >= sum(int(inst.latency[a]) for a in p)
