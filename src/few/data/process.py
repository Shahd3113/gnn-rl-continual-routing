"""Turn raw downloads into processed, verified artefacts under ``data/processed``."""
from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path

import networkx as nx
import numpy as np

from few.data.sndlib import parse_native
from few.data.splits import chronological_split
from few.data.topology import (Topology, bfs_subgraph, load_sndlib_topology, load_zoo_topology,
                               read_as733_snapshot)

SNDLIB_TOPOS = {"abilene": "abilene.txt", "geant": "geant.txt", "germany50": "germany50.txt"}
TM_ARCHIVES = {
    "abilene": "directed-abilene-zhang-5min-over-6months-ALL-native",
    "geant": "directed-geant-uhlig-15min-over-4months-ALL-native",
    "germany50": "directed-germany50-DFN-aggregated-5min-over-1day-native",
}
_TS = re.compile(r"(\d{8})-(\d{4})\.txt$")


def _graph_stats(t: Topology) -> dict:
    g = t.to_networkx()
    deg = np.array([d for _, d in g.degree()])
    return {"nodes": t.n, "edges": t.m, "connected": nx.is_connected(g),
            "diameter": nx.diameter(g) if nx.is_connected(g) else None,
            "degree_min": int(deg.min()), "degree_mean": float(deg.mean()), "degree_max": int(deg.max()),
            "has_real_capacity": t.capacity is not None, "has_geography": t.lonlat is not None}


def process_topologies(extracted: Path, raw: Path, out_dir: Path, zoo_names: tuple[str, ...]) -> dict:
    """Write one JSON per topology and return verified statistics."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    net_dir = extracted / "sndlib-networks-native" / "sndlib-networks-native"
    for name, fn in SNDLIB_TOPOS.items():
        t = load_sndlib_topology(net_dir / fn, name)
        t.save(out_dir / f"{name}.json")
        stats[name] = _graph_stats(t)
    for zn in zoo_names:
        p = raw / "topologyzoo" / f"{zn}.graphml"
        if not p.exists():
            stats[zn.lower()] = {"error": f"missing {p}"}
            continue
        t = load_zoo_topology(p, zn.lower())
        t.save(out_dir / f"{zn.lower()}.json")
        stats[zn.lower()] = {**_graph_stats(t), "raw_nodes": t.provenance["raw_nodes"],
                             "raw_simple_edges": t.provenance["raw_simple_edges"]}
    return stats


def _fast_demands(path: Path) -> list[tuple[str, str, float]]:
    """Read only the DEMANDS section of an SNDlib file (faster than the full parser)."""
    out, on = [], False
    with open(path, encoding="latin-1") as f:
        for ln in f:
            s = ln.strip()
            if s.startswith("DEMANDS"):
                on = True
                continue
            if on:
                if s == ")":
                    break
                if not s or s.startswith("#"):
                    continue
                head, _, rest = s.partition(")")
                src, tgt = head.partition("(")[2].split()
                out.append((src, tgt, float(rest.split()[1])))
    return out


def process_traffic(extracted: Path, topo_dir: Path, out_dir: Path, name: str,
                    fractions=(0.70, 0.15, 0.15)) -> dict:
    """Stack all demand matrices of one network into ``tm[T, N, N]`` (source unit, Mbit/s).

    Node order follows the topology JSON. Files are sorted by their timestamp;
    the split is chronological (never random).
    """
    topo = Topology.load(topo_dir / f"{name}.json")
    idx = {v: i for i, v in enumerate(topo.nodes)}
    folder = extracted / TM_ARCHIVES[name] / TM_ARCHIVES[name]
    files = sorted(folder.glob("demandMatrix-*.txt"), key=lambda p: _TS.search(p.name).groups())
    times, tms, unknown = [], [], set()
    first = parse_native(files[0])
    for p in files:
        d8, hm = _TS.search(p.name).groups()
        times.append(dt.datetime.strptime(d8 + hm, "%Y%m%d%H%M"))
        m = np.zeros((topo.n, topo.n), dtype=np.float32)
        for s, t, v in _fast_demands(p):
            if s in idx and t in idx:
                m[idx[s], idx[t]] += v
            else:
                unknown.add(s if s not in idx else t)
        tms.append(m)
    tm = np.stack(tms)
    iso = np.array([t.isoformat() for t in times])
    steps = np.diff(np.array(times, dtype="datetime64[m]")).astype(int)
    split = chronological_split(len(times), fractions)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Matrices that are all zero are measurement gaps (seen in GEANT); they are kept
    # in time order but flagged so downstream code can skip them.
    valid = tm.sum(axis=(1, 2)) > 0
    np.savez_compressed(out_dir / f"{name}_tm.npz", tm=tm, timestamps=iso, nodes=np.array(topo.nodes),
                        valid=valid, train_idx=split["train"], val_idx=split["val"], test_idx=split["test"])
    nz = tm[tm > 0]
    return {"matrices": int(tm.shape[0]), "nodes": int(tm.shape[1]), "unit": first.meta.get("unit"),
            "first": iso[0], "last": iso[-1],
            "step_minutes_mode": int(np.bincount(steps).argmax()), "gaps_over_mode": int((steps > np.bincount(steps).argmax()).sum()),
            "max_gap_minutes": int(steps.max()), "nonzero_fraction": float((tm > 0).mean()),
            "nonzero_median": float(np.median(nz)) if nz.size else 0.0, "all_zero_matrices": int((tm.sum(axis=(1, 2)) == 0).sum()),
            "node_names_not_in_topology": sorted(unknown),
            "valid_per_split": {k: int(valid[v].sum()) for k, v in split.items()},
            "split_sizes": {k: int(len(v)) for k, v in split.items()},
            "split_boundaries": {k: [iso[v[0]], iso[v[-1]]] for k, v in split.items()}}


def process_as733(extracted: Path, out_dir: Path, seed_ranks=(10, 50, 100), n_target: int = 300,
                  max_degree: int = 100, fractions=(0.70, 0.15, 0.15)) -> dict:
    """Extract one BFS subgraph series per seed over all 733 daily snapshots.

    Seeds are chosen deterministically: nodes present in the first and last snapshot,
    ranked by degree in the first snapshot (rank 0 = highest degree).
    """
    files = sorted((extracted / "as-733").glob("as*.txt"))
    dates = [p.stem[2:] for p in files]
    g_first, g_last = read_as733_snapshot(files[0]), read_as733_snapshot(files[-1])
    common = set(g_first) & set(g_last)
    ranked = sorted(common, key=lambda v: (-g_first.degree(v), v))
    seeds = [int(ranked[r]) for r in seed_ranks]
    snaps = [read_as733_snapshot(p) for p in files]
    full_nodes = np.array([g.number_of_nodes() for g in snaps], dtype=float)
    # Some AS-733 days are anomalously small (known collection gaps). A day is flagged
    # if its full graph has < 50% of the nodes of its centred 15-day moving average.
    pad = np.pad(full_nodes, 7, mode="edge")
    moving = np.convolve(pad, np.ones(15) / 15, mode="valid")
    day_ok = full_nodes >= 0.5 * moving
    out_dir.mkdir(parents=True, exist_ok=True)
    split = chronological_split(len(files), fractions)
    summary = {"snapshots": len(files), "first": dates[0], "last": dates[-1],
               "full_graph_nodes_first_last": [g_first.number_of_nodes(), g_last.number_of_nodes()],
               "full_graph_edges_first_last": [g_first.number_of_edges(), g_last.number_of_edges()],
               "n_target": n_target, "max_degree": max_degree, "series": {}}
    for seed in seeds:
        edge_blocks, offsets, n_nodes, n_edges, diam, prev, jacc = [], [0], [], [], [], None, []
        for g in snaps:
            s = bfs_subgraph(g, seed, n_target, max_degree)
            e = np.array(sorted((min(a, b), max(a, b)) for a, b in s.edges()), dtype=np.int64).reshape(-1, 2)
            edge_blocks.append(e); offsets.append(offsets[-1] + len(e))
            n_nodes.append(s.number_of_nodes()); n_edges.append(s.number_of_edges())
            nodes = set(s.nodes())
            if prev is not None:
                jacc.append(len(nodes & prev) / max(1, len(nodes | prev)))
            prev = nodes
        sample = [bfs_subgraph(snaps[i], seed, n_target, max_degree) for i in (0, len(snaps) // 2, len(snaps) - 1)]
        diam = [nx.diameter(x) if x.number_of_nodes() > 1 else 0 for x in sample]
        valid = day_ok & (np.array(n_nodes) >= int(0.9 * n_target))
        np.savez_compressed(out_dir / f"as733_seed{seed}.npz", edges=np.concatenate(edge_blocks),
                            offsets=np.array(offsets), dates=np.array(dates), seed=seed, valid=valid,
                            full_graph_nodes=full_nodes.astype(np.int64),
                            train_idx=split["train"], val_idx=split["val"], test_idx=split["test"])
        summary["series"][str(seed)] = {
            "nodes_min_median_max": [int(np.min(n_nodes)), int(np.median(n_nodes)), int(np.max(n_nodes))],
            "edges_min_median_max": [int(np.min(n_edges)), int(np.median(n_edges)), int(np.max(n_edges))],
            "diameter_first_mid_last": diam,
            "daily_node_jaccard_mean": float(np.mean(jacc)), "daily_node_jaccard_min": float(np.min(jacc)),
            "seed_degree_first_snapshot": int(g_first.degree(seed)),
            "valid_days": int(valid.sum()), "invalid_dates": [dates[i] for i in np.where(~valid)[0]]}
    summary["anomalous_full_graph_days"] = [dates[i] for i in np.where(~day_ok)[0]]
    summary["split_sizes"] = {k: int(len(v)) for k, v in split.items()}
    return summary


def process_all(root: Path, zoo_names: tuple[str, ...]) -> dict:
    """Run every processing step and write ``data/manifests/processed_summary.json``."""
    extracted, raw, proc = root / "data/extracted", root / "data/raw", root / "data/processed"
    summary = {"utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    summary["topologies"] = process_topologies(extracted, raw, proc / "topologies", zoo_names)
    summary["traffic"] = {n: process_traffic(extracted, proc / "topologies", proc / "traffic", n) for n in TM_ARCHIVES}
    summary["as733"] = process_as733(extracted, proc / "as733")
    (root / "data/manifests").mkdir(parents=True, exist_ok=True)
    (root / "data/manifests/processed_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
