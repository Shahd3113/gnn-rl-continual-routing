"""Run directories, seeding and provenance logging (working rule 4)."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import platform
import random
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
PACKAGES = ("numpy", "scipy", "networkx", "gymnasium", "pandas", "pyyaml", "torch", "torch_geometric",
            "scikit-learn", "lightgbm", "shap", "matplotlib")


def set_seeds(seed: int) -> None:
    """Seed Python, NumPy and (if installed) PyTorch. The simulator takes its own explicit seeds."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def git_commit() -> str:
    try:
        out = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True,
                                      stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain", "--", "src", "scripts", "configs"],
                                        text=True, stderr=subprocess.DEVNULL).strip()
        return out + ("-dirty" if dirty else "")
    except Exception:
        return "unavailable"


def code_hash() -> str:
    """SHA-256 over all source files; identifies the code even when git is unavailable."""
    h = hashlib.sha256()
    for p in sorted((ROOT / "src").rglob("*.py")) + sorted((ROOT / "scripts").glob("*.py")):
        h.update(p.relative_to(ROOT).as_posix().encode()); h.update(p.read_bytes())
    return h.hexdigest()[:16]


def package_versions() -> dict:
    out = {}
    for n in PACKAGES:
        try:
            out[n] = version(n)
        except PackageNotFoundError:
            out[n] = None
    return out


def hardware() -> dict:
    info = {"platform": platform.platform(), "python": platform.python_version(),
            "machine": platform.machine(), "cpu_count": os.cpu_count(), "gpu": None}
    try:
        import torch
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info


def load_config(path: Path, variant: str | None = None) -> dict:
    """Load a YAML config; ``variant`` (e.g. ``"smoke"``) overrides keys from the ``variants`` section."""
    cfg = yaml.safe_load(Path(path).read_text())
    variants = cfg.pop("variants", {}) or {}
    if variant:
        if variant not in variants:
            raise KeyError(f"variant {variant!r} not in {path}; available: {list(variants)}")
        cfg = _deep_update(cfg, variants[variant])
        cfg["variant"] = variant
    return cfg


def _deep_update(base: dict, upd: dict) -> dict:
    out = dict(base)
    for k, v in upd.items():
        out[k] = _deep_update(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def make_run_dir(experiment: str, cfg: dict, seed: int, results_root: Path | None = None) -> Path:
    """Create ``results/<experiment>/<run_id>/`` and write config.yaml and meta.json."""
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{stamp}_seed{seed}" + (f"_{cfg['variant']}" if cfg.get("variant") else "")
    d = (results_root or ROOT / "results") / experiment / run_id
    d.mkdir(parents=True, exist_ok=False)
    (d / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    meta = {"experiment": experiment, "run_id": run_id, "seed": seed,
            "utc_start": dt.datetime.now(dt.timezone.utc).isoformat(), "git_commit": git_commit(),
            "code_hash": code_hash(), "packages": package_versions(), "hardware": hardware()}
    (d / "meta.json").write_text(json.dumps(meta, indent=2))
    return d


def finish_run(run_dir: Path, extra: dict | None = None) -> None:
    """Record the end time (and anything else) in meta.json."""
    p = run_dir / "meta.json"
    meta = json.loads(p.read_text())
    meta["utc_end"] = dt.datetime.now(dt.timezone.utc).isoformat()
    if extra:
        meta.update(extra)
    p.write_text(json.dumps(meta, indent=2))
