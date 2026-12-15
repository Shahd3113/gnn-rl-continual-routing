"""E5: the FEW predictor, its baselines and the evaluation protocols (proposal §8, §9 E5).

A row is one shift event seen from one history: (family, event_id, h). Labels are averaged over the
label seeds for each action. Features are measured on the pre-update policy only (feature seed block),
so nothing in a row depends on the adapted policy.

Protocols (each yields out-of-fold predictions for every test row):

* ``loto``      leave one topology family out (main protocol);
* ``lotype``    leave one shift type out (S1, S2, S3, natural);
* ``temporal``  natural events: train on everything except the later half of each family's natural
                events (in time order), test on that later half;
* ``history``   train on h = 1, test on h > 1.

Models: ridge regression (imputed, scaled, RidgeCV) and a small LightGBM with fixed
hyper-parameters; ``mean`` predicts the training-fold mean.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable, Iterator

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

KEY = ["family", "event_id", "h"]
GROUPS = {"d": "descriptors", "b": "behaviour", "r": "representation", "g": "gradient", "v": "value",
          "p": "probe"}
LABELS = ["y_G", "y_F"]
INTERVAL_LEVELS = (0.5, 0.8, 0.9)


# ----------------------------------------------------------------------------------------- data
def build_dataset(events: pd.DataFrame, features: pd.DataFrame, labels: pd.DataFrame, action: str) -> pd.DataFrame:
    """Seed-mean labels for one action, joined with the event table and the pre-update features."""
    lab = labels[labels["action"] == action]
    agg = lab.groupby(KEY).agg(y_G=("y_G", "mean"), y_F=("y_F", "mean"), c=("c", "mean"),
                               n_seeds=("seed", "nunique")).reset_index()
    ev = events[["event_id", "family", "kind", "shift", "bin", "order"]]
    out = agg.merge(ev, on=["family", "event_id"], how="left").merge(features, on=KEY, how="inner")
    out["shift_type"] = np.where(is_natural(out), "natural", out["shift"])
    return out.sort_values(KEY).reset_index(drop=True)


def is_natural(df: pd.DataFrame) -> pd.Series:
    """Natural traffic-matrix events (kind ``natural_tm``)."""
    return df["kind"].astype(str).str.startswith("natural")


def feature_columns(df: pd.DataFrame, prefixes: tuple[str, ...]) -> list[str]:
    """Feature columns whose group prefix is in ``prefixes`` (the per-regime drift columns are excluded)."""
    return [c for c in df.columns if "_" in c and c.split("_", 1)[0] in prefixes and not c.startswith("drift_")
            and c not in ("y_G", "y_F")]


def feature_sets(df: pd.DataFrame) -> dict[str, list[str]]:
    """The FEW feature tiers, the baselines and the H5 nested sets; every set also gets ``h`` as context."""
    zs = [c for c in df.columns if c.startswith("b_zs_")]
    desc = feature_columns(df, ("d",))
    gr = feature_columns(df, ("g", "r"))
    sets = {
        "few_zero_update": feature_columns(df, ("d", "b", "r", "g", "v")),
        "few_probe": feature_columns(df, ("d", "b", "r", "g", "v", "p")),
        "zero_shot": zs,
        "descriptors": desc,
        "M_only": ["d_M_cur"],
        "zero_shot+grad+rep": zs + gr,
        "descriptors+grad+rep": desc + gr,
    }
    return {k: v + ["h"] for k, v in sets.items()}


# ----------------------------------------------------------------------------------------- models
def make_model(kind: str, seed: int = 0):
    """``ridge`` | ``lgbm`` | ``mean``. Fixed hyper-parameters: no tuning on test families."""
    if kind == "ridge":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             RidgeCV(alphas=np.logspace(-3, 3, 13)))
    if kind == "lgbm":
        import lightgbm as lgb
        return lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=7, min_child_samples=5,
                                 subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                                 random_state=seed, n_jobs=1, verbose=-1, deterministic=True,
                                 force_col_wise=True)
    if kind == "mean":
        return _MeanModel()
    raise ValueError(kind)


class _MeanModel:
    def fit(self, X, y):
        self.m = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.m)


# ----------------------------------------------------------------------------------------- protocols
@dataclass
class Fold:
    name: str
    train: np.ndarray
    test: np.ndarray


def protocol_folds(df: pd.DataFrame, protocol: str) -> list[Fold]:
    """Train/test row indices for a protocol. Folds with an empty side are dropped."""
    idx = np.arange(len(df))
    folds: list[Fold] = []
    if protocol == "loto":
        for f in sorted(df["family"].unique()):
            m = (df["family"] == f).values
            folds.append(Fold(f, idx[~m], idx[m]))
    elif protocol == "lotype":
        for t in sorted(df["shift_type"].dropna().unique()):
            m = (df["shift_type"] == t).values
            folds.append(Fold(t, idx[~m], idx[m]))
    elif protocol == "temporal":
        nat = df[is_natural(df)]
        late = np.zeros(len(df), bool)
        for f, g in nat.groupby("family"):
            orders = np.sort(g["order"].unique())
            if len(orders) < 2:
                continue
            cut = orders[len(orders) // 2]
            late |= ((df["family"] == f) & is_natural(df) & (df["order"] >= cut)).values
        folds.append(Fold("late_natural", idx[~late], idx[late]))
    elif protocol == "history":
        m1 = (df["h"] == 1).values
        folds.append(Fold("h1->h>1", idx[m1], idx[~m1]))
    else:
        raise ValueError(protocol)
    return [f for f in folds if len(f.train) >= 5 and len(f.test) >= 1]


def oof_predict(df: pd.DataFrame, cols: list[str], label: str, model: str, folds: list[Fold],
                seed: int = 0, interval_levels=INTERVAL_LEVELS, inner_splits: int = 5) -> pd.DataFrame:
    """Out-of-fold predictions plus split-conformal-style intervals.

    Interval half-widths are quantiles of |residual| from an inner K-fold inside the training fold only,
    so the test fold never informs its own interval.
    """
    rows = []
    X = df[cols].to_numpy(float)
    y = df[label].to_numpy(float)
    for fold in folds:
        tr, te = fold.train, fold.test
        m = make_model(model, seed).fit(X[tr], y[tr])
        pred = m.predict(X[te])
        res = []
        if len(tr) >= 2 * inner_splits:
            for itr, ite in KFold(inner_splits, shuffle=True, random_state=seed).split(tr):
                mi = make_model(model, seed).fit(X[tr[itr]], y[tr[itr]])
                res.append(np.abs(y[tr[ite]] - mi.predict(X[tr[ite]])))
        res = np.concatenate(res) if res else np.abs(y[tr] - m.predict(X[tr]))
        q = {a: float(np.quantile(res, a)) for a in interval_levels}
        for i, p in zip(te, pred):
            r = {"row": int(i), "fold": fold.name, "y": y[i], "pred": float(p)}
            for a in interval_levels:
                r[f"covered_{int(a * 100)}"] = bool(abs(y[i] - p) <= q[a])
            rows.append(r)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------- metrics
def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(spearmanr(a, b).statistic)


def score(oof: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    """Spearman (bootstrap CI over rows), R², MAE and interval ECE of pooled OOF predictions."""
    y, p = oof["y"].to_numpy(), oof["pred"].to_numpy()
    rng = np.random.default_rng(seed)
    boots = [_spearman(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n_boot))]
    boots = [b for b in boots if np.isfinite(b)]
    cov = {a: float(oof[f"covered_{int(a * 100)}"].mean()) for a in INTERVAL_LEVELS
           if f"covered_{int(a * 100)}" in oof}
    per_fold = [_spearman(g["y"].to_numpy(), g["pred"].to_numpy()) for _, g in oof.groupby("fold")]
    return {"n": int(len(y)), "spearman": _spearman(y, p),
            "spearman_lo": float(np.percentile(boots, 2.5)) if boots else np.nan,
            "spearman_hi": float(np.percentile(boots, 97.5)) if boots else np.nan,
            "spearman_fold_mean": float(np.nanmean(per_fold)) if np.isfinite(per_fold).any() else np.nan,
            "r2": float(r2_score(y, p)) if len(y) > 1 else np.nan, "mae": float(mean_absolute_error(y, p)),
            **{f"coverage_{int(a * 100)}": v for a, v in cov.items()},
            "interval_ece": float(np.mean([abs(v - a) for a, v in cov.items()])) if cov else np.nan}


def paired_bootstrap(oof_a: pd.DataFrame, oof_b: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    """Spearman(A) − Spearman(B) on the same test rows; CI and one-sided p (P[diff ≤ 0])."""
    a = oof_a.set_index("row").sort_index()
    b = oof_b.set_index("row").loc[a.index]
    y, pa, pb = a["y"].to_numpy(), a["pred"].to_numpy(), b["pred"].to_numpy()
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        v = _spearman(y[i], pa[i]) - _spearman(y[i], pb[i])
        if np.isfinite(v):
            d.append(v)
    d = np.asarray(d)
    return {"diff": _spearman(y, pa) - _spearman(y, pb),
            "lo": float(np.percentile(d, 2.5)) if d.size else np.nan,
            "hi": float(np.percentile(d, 97.5)) if d.size else np.nan,
            "p_one_sided": float((d <= 0).mean()) if d.size else np.nan}


# ----------------------------------------------------------------------------------------- decisions
def utility(y_G, y_F, c, lam_F: float, lam_c: float, c_ref: float):
    """U(a) = y_G − λ_F·y_F − λ_c·c/c_ref; keep has U = 0."""
    return np.asarray(y_G) - lam_F * np.asarray(y_F) - lam_c * np.asarray(c) / c_ref


def action_choice(table: pd.DataFrame, lam_F: float, lam_c: float, c_ref: float,
                  true_cols=("y_G", "y_F"), pred_cols=("pred_G", "pred_F")) -> dict:
    """Oracle vs predicted best action among keep / adapt / retrain for one (λ_F, λ_c).

    ``table`` has one row per (event, action) with true and predicted labels and cost ``c``.
    Returns accuracy and mean regret (true utility of the oracle choice minus that of the predicted one).
    """
    acc, regret, n = 0, 0.0, 0
    for _, g in table.groupby(KEY):
        u_true = {"keep": 0.0}
        u_pred = {"keep": 0.0}
        for _, r in g.iterrows():
            u_true[r["action"]] = float(utility(r[true_cols[0]], r[true_cols[1]], r["c"], lam_F, lam_c, c_ref))
            u_pred[r["action"]] = float(utility(r[pred_cols[0]], r[pred_cols[1]], r["c"], lam_F, lam_c, c_ref))
        best = max(u_true, key=u_true.get)
        pick = max(u_pred, key=u_pred.get)
        acc += best == pick
        regret += u_true[best] - u_true[pick]
        n += 1
    return {"n_events": n, "accuracy": acc / n if n else np.nan, "regret": regret / n if n else np.nan}


# ----------------------------------------------------------------------------------------- SHAP
def shap_importance(df: pd.DataFrame, cols: list[str], label: str, seed: int = 0) -> pd.DataFrame:
    """Mean |SHAP| per feature (and its group) of an LGBM fit on all rows (descriptive, not a test)."""
    import shap
    X = df[cols].astype(float)
    m = make_model("lgbm", seed).fit(X, df[label].to_numpy(float))
    sv = shap.TreeExplainer(m).shap_values(X)
    imp = pd.DataFrame({"feature": cols, "mean_abs_shap": np.abs(sv).mean(0)})
    imp["group"] = [GROUPS.get(c.split("_", 1)[0], "context") for c in cols]
    return imp.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def iter_grid(lams_F: list[float], lams_c: list[float]) -> Iterator[tuple[float, float]]:
    for a in lams_F:
        for b in lams_c:
            yield a, b


def run_e5(df: pd.DataFrame, label: str, protocols: list[str], models: list[str],
           sets: dict[str, list[str]], seed: int = 0, n_boot: int = 2000,
           log: Callable[[str], None] = print) -> tuple[pd.DataFrame, dict]:
    """All (protocol, feature set, model) scores for one label; returns the table and the OOF frames."""
    rows, oofs = [], {}
    for proto in protocols:
        folds = protocol_folds(df, proto)
        if not folds:
            log(f"  {label} {proto}: no usable folds")
            continue
        for sname, cols in sets.items():
            cols = [c for c in cols if c in df and df[c].notna().any()]
            for model in (["mean"] if sname == "mean" else models):
                oof = oof_predict(df, cols, label, model, folds, seed)
                oofs[(proto, sname, model)] = oof
                rows.append({"label": label, "protocol": proto, "feature_set": sname, "model": model,
                             "n_features": len(cols), "n_folds": len(folds),
                             **score(oof, n_boot, seed)})
    return pd.DataFrame(rows), oofs
