"""Placebo references and fully-observed (small-matrix) validity test.

See EXPERIMENT_PLAN_placebo.md. Pure functions; no model training.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

PLACEBO_SEED = 20261209


def make_placebo(emb_path: Path, kind: str, out_path: Path, seed: int = PLACEBO_SEED) -> Path:
    """Write a placebo embedding with the same shape as emb_path.

    perm:  rows of the real embedding permuted across items (same marginal geometry and ties,
           item-to-vector mapping destroyed).
    gauss: i.i.d. standard normal vectors (no structure at all).
    """
    emb = np.load(emb_path).astype(np.float32)
    rng = np.random.default_rng(seed)
    if kind == "perm":
        out = emb[rng.permutation(emb.shape[0])]
    elif kind == "gauss":
        out = rng.standard_normal(emb.shape).astype(np.float32)
    else:
        raise ValueError(kind)
    np.save(out_path, out)
    return Path(out_path)


def _auc(sp: np.ndarray, sn: np.ndarray) -> float:
    return float((sp[:, None] > sn[None, :]).mean() + 0.5 * (sp[:, None] == sn[None, :]).mean())


def _boot(a: np.ndarray, rng, n_boot: int):
    b = np.array([a[rng.integers(0, len(a), len(a))].mean() for _ in range(n_boot)])
    return [float(np.quantile(b, .025)), float(np.quantile(b, .975))]


def small_matrix_pairs(processed_dir: Path, small_matrix: Path, hi: float = 2.0, lo: float = 0.5,
                       seen: Optional[Dict[int, set]] = None) -> Dict[int, Dict[str, list]]:
    """Per user: processed item ids with watch_ratio >= hi (liked) and < lo (rejected) in the
    fully observed small matrix, excluding items in the user's training history."""
    p = Path(processed_dir)
    users = pd.read_csv(p / "users.csv")[["user_id", "user_raw"]]
    items = pd.read_csv(p / "items.csv")[["item_id", "item_raw"]]
    raw = pd.read_csv(small_matrix, usecols=["user_id", "video_id", "watch_ratio"])
    raw = raw.rename(columns={"user_id": "user_raw", "video_id": "item_raw"})
    raw = raw.groupby(["user_raw", "item_raw"], as_index=False)["watch_ratio"].max()
    j = raw.merge(users, on="user_raw").merge(items, on="item_raw")
    seen = seen or {}
    out = {}
    for u, g in j.groupby("user_id"):
        s = seen.get(int(u), set())
        pos = [int(i) for i in g.loc[g.watch_ratio >= hi, "item_id"] if int(i) not in s]
        neg = [int(i) for i in g.loc[g.watch_ratio < lo, "item_id"] if int(i) not in s]
        if pos and neg:
            out[int(u)] = {"pos": pos, "neg": neg}
    return out


def small_matrix_auc(sem, pairs: Dict[int, Dict[str, list]], counts: Optional[Dict[int, int]] = None,
                     seed: int = PLACEBO_SEED, n_boot: int = 2000) -> Dict:
    """Per-user AUC of history similarity (state3) for liked vs rejected items; with counts, the same
    AUC for log-popularity (exposure-free confound check)."""
    rng = np.random.default_rng(seed)
    a, ap = [], []
    for u, d in pairs.items():
        sp = sem.ref(u, d["pos"]); sn = sem.ref(u, d["neg"])
        if not sp or not sn:
            continue
        a.append(_auc(np.array(list(sp.values())), np.array(list(sn.values()))))
        if counts is not None:
            lp = lambda xs: np.log1p(np.array([counts.get(int(i), 0) for i in xs], dtype=float))  # noqa: E731
            ap.append(_auc(lp(d["pos"]), lp(d["neg"])))
    a = np.asarray(a)
    out = {"auc": float(a.mean()), "ci": _boot(a, rng, n_boot), "n_users": int(len(a)),
           "n_pos": int(sum(len(d["pos"]) for d in pairs.values())),
           "n_neg": int(sum(len(d["neg"]) for d in pairs.values()))}
    if ap:
        ap = np.asarray(ap)
        out["pop_auc"] = float(ap.mean()); out["pop_ci"] = _boot(ap, rng, n_boot)
    return out


def decision(placebo: pd.DataFrame, real: pd.DataFrame, measures=("own", "c_b", "r_tau")) -> Dict:
    """Pre-registered rule (EXPERIMENT_PLAN_placebo.md). Inputs: contrast tables with columns
    contrast, measure, effect, ci_low, ci_high for PU - G-conf and PU - G-acc."""
    rows = []
    for _, r in placebo[placebo.measure.isin(measures)].iterrows():
        m = real[(real.contrast == r.contrast) & (real.measure == r.measure)]
        if not len(m):
            continue
        e_real = float(m.effect.iloc[0])
        ratio = float(r.effect / e_real) if e_real != 0 else float("nan")
        excl0 = bool(r.ci_high < 0 or r.ci_low > 0)
        rows.append({"contrast": r.contrast, "measure": r.measure, "placebo": float(r.effect),
                     "real": e_real, "ratio": ratio, "placebo_excludes_0": excl0})
    t = pd.DataFrame(rows)
    real_neg = t[t.real < 0]
    if not len(real_neg):
        verdict = "not applicable"
    elif (real_neg.ratio >= 0.75).all() and real_neg.placebo_excludes_0.all():
        verdict = "reference-agnostic"
    elif ((real_neg.ratio < 0.25) | ~real_neg.placebo_excludes_0).all():
        verdict = "reference-dependent"
    else:
        verdict = "mixed"
    return {"verdict": verdict, "table": t.to_dict(orient="records")}
