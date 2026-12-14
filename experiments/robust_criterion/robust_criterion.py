"""Shared-criterion gate, category calibration and reference re-runs (EXPERIMENT_PLAN_robust_criterion.md).

Per user and per alpha on the fine grid the grids hold: NDCG@10, own-score conflict (Definition 1 with
the mixed scores), C_q, C_b, R_tau, closeness and Steck-style category miscalibration KL(p_u || q~_L).
The gate of Eq. (2) is applied with any of these criteria ('own', 'c_b', 'r_tau').
Own-score fields are computed exactly as dense_reference.build_dense_grids (checked in tests).
"""
from __future__ import annotations

import math
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from rga.data.processed import load_processed, popularity_from_train, seen_items_from_train
from rga.eval.metrics import ndcg_at_k, recall_at_k
from rga.eval.semantic import semantic_conflict

import gate_variants as gv
import dense_reference as dr
import common_score as cs

K = dr.K
FG = gv.FINE_GRID
CRITS = ("own", "c_b", "r_tau")
MEASURES = ("own", "c_q", "c_b", "r_tau", "kl")
BETA = 0.01
_nan = lambda: np.full(len(FG), np.nan)  # noqa: E731
_zero = lambda: np.full(len(FG), 0.0)  # noqa: E731


# ---------------------------------------------------------------------------
# Category calibration
# ---------------------------------------------------------------------------

def history_distributions(train: pd.DataFrame, cat_of: Dict[int, str]) -> Dict[int, Dict[str, float]]:
    out = {}
    for u, g in train.groupby("user_id"):
        cats = [cat_of[i] for i in set(int(x) for x in g["item_id"]) if i in cat_of]
        if cats:
            s = pd.Series(cats).value_counts(normalize=True)
            out[int(u)] = {str(k): float(v) for k, v in s.items()}
    return out


def calibration_kl(ranked: Sequence[int], p: Optional[Dict[str, float]], cat_of: Dict[int, str],
                   beta: float = BETA) -> float:
    """KL(p || (1-beta) q + beta p) with q the list's category distribution (Steck 2018)."""
    if not p:
        return float("nan")
    cats = [cat_of[int(i)] for i in ranked if int(i) in cat_of]
    if not cats:
        return float("nan")
    q = pd.Series(cats).value_counts(normalize=True).to_dict()
    kl = 0.0
    for c, pc in p.items():
        qt = (1.0 - beta) * float(q.get(c, 0.0)) + beta * pc
        kl += pc * math.log(pc / qt)
    return float(kl)


# ---------------------------------------------------------------------------
# Grids
# ---------------------------------------------------------------------------

@dataclass
class RGrid:
    user_id: int
    has_candidates: bool
    gate_reference: bool
    relevant_n: int = 0
    ndcg: np.ndarray = field(default_factory=_zero)
    recall: np.ndarray = field(default_factory=_zero)
    own: np.ndarray = field(default_factory=_nan)
    c_q: np.ndarray = field(default_factory=_nan)
    c_b: np.ndarray = field(default_factory=_nan)
    r_tau: np.ndarray = field(default_factory=_nan)
    s_abs: np.ndarray = field(default_factory=_nan)
    kl: np.ndarray = field(default_factory=_nan)
    bc_own: float = float("nan")
    bc_c_q: float = float("nan")
    bc_c_b: float = float("nan")
    bc_r_tau: float = float("nan")
    bc_kl: float = float("nan")
    # semantic re-ranker sweep (descriptive)
    cal_ndcg: np.ndarray = field(default_factory=_zero)
    cal_kl: np.ndarray = field(default_factory=_nan)
    cal_r_tau: np.ndarray = field(default_factory=_nan)
    cal_c_b: np.ndarray = field(default_factory=_nan)


def build_grids(model, processed_dir: Path, candidates: Dict[int, Dict], split: str, sem: dr.Semantics,
                cat_of: Optional[Dict[int, str]] = None, p_hist: Optional[Dict[int, Dict[str, float]]] = None,
                with_cal: bool = False) -> Dict[int, RGrid]:
    _, _, _, train, val, test = load_processed(processed_dir)
    seen = seen_items_from_train(train)
    pop = popularity_from_train(train).to_dict()
    frame = {"val": val, "test": test}[split]
    positives = {int(u): set(int(i) for i in g["item_id"].tolist()) for u, g in frame.groupby("user_id")}
    use_kl = cat_of is not None and p_hist is not None
    out: Dict[int, RGrid] = {}
    for u, relevant in positives.items():
        rec = candidates.get(int(u))
        if not rec or not rec.get("items"):
            if split == "test":
                out[u] = RGrid(u, has_candidates=False, gate_reference=False)
            continue
        items = rec["items"]
        ctx = gv._context(rec, pop)
        user_seen = seen.get(int(u), set())
        iql_scores = model.iql_model.score_candidates(int(u), items, user_seen, candidate_context=ctx)
        bc_scores = model.behavior_model.score_candidates(int(u), items, user_seen, candidate_context=ctx)
        eligible = sorted(set(int(i) for i in iql_scores) | set(int(i) for i in bc_scores))
        if not eligible:
            out[u] = RGrid(u, has_candidates=False, gate_reference=False)
            continue
        iql_norm = gv._normalize({i: float(iql_scores.get(i, 0.0)) for i in eligible})
        bc_norm = gv._normalize({i: float(bc_scores.get(i, 0.0)) for i in eligible})
        q_full = {i: float(iql_norm.get(i, 0.0)) for i in eligible}
        b_full = {i: float(bc_norm.get(i, 0.0)) for i in eligible}
        ref = sem.ref(int(u), eligible, "state3")
        p = p_hist.get(int(u)) if use_kl else None
        g = RGrid(u, has_candidates=True, gate_reference=bool(ref))
        g.relevant_n = len(relevant)
        bc_ranked = gv._rank(bc_norm)
        if use_kl:
            g.bc_kl = calibration_kl(bc_ranked, p, cat_of)
        if ref:
            g.bc_own = float(semantic_conflict(bc_ranked, bc_norm, ref)[0])
            m = cs.common_measures(bc_ranked, q_full, b_full, ref)
            g.bc_c_q, g.bc_c_b, g.bc_r_tau = m["c_q"], m["c_b"], m["r_tau"]
            a_hat = gv._normalize({i: float(ref.get(i, 0.0)) for i in eligible})
        for j, alpha in enumerate(FG):
            mixed = {int(i): float(alpha) * float(iql_norm.get(i, 0.0))
                     + (1.0 - float(alpha)) * float(bc_norm.get(i, 0.0)) for i in eligible}
            ranked = gv._rank(mixed)
            g.ndcg[j] = ndcg_at_k(ranked, relevant, K)
            g.recall[j] = recall_at_k(ranked, relevant, K)
            if use_kl:
                g.kl[j] = calibration_kl(ranked, p, cat_of)
            if ref:
                g.own[j] = float(semantic_conflict(ranked, mixed, ref)[0])
                g.s_abs[j] = float(np.mean([ref[i] for i in ranked]))
                m = cs.common_measures(ranked, q_full, b_full, ref)
                g.c_q[j], g.c_b[j], g.r_tau[j] = m["c_q"], m["c_b"], m["r_tau"]
            if with_cal:
                if ref:
                    s = {int(i): (1.0 - float(alpha)) * float(iql_norm.get(i, 0.0)) + float(alpha) * float(a_hat.get(i, 0.0))
                         for i in eligible}
                    cr = gv._rank(s)
                    g.cal_r_tau[j] = cs.r_tau(cr, ref)
                    g.cal_c_b[j] = float(semantic_conflict(cr, b_full, ref)[0])
                else:
                    cr = gv._rank(iql_norm)
                g.cal_ndcg[j] = ndcg_at_k(cr, relevant, K)
                if use_kl:
                    g.cal_kl[j] = calibration_kl(cr, p, cat_of)
        out[u] = g
    return out


# ---------------------------------------------------------------------------
# Gate with an arbitrary criterion; alpha_max selection
# ---------------------------------------------------------------------------

def gate_index(g: RGrid, grid: Sequence[float], alpha_max: float, crit: str = "own") -> int:
    """Eq. (2) with criterion `crit`; identical to gate_variants.per_user_gate_index for crit='own'."""
    zero = FG.index(0.0)
    if not g.has_candidates or not g.gate_reference:
        return zero
    maximum = min(1.0, max(0.0, float(alpha_max)))
    allowed = sorted({min(1.0, max(0.0, float(v))) for v in grid if float(v) <= maximum + 1e-12} | {0.0}, reverse=True)
    arr, base = getattr(g, crit), getattr(g, "bc_" + crit)
    for alpha in allowed:
        j = FG.index(alpha)
        c = arr[j]
        if np.isfinite(c) and np.isfinite(base) and c <= base + 1e-12:
            return j
    return zero


def reselect_alpha_max(val: Dict[int, RGrid], grid: Sequence[float], q_weight: float, conflict_penalty: float,
                       crit: str = "own", utility_relative_margin: float = 0.01, n_boot: int = 1000,
                       bootstrap_seed: int = 42) -> Dict:
    """dense_reference.reselect_alpha_max with the gate criterion substituted (same seeds, same ties)."""
    users = [g for g in val.values() if g.has_candidates]
    zero = FG.index(0.0)
    base_ndcg = np.array([g.ndcg[zero] for g in users])
    margin = max(0.0, utility_relative_margin) * float(base_ndcg.mean())
    rows = []
    for amax in sorted(set(float(a) for a in grid) | {0.0}):
        idx = [gate_index(g, grid, amax, crit) for g in users]
        nd = np.array([g.ndcg[j] for g, j in zip(users, idx)])
        cf = np.array([getattr(g, crit)[j] for g, j in zip(users, idx)])
        seed = int(bootstrap_seed) + int(round(q_weight * 1000)) * 101 + int(round(conflict_penalty * 1000)) * 17 + int(round(amax * 1000))
        lower = dr._paired_bootstrap_lower(nd - base_ndcg, n_boot, seed)
        rows.append({"alpha_max": amax, "val_ndcg": float(nd.mean()), "val_conflict": float(np.nanmean(cf)),
                     "ndcg_diff_lower": lower, "feasible": bool(lower >= -margin - 1e-15)})
    feas = [r for r in rows if r["feasible"]]
    sel = min(feas, key=lambda r: (-r["val_ndcg"], r["val_conflict"], -r["alpha_max"]))
    return {"selected_alpha_max": sel["alpha_max"], "grid_rows": rows}


def arm_rows(grids: Dict[int, RGrid], chooser, arm: str, seed: int) -> pd.DataFrame:
    rows = []
    for u, g in grids.items():
        j = chooser(g)
        r = {"seed": int(seed), "arm": arm, "user_id": int(u),
             "alpha": float(FG[j]) if g.has_candidates else float("nan"),
             "ndcg@10": float(g.ndcg[j]), "recall@10": float(g.recall[j]), "s_abs": float(g.s_abs[j])}
        for m in MEASURES:
            v, b = float(getattr(g, m)[j]), float(getattr(g, "bc_" + m))
            r[m] = v
            r["viol_" + m] = float(v > b + gv.TIE_TOL) if np.isfinite(v) and np.isfinite(b) else float("nan")
        r["avg_conflict"] = r["own"]
        rows.append(r)
    return pd.DataFrame(rows)


def cal_rows(grids: Dict[int, RGrid], j: int, arm: str, seed: int) -> pd.DataFrame:
    rows = []
    for u, g in grids.items():
        r = {"seed": int(seed), "arm": arm, "user_id": int(u), "alpha": float(FG[j]), "ndcg@10": float(g.cal_ndcg[j]),
             "kl": float(g.cal_kl[j]), "r_tau": float(g.cal_r_tau[j]), "c_b": float(g.cal_c_b[j])}
        for m in ("kl", "r_tau", "c_b"):
            b = float(getattr(g, "bc_" + m))
            r["viol_" + m] = float(r[m] > b + gv.TIE_TOL) if np.isfinite(r[m]) and np.isfinite(b) else float("nan")
        rows.append(r)
    return pd.DataFrame(rows)


def _val_mean(grids, chooser, m):
    vals = []
    for g in grids.values():
        j = chooser(g)
        vals.append(float(g.ndcg[j]) if m == "ndcg@10" else float(getattr(g, m)[j]))
    return float(np.nanmean(vals)) if m != "ndcg@10" else float(np.mean(vals))


def run_seed(unit_dir: Path, processed_dir: Path, candidates_path: Path, seed: int, sem: dr.Semantics,
             cat_of=None, p_hist=None, with_cal: bool = False) -> Dict:
    with (Path(unit_dir) / "m4/models/ranker_iql_safe.pkl").open("rb") as h:
        model = pickle.load(h)
    candidates = gv.read_candidates(candidates_path)
    grid = tuple(float(v) for v in getattr(model, "mix_weight_grid", gv.ORIGINAL_GRID))
    qw = float(getattr(model.iql_model, "q_score_weight", 0.0))
    lc = float(getattr(model.iql_model, "conflict_penalty", 0.0))
    val = build_grids(model, processed_dir, candidates, "val", sem, cat_of, p_hist, with_cal=False)
    test = build_grids(model, processed_dir, candidates, "test", sem, cat_of, p_hist, with_cal=with_cal)
    frames, sel = [], {}
    gl = lambda a: (lambda g: FG.index(round(float(a), 10)))  # noqa: E731
    for crit, tag in (("own", ""), ("c_b", "-Cb"), ("r_tau", "-Rtau")):
        s = reselect_alpha_max(val, grid, qw, lc, crit)
        amax = s["selected_alpha_max"]
        pu = lambda g, amax=amax, crit=crit: gate_index(g, grid, amax, crit)  # noqa: E731
        pu_val_ndcg = _val_mean(val, pu, "ndcg@10")
        gv_crit = {a: _val_mean(val, gl(a), crit) for a in FG}
        gv_ndcg = {a: _val_mean(val, gl(a), "ndcg@10") for a in FG}
        g_conf = max(a for a in FG if gv_crit[a] <= gv_crit[0.0] + 1e-12)
        g_acc = min(FG, key=lambda a: (abs(gv_ndcg[a] - pu_val_ndcg), a))
        frames += [arm_rows(test, pu, "PU" + tag, seed),
                   arm_rows(test, gl(g_conf), "G-conf" + tag, seed),
                   arm_rows(test, gl(g_acc), "G-acc" + tag, seed)]
        if crit == "own":
            frames.append(arm_rows(test, lambda g, amax=amax: gate_index(g, (amax,), amax, "own"), "PU-bin", seed))
        sel[crit] = {"alpha_max": amax, "G-conf": g_conf, "G-acc": g_acc, "pu_val_ndcg": pu_val_ndcg, "grid_rows": s["grid_rows"]}
    frames += [arm_rows(test, gl(0.0), "BC", seed), arm_rows(test, gl(1.0), "IQL", seed)]
    for a in FG:
        frames.append(arm_rows(test, gl(a), f"G-grid@{a:.2f}", seed))
        if with_cal:
            frames.append(cal_rows(test, FG.index(a), f"Cal-grid@{a:.2f}", seed))
    return {"seed": int(seed), "selection": sel, "rows": pd.concat(frames, ignore_index=True)}


# ---------------------------------------------------------------------------
# Integrity and statistics
# ---------------------------------------------------------------------------

def replay_against_archive(rows: pd.DataFrame, archived: pd.DataFrame, tol: float = 1e-9) -> pd.DataFrame:
    arms = ["PU", "G-conf", "G-acc", "BC", "IQL"]
    new = rows[rows.arm.isin(arms)].groupby(["arm", "seed"])[["avg_conflict", "ndcg@10"]].mean().groupby("arm").mean()
    old = archived.set_index("arm")
    out = []
    for a in arms:
        for m, col in (("avg_conflict", "avg_conflict_mean"), ("ndcg@10", "ndcg@10_mean")):
            d = abs(float(new.loc[a, m]) - float(old.loc[a, col]))
            out.append({"arm": a, "measure": col, "new": float(new.loc[a, m]), "archived": float(old.loc[a, col]),
                        "abs_diff": d, "passed": d <= tol})
    return pd.DataFrame(out)


F1 = ((("PU-Cb", "G-conf-Cb"), ("c_b", "r_tau", "ndcg@10")), (("PU-Cb", "G-acc-Cb"), ("c_b", "r_tau", "ndcg@10")))
F2 = ((("PU", "G-conf"), ("kl",)), (("PU", "G-acc"), ("kl",)), (("PU-Cb", "G-conf-Cb"), ("kl",)), (("PU-Cb", "G-acc-Cb"), ("kl",)))
F3 = ((("PU", "G-conf"), ("own", "c_b", "r_tau", "ndcg@10")), (("PU", "G-acc"), ("own", "c_b", "r_tau")))
SECONDARY = ((("PU-Rtau", "G-conf-Rtau"), ("c_b", "r_tau", "ndcg@10", "kl")),
             (("PU-Rtau", "G-acc-Rtau"), ("c_b", "r_tau", "ndcg@10", "kl")),
             (("PU", "BC"), ("ndcg@10", "own", "c_q", "c_b", "r_tau", "kl")),
             (("PU", "IQL"), ("ndcg@10", "own", "c_q", "c_b", "r_tau", "kl")),
             (("PU-Cb", "BC"), ("ndcg@10", "c_b", "r_tau", "kl")),
             (("PU-Cb", "PU"), ("ndcg@10", "own", "c_b", "r_tau", "kl")),
             (("PU", "PU-bin"), ("kl",)))


def contrasts(rows: pd.DataFrame, family, n_draws: int = 10_000) -> pd.DataFrame:
    out = []
    for (a, b), measures in family:
        for m in measures:
            if m not in rows.columns or rows.loc[rows.arm.isin([a, b]), m].notna().sum() == 0:
                continue
            diff, _, _ = gv.paired_matrix(rows, a, b, m)
            out.append({"contrast": f"{a} - {b}", "measure": m, **gv.shared_user_bootstrap(diff, n_draws=n_draws)})
    df = pd.DataFrame(out)
    if len(df):
        df["holm_tail"] = gv.holm(df["tail"].tolist())
    return df


def summary(rows: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in ["ndcg@10", "s_abs", "alpha", *MEASURES, *("viol_" + m for m in MEASURES)] if c in rows.columns]
    per_seed = rows.groupby(["arm", "seed"])[cols].mean()
    return per_seed.groupby("arm").agg(["mean", "std"]).pipe(
        lambda d: d.set_axis([f"{a}_{b}" for a, b in d.columns], axis=1)).reset_index()
