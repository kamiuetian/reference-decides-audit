"""Common-score re-analysis of the Part B re-gated policies (EXPERIMENT_PLAN_common_score.md).

Part B (dense_reference.run_seed_part_b) evaluates each arm's list with Definition 1 using that
arm's own normalized scores. Here every list is additionally scored with measures that are shared
by all arms:

    C_q   Definition 1 with f = normalized fused learned score q (same for every arm)
    C_b   Definition 1 with f = normalized BC score b            (same for every arm)
    R_tau (1 - Kendall tau_b(K - position, a)) / 2              (rank only)

Gate decisions, alpha_max selection, G-conf and G-acc are reproduced exactly as in Part B;
the own-score fields of the grids are computed by the same code path and are checked against
dense_reference.build_dense_grids in tests/test_common_score.py.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from rga.data.processed import load_processed, popularity_from_train, seen_items_from_train
from rga.eval.metrics import ndcg_at_k, recall_at_k
from rga.eval.semantic import semantic_conflict

import gate_variants as gv
import dense_reference as dr

K = dr.K
MEASURES = ("c_q", "c_b", "r_tau")
_nan = lambda: np.full(len(gv.FINE_GRID), np.nan)  # noqa: E731


@dataclass
class CSGrid(dr.DenseGrid):
    c_q: np.ndarray = field(default_factory=_nan)
    c_b: np.ndarray = field(default_factory=_nan)
    r_tau: np.ndarray = field(default_factory=_nan)
    bc_c_q: float = float("nan")
    bc_c_b: float = float("nan")
    bc_r_tau: float = float("nan")


def r_tau(ranked, ref) -> float:
    vals = [ref.get(int(i), np.nan) for i in ranked]
    if not ranked or not np.all(np.isfinite(vals)):
        return float("nan")
    tau = dr.kendall_tau_b([len(ranked) - r for r in range(len(ranked))], vals)
    return float((1.0 - tau) / 2.0) if np.isfinite(tau) else float("nan")


def common_measures(ranked, q_norm, b_norm, ref) -> Dict[str, float]:
    return {"c_q": float(semantic_conflict(ranked, q_norm, ref)[0]),
            "c_b": float(semantic_conflict(ranked, b_norm, ref)[0]),
            "r_tau": r_tau(ranked, ref)}


def build_cs_grids(model, processed_dir: Path, candidates: Dict[int, Dict], split: str,
                   sem: dr.Semantics, extras: bool = True) -> Dict[int, CSGrid]:
    """dense_reference.build_dense_grids plus the common measures (identical own-score fields)."""
    _, _, _, train, val, test = load_processed(processed_dir)
    seen = seen_items_from_train(train)
    pop = popularity_from_train(train).to_dict()
    frame = {"val": val, "test": test}[split]
    positives = {int(u): set(int(i) for i in g["item_id"].tolist()) for u, g in frame.groupby("user_id")}
    out: Dict[int, CSGrid] = {}
    for u, relevant in positives.items():
        rec = candidates.get(int(u))
        if not rec or not rec.get("items"):
            if split == "test":
                out[u] = CSGrid(u, has_candidates=False, gate_reference=False)
            continue
        items = rec["items"]
        ctx = gv._context(rec, pop)
        user_seen = seen.get(int(u), set())
        iql_scores = model.iql_model.score_candidates(int(u), items, user_seen, candidate_context=ctx)
        bc_scores = model.behavior_model.score_candidates(int(u), items, user_seen, candidate_context=ctx)
        eligible = sorted(set(int(i) for i in iql_scores) | set(int(i) for i in bc_scores))
        if not eligible:
            out[u] = CSGrid(u, has_candidates=False, gate_reference=False)
            continue
        iql_norm = gv._normalize({i: float(iql_scores.get(i, 0.0)) for i in eligible})
        bc_norm = gv._normalize({i: float(bc_scores.get(i, 0.0)) for i in eligible})
        q_full = {i: float(iql_norm.get(i, 0.0)) for i in eligible}
        b_full = {i: float(bc_norm.get(i, 0.0)) for i in eligible}
        ref = sem.ref(int(u), eligible, "state3")
        g = CSGrid(u, has_candidates=True, gate_reference=bool(ref))
        g.relevant_n = len(relevant)
        bc_ranked = gv._rank(bc_norm)
        if ref:
            g.bc_gate_conf = g.bc_eval_conf = float(semantic_conflict(bc_ranked, bc_norm, ref)[0])
            if extras:
                m = common_measures(bc_ranked, q_full, b_full, ref)
                g.bc_c_q, g.bc_c_b, g.bc_r_tau = m["c_q"], m["c_b"], m["r_tau"]
        for j, alpha in enumerate(gv.FINE_GRID):
            mixed = {int(i): float(alpha) * float(iql_norm.get(i, 0.0))
                     + (1.0 - float(alpha)) * float(bc_norm.get(i, 0.0)) for i in eligible}
            ranked = gv._rank(mixed)
            g.ndcg[j] = ndcg_at_k(ranked, relevant, K)
            g.recall[j] = recall_at_k(ranked, relevant, K)
            if ref:
                c = float(semantic_conflict(ranked, mixed, ref)[0])
                g.gate_conf[j] = g.eval_conf[j] = c
                g.s_abs[j] = float(np.mean([ref[i] for i in ranked]))
                if extras:
                    m = common_measures(ranked, q_full, b_full, ref)
                    g.c_q[j], g.c_b[j], g.r_tau[j] = m["c_q"], m["c_b"], m["r_tau"]
        out[u] = g
    return out


def cs_arm_rows(grids: Dict[int, CSGrid], chooser, arm: str, seed: int) -> pd.DataFrame:
    df = dr.dense_arm_rows(grids, chooser, arm, seed)
    cols = {m: [] for m in MEASURES}
    viol = {m: [] for m in MEASURES}
    for u, g in grids.items():
        j = chooser(g)
        for m in MEASURES:
            v, b = float(getattr(g, m)[j]), float(getattr(g, "bc_" + m))
            cols[m].append(v)
            viol[m].append(float(v > b + gv.TIE_TOL) if np.isfinite(v) and np.isfinite(b) else float("nan"))
    for m in MEASURES:
        df[m] = cols[m]
        df["viol_" + m] = viol[m]
    return df


def run_seed(unit_dir: Path, processed_dir: Path, candidates_path: Path, seed: int, sem: dr.Semantics) -> Dict:
    """Mirror of dense_reference.run_seed_part_b (same selections), with common measures on test."""
    with (Path(unit_dir) / "m4/models/ranker_iql_safe.pkl").open("rb") as h:
        model = pickle.load(h)
    candidates = gv.read_candidates(candidates_path)
    grid = tuple(float(v) for v in getattr(model, "mix_weight_grid", gv.ORIGINAL_GRID))
    qw = float(getattr(model.iql_model, "q_score_weight", 0.0))
    lc = float(getattr(model.iql_model, "conflict_penalty", 0.0))
    val = build_cs_grids(model, processed_dir, candidates, "val", sem, extras=False)
    test = build_cs_grids(model, processed_dir, candidates, "test", sem, extras=True)
    sel = dr.reselect_alpha_max(val, grid, qw, lc)
    amax = sel["selected_alpha_max"]

    def val_mean(chooser):
        d = dr.dense_arm_rows(val, chooser, "val", seed)
        return {"ndcg@10": float(d["ndcg@10"].mean()), "avg_conflict": float(d["avg_conflict"].mean())}

    pu_val = val_mean(lambda g: gv.per_user_gate_index(g, grid, amax))
    gval = {a: val_mean(lambda g, a=a: gv.global_index(a)) for a in gv.FINE_GRID}
    bc_c = gval[0.0]["avg_conflict"]
    g_conf = max(a for a in gv.FINE_GRID if gval[a]["avg_conflict"] <= bc_c + 1e-12)
    g_acc = min(gv.FINE_GRID, key=lambda a: (abs(gval[a]["ndcg@10"] - pu_val["ndcg@10"]), a))
    frames = [cs_arm_rows(test, lambda g: gv.per_user_gate_index(g, grid, amax), "PU", seed),
              cs_arm_rows(test, lambda g: gv.global_index(g_conf), "G-conf", seed),
              cs_arm_rows(test, lambda g: gv.global_index(g_acc), "G-acc", seed),
              cs_arm_rows(test, lambda g: gv.global_index(0.0), "BC", seed),
              cs_arm_rows(test, lambda g: gv.global_index(1.0), "IQL", seed)]
    for a in gv.FINE_GRID:
        frames.append(cs_arm_rows(test, lambda g, a=a: gv.global_index(a), f"G-grid@{a:.2f}", seed))
    return {"seed": int(seed), "selected_alpha_max_dense": amax, "G-conf_alpha": g_conf, "G-acc_alpha": g_acc,
            "rows": pd.concat(frames, ignore_index=True)}


def replay_against_archive(rows: pd.DataFrame, archived_summary: pd.DataFrame, tol: float = 1e-9) -> pd.DataFrame:
    """Per-arm mean own-score conflict and NDCG@10 must match archived partB_arm_summary.csv."""
    arms = ["PU", "G-conf", "G-acc", "BC", "IQL"]
    new = gv.arm_summary(rows[rows.arm.isin(arms)]).set_index("arm")
    old = archived_summary.set_index("arm")
    out = []
    for a in arms:
        for m in ("avg_conflict_mean", "ndcg@10_mean"):
            d = abs(float(new.loc[a, m]) - float(old.loc[a, m]))
            out.append({"arm": a, "measure": m, "new": float(new.loc[a, m]), "archived": float(old.loc[a, m]),
                        "abs_diff": d, "passed": d <= tol})
    return pd.DataFrame(out)


PRIMARY = (("PU", "G-conf"), ("PU", "G-acc"))
SECONDARY = (("PU", "BC"), ("PU", "IQL"), ("G-conf", "BC"), ("G-acc", "BC"))


def contrasts(rows: pd.DataFrame, pairs, n_draws: int = 10_000) -> pd.DataFrame:
    out = []
    for a, b in pairs:
        for m in MEASURES:
            diff, _, _ = gv.paired_matrix(rows, a, b, m)
            out.append({"contrast": f"{a} - {b}", "measure": m, **gv.shared_user_bootstrap(diff, n_draws=n_draws)})
    df = pd.DataFrame(out)
    df["holm_tail"] = gv.holm(df["tail"].tolist())
    return df


def summary(rows: pd.DataFrame) -> pd.DataFrame:
    cols = ["ndcg@10", "avg_conflict", "s_abs", *MEASURES, *("viol_" + m for m in MEASURES), "violation"]
    per_seed = rows.groupby(["arm", "seed"])[cols].mean()
    return per_seed.groupby("arm").agg(["mean", "std"]).pipe(
        lambda d: d.set_axis([f"{a}_{b}" for a, b in d.columns], axis=1)).reset_index()
