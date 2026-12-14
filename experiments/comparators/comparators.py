"""Stronger comparators for the per-user gate (EXPERIMENT_PLAN_baselines.md).

Arms added to the common-score re-analysis (whose PU/G-conf/G-acc/BC/IQL rows are reused unchanged):
    PU-bin      per-user binary fallback: alpha_max list if its own conflict <= BC's, else BC
    Cal-acc     s = (1-lam) q_hat + lam a_hat, lam matched to PU's validation NDCG@10
    Cal-conf    smallest lam with validation R_tau <= BC's
    UCB family  gate / global mixing rebuilt with a refit UCB as the engagement scorer
"""
from __future__ import annotations

import json
import pickle
import re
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
_nan = lambda: np.full(len(FG), np.nan)  # noqa: E731
_zero = lambda: np.full(len(FG), 0.0)  # noqa: E731
SHARED = ("c_q", "c_b", "r_tau")


# ---------------------------------------------------------------------------
# UCB refit (UCBRanker has no randomness; parameters must replay archived lists)
# ---------------------------------------------------------------------------

def ucb_stats(processed_dir: Path, reward_mode: str) -> Dict:
    from rga.bandit.dataset import make_bandit_dataset
    _, _, _, train, _, _ = load_processed(processed_dir)
    item_pop = {int(i): int(c) for i, c in popularity_from_train(train).to_dict().items()}
    trans = make_bandit_dataset(str(processed_dir), recent_k=3, reward_mode=reward_mode)
    s, n, rewards = {}, {}, []
    for tr in trans:
        i, r = int(tr.item_id), float(tr.reward)
        s[i] = s.get(i, 0.0) + r
        n[i] = n.get(i, 0) + 1
        rewards.append(r)
    return {"item_sum": s, "item_count": n, "item_pop": item_pop, "total_count": len(rewards),
            "global_mean": float(np.mean(rewards)) if rewards else 0.0}


def make_ucb(stats: Dict, alpha: float, lambda_pop: float):
    from rga.models.ranker_bandit.ucb import UCBRanker
    m = UCBRanker(alpha=float(alpha), lambda_pop=float(lambda_pop))
    for k, v in stats.items():
        setattr(m, k, v)
    return m


def config_values(roots: Iterable[Path], key: str) -> List[float]:
    """Numeric values assigned to `key` in yaml/json files under roots (deduplicated, file order)."""
    pat = re.compile(rf'["\']?{key}["\']?\s*[:=]\s*([-+0-9.eE]+)')
    out: List[float] = []
    for root in roots:
        root = Path(root)
        files = [root] if root.is_file() else [p for ext in ("*.yaml", "*.yml", "*.json") for p in root.rglob(ext)]
        for p in files:
            try:
                if p.stat().st_size > 5_000_000:
                    continue
                for m in pat.finditer(p.read_text(encoding="utf-8", errors="ignore")):
                    try:
                        v = float(m.group(1))
                    except ValueError:
                        continue
                    if v not in out:
                        out.append(v)
            except OSError:
                continue
    return out


def ucb_candidates(found_lp: Sequence[float], found_alpha: Sequence[float]) -> List[Dict]:
    lps = list(dict.fromkeys([*found_lp, 0.1, 0.05, 0.03, 0.02, 0.015, 0.01, 0.0]))
    alphas = list(dict.fromkeys([*found_alpha, 1.0]))
    return [{"reward_mode": m, "lambda_pop": lp, "ucb_alpha": a}
            for m in ("binary", "shaped", "explicit") for lp in lps for a in alphas]


def archived_lists(path: Path) -> Dict[int, List[int]]:
    df = pd.read_csv(path)
    return {int(u): (json.loads(t) if isinstance(t, str) else []) for u, t in zip(df["user_id"], df["top_items"])}


def ucb_lists(model, candidates: Dict[int, Dict], seen: Dict[int, set], users: Iterable[int]) -> Dict[int, List[int]]:
    out = {}
    for u in users:
        rec = candidates.get(int(u))
        if not rec or not rec.get("items"):
            out[int(u)] = []
            continue
        out[int(u)] = [int(i) for i in model.rank_from_candidates(int(u), rec["items"], seen.get(int(u), set()), K)]
    return out


def replay_mismatch(model, candidates, seen, archived: Dict[int, List[int]]) -> int:
    got = ucb_lists(model, candidates, seen, archived.keys())
    return int(sum(got[u] != archived[u] for u in archived))


def select_ucb(processed_dir: Path, candidates, archived, found_lp=(), found_alpha=(), stats_cache=None):
    """First parameter set (plan order) whose lists equal the archived UCB lists for every user."""
    _, _, _, train, _, _ = load_processed(processed_dir)
    seen = seen_items_from_train(train)
    cache = {} if stats_cache is None else stats_cache
    tried = []
    for c in ucb_candidates(found_lp, found_alpha):
        if c["reward_mode"] not in cache:
            try:
                cache[c["reward_mode"]] = ucb_stats(processed_dir, c["reward_mode"])
            except Exception as e:  # reward mode unsupported by the data
                cache[c["reward_mode"]] = e
        st = cache[c["reward_mode"]]
        if isinstance(st, Exception):
            tried.append({**c, "mismatch": None, "error": repr(st)})
            continue
        mm = replay_mismatch(make_ucb(st, c["ucb_alpha"], c["lambda_pop"]), candidates, seen, archived)
        tried.append({**c, "mismatch": mm})
        if mm == 0:
            return c, tried, cache
    return None, tried, cache


# ---------------------------------------------------------------------------
# Grids for Cal and for the UCB family
# ---------------------------------------------------------------------------

@dataclass
class CalGrid:
    user_id: int
    has_ref: bool
    ndcg: np.ndarray = field(default_factory=_zero)
    recall: np.ndarray = field(default_factory=_zero)
    own: np.ndarray = field(default_factory=_nan)
    c_q: np.ndarray = field(default_factory=_nan)
    c_b: np.ndarray = field(default_factory=_nan)
    r_tau: np.ndarray = field(default_factory=_nan)
    s_abs: np.ndarray = field(default_factory=_nan)
    bc_c_q: float = float("nan")
    bc_c_b: float = float("nan")
    bc_r_tau: float = float("nan")


def build_extra_grids(model, ucb, processed_dir: Path, candidates: Dict[int, Dict], split: str,
                      sem: dr.Semantics, extras: bool = True):
    """Cal grid and UCB-family grid (CSGrid with UCB in the engagement role) per user.
    Eligible items, BC list and common scores are constructed exactly as in common_score.build_cs_grids."""
    _, _, _, train, val, test = load_processed(processed_dir)
    seen = seen_items_from_train(train)
    pop = popularity_from_train(train).to_dict()
    frame = {"val": val, "test": test}[split]
    positives = {int(u): set(int(i) for i in g["item_id"].tolist()) for u, g in frame.groupby("user_id")}
    cal: Dict[int, CalGrid] = {}
    ug: Dict[int, cs.CSGrid] = {}
    for u, relevant in positives.items():
        rec = candidates.get(int(u))
        if not rec or not rec.get("items"):
            if split == "test":
                cal[u] = CalGrid(u, has_ref=False)
                ug[u] = cs.CSGrid(u, has_candidates=False, gate_reference=False)
            continue
        items = rec["items"]
        ctx = gv._context(rec, pop)
        user_seen = seen.get(int(u), set())
        iql_scores = model.iql_model.score_candidates(int(u), items, user_seen, candidate_context=ctx)
        bc_scores = model.behavior_model.score_candidates(int(u), items, user_seen, candidate_context=ctx)
        eligible = sorted(set(int(i) for i in iql_scores) | set(int(i) for i in bc_scores))
        if not eligible:
            cal[u] = CalGrid(u, has_ref=False)
            ug[u] = cs.CSGrid(u, has_candidates=False, gate_reference=False)
            continue
        iql_norm = gv._normalize({i: float(iql_scores.get(i, 0.0)) for i in eligible})
        bc_norm = gv._normalize({i: float(bc_scores.get(i, 0.0)) for i in eligible})
        q_full = {i: float(iql_norm.get(i, 0.0)) for i in eligible}
        b_full = {i: float(bc_norm.get(i, 0.0)) for i in eligible}
        ucb_scores = ucb.score_candidates(int(u), items, user_seen, candidate_context=ctx)
        ucb_norm = gv._normalize({i: float(ucb_scores.get(i, 0.0)) for i in eligible})
        ref = sem.ref(int(u), eligible, "state3")
        bc_ranked = gv._rank(bc_norm)
        # ---- Cal
        c = CalGrid(u, has_ref=bool(ref))
        g = cs.CSGrid(u, has_candidates=True, gate_reference=bool(ref))
        g.relevant_n = len(relevant)
        if ref:
            m = cs.common_measures(bc_ranked, q_full, b_full, ref)
            c.bc_c_q, c.bc_c_b, c.bc_r_tau = m["c_q"], m["c_b"], m["r_tau"]
            g.bc_gate_conf = g.bc_eval_conf = float(semantic_conflict(bc_ranked, bc_norm, ref)[0])
            g.bc_c_q, g.bc_c_b, g.bc_r_tau = m["c_q"], m["c_b"], m["r_tau"]
            a_hat = gv._normalize({i: float(ref.get(i, 0.0)) for i in eligible})
        q_ranked = gv._rank(iql_norm)
        for j, lam in enumerate(FG):
            if not ref:  # no history state: the re-ranker has nothing to pull toward; keep the IQL list
                c.ndcg[j] = ndcg_at_k(q_ranked, relevant, K)
                c.recall[j] = recall_at_k(q_ranked, relevant, K)
            else:
                s = {int(i): (1.0 - float(lam)) * float(iql_norm.get(i, 0.0)) + float(lam) * float(a_hat.get(i, 0.0))
                     for i in eligible}
                ranked = gv._rank(s)
                c.ndcg[j] = ndcg_at_k(ranked, relevant, K)
                c.recall[j] = recall_at_k(ranked, relevant, K)
                c.r_tau[j] = cs.r_tau(ranked, ref)
                if extras:
                    c.own[j] = float(semantic_conflict(ranked, s, ref)[0])
                    m = cs.common_measures(ranked, q_full, b_full, ref)
                    c.c_q[j], c.c_b[j] = m["c_q"], m["c_b"]
                    c.s_abs[j] = float(np.mean([ref[i] for i in ranked]))
            # ---- UCB family (alpha * UCB + (1 - alpha) * BC)
            mixed = {int(i): float(lam) * float(ucb_norm.get(i, 0.0)) + (1.0 - float(lam)) * float(bc_norm.get(i, 0.0))
                     for i in eligible}
            ranked = gv._rank(mixed)
            g.ndcg[j] = ndcg_at_k(ranked, relevant, K)
            g.recall[j] = recall_at_k(ranked, relevant, K)
            if ref:
                cf = float(semantic_conflict(ranked, mixed, ref)[0])
                g.gate_conf[j] = g.eval_conf[j] = cf
                g.s_abs[j] = float(np.mean([ref[i] for i in ranked]))
                if extras:
                    m = cs.common_measures(ranked, q_full, b_full, ref)
                    g.c_q[j], g.c_b[j], g.r_tau[j] = m["c_q"], m["c_b"], m["r_tau"]
        cal[u] = c
        ug[u] = g
    return cal, ug


def cal_rows(grids: Dict[int, CalGrid], j: int, arm: str, seed: int) -> pd.DataFrame:
    rows = []
    for u, c in grids.items():
        r = {"seed": int(seed), "arm": arm, "user_id": int(u), "alpha": float(FG[j]),
             "ndcg@10": float(c.ndcg[j]), "recall@10": float(c.recall[j]),
             "avg_conflict": float(c.own[j]), "bc_avg_conflict": float("nan"), "violation": float("nan"),
             "s_abs": float(c.s_abs[j])}
        for m in SHARED:
            v, b = float(getattr(c, m)[j]), float(getattr(c, "bc_" + m))
            r[m] = v
            r["viol_" + m] = float(v > b + gv.TIE_TOL) if np.isfinite(v) and np.isfinite(b) else float("nan")
        rows.append(r)
    return pd.DataFrame(rows)


def _val_mean(grids, chooser, seed):
    d = dr.dense_arm_rows(grids, chooser, "val", seed)
    return {"ndcg@10": float(d["ndcg@10"].mean()), "avg_conflict": float(d["avg_conflict"].mean())}


def run_seed(unit_dir: Path, processed_dir: Path, candidates_path: Path, seed: int, sem: dr.Semantics, ucb) -> Dict:
    """Common-score arms (selection code identical to common_score.run_seed) plus PU-bin, Cal and the UCB family."""
    with (Path(unit_dir) / "m4/models/ranker_iql_safe.pkl").open("rb") as h:
        model = pickle.load(h)
    candidates = gv.read_candidates(candidates_path)
    grid = tuple(float(v) for v in getattr(model, "mix_weight_grid", gv.ORIGINAL_GRID))
    qw = float(getattr(model.iql_model, "q_score_weight", 0.0))
    lc = float(getattr(model.iql_model, "conflict_penalty", 0.0))
    val = cs.build_cs_grids(model, processed_dir, candidates, "val", sem, extras=False)
    test = cs.build_cs_grids(model, processed_dir, candidates, "test", sem, extras=True)
    sel = dr.reselect_alpha_max(val, grid, qw, lc)
    amax = sel["selected_alpha_max"]
    pu_val = _val_mean(val, lambda g: gv.per_user_gate_index(g, grid, amax), seed)
    gval = {a: _val_mean(val, lambda g, a=a: gv.global_index(a), seed) for a in FG}
    bc_c = gval[0.0]["avg_conflict"]
    g_conf = max(a for a in FG if gval[a]["avg_conflict"] <= bc_c + 1e-12)
    g_acc = min(FG, key=lambda a: (abs(gval[a]["ndcg@10"] - pu_val["ndcg@10"]), a))
    frames = [cs.cs_arm_rows(test, lambda g: gv.per_user_gate_index(g, grid, amax), "PU", seed),
              cs.cs_arm_rows(test, lambda g: gv.global_index(g_conf), "G-conf", seed),
              cs.cs_arm_rows(test, lambda g: gv.global_index(g_acc), "G-acc", seed),
              cs.cs_arm_rows(test, lambda g: gv.global_index(0.0), "BC", seed),
              cs.cs_arm_rows(test, lambda g: gv.global_index(1.0), "IQL", seed),
              cs.cs_arm_rows(test, lambda g: gv.per_user_gate_index(g, (amax,), amax), "PU-bin", seed)]
    for a in FG:
        frames.append(cs.cs_arm_rows(test, lambda g, a=a: gv.global_index(a), f"G-grid@{a:.2f}", seed))
    # Cal and UCB grids
    val_cal, val_ucb = build_extra_grids(model, ucb, processed_dir, candidates, "val", sem, extras=False)
    test_cal, test_ucb = build_extra_grids(model, ucb, processed_dir, candidates, "test", sem, extras=True)
    allv = list(val_cal.values())
    vu = [c for c in allv if c.has_ref]
    cal_val_ndcg = np.array([np.mean([c.ndcg[j] for c in allv]) for j in range(len(FG))])
    cal_val_rtau = np.array([np.nanmean([c.r_tau[j] for c in vu]) for j in range(len(FG))])
    bc_val_rtau = float(np.nanmean([c.bc_r_tau for c in vu]))
    j_acc = min(range(len(FG)), key=lambda j: (abs(cal_val_ndcg[j] - pu_val["ndcg@10"]), -FG[j]))
    ok = [j for j in range(len(FG)) if cal_val_rtau[j] <= bc_val_rtau + 1e-12]
    j_conf = min(ok, key=lambda j: FG[j]) if ok else FG.index(1.0)
    frames += [cal_rows(test_cal, j_acc, "Cal-acc", seed), cal_rows(test_cal, j_conf, "Cal-conf", seed)]
    for j, lam in enumerate(FG):
        frames.append(cal_rows(test_cal, j, f"Cal-grid@{lam:.2f}", seed))
    # UCB family
    sel_u = dr.reselect_alpha_max(val_ucb, grid, qw, lc)
    amax_u = sel_u["selected_alpha_max"]
    pu_u_val = _val_mean(val_ucb, lambda g: gv.per_user_gate_index(g, grid, amax_u), seed)
    gval_u = {a: _val_mean(val_ucb, lambda g, a=a: gv.global_index(a), seed) for a in FG}
    bc_cu = gval_u[0.0]["avg_conflict"]
    gconf_u = max(a for a in FG if gval_u[a]["avg_conflict"] <= bc_cu + 1e-12)
    gacc_u = min(FG, key=lambda a: (abs(gval_u[a]["ndcg@10"] - pu_u_val["ndcg@10"]), a))
    frames += [cs.cs_arm_rows(test_ucb, lambda g: gv.per_user_gate_index(g, grid, amax_u), "PU-UCB", seed),
               cs.cs_arm_rows(test_ucb, lambda g: gv.global_index(gconf_u), "G-conf-UCB", seed),
               cs.cs_arm_rows(test_ucb, lambda g: gv.global_index(gacc_u), "G-acc-UCB", seed),
               cs.cs_arm_rows(test_ucb, lambda g: gv.global_index(1.0), "UCB", seed),
               cs.cs_arm_rows(test_ucb, lambda g: gv.global_index(0.0), "BC-via-UCB-grid", seed)]
    for a in FG:
        frames.append(cs.cs_arm_rows(test_ucb, lambda g, a=a: gv.global_index(a), f"UCB-grid@{a:.2f}", seed))
    return {"seed": int(seed), "selected_alpha_max_dense": amax, "G-conf_alpha": g_conf, "G-acc_alpha": g_acc,
            "pu_val_ndcg": pu_val["ndcg@10"], "Cal-acc_lambda": FG[j_acc], "Cal-conf_lambda": FG[j_conf],
            "cal_val_ndcg": cal_val_ndcg.tolist(), "cal_val_rtau": cal_val_rtau.tolist(), "bc_val_rtau": bc_val_rtau,
            "alpha_max_ucb": amax_u, "G-conf-UCB_alpha": gconf_u, "G-acc-UCB_alpha": gacc_u,
            "ucb_selection": sel_u["grid_rows"], "rows": pd.concat(frames, ignore_index=True)}


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

PRIMARY = ((("PU", "PU-bin"), ("ndcg@10", "c_b", "r_tau")),
           (("PU", "Cal-acc"), ("c_q", "c_b", "r_tau")),
           (("PU-UCB", "G-conf-UCB"), ("avg_conflict", "c_b", "r_tau")),
           (("PU-UCB", "G-acc-UCB"), ("avg_conflict", "c_b", "r_tau")))
SECONDARY = ((("PU", "Cal-acc"), ("ndcg@10",)),
             (("PU", "Cal-conf"), ("ndcg@10", "c_q", "c_b", "r_tau")),
             (("PU-UCB", "UCB"), ("ndcg@10", "c_q", "c_b", "r_tau")),
             (("PU", "PU-bin"), ("c_q", "avg_conflict")),
             (("PU-UCB", "G-acc-UCB"), ("ndcg@10", "c_q")),
             (("PU-UCB", "PU"), ("ndcg@10", "c_q", "c_b", "r_tau")))


def contrasts(rows: pd.DataFrame, family, n_draws: int = 10_000) -> pd.DataFrame:
    out = []
    for (a, b), measures in family:
        for m in measures:
            diff, _, _ = gv.paired_matrix(rows, a, b, m)
            out.append({"contrast": f"{a} - {b}", "measure": m, **gv.shared_user_bootstrap(diff, n_draws=n_draws)})
    df = pd.DataFrame(out)
    df["holm_tail"] = gv.holm(df["tail"].tolist())
    return df


def summary(rows: pd.DataFrame) -> pd.DataFrame:
    cols = ["ndcg@10", "avg_conflict", "s_abs", *SHARED, *("viol_" + m for m in SHARED), "violation", "alpha"]
    per_seed = rows.groupby(["arm", "seed"])[cols].mean()
    return per_seed.groupby("arm").agg(["mean", "std"]).pipe(
        lambda d: d.set_axis([f"{a}_{b}" for a, b in d.columns], axis=1)).reset_index()
