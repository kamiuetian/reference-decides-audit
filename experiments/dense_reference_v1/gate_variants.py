"""Extraction-only gate-variant experiments for SALSARec (E1 global mixing, E2 alpha_max sweep).

Plan: SALSARec_publication_20261207/EXPERIMENT_PLAN_gate_variants.md.

Every arm reuses one seed's frozen ``ranker_iql_safe.pkl`` (fitted IQL and BC models,
validation-selected q_score_weight / conflict_penalty / iql_mix_weight), the frozen
candidate file and the processed splits. Nothing is refitted. Only the rule that maps
the normalized BC and IQL scores to a mixing weight changes.

Per user, the normalized IQL and BC scores are computed once. The mixed list, its
metrics and its list conflict are then computed for each value of a fine alpha grid
{0, 0.05, ..., 1}, which contains the original gate grid {0, .1, .25, .5, .75, 1} as
exact floats. Every per-user gate variant is a descending scan over those cached
values, identical to ``SafetyConstrainedIQLRanker.score_candidates_with_gate``.
Every global variant reads a single grid column.

Requires the Thesis-code ``src`` directory (package ``rga``) on ``sys.path`` so the
pickled models load and the original metric/conflict functions are reused.
"""
from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from rga.data.processed import load_processed, popularity_from_train, seen_items_from_train
from rga.eval.conflict_reference import get_conflict_reference_scores, parse_conflict_reference_scores
from rga.eval.metrics import ndcg_at_k, recall_at_k
from rga.eval.semantic import semantic_conflict

K = 10
TIE_TOL = 1e-12
ORIGINAL_GRID: Tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
FINE_GRID: Tuple[float, ...] = tuple(round(0.05 * k, 10) for k in range(21))
SWEEP_MAX: Tuple[float, ...] = ORIGINAL_GRID
assert set(ORIGINAL_GRID) <= set(FINE_GRID), "original grid must be exact members of the fine grid"


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def read_candidates(path: Path) -> Dict[int, Dict]:
    """Same parsing as rga.entrypoints.eval_ranker_bandit._read_candidates."""
    out: Dict[int, Dict] = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            obj = json.loads(line)
            items = [int(x) for x in obj["candidates"]]
            rec: Dict = {"items": items,
                         "ann_confidence": float(obj.get("ann_confidence", 0.0)),
                         "history_len": int(obj.get("history_len", 0))}
            for key in ("candidate_scores", "ann_scores", "cf_scores"):
                vals = obj.get(key)
                if isinstance(vals, list) and len(vals) == len(items):
                    rec[key] = {int(i): float(v) for i, v in zip(items, vals)}
            ref = parse_conflict_reference_scores(obj, items)
            if ref is not None:
                rec["conflict_reference_scores"] = ref
            out[int(obj["user_id"])] = rec
    return out


def candidate_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _context(rec: Dict, pop: Dict[int, float]) -> Dict:
    items = rec["items"]
    ctx = {
        "candidate_scores": rec.get("candidate_scores", {}) or {},
        "ann_scores": rec.get("ann_scores", {}) or {},
        "cf_scores": rec.get("cf_scores", {}) or {},
        "pop_scores": {int(i): float(pop.get(int(i), 0)) for i in items},
        "ann_confidence": float(rec.get("ann_confidence", 0.0)),
        "history_len": int(rec.get("history_len", 0)),
    }
    ref = get_conflict_reference_scores(rec, items)
    if ref is not None:
        ctx["conflict_reference_scores"] = ref
    return ctx


def _normalize(scores: Dict[int, float]) -> Dict[int, float]:
    """Identical to safety_constrained._normalize_scores."""
    if not scores:
        return {}
    values = np.asarray(list(scores.values()), dtype=float)
    lo, hi = float(np.nanmin(values)), float(np.nanmax(values))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo <= 1e-12:
        return {int(i): 0.0 for i in scores}
    scale = hi - lo
    return {int(i): float((float(s) - lo) / scale) for i, s in scores.items()}


def _rank(scores: Dict[int, float], k: int = K) -> List[int]:
    return [int(i) for i, _ in sorted(scores.items(), key=lambda p: (-p[1], p[0]))[: max(1, int(k))]]


# ---------------------------------------------------------------------------
# Per-user cache over the fine alpha grid
# ---------------------------------------------------------------------------

@dataclass
class UserGrid:
    user_id: int
    has_candidates: bool
    gate_reference: bool                       # gate takes its fail-safe path when False
    ndcg: np.ndarray = field(default_factory=lambda: np.full(len(FINE_GRID), 0.0))
    recall: np.ndarray = field(default_factory=lambda: np.full(len(FINE_GRID), 0.0))
    gate_conf: np.ndarray = field(default_factory=lambda: np.full(len(FINE_GRID), np.nan))
    eval_conf: np.ndarray = field(default_factory=lambda: np.full(len(FINE_GRID), np.nan))
    bc_gate_conf: float = float("nan")
    bc_eval_conf: float = float("nan")
    top_items: Dict[float, List[int]] = field(default_factory=dict)


def build_user_grids(model, processed_dir: Path, candidates: Dict[int, Dict], split: str,
                     keep_top_items: bool = False) -> Dict[int, UserGrid]:
    """Score each user once with the frozen models and evaluate the whole alpha grid.

    split: "val" or "test". Test users are all users with test positives (as in
    eval_ranker_bandit); validation users are those with positives and candidates (as
    in select_safety_constrained_iql_on_validation).
    """
    _, _, _, train, val, test = load_processed(processed_dir)
    seen = seen_items_from_train(train)
    pop = popularity_from_train(train).to_dict()
    frame = {"val": val, "test": test}[split]
    positives = {int(u): set(int(i) for i in g["item_id"].tolist()) for u, g in frame.groupby("user_id")}

    out: Dict[int, UserGrid] = {}
    for u, relevant in positives.items():
        rec = candidates.get(int(u))
        if not rec or not rec.get("items"):
            if split == "val":
                continue
            out[u] = UserGrid(u, has_candidates=False, gate_reference=False)
            continue
        if split == "val" and not relevant:
            continue
        items = rec["items"]
        ctx = _context(rec, pop)
        user_seen = seen.get(int(u), set())
        iql_scores = model.iql_model.score_candidates(int(u), items, user_seen, candidate_context=ctx)
        bc_scores = model.behavior_model.score_candidates(int(u), items, user_seen, candidate_context=ctx)
        eligible = sorted(set(int(i) for i in iql_scores) | set(int(i) for i in bc_scores))
        if not eligible:
            out[u] = UserGrid(u, has_candidates=False, gate_reference=False)
            continue
        iql_norm = _normalize({i: float(iql_scores.get(i, 0.0)) for i in eligible})
        bc_norm = _normalize({i: float(bc_scores.get(i, 0.0)) for i in eligible})
        ref = get_conflict_reference_scores(ctx, items)
        gate_sem = ref if ref is not None else (ctx.get("ann_scores") or {})
        eval_sem = ref if ref is not None else (ctx.get("ann_scores") or {})
        # eval_ranker_bandit falls back to a user-profile embedding reference when both are
        # absent; that path needs the embedding index and is reported as NaN here instead.
        g = UserGrid(u, has_candidates=True, gate_reference=bool(gate_sem))
        bc_ranked = _rank(bc_norm)
        if gate_sem:
            g.bc_gate_conf = float(semantic_conflict(bc_ranked, bc_norm, gate_sem)[0])
        if eval_sem:
            g.bc_eval_conf = float(semantic_conflict(bc_ranked, bc_norm, eval_sem)[0])
        for j, alpha in enumerate(FINE_GRID):
            mixed = {int(i): float(alpha) * float(iql_norm.get(i, 0.0))
                     + (1.0 - float(alpha)) * float(bc_norm.get(i, 0.0)) for i in eligible}
            ranked = _rank(mixed)
            g.ndcg[j] = ndcg_at_k(ranked, relevant, K)
            g.recall[j] = recall_at_k(ranked, relevant, K)
            if gate_sem:
                g.gate_conf[j] = float(semantic_conflict(ranked, mixed, gate_sem)[0])
            if eval_sem:
                g.eval_conf[j] = float(semantic_conflict(ranked, mixed, eval_sem)[0])
            if keep_top_items:
                g.top_items[alpha] = ranked
        out[u] = g
    return out


# ---------------------------------------------------------------------------
# Rules mapping a user's grid to a chosen alpha
# ---------------------------------------------------------------------------

def per_user_gate_index(g: UserGrid, grid: Sequence[float], alpha_max: float, margin: float = 0.0) -> int:
    """Column index chosen by the per-user gate; mirrors score_candidates_with_gate."""
    zero = FINE_GRID.index(0.0)
    if not g.has_candidates or not g.gate_reference:
        return zero
    maximum = min(1.0, max(0.0, float(alpha_max)))
    allowed = sorted({min(1.0, max(0.0, float(v))) for v in grid if float(v) <= maximum + 1e-12} | {0.0},
                     reverse=True)
    for alpha in allowed:
        j = FINE_GRID.index(alpha)
        c = g.gate_conf[j]
        if np.isfinite(c) and c <= g.bc_gate_conf + max(0.0, float(margin)) + 1e-12:
            return j
    return zero


def global_index(alpha: float) -> int:
    return FINE_GRID.index(round(float(alpha), 10))


def arm_rows(grids: Dict[int, UserGrid], chooser, arm: str, seed: int) -> pd.DataFrame:
    rows = []
    for u, g in grids.items():
        j = chooser(g)
        conf = g.eval_conf[j]
        violated = (np.isfinite(conf) and np.isfinite(g.bc_eval_conf)
                    and conf > g.bc_eval_conf + TIE_TOL)
        rows.append({
            "seed": int(seed), "arm": arm, "user_id": int(u),
            "alpha": float(FINE_GRID[j]) if g.has_candidates else float("nan"),
            "ndcg@10": float(g.ndcg[j]), "recall@10": float(g.recall[j]),
            "avg_conflict": float(conf), "bc_avg_conflict": float(g.bc_eval_conf),
            "violation": float(violated) if np.isfinite(conf) and np.isfinite(g.bc_eval_conf) else float("nan"),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# One seed: all arms
# ---------------------------------------------------------------------------

def run_seed(unit_dir: Path, processed_dir: Path, candidates_path: Path, seed: int,
             expected_candidate_sha: Optional[str] = None) -> Dict:
    """Evaluate every arm for one seed. Returns per-user test rows, validation summaries
    and the replay check against the archived per-user metrics."""
    unit_dir = Path(unit_dir)
    with (unit_dir / "m4/models/ranker_iql_safe.pkl").open("rb") as handle:
        model = pickle.load(handle)
    cand_sha = candidate_file_sha256(candidates_path)
    candidates = read_candidates(candidates_path)
    selected_alpha_max = float(model.iql_mix_weight)
    margin = float(getattr(model, "conflict_margin", 0.0))
    grid = tuple(float(v) for v in getattr(model, "mix_weight_grid", ORIGINAL_GRID))
    if not set(grid) <= set(FINE_GRID):
        raise ValueError(f"Model gate grid {grid} is not contained in the fine grid")

    val_grids = build_user_grids(model, processed_dir, candidates, "val")
    test_grids = build_user_grids(model, processed_dir, candidates, "test")

    # ---- validation summaries, used only to select the global comparators ----
    def val_mean(chooser) -> Dict[str, float]:
        df = arm_rows(val_grids, chooser, "val", seed)
        return {"ndcg@10": float(df["ndcg@10"].mean()), "recall@10": float(df["recall@10"].mean()),
                "avg_conflict": float(df["avg_conflict"].mean()),
                "bc_avg_conflict": float(df["bc_avg_conflict"].mean())}

    pu_val = val_mean(lambda g: per_user_gate_index(g, grid, selected_alpha_max, margin))
    global_val = {a: val_mean(lambda g, a=a: global_index(a)) for a in FINE_GRID}
    bc_val_conflict = global_val[0.0]["avg_conflict"]
    feasible = [a for a in FINE_GRID if global_val[a]["avg_conflict"] <= bc_val_conflict + 1e-12]
    g_conf = max(feasible)  # alpha = 0 is always feasible
    g_acc = min(FINE_GRID, key=lambda a: (abs(global_val[a]["ndcg@10"] - pu_val["ndcg@10"]), a))

    # ---- test rows for every arm ----
    frames = [
        arm_rows(test_grids, lambda g: per_user_gate_index(g, grid, selected_alpha_max, margin), "PU", seed),
        arm_rows(test_grids, lambda g: global_index(g_conf), "G-conf", seed),
        arm_rows(test_grids, lambda g: global_index(g_acc), "G-acc", seed),
    ]
    for a in FINE_GRID:
        frames.append(arm_rows(test_grids, lambda g, a=a: global_index(a), f"G-grid@{a:.2f}", seed))
    for amax in SWEEP_MAX:
        frames.append(arm_rows(test_grids, lambda g, m=amax: per_user_gate_index(g, grid, m, margin),
                               f"PU-sweep@{amax:.2f}", seed))
        frames.append(arm_rows(test_grids, lambda g, m=amax: per_user_gate_index(g, FINE_GRID, m, margin),
                               f"PU-fine@{amax:.2f}", seed))
    test = pd.concat(frames, ignore_index=True)

    # ---- Proposition 2 check: alpha* non-decreasing in alpha_max for every user ----
    prop2 = {}
    for prefix in ("PU-sweep", "PU-fine"):
        wide = test[test["arm"].str.startswith(prefix + "@")].pivot(index="user_id", columns="arm", values="alpha")
        cols = [f"{prefix}@{m:.2f}" for m in SWEEP_MAX]
        diffs = np.diff(wide[cols].to_numpy(dtype=float), axis=1)
        prop2[prefix] = int(np.nansum(diffs < -1e-12))

    # ---- replay check against archived per-user metrics of the published run ----
    replay = replay_check(unit_dir, test[test["arm"] == "PU"])

    return {
        "seed": int(seed), "unit_dir": str(unit_dir), "candidate_sha256": cand_sha,
        "candidate_sha_matches_expected": (None if expected_candidate_sha is None
                                           else cand_sha == expected_candidate_sha),
        "selected_alpha_max": selected_alpha_max, "gate_grid": list(grid), "conflict_margin": margin,
        "q_score_weight": float(getattr(model.iql_model, "q_score_weight", float("nan"))),
        "conflict_penalty": float(getattr(model.iql_model, "conflict_penalty", float("nan"))),
        "validation": {"PU": pu_val, "global": {f"{a:.2f}": v for a, v in global_val.items()},
                       "G-conf_alpha": g_conf, "G-acc_alpha": g_acc},
        "prop2_monotonicity_violations": prop2,
        "replay": replay,
        "test_rows": test,
    }


def replay_check(unit_dir: Path, pu_rows: pd.DataFrame) -> Dict:
    """Compare the recomputed PU arm with the archived per-user metrics, user by user."""
    path = Path(unit_dir) / "m4/bandit/iql_safety_constrained/per_user_metrics.csv"
    if not path.exists():
        return {"available": False, "passed": False, "path": str(path)}
    old = pd.read_csv(path)
    merged = pu_rows.merge(old, on="user_id", how="outer", suffixes=("", "_archived"), indicator=True)
    out = {"available": True, "path": str(path),
           "users_recomputed": int((merged["_merge"] != "right_only").sum()),
           "users_archived": int((merged["_merge"] != "left_only").sum()),
           "users_unmatched": int((merged["_merge"] != "both").sum())}
    both = merged[merged["_merge"] == "both"]
    checks = {"ndcg@10": "ndcg@10_archived", "recall@10": "recall@10_archived",
              "avg_conflict": "avg_conflict_archived", "alpha": "iql_gate_mix_weight"}
    passed = out["users_unmatched"] == 0
    for new, arch in checks.items():
        if arch not in both.columns:
            out[f"{new}_max_abs_diff"] = None
            continue
        a, b = both[new].to_numpy(dtype=float), both[arch].to_numpy(dtype=float)
        nan_mismatch = int(np.sum(np.isnan(a) != np.isnan(b)))
        diff = np.abs(a - b)
        mx = float(np.nanmax(diff)) if np.isfinite(diff).any() else 0.0
        out[f"{new}_max_abs_diff"] = mx
        out[f"{new}_nan_mismatch"] = nan_mismatch
        out[f"{new}_mean_new"] = float(np.nanmean(a))
        out[f"{new}_mean_archived"] = float(np.nanmean(b))
        passed = passed and nan_mismatch == 0 and mx <= 1e-9
    out["passed"] = bool(passed)
    return out


# ---------------------------------------------------------------------------
# Statistics across seeds (shared-user bootstrap, Holm)
# ---------------------------------------------------------------------------

METRICS = ("ndcg@10", "recall@10", "avg_conflict", "violation")


def paired_matrix(rows: pd.DataFrame, arm_a: str, arm_b: str, metric: str) -> Tuple[np.ndarray, List[int], List[int]]:
    """Seed x user matrix of arm_a minus arm_b (NaN where either value is missing)."""
    sub = rows[rows["arm"].isin([arm_a, arm_b])]
    wide = sub.pivot_table(index=["seed", "user_id"], columns="arm", values=metric, aggfunc="first")
    diff = (wide[arm_a] - wide[arm_b]).unstack("user_id")
    return diff.to_numpy(dtype=float), list(diff.index), list(diff.columns)


def shared_user_bootstrap(diff: np.ndarray, n_draws: int = 10_000, seed: int = 20261207) -> Dict:
    """Seed and user multiplicities drawn once per replicate and shared (Eq. abl_crossed)."""
    H, n = diff.shape
    mask = np.isfinite(diff)
    d = np.where(mask, diff, 0.0)
    point = float(d.sum() / mask.sum())
    rng = np.random.default_rng(seed)
    draws = np.empty(n_draws)
    for b in range(n_draws):
        W = rng.multinomial(H, np.full(H, 1.0 / H))
        V = rng.multinomial(n, np.full(n, 1.0 / n))
        w = np.outer(W, V)
        denom = float((w * mask).sum())
        draws[b] = float((w * d).sum() / denom) if denom > 0 else np.nan
    draws = draws[np.isfinite(draws)]
    lo, hi = np.quantile(draws, [0.025, 0.975])
    tail = min(1.0, 2.0 * (1 + min((draws <= 0).sum(), (draws >= 0).sum())) / (len(draws) + 1))
    return {"effect": point, "ci_low": float(lo), "ci_high": float(hi), "tail": float(tail), "n_draws": int(len(draws))}


def holm(tails: Sequence[float]) -> List[float]:
    order = np.argsort(tails)
    m = len(tails)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * float(tails[idx])))
        adjusted[idx] = running
    return adjusted.tolist()


PRESPECIFIED_CONTRASTS = (("PU", "G-conf"), ("PU", "G-acc"))


def analyze(rows: pd.DataFrame, n_draws: int = 10_000) -> pd.DataFrame:
    """Pre-specified family: 2 contrasts x 4 metrics per dataset, Holm-adjusted."""
    out = []
    for a, b in PRESPECIFIED_CONTRASTS:
        for metric in METRICS:
            diff, _, _ = paired_matrix(rows, a, b, metric)
            res = shared_user_bootstrap(diff, n_draws=n_draws)
            out.append({"contrast": f"{a} - {b}", "metric": metric, **res})
    df = pd.DataFrame(out)
    df["holm_tail"] = holm(df["tail"].tolist())
    return df


def arm_summary(rows: pd.DataFrame) -> pd.DataFrame:
    """Seed means, then mean and SD across seeds, for every arm."""
    seed_means = rows.groupby(["arm", "seed"])[list(METRICS) + ["alpha"]].mean()
    seed_means["positive_alpha"] = rows.assign(pos=(rows["alpha"] > 0).astype(float)).groupby(["arm", "seed"])["pos"].mean()
    agg = seed_means.groupby("arm").agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    return agg.reset_index()
