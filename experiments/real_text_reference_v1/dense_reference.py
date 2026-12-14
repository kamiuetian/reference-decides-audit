"""Dense-reference re-evaluation (Part A) and re-gating (Part B) for SALSARec.

Plan: SALSARec_publication_20261207/EXPERIMENT_PLAN_dense_reference.md.

The published conflict measure used the frozen ANN retrieval score as its semantic
reference, zero for candidates ANN did not retrieve; in the published top-10 lists that
reference is identically zero for 90.2% (KuaiRec) / 99.5% (KuaiRand) of users. Here the
reference is defined for every item:

    a_{u,i} = cos(e_{s_u}, e_i),  e_{s_u} = l2-normalized mean of the embeddings of the
                                     user's 3 most recent training items (paper Sec. IV-B)

and, as a sensitivity, the l2-normalized mean over all training-seen items (the profile the
original baseline evaluator used).

Part A re-scores the saved top-10 lists of every published arm (no retraining). Part B
re-runs the per-user gate with the dense reference, reusing frozen models (no retraining).
Requires the Thesis-code ``src`` (package ``rga``) on sys.path and gate_variants.py.
"""
from __future__ import annotations

import json
import os
import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from rga.data.processed import load_processed, popularity_from_train, seen_items_from_train
from rga.eval.conflict_reference import get_conflict_reference_scores
from rga.eval.metrics import ndcg_at_k, recall_at_k
from rga.eval.semantic import semantic_conflict, user_profile_embedding, semantic_scores_to_user

import gate_variants as gv

K = 10
STATE_RECENT = 3
MODEL_FILES = {
    "behavior_cloning": "ranker_behavior_cloning.pkl",
    "iql_tabular": "ranker_iql.pkl",
    "iql_safety_constrained": "ranker_iql_safe.pkl",
    "iql_prior_ablation": "ranker_iql.pkl",
    "epsgreedy": "ranker_eps.pkl",
    "ucb": "ranker_ucb.pkl",
    "thompson": "ranker_thompson.pkl",
}


# ---------------------------------------------------------------------------
# Embeddings and user semantic states
# ---------------------------------------------------------------------------

@dataclass
class Semantics:
    emb: np.ndarray                    # (n_items, d), l2-normalized rows
    row: Dict[int, int]                # item_id -> row
    state3: Dict[int, np.ndarray]      # paper's state: last 3 training items
    profile: Dict[int, np.ndarray]     # all training-seen items (original baseline evaluator)
    emb_map: Dict[int, np.ndarray] = field(default_factory=dict)  # lazy view for rga helpers

    def ref(self, user: int, items: Iterable[int], kind: str = "state3") -> Dict[int, float]:
        vec = (self.state3 if kind == "state3" else self.profile).get(int(user))
        if vec is None:
            return {}
        items = [int(i) for i in items if int(i) in self.row]
        if not items:
            return {}
        sims = self.emb[[self.row[i] for i in items]] @ vec
        return {i: float(s) for i, s in zip(items, sims)}


def load_semantics(processed_dir: Path, embeddings_path: Path) -> Semantics:
    emb = np.load(embeddings_path).astype(np.float32)
    emb /= (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)  # as rga.eval.semantic.load_embedding_map
    items = pd.read_csv(Path(processed_dir) / "items.csv").sort_values("item_id").reset_index(drop=True)
    if len(items) != emb.shape[0]:
        raise ValueError(f"embedding rows {emb.shape[0]} != items {len(items)}")
    row = {int(i): r for r, i in enumerate(items["item_id"].astype(int))}
    _, _, _, train, _, _ = load_processed(processed_dir)
    train = train.sort_values(["user_id", "timestamp"], kind="mergesort")
    state3: Dict[int, np.ndarray] = {}
    profile: Dict[int, np.ndarray] = {}
    for u, g in train.groupby("user_id", sort=False):
        seq = [int(i) for i in g["item_id"] if int(i) in row]
        if not seq:
            continue
        recent = emb[[row[i] for i in seq[-STATE_RECENT:]]].sum(axis=0)
        n = float(np.linalg.norm(recent))
        if n > 0:
            state3[int(u)] = (recent / n).astype(np.float32)
        uniq = sorted(set(seq))
        v = emb[[row[i] for i in uniq]].mean(axis=0)
        profile[int(u)] = (v / (float(np.linalg.norm(v)) + 1e-9)).astype(np.float32)
    return Semantics(emb=emb, row=row, state3=state3, profile=profile)


# ---------------------------------------------------------------------------
# List measures
# ---------------------------------------------------------------------------

def kendall_tau_b(x: Sequence[float], y: Sequence[float]) -> float:
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    n = len(x)
    if n < 2:
        return float("nan")
    conc = disc = tx = ty = 0
    for i in range(n - 1):
        dx = np.sign(x[i + 1:] - x[i]); dy = np.sign(y[i + 1:] - y[i])
        prod = dx * dy
        conc += int((prod > 0).sum()); disc += int((prod < 0).sum())
        tx += int(((dx == 0) & (dy != 0)).sum()); ty += int(((dy == 0) & (dx != 0)).sum())
    denom = np.sqrt((conc + disc + tx) * (conc + disc + ty))
    return float((conc - disc) / denom) if denom > 0 else float("nan")


def list_measures(ranked: List[int], final_scores: Optional[Dict[int, float]], ref: Dict[int, float],
                  prefix: str) -> Dict[str, float]:
    """C (Definition 1 with given scores), C_rank (rank-position scores), R_tau, S_abs."""
    out = {f"{prefix}c_score": float("nan"), f"{prefix}c_rank": float("nan"),
           f"{prefix}r_tau": float("nan"), f"{prefix}s_abs": float("nan")}
    if not ranked or not ref:
        return out
    if final_scores is not None:
        out[f"{prefix}c_score"] = float(semantic_conflict(ranked, final_scores, ref)[0])
    out[f"{prefix}c_rank"] = float(semantic_conflict(ranked, None, ref)[0])
    vals = [ref.get(int(i), np.nan) for i in ranked]
    pos = [len(ranked) - r for r in range(len(ranked))]  # higher = earlier in list
    tau = kendall_tau_b(pos, vals) if np.all(np.isfinite(vals)) else float("nan")
    out[f"{prefix}r_tau"] = float((1.0 - tau) / 2.0) if np.isfinite(tau) else float("nan")
    out[f"{prefix}s_abs"] = float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan")
    return out


# ---------------------------------------------------------------------------
# Discovery of published arms
# ---------------------------------------------------------------------------

PU_RE = re.compile(r"outputs/(?P<ds>[^/]+)/seed_runs/seed_(?P<seed>\d+)/(?P<variant>[^/]+)/(?P<exp>[^/]+)/bandit/(?P<algo>[^/]+)/per_user_metrics\.csv$")
BASE_RE = re.compile(r"outputs/(?P<ds>[^/]+)/(?:(?:seed_runs/seed_(?P<seed>\d+)/)?(?P<variant>[^/]+)/)?(?P<exp>[^/]+)/baselines/(?P<algo>[^/]+)/per_user_metrics\.csv$")


def discover_arms(roots: Sequence[Path], dataset: str) -> pd.DataFrame:
    rows = []
    for root in roots:
        if not Path(root).exists():
            continue
        for dirpath, _, files in os.walk(root):
            if "per_user_metrics.csv" not in files or "/shards/" in dirpath.replace("\\", "/") + "/":
                continue
            p = (Path(dirpath) / "per_user_metrics.csv").as_posix()
            m = PU_RE.search(p)
            kind = "bandit"
            if not m:
                m = BASE_RE.search(p); kind = "baseline"
            if not m or m.group("ds") != dataset:
                continue
            rows.append({"path": p, "kind": kind, "seed": int(m.group("seed")) if m.group("seed") else None,
                         "variant": m.group("variant") or "", "exp": m.group("exp"), "algo": m.group("algo")})
    df = pd.DataFrame(rows)
    if len(df):
        # one file per (kind, seed, variant, algo): prefer the shortest path (no nested duplicates)
        df["plen"] = df["path"].str.len()
        df = df.sort_values("plen").drop_duplicates(["kind", "seed", "variant", "algo"]).drop(columns="plen")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Re-scoring a bandit arm with its saved model (mirrors eval_ranker_bandit)
# ---------------------------------------------------------------------------

def find_candidates(unit_dir: Path, reference_variant: str) -> Optional[Path]:
    own = unit_dir / "m3" / "candidates.jsonl"
    if own.is_file():
        return own
    man = unit_dir / "seed_unit_manifest.json"
    if man.is_file():
        cp = json.loads(man.read_text()).get("candidates_path")
        if cp:
            root = unit_dir
            while root.name != "outputs" and root.parent != root:
                root = root.parent
            for base in (root.parent, root):
                q = base / cp
                if q.is_file():
                    return q
    shared = unit_dir.parent.parent.parent / unit_dir.name / "m3" / "candidates.jsonl"
    if shared.is_file():
        return shared
    ref = unit_dir.parent.parent.parent / reference_variant / "m3" / "candidates.jsonl"
    return ref if ref.is_file() else None


@dataclass
class Context:
    train_seen: Dict[int, set]
    pop: Dict[int, float]
    test_users: List[int]


def load_context(processed_dir: Path) -> Context:
    _, _, _, train, _, test = load_processed(processed_dir)
    return Context(train_seen=seen_items_from_train(train), pop=popularity_from_train(train).to_dict(),
                   test_users=sorted(int(u) for u in test["user_id"].unique()))


def rescore_arm(model, algo: str, candidates: Dict[int, Dict], ctx: Context, users: Iterable[int]
                ) -> Dict[int, Tuple[Optional[Dict[int, float]], List[int]]]:
    """Final scores and the recomputed top-K for each user, exactly as eval_ranker_bandit."""
    if algo == "iql_prior_ablation":
        model.q_generalizer_enabled = False
    out = {}
    for u in users:
        rec = candidates.get(int(u))
        if not rec or not rec.get("items"):
            out[int(u)] = (None, [])
            continue
        cand = rec["items"]
        sset = ctx.train_seen.get(int(u), set())
        context = gv._context(rec, ctx.pop)
        try:
            ranked = model.rank_from_candidates(int(u), cand, sset, K, candidate_context=context)
        except TypeError:
            ranked = model.rank_from_candidates(int(u), cand, sset, K)
        final = None
        if hasattr(model, "score_candidates_with_gate"):
            try:
                final, _ = model.score_candidates_with_gate(int(u), cand, sset, candidate_context=context)
            except TypeError:
                final = None
        elif hasattr(model, "score_candidates"):
            try:
                final = model.score_candidates(int(u), cand, sset, candidate_context=context)
            except TypeError:
                final = None
        out[int(u)] = (final, [int(i) for i in ranked[:K]])
    return out


def evaluate_arm(arm: Dict, sem: Semantics, ctx: Context, reference_variant: str, rescore: bool) -> Tuple[pd.DataFrame, Dict]:
    """Per-user dense measures for one published arm, plus its replay record."""
    df = pd.read_csv(arm["path"])
    users = [int(u) for u in df["user_id"]]
    saved = {int(u): (json.loads(t) if isinstance(t, str) else []) for u, t in zip(df["user_id"], df["top_items"])}
    archived = dict(zip(df["user_id"].astype(int), df.get("avg_conflict", pd.Series([np.nan] * len(df)))))
    rec = {"arm": f"{arm['variant']}/{arm['algo']}", "kind": arm["kind"], "seed": arm["seed"],
           "path": arm["path"], "rescored": False}
    scored: Dict[int, Tuple[Optional[Dict[int, float]], List[int]]] = {}
    candidates = None
    if rescore and arm["kind"] == "bandit" and arm["algo"] in MODEL_FILES:
        unit = Path(arm["path"]).parents[3]  # .../<variant>/<exp>/bandit/<algo>/per_user_metrics.csv
        mpath = unit / arm["exp"] / "models" / MODEL_FILES[arm["algo"]]
        cpath = find_candidates(unit, reference_variant)
        if mpath.is_file() and cpath is not None:
            with mpath.open("rb") as h:
                model = pickle.load(h)
            candidates = gv.read_candidates(cpath)
            scored = rescore_arm(model, arm["algo"], candidates, ctx, users)
            rec.update({"rescored": True, "model": str(mpath), "candidates": str(cpath)})
    rows, c_ann_diff, rank_mismatch, n_cmp = [], [], 0, 0
    for u in users:
        ranked = saved.get(u, [])
        final = None
        if scored:
            final, recomputed = scored.get(u, (None, []))
            if recomputed != ranked:
                rank_mismatch += 1
            # replay of the original conflict
            crec = candidates.get(u) if candidates else None
            if crec is not None and ranked:
                ref_old = get_conflict_reference_scores(crec, crec["items"])
                if ref_old is None:
                    ref_old = crec.get("ann_scores") or {}
                if not ref_old:
                    uvec = user_profile_embedding(u, ctx.train_seen.get(u, set()), _EmbView(sem))
                    ref_old = semantic_scores_to_user(ranked, uvec, _EmbView(sem))
                c_old = float(semantic_conflict(ranked, final, ref_old)[0]) if ref_old else float("nan")
                a = archived.get(u, np.nan)
                if np.isfinite(c_old) or np.isfinite(a):
                    n_cmp += 1
                    c_ann_diff.append(abs(c_old - a) if (np.isfinite(c_old) and np.isfinite(a)) else np.inf)
        elif arm["kind"] == "baseline" and ranked:
            # replay of the baseline evaluator (eval_baselines._semantic_extras_for_user), using the
            # same rga helpers so float32 summation order is identical
            view = _EmbView(sem)
            uvec = user_profile_embedding(u, ctx.train_seen.get(u, set()), view)
            pref = semantic_scores_to_user(ranked, uvec, view)
            c_old = float(semantic_conflict(ranked, None, pref)[0]) if pref else float("nan")
            a = archived.get(u, np.nan)
            n_cmp += 1
            c_ann_diff.append(abs(c_old - a) if (np.isfinite(c_old) and np.isfinite(a))
                              else (0.0 if (np.isnan(c_old) and np.isnan(a)) else np.inf))
        row = {"seed": arm["seed"], "arm": rec["arm"], "kind": arm["kind"], "user_id": u}
        row.update(list_measures(ranked, final, sem.ref(u, ranked, "state3"), ""))
        row.update(list_measures(ranked, final, sem.ref(u, ranked, "profile"), "prof_"))
        rows.append(row)
    diffs = np.asarray(c_ann_diff, dtype=float)
    rec.update({"users": len(users), "replay_compared": int(n_cmp),
                "replay_max_abs_diff": float(np.max(diffs)) if diffs.size else None,
                "replay_n_over_1e9": int((diffs > 1e-9).sum()) if diffs.size else None,
                "rank_mismatch_users": int(rank_mismatch) if scored else None})
    checked = bool(scored) or arm["kind"] == "baseline"
    rec["replay_checked"] = checked
    rec["replay_passed"] = (bool(diffs.size and np.all(diffs <= 1e-9) and (not scored or rank_mismatch == 0))
                            if checked else None)
    return pd.DataFrame(rows), rec


class _EmbView(dict):
    """Minimal mapping view so rga.eval.semantic helpers can read Semantics embeddings."""
    def __init__(self, sem: Semantics):
        super().__init__()
        self._sem = sem

    def __contains__(self, key):
        return int(key) in self._sem.row

    def __getitem__(self, key):
        return self._sem.emb[self._sem.row[int(key)]]

    def __bool__(self):
        return True


def anchor_rows(candidates: Dict[int, Dict], sem: Semantics, ctx: Context, seed: int) -> pd.DataFrame:
    """Semantic-only and random top-10 lists on the same candidate pool (unseen items only)."""
    rng = np.random.default_rng(20261207 + int(seed))
    rows = []
    for u in ctx.test_users:
        rec = candidates.get(u)
        if not rec:
            continue
        sset = ctx.train_seen.get(u, set())
        elig = [int(i) for i in rec["items"] if int(i) not in sset]
        if not elig:
            continue
        ref = sem.ref(u, elig, "state3")
        if not ref:
            continue
        sem_list = [i for i, _ in sorted(ref.items(), key=lambda p: (-p[1], p[0]))[:K]]
        rnd = [int(x) for x in rng.permutation(elig)[:K]]
        for name, lst, scores in (("ANCHOR/semantic_only", sem_list, {i: ref[i] for i in sem_list}),
                                  ("ANCHOR/random", rnd, None)):
            row = {"seed": seed, "arm": name, "kind": "anchor", "user_id": u}
            row.update(list_measures(lst, scores, {i: ref[i] for i in lst}, ""))
            row.update(list_measures(lst, scores, sem.ref(u, lst, "profile"), "prof_"))
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Part B: re-gating with the dense reference
# ---------------------------------------------------------------------------

@dataclass
class DenseGrid(gv.UserGrid):
    s_abs: np.ndarray = field(default_factory=lambda: np.full(len(gv.FINE_GRID), np.nan))
    relevant_n: int = 0


def build_dense_grids(model, processed_dir: Path, candidates: Dict[int, Dict], split: str,
                      sem: Semantics) -> Dict[int, DenseGrid]:
    """As gate_variants.build_user_grids, but the gate and the evaluation both use the dense
    state3 reference over the user's eligible candidates."""
    _, _, _, train, val, test = load_processed(processed_dir)
    seen = seen_items_from_train(train)
    pop = popularity_from_train(train).to_dict()
    frame = {"val": val, "test": test}[split]
    positives = {int(u): set(int(i) for i in g["item_id"].tolist()) for u, g in frame.groupby("user_id")}
    out: Dict[int, DenseGrid] = {}
    for u, relevant in positives.items():
        rec = candidates.get(int(u))
        if not rec or not rec.get("items"):
            if split == "test":
                out[u] = DenseGrid(u, has_candidates=False, gate_reference=False)
            continue
        items = rec["items"]
        ctx = gv._context(rec, pop)
        user_seen = seen.get(int(u), set())
        iql_scores = model.iql_model.score_candidates(int(u), items, user_seen, candidate_context=ctx)
        bc_scores = model.behavior_model.score_candidates(int(u), items, user_seen, candidate_context=ctx)
        eligible = sorted(set(int(i) for i in iql_scores) | set(int(i) for i in bc_scores))
        if not eligible:
            out[u] = DenseGrid(u, has_candidates=False, gate_reference=False)
            continue
        iql_norm = gv._normalize({i: float(iql_scores.get(i, 0.0)) for i in eligible})
        bc_norm = gv._normalize({i: float(bc_scores.get(i, 0.0)) for i in eligible})
        ref = sem.ref(int(u), eligible, "state3")
        g = DenseGrid(u, has_candidates=True, gate_reference=bool(ref))
        g.relevant_n = len(relevant)
        bc_ranked = gv._rank(bc_norm)
        if ref:
            g.bc_gate_conf = g.bc_eval_conf = float(semantic_conflict(bc_ranked, bc_norm, ref)[0])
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
        out[u] = g
    return out


def _paired_bootstrap_lower(diffs: Sequence[float], n_boot: int, seed: int, confidence: float = 0.95) -> float:
    """Lower percentile bound, identical to tools/run_pipeline._paired_bootstrap_interval."""
    values = np.asarray(diffs, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return float("nan")
    if np.allclose(values, values[0], atol=1e-15, rtol=0.0):
        return float(values[0])
    rng = np.random.default_rng(int(seed))
    draws = np.empty(max(1, int(n_boot)))
    for start in range(0, len(draws), 200):
        stop = min(len(draws), start + 200)
        idx = rng.integers(0, len(values), size=(stop - start, len(values)))
        draws[start:stop] = values[idx].mean(axis=1)
    return float(np.quantile(draws, (1.0 - confidence) / 2.0))


def reselect_alpha_max(val: Dict[int, DenseGrid], grid: Sequence[float], q_weight: float, conflict_penalty: float,
                       utility_relative_margin: float = 0.01, n_boot: int = 1000, bootstrap_seed: int = 42) -> Dict:
    """Paper's validation rule with w_Q and lambda_c fixed: NDCG non-inferiority to BC
    (lower 95% paired bound >= -1% of BC NDCG); highest mean NDCG among feasible, ties by
    lower conflict then higher alpha_max. The conflict check is omitted: the per-user gate
    makes it hold by construction."""
    users = [g for g in val.values() if g.has_candidates]
    zero = gv.FINE_GRID.index(0.0)
    base_ndcg = np.array([g.ndcg[zero] for g in users])
    margin = max(0.0, utility_relative_margin) * float(base_ndcg.mean())
    rows = []
    for amax in sorted(set(float(a) for a in grid) | {0.0}):
        idx = [gv.per_user_gate_index(g, grid, amax) for g in users]
        nd = np.array([g.ndcg[j] for g, j in zip(users, idx)])
        cf = np.array([g.eval_conf[j] for g, j in zip(users, idx)])
        seed = int(bootstrap_seed) + int(round(q_weight * 1000)) * 101 + int(round(conflict_penalty * 1000)) * 17 + int(round(amax * 1000))
        lower = _paired_bootstrap_lower(nd - base_ndcg, n_boot, seed)
        rows.append({"alpha_max": amax, "val_ndcg": float(nd.mean()), "val_conflict": float(np.nanmean(cf)),
                     "ndcg_diff_lower": lower, "feasible": bool(lower >= -margin - 1e-15)})
    feas = [r for r in rows if r["feasible"]]
    sel = min(feas, key=lambda r: (-r["val_ndcg"], r["val_conflict"], -r["alpha_max"]))
    return {"selected_alpha_max": sel["alpha_max"], "grid_rows": rows}


def dense_arm_rows(grids: Dict[int, DenseGrid], chooser, arm: str, seed: int) -> pd.DataFrame:
    df = gv.arm_rows(grids, chooser, arm, seed)
    s_abs = []
    for u, g in grids.items():
        j = chooser(g)
        s_abs.append(float(g.s_abs[j]))
    df["s_abs"] = s_abs
    return df


def run_seed_part_b(unit_dir: Path, processed_dir: Path, candidates_path: Path, seed: int, sem: Semantics) -> Dict:
    with (Path(unit_dir) / "m4/models/ranker_iql_safe.pkl").open("rb") as h:
        model = pickle.load(h)
    candidates = gv.read_candidates(candidates_path)
    grid = tuple(float(v) for v in getattr(model, "mix_weight_grid", gv.ORIGINAL_GRID))
    qw = float(getattr(model.iql_model, "q_score_weight", 0.0))
    lc = float(getattr(model.iql_model, "conflict_penalty", 0.0))
    val = build_dense_grids(model, processed_dir, candidates, "val", sem)
    test = build_dense_grids(model, processed_dir, candidates, "test", sem)
    sel = reselect_alpha_max(val, grid, qw, lc)
    amax = sel["selected_alpha_max"]
    published_amax = float(model.iql_mix_weight)

    def val_mean(chooser):
        d = dense_arm_rows(val, chooser, "val", seed)
        return {"ndcg@10": float(d["ndcg@10"].mean()), "avg_conflict": float(d["avg_conflict"].mean())}

    pu_val = val_mean(lambda g: gv.per_user_gate_index(g, grid, amax))
    gval = {a: val_mean(lambda g, a=a: gv.global_index(a)) for a in gv.FINE_GRID}
    bc_c = gval[0.0]["avg_conflict"]
    g_conf = max(a for a in gv.FINE_GRID if gval[a]["avg_conflict"] <= bc_c + 1e-12)
    g_acc = min(gv.FINE_GRID, key=lambda a: (abs(gval[a]["ndcg@10"] - pu_val["ndcg@10"]), a))
    frames = [dense_arm_rows(test, lambda g: gv.per_user_gate_index(g, grid, amax), "PU", seed),
              dense_arm_rows(test, lambda g: gv.per_user_gate_index(g, grid, published_amax), "PU-published-amax", seed),
              dense_arm_rows(test, lambda g: gv.global_index(g_conf), "G-conf", seed),
              dense_arm_rows(test, lambda g: gv.global_index(g_acc), "G-acc", seed),
              dense_arm_rows(test, lambda g: gv.global_index(0.0), "BC", seed),
              dense_arm_rows(test, lambda g: gv.global_index(1.0), "IQL", seed)]
    for a in gv.FINE_GRID:
        frames.append(dense_arm_rows(test, lambda g, a=a: gv.global_index(a), f"G-grid@{a:.2f}", seed))
    for m in gv.SWEEP_MAX:
        frames.append(dense_arm_rows(test, lambda g, m=m: gv.per_user_gate_index(g, grid, m), f"PU-sweep@{m:.2f}", seed))
    rows = pd.concat(frames, ignore_index=True)
    wide = rows[rows["arm"].str.startswith("PU-sweep@")].pivot(index="user_id", columns="arm", values="alpha")
    cols = [f"PU-sweep@{m:.2f}" for m in gv.SWEEP_MAX]
    prop2 = int(np.nansum(np.diff(wide[cols].to_numpy(dtype=float), axis=1) < -1e-12))
    return {"seed": int(seed), "selected_alpha_max_dense": amax, "published_alpha_max": published_amax,
            "selection": sel, "G-conf_alpha": g_conf, "G-acc_alpha": g_acc, "prop2_violations": prop2,
            "q_score_weight": qw, "conflict_penalty": lc, "rows": rows}


# ---------------------------------------------------------------------------
# Part A statistics
# ---------------------------------------------------------------------------

PART_A_MEASURES = ("c_score", "r_tau", "s_abs")


def part_a_contrasts(rows: pd.DataFrame, reference_variant: str, n_draws: int = 10_000) -> pd.DataFrame:
    """Pre-specified family: IQL-BC, PU-BC, PU-IQL x {c_score, r_tau, s_abs}, Holm within dataset."""
    names = {"BC": f"{reference_variant}/behavior_cloning", "IQL": f"{reference_variant}/iql_tabular",
             "PU": f"{reference_variant}/iql_safety_constrained"}
    sub = rows[rows["arm"].isin(names.values())].copy()
    inv = {v: k for k, v in names.items()}
    sub["arm"] = sub["arm"].map(inv)
    out = []
    for a, b in (("IQL", "BC"), ("PU", "BC"), ("PU", "IQL")):
        for m in PART_A_MEASURES:
            diff, _, _ = gv.paired_matrix(sub, a, b, m)
            out.append({"contrast": f"{a} - {b}", "measure": m, **gv.shared_user_bootstrap(diff, n_draws=n_draws)})
    df = pd.DataFrame(out)
    df["holm_tail"] = gv.holm(df["tail"].tolist())
    return df


def ablation_contrasts(rows: pd.DataFrame, reference_variant: str, n_draws: int = 10_000) -> pd.DataFrame:
    """Full (reference PU) minus each ablation variant's PU arm on c_rank, r_tau, s_abs (rank-based,
    so every arm is comparable whether or not it could be re-scored). Holm within dataset."""
    full = f"{reference_variant}/iql_safety_constrained"
    abl = sorted(a for a in rows["arm"].unique()
                 if a.endswith("/iql_safety_constrained") and a != full and a.startswith("abl_"))
    out = []
    for a in abl:
        sub = rows[rows["arm"].isin([full, a])]
        if sub.groupby("arm")["seed"].nunique().min() < 2:
            continue
        for m in ("c_rank", "r_tau", "s_abs"):
            diff, _, _ = gv.paired_matrix(sub, full, a, m)
            if not np.isfinite(diff).any():
                continue
            out.append({"removal": a.split("/")[0], "measure": m, **gv.shared_user_bootstrap(diff, n_draws=n_draws)})
    df = pd.DataFrame(out)
    if len(df):
        df["holm_tail"] = gv.holm(df["tail"].tolist())
    return df


def arm_table(rows: pd.DataFrame) -> pd.DataFrame:
    meas = [c for c in rows.columns if c.endswith(("c_score", "c_rank", "r_tau", "s_abs"))]
    per_seed = rows.groupby(["arm", "seed"], dropna=False)[meas].mean()
    agg = per_seed.groupby("arm").agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["n_seeds"] = rows.groupby("arm")["seed"].nunique()
    return agg.reset_index()
