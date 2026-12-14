"""RQ3 with test-start histories; Check 3 on KuaiRand random exposure (EXPERIMENT_PLAN_rq3_teststart.md)."""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import gate_variants as gv
import robust_criterion as rc
from rga.data.processed import load_processed

BOOT_SEED = 20261212
POS_COLS = ("is_click", "long_view", "is_like", "is_follow", "is_comment", "is_forward", "is_profile_enter")


# ---------------------------------------------------------------------------
# Part 1: RQ3 with separate validation-start and test-start states
# ---------------------------------------------------------------------------

def run_seed_ts(unit_dir: Path, processed_dir: Path, candidates_path: Path, seed: int, sem_val, sem_test) -> Dict:
    """robust_criterion.run_seed with validation grids under sem_val and test grids under sem_test (no Cal arms)."""
    with (Path(unit_dir) / "m4/models/ranker_iql_safe.pkl").open("rb") as h:
        model = pickle.load(h)
    candidates = gv.read_candidates(candidates_path)
    grid = tuple(float(v) for v in getattr(model, "mix_weight_grid", gv.ORIGINAL_GRID))
    qw = float(getattr(model.iql_model, "q_score_weight", 0.0))
    lc = float(getattr(model.iql_model, "conflict_penalty", 0.0))
    val = rc.build_grids(model, processed_dir, candidates, "val", sem_val)
    test = rc.build_grids(model, processed_dir, candidates, "test", sem_test)
    FG = rc.FG
    frames, sel = [], {}
    gl = lambda a: (lambda g: FG.index(round(float(a), 10)))  # noqa: E731
    for crit, tag in (("own", ""), ("c_b", "-Cb"), ("r_tau", "-Rtau")):
        s = rc.reselect_alpha_max(val, grid, qw, lc, crit)
        amax = s["selected_alpha_max"]
        pu = lambda g, amax=amax, crit=crit: rc.gate_index(g, grid, amax, crit)  # noqa: E731
        pu_val_ndcg = rc._val_mean(val, pu, "ndcg@10")
        gv_crit = {a: rc._val_mean(val, gl(a), crit) for a in FG}
        gv_ndcg = {a: rc._val_mean(val, gl(a), "ndcg@10") for a in FG}
        g_conf = max(a for a in FG if gv_crit[a] <= gv_crit[0.0] + 1e-12)
        g_acc = min(FG, key=lambda a: (abs(gv_ndcg[a] - pu_val_ndcg), a))
        frames += [rc.arm_rows(test, pu, "PU" + tag, seed),
                   rc.arm_rows(test, gl(g_conf), "G-conf" + tag, seed),
                   rc.arm_rows(test, gl(g_acc), "G-acc" + tag, seed)]
        if crit == "own":
            frames.append(rc.arm_rows(test, lambda g, amax=amax: rc.gate_index(g, (amax,), amax, "own"), "PU-bin", seed))
        sel[crit] = {"alpha_max": amax, "G-conf": g_conf, "G-acc": g_acc, "pu_val_ndcg": pu_val_ndcg}
    frames += [rc.arm_rows(test, gl(0.0), "BC", seed), rc.arm_rows(test, gl(1.0), "IQL", seed)]
    for a in FG:
        frames.append(rc.arm_rows(test, gl(a), f"G-grid@{a:.2f}", seed))
    return {"seed": int(seed), "selection": sel, "rows": pd.concat(frames, ignore_index=True)}


FAMILY = ((("PU", "G-conf"), ("own", "c_q", "c_b", "r_tau", "ndcg@10")),
          (("PU", "G-acc"), ("own", "c_q", "c_b", "r_tau", "ndcg@10")))


def state_robustness(ts: pd.DataFrame, pipe: pd.DataFrame, measures=("own", "c_q", "c_b", "r_tau")) -> List[Dict]:
    out = []
    for _, r in ts[ts.measure.isin(measures)].iterrows():
        m = pipe[(pipe.contrast == r.contrast) & (pipe.measure == r.measure)]
        if not len(m):
            continue
        p = m.iloc[0]
        p_sign = 1 if p.ci_low > 0 else (-1 if p.ci_high < 0 else 0)
        t_sign = 1 if r.ci_low > 0 else (-1 if r.ci_high < 0 else 0)
        out.append({"contrast": r.contrast, "measure": r.measure, "pipeline": float(p.effect), "teststart": float(r.effect),
                    "teststart_ci": [float(r.ci_low), float(r.ci_high)],
                    "verdict": "state-robust" if (p_sign != 0 and t_sign == p_sign) else "state-dependent"})
    return out


def cold_share(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> Dict:
    tr = set(train.item_id.astype(int)); tv = tr | set(val.item_id.astype(int))
    it = test.item_id.astype(int)
    return {"test_rows": int(len(test)), "no_train_interaction": float((~it.isin(tr)).mean()),
            "no_train_or_val_interaction": float((~it.isin(tv)).mean())}


# ---------------------------------------------------------------------------
# Part 2: KuaiRand random exposure
# ---------------------------------------------------------------------------

def random_pairs(raw_csv: Path, processed_dir: Path) -> Tuple[pd.DataFrame, int, Dict]:
    """Random-log exposures as (user_id, item_id, label) in processed ids, the cutoff T (seconds), and mapping info."""
    head = pd.read_csv(raw_csv, nrows=0).columns
    cols = ["user_id", "video_id", "time_ms"] + [c for c in POS_COLS + ("is_hate",) if c in head]
    raw = pd.read_csv(raw_csv, usecols=cols)
    t_cut = int(pd.to_numeric(raw.time_ms, errors="coerce").min() // 1000)
    pos = np.zeros(len(raw), dtype=bool)
    for c in POS_COLS:
        if c in raw.columns:
            pos |= pd.to_numeric(raw[c], errors="coerce").fillna(0).to_numpy() > 0
    if "is_hate" in raw.columns:
        pos &= ~(pd.to_numeric(raw["is_hate"], errors="coerce").fillna(0).to_numpy() > 0)
    raw["label"] = pos.astype(int)
    users = pd.read_csv(Path(processed_dir) / "users.csv", usecols=["user_id", "user_raw"])
    items = pd.read_csv(Path(processed_dir) / "items.csv", usecols=["item_id", "item_raw"])
    m = raw.merge(users, left_on="user_id", right_on="user_raw", suffixes=("_raw", "")) \
           .merge(items, left_on="video_id", right_on="item_raw")
    info = {"rows": int(len(raw)), "users": int(raw.user_id.nunique()),
            "users_mapped_share": float(raw.user_id.isin(users.user_raw).mean() if len(raw) else 0.0),
            "user_share_mapped": float(pd.Series(raw.user_id.unique()).isin(users.user_raw).mean()),
            "rows_item_mapped_share": float(raw.video_id.isin(items.item_raw).mean()),
            "positive_rate": float(raw.label.mean()), "t_cut": t_cut}
    p = m.groupby(["user_id", "item_id"], as_index=False)["label"].max()
    info["pairs"] = int(len(p)); info["pair_positive_rate"] = float(p.label.mean())
    return p, t_cut, info


def pre_history(processed_dir: Path, t_cut: int) -> pd.DataFrame:
    _, _, _, train, val, test = load_processed(processed_dir)
    h = pd.concat([train, val, test], ignore_index=True)
    return h[h.timestamp.astype("int64") < int(t_cut)].copy()


def user_sets(pairs: pd.DataFrame, hist: pd.DataFrame, keep_items: Optional[set] = None) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    seen = {int(u): set(int(i) for i in g.item_id) for u, g in hist.groupby("user_id")}
    out = {}
    for u, g in pairs.groupby("user_id"):
        u = int(u)
        if u not in seen:
            continue
        g = g[~g.item_id.astype(int).isin(seen[u])]
        if keep_items is not None:
            g = g[g.item_id.astype(int).isin(keep_items)]
        if g.label.nunique() < 2:
            continue
        out[u] = (g.item_id.astype(int).to_numpy(), g.label.astype(int).to_numpy())
    return out


def _auc(s: np.ndarray, y: np.ndarray) -> float:
    sp, sn = s[y == 1], s[y == 0]
    return float((sp[:, None] > sn[None, :]).mean() + 0.5 * (sp[:, None] == sn[None, :]).mean())


def per_user_auc(scorers: Dict[str, Callable[[int, np.ndarray], Optional[np.ndarray]]],
                 sets: Dict[int, Tuple[np.ndarray, np.ndarray]]) -> pd.DataFrame:
    """One row per user scored by every scorer (users any scorer cannot score are dropped for all)."""
    rows = []
    for u, (items, y) in sets.items():
        r = {"user_id": u, "n": int(len(y)), "n_pos": int(y.sum())}
        ok = True
        for k, f in scorers.items():
            s = f(u, items)
            if s is None:
                ok = False; break
            r[k] = _auc(np.asarray(s, dtype=float), y)
        if ok:
            rows.append(r)
    return pd.DataFrame(rows)


def sem_scorer(sem) -> Callable[[int, np.ndarray], Optional[np.ndarray]]:
    def f(u, items):
        d = sem.ref(int(u), [int(i) for i in items], "state3")
        if not d or len(d) < len(items):
            return None
        return np.array([d[int(i)] for i in items])
    return f


def pop_scorer(counts: Dict[int, int]) -> Callable[[int, np.ndarray], np.ndarray]:
    return lambda u, items: np.log1p(np.array([counts.get(int(i), 0) for i in items], dtype=float))


def summarize(t: pd.DataFrame, names, n_boot: int = 10_000, seed: int = BOOT_SEED) -> Dict:
    rng = np.random.default_rng(seed)
    n = len(t)
    idx = rng.integers(0, n, size=(n_boot, n))
    pop = t["pop"].to_numpy()
    pb = pop[idx].mean(axis=1)
    res = {"n_users": int(n), "pairs": int(t.n.sum()), "positives": int(t.n_pos.sum())}
    for k in names:
        a = t[k].to_numpy()
        b = a[idx].mean(axis=1)
        d = b - pb
        res[k] = {"auc": float(a.mean()), "ci": [float(np.quantile(b, .025)), float(np.quantile(b, .975))],
                  "minus_pop": float(a.mean() - pop.mean()),
                  "minus_pop_ci": [float(np.quantile(d, .025)), float(np.quantile(d, .975))]}
    return res


def passes(r: Dict) -> bool:
    return bool(r["ci"][0] > 0.5 and r["minus_pop_ci"][0] > 0)


def at_chance(r: Dict) -> bool:
    return bool(r["ci"][0] <= 0.5 <= r["ci"][1])


def decide_random(res: Dict, controls=("svd64", "mf"), refs=("minilm_id", "tags")) -> Dict:
    ctrl = {c: passes(res[c]) for c in controls if c in res}
    out = {"controls": ctrl}
    if not any(ctrl.values()):
        out["verdict"] = "inconclusive (no positive control passes)"
        out["references"] = {r: "inconclusive" for r in refs}
        return out
    refv = {}
    for r in refs:
        if r not in res:
            continue
        negs = [res[k] for k in (f"{r}_perm", f"{r}_gauss") if k in res]
        if not passes(res[r]):
            refv[r] = "fails"
        elif all(at_chance(x) for x in negs):
            refv[r] = "passes"
        else:
            refv[r] = "inconclusive (negative control not at chance)"
    out["references"] = refv
    out["verdict"] = "control passes"
    return out
