"""Text-rich replication of the reference audit on MIND-small (EXPERIMENT_PLAN_mind_replication.md).

Self-contained: numpy, pandas, scipy (+ sentence-transformers only to encode text on Kaggle).
"""
from __future__ import annotations

import json
import math
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

K = 10
MIN_CANDS = 20
GATE_GRID = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
FINE = tuple(round(0.05 * k, 10) for k in range(21))
GATE_IDX = [FINE.index(a) for a in GATE_GRID]
PLACEBO_SEED = 20261216
TOL = 1e-12


# ----------------------------------------------------------------------------- measures
def minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo <= 1e-12:
        return np.zeros_like(x, dtype=float)
    return (x - lo) / (hi - lo)


def conf(f: np.ndarray, a: np.ndarray) -> float:
    """Definition 1: mean |minmax(f) - minmax(a)| over the list (as rga.eval.semantic.semantic_conflict)."""
    return float(np.mean(np.abs(minmax(np.asarray(f, float)) - minmax(np.asarray(a, float)))))


def kendall_tau_b(x: Sequence[float], y: Sequence[float]) -> float:
    x = np.asarray(x, float); y = np.asarray(y, float)
    n = len(x)
    if n < 2:
        return float("nan")
    iu = np.triu_indices(n, 1)
    dx = np.sign(x[iu[1]] - x[iu[0]]); dy = np.sign(y[iu[1]] - y[iu[0]])
    prod = dx * dy
    conc = int((prod > 0).sum()); disc = int((prod < 0).sum())
    tx = int(((dx == 0) & (dy != 0)).sum()); ty = int(((dy == 0) & (dx != 0)).sum())
    denom = math.sqrt((conc + disc + tx) * (conc + disc + ty))
    return float((conc - disc) / denom) if denom > 0 else float("nan")


def r_tau(a_list: np.ndarray) -> float:
    pos = np.arange(len(a_list), 0, -1, dtype=float)
    t = kendall_tau_b(pos, a_list)
    return float((1.0 - t) / 2.0) if np.isfinite(t) else float("nan")


def ndcg_at_k(order: np.ndarray, rel: np.ndarray, k: int = K) -> float:
    gains = rel[order[:k]].astype(float)
    dcg = float((gains / np.log2(np.arange(2, len(gains) + 2))).sum())
    ideal = int(min(rel.sum(), k))
    if ideal == 0:
        return 0.0
    return dcg / float((1.0 / np.log2(np.arange(2, ideal + 2))).sum())


def topk(scores: np.ndarray, k: int = K) -> np.ndarray:
    """Descending score, ties by candidate position (stable)."""
    return np.lexsort((np.arange(len(scores)), -scores))[:k]


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


# ----------------------------------------------------------------------------- data
def load(data_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    news = pd.read_csv(data_dir / "news.tsv", sep="\t", header=None, quoting=3,
                       names=["nid", "category", "subcategory", "title", "abstract", "url", "te", "ae"])
    beh = pd.read_csv(data_dir / "behaviors.tsv", sep="\t", header=None, quoting=3,
                      names=["iid", "uid", "time", "history", "imps"])
    beh["time"] = pd.to_datetime(beh["time"], format="%m/%d/%Y %I:%M:%S %p")
    return news, beh


@dataclass
class Prepared:
    nid: List[str]
    row: Dict[str, int]
    cat: np.ndarray
    subcat: np.ndarray
    text: List[str]
    imps: pd.DataFrame          # one row per impression: iid, uid, time, split, cands (row idx), labels
    hist_field: Dict[str, List[int]]
    clicks: pd.DataFrame        # uid, time, item (row idx), from impressions
    val_start: pd.Timestamp
    test_start: pd.Timestamp


def prepare(news: pd.DataFrame, beh: pd.DataFrame) -> Prepared:
    news = news.drop_duplicates("nid").reset_index(drop=True)
    row = {n: i for i, n in enumerate(news["nid"])}
    days = sorted(beh["time"].dt.normalize().unique())
    test_start, val_start = pd.Timestamp(days[-1]), pd.Timestamp(days[-2])
    hist_field = {}
    for uid, h in beh.groupby("uid")["history"].first().items():
        hist_field[uid] = [row[x] for x in str(h).split() if x in row] if isinstance(h, str) else []
    recs, clk = [], []
    for r in beh.itertuples(index=False):
        c, y = [], []
        for tok in str(r.imps).split():
            n, lab = tok.rsplit("-", 1)
            if n in row:
                c.append(row[n]); y.append(int(lab))
        split = "test" if r.time >= test_start else ("val" if r.time >= val_start else "train")
        recs.append((r.iid, r.uid, r.time, split, np.asarray(c, int), np.asarray(y, int)))
        for i, l in zip(c, y):
            if l:
                clk.append((r.uid, r.time, i))
    imps = pd.DataFrame(recs, columns=["iid", "uid", "time", "split", "cands", "labels"])
    clicks = pd.DataFrame(clk, columns=["uid", "time", "item"]).sort_values(["uid", "time"], kind="mergesort")
    text = (news["title"].fillna("") + ". " + news["abstract"].fillna("")).tolist()
    cat_codes = pd.factorize(news["category"].fillna(""))[0]
    sub_codes = pd.factorize(news["subcategory"].fillna(""))[0]
    return Prepared(news["nid"].tolist(), row, cat_codes, sub_codes, text, imps, hist_field, clicks, val_start, test_start)


class History:
    """User click sequences: release history field, then impression clicks by time."""

    def __init__(self, p: Prepared):
        self.field = p.hist_field
        self.seq: Dict[str, Tuple[List[pd.Timestamp], List[int]]] = {}
        for uid, g in p.clicks.groupby("uid", sort=False):
            self.seq[uid] = (list(g["time"]), list(g["item"]))

    def before(self, uid: str, t: pd.Timestamp) -> List[int]:
        h = list(self.field.get(uid, []))
        if uid in self.seq:
            ts, it = self.seq[uid]
            h += it[:bisect_left(ts, t)]
        return h


def transitions_and_pop(p: Prepared, hist: History, n_items: int):
    """Consecutive-click transition matrix and popularity from history before the validation day."""
    from scipy.sparse import coo_matrix
    a, b = [], []
    pop = np.zeros(n_items)
    for uid in set(p.hist_field) | set(hist.seq):
        s = hist.before(uid, p.val_start)
        if len(s) >= 2:
            a += s[:-1]; b += s[1:]
        np.add.at(pop, s, 1)
    T = coo_matrix((np.ones(len(a)), (a, b)), shape=(n_items, n_items)).tocsr()
    return T, pop


def svd_factors(p: Prepared, hist: History, n_items: int, k: int = 64, seed: int = 20261210):
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import svds
    users = sorted(set(p.hist_field) | set(hist.seq))
    urow = {u: r for r, u in enumerate(users)}
    rr, cc = [], []
    for u in users:
        s = set(hist.before(u, p.val_start))
        rr += [urow[u]] * len(s); cc += list(s)
    X = coo_matrix((np.ones(len(rr)), (rr, cc)), shape=(len(users), n_items)).tocsr()
    X.data[:] = 1.0
    v0 = np.random.default_rng(seed).random(min(X.shape))
    u_, s, vt = svds(X.astype(np.float64), k=k, v0=v0)
    item = (vt.T * np.sqrt(s)).astype(np.float32)
    user = {u: (u_[r] * np.sqrt(s)).astype(np.float32) for u, r in urow.items()}
    return item, user


class RecentPop:
    """Clicks on an item by all users in the 24 h before t."""

    def __init__(self, clicks: pd.DataFrame):
        self.t = {i: np.sort(g["time"].values.astype("datetime64[s]").astype(np.int64))
                  for i, g in clicks.groupby("item")}

    def __call__(self, items: np.ndarray, t: pd.Timestamp) -> np.ndarray:
        now = np.datetime64(t, "s").astype(np.int64)
        out = np.zeros(len(items))
        for j, i in enumerate(items):
            arr = self.t.get(int(i))
            if arr is not None:
                out[j] = np.searchsorted(arr, now) - np.searchsorted(arr, now - 86400)
        return np.log1p(out)


def normed(emb: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(emb, axis=1, keepdims=True)
    return (emb / np.where(n > 0, n, 1.0)).astype(np.float32)


def state_vec(emb_n: np.ndarray, items: List[int], w: int = 3) -> Optional[np.ndarray]:
    if not items:
        return None
    v = emb_n[items[-w:]].sum(axis=0)
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 0 else None


def category_embedding(p: Prepared) -> np.ndarray:
    nc, ns = int(p.cat.max()) + 1, int(p.subcat.max()) + 1
    e = np.zeros((len(p.cat), nc + ns), dtype=np.float32)
    e[np.arange(len(p.cat)), p.cat] = 1.0
    e[np.arange(len(p.cat)), nc + p.subcat] = 1.0
    return e


def placebo(emb: np.ndarray, kind: str, seed: int = PLACEBO_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == "perm":
        return emb[rng.permutation(emb.shape[0])]
    return rng.standard_normal(emb.shape).astype(np.float32)


# ----------------------------------------------------------------------------- per-impression grids
def b_scores(T, pop: np.ndarray, hist_items: List[int], cands: np.ndarray) -> np.ndarray:
    s = 0.1 * np.log1p(pop[cands])
    for h in hist_items[-5:]:
        s = s + np.log1p(np.asarray(T[h, cands].todense()).ravel())
    return s


def impression_grid(b: np.ndarray, e: np.ndarray, labels: np.ndarray, refs: Dict[str, np.ndarray]):
    """Per alpha on the fine grid: NDCG@10 and, per reference, (Conf, C_b, R_tau); plus each list's top items."""
    bh, eh = minmax(b), minmax(e)
    nd = np.empty(len(FINE)); M = {r: np.full((len(FINE), 3), np.nan) for r in refs}
    tops = []
    for j, a in enumerate(FINE):
        g = (1 - a) * bh + a * eh
        top = topk(g)
        tops.append(top)
        nd[j] = ndcg_at_k(top, labels)
        for r, av in refs.items():
            al = av[top]
            M[r][j] = (conf(g[top], al), conf(b[top], al), r_tau(al))
    return nd, M, tops


def gate_choice(own: np.ndarray, alpha_max: float) -> int:
    """Index on FINE of the largest gate-grid alpha <= alpha_max with own Conf <= BC's."""
    best = 0
    for a, j in zip(GATE_GRID, GATE_IDX):
        if a <= alpha_max + 1e-12 and own[j] <= own[0] + TOL:
            best = j
    return best


# ----------------------------------------------------------------------------- statistics
def user_means(df: pd.DataFrame, col: str) -> pd.Series:
    return df.groupby("uid")[col].mean().dropna()


def boot(values: np.ndarray, n_draws: int = 10_000, seed: int = 20261216) -> Dict:
    v = np.asarray(values, float); v = v[np.isfinite(v)]
    rng = np.random.default_rng(seed)
    n = len(v)
    draws = np.array([v[rng.integers(0, n, n)].mean() for _ in range(n_draws)])
    lo, hi = np.quantile(draws, [0.025, 0.975])
    tail = min(1.0, 2.0 * (1 + min((draws <= 0).sum(), (draws >= 0).sum())) / (n_draws + 1))
    return {"effect": float(v.mean()), "ci_low": float(lo), "ci_high": float(hi), "p": float(tail), "n_users": int(n)}


def holm(ps: Sequence[float]) -> List[float]:
    m = len(ps); order = np.argsort(ps); adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj.tolist()


def category_validity(emb_n: np.ndarray, cat: np.ndarray, n_q: int = 3000, k: int = 10, seed: int = 20261216) -> Dict:
    rng = np.random.default_rng(seed)
    q = rng.choice(len(cat), size=min(n_q, len(cat)), replace=False)
    counts = np.bincount(cat)
    prec, chance = [], []
    for i in q:
        s = emb_n @ emb_n[i]; s[i] = -np.inf
        nn = np.argpartition(-s, k)[:k]
        prec.append(float((cat[nn] == cat[i]).mean()))
        chance.append((counts[cat[i]] - 1) / (len(cat) - 1))
    return {"V1": float(np.mean(prec)), "chance": float(np.mean(chance)), "ratio": float(np.mean(prec) / np.mean(chance)),
            "n_categories": int(len(counts))}


# ----------------------------------------------------------------------------- driver
def run(data_dir: Path, out: Path, text_emb: np.ndarray, log=print, n_draws: int = 10_000) -> Dict:
    out.mkdir(parents=True, exist_ok=True)
    news, beh = load(data_dir)
    p = prepare(news, beh)
    n = len(p.nid)
    assert text_emb.shape[0] == n, (text_emb.shape, n)
    hist = History(p)
    T, pop = transitions_and_pop(p, hist, n)
    svd_item, svd_user = svd_factors(p, hist, n)
    rp = RecentPop(p.clicks)
    E = {"text": normed(text_emb), "cat": normed(category_embedding(p)),
         "perm": normed(placebo(text_emb, "perm")), "gauss": normed(placebo(text_emb, "gauss"))}
    svd_n = normed(svd_item)
    rec = {"n_items": n, "val_start": str(p.val_start), "test_start": str(p.test_start),
           "impressions": {s: int((p.imps.split == s).sum()) for s in ("train", "val", "test")}}
    rec["V1"] = category_validity(E["text"], p.cat)
    log("V1", rec["V1"])
    ev = p.imps[p.imps.split.isin(["val", "test"])]
    ev = ev[(ev.cands.map(len) >= MIN_CANDS) & (ev.labels.map(lambda y: int(y.sum())) >= 1)].reset_index(drop=True)
    rec["evaluated"] = {s: int((ev.split == s).sum()) for s in ("val", "test")}
    log("evaluated", rec["evaluated"])
    rng = np.random.default_rng(PLACEBO_SEED)
    meta, ND, MM, AUCS, ANCH = [], [], {r: [] for r in ("text", "cat", "ret", "perm", "gauss")}, [], []
    for k_, r in enumerate(ev.itertuples(index=False)):
        h_now = hist.before(r.uid, r.time); h_tb = hist.before(r.uid, p.val_start)
        st = {name: state_vec(E[name], h_now) for name in E}
        if st["text"] is None:
            continue
        c, y = r.cands, r.labels
        refs = {name: E[name][c] @ st[name] for name in E}
        sims = E["text"] @ st["text"]
        top200 = set(np.argpartition(-sims, 200)[:200].tolist())
        refs["ret"] = np.array([refs["text"][j] if int(c[j]) in top200 else 0.0 for j in range(len(c))])
        b = b_scores(T, pop, h_now, c); e = rp(c, r.time)
        nd, M, tops = impression_grid(b, e, y, refs)
        meta.append((r.iid, r.uid, r.split)); ND.append(nd)
        for name in MM:
            MM[name].append(M[name])
        if r.split == "test":
            pos, neg = y == 1, y == 0
            sc = {"text": refs["text"], "cat": refs["cat"], "B": b, "E": e, "pop": np.log1p(pop[c])}
            ssv = state_vec(svd_n, h_now)
            sc["svd"] = svd_n[c] @ ssv if ssv is not None else None
            uv = svd_user.get(r.uid)
            sc["mf"] = svd_item[c] @ uv if uv is not None else None
            sbt = state_vec(E["text"], h_tb); sbc = state_vec(E["cat"], h_tb); sbs = state_vec(svd_n, h_tb)
            sc["text_tb"] = E["text"][c] @ sbt if sbt is not None else None
            sc["cat_tb"] = E["cat"][c] @ sbc if sbc is not None else None
            sc["svd_tb"] = svd_n[c] @ sbs if sbs is not None else None
            sc["B_tb"] = b_scores(T, pop, h_tb, c) if h_tb else None
            AUCS.append({"uid": r.uid, **{kk: (auc(v[pos], v[neg]) if v is not None else np.nan) for kk, v in sc.items()}})
            sem = topk(refs["text"]); rnd = rng.permutation(len(c))[:K]
            ANCH.append({"uid": r.uid, "sem_rtau": r_tau(refs["text"][sem]), "rnd_rtau": r_tau(refs["text"][rnd]),
                         "sem_cb": conf(b[sem], refs["text"][sem]), "rnd_cb": conf(b[rnd], refs["text"][rnd])})
        if k_ % 5000 == 0:
            log("impression", k_, "of", len(ev), flush=True)
    meta = pd.DataFrame(meta, columns=["iid", "uid", "split"]); ND = np.vstack(ND)
    MM = {k: np.stack(v) for k, v in MM.items()}  # (n_imp, 21, 3)
    rec["evaluated_with_history"] = {s: int((meta.split == s).sum()) for s in ("val", "test")}
    np.save(out / "nd.npy", ND)
    for k, v in MM.items():
        np.save(out / f"M_{k}.npy", v)
    meta.to_csv(out / "meta.csv", index=False)
    val, test = (meta.split == "val").values, (meta.split == "test").values

    # Check 1: constant share of EV and BC lists (R_tau undefined)
    rec["constant_share"] = {k: {"BC": float(np.isnan(v[test, 0, 2]).mean()), "EV": float(np.isnan(v[test, -1, 2]).mean())}
                             for k, v in MM.items()}
    log("constant share", rec["constant_share"])

    # selection per gating reference
    def select(rname):
        own = MM[rname][:, :, 0]
        nd_bc = ND[val, 0].mean()
        res = {}
        for am in GATE_GRID:
            ch = np.array([gate_choice(own[i], am) for i in np.where(val)[0]])
            res[am] = ND[np.where(val)[0], ch].mean()
        ok = [am for am in GATE_GRID if res[am] >= 0.99 * nd_bc]
        amax = max(ok, key=lambda a: (res[a], a)) if ok else 0.0
        vo = own[val].mean(axis=0)
        gconf = max([j for j in range(len(FINE)) if vo[j] <= vo[0] + 1e-12] or [0])
        gate_nd = res[amax]
        vn = ND[val].mean(axis=0)
        gacc = min(range(len(FINE)), key=lambda j: (abs(vn[j] - gate_nd), -j))
        return {"alpha_max": amax, "G-conf": FINE[gconf], "G-acc": FINE[gacc], "j_conf": gconf, "j_acc": gacc}

    rows = []
    sel = {}
    for g in ("text", "perm", "gauss", "cat"):
        sel[g] = select(g)
        own = MM[g][:, :, 0]
        jg = np.array([gate_choice(own[i], sel[g]["alpha_max"]) for i in range(len(meta))])
        for arm, jj in (("BC", np.zeros(len(meta), int)), ("EV", np.full(len(meta), len(FINE) - 1)), ("Gate", jg),
                        ("G-conf", np.full(len(meta), sel[g]["j_conf"])), ("G-acc", np.full(len(meta), sel[g]["j_acc"]))):
            for scored in ({g, "text"} if g in ("perm", "gauss") else {g}):
                vals = MM[scored][np.arange(len(meta)), jj]
                bc = MM[scored][:, 0]
                rows.append(pd.DataFrame({"uid": meta.uid, "split": meta.split, "gate_ref": g, "scored_ref": scored, "arm": arm,
                                          "own": vals[:, 0], "c_b": vals[:, 1], "r_tau": vals[:, 2], "ndcg": ND[np.arange(len(meta)), jj],
                                          "viol_own": (vals[:, 0] > bc[:, 0] + TOL).astype(float),
                                          "viol_c_b": (vals[:, 1] > bc[:, 1] + TOL).astype(float),
                                          "viol_r_tau": (vals[:, 2] > bc[:, 2] + TOL).astype(float)}))
    rows = pd.concat(rows, ignore_index=True)
    rows = rows[rows.split == "test"]
    rows.to_csv(out / "arm_rows_test.csv.gz", index=False)
    rec["selection"] = sel
    log("selection", sel)

    def contrast(gate_ref, scored, a, b_, m):
        sub = rows[(rows.gate_ref == gate_ref) & (rows.scored_ref == scored)]
        wa = sub[sub.arm == a].groupby("uid")[m].mean(); wb = sub[sub.arm == b_].groupby("uid")[m].mean()
        d = (wa - wb).dropna().values
        return boot(d, n_draws)

    con = []
    for g in ("text", "perm", "gauss", "cat"):
        for comp in ("G-conf", "G-acc"):
            for m in ("own", "c_b", "r_tau", "ndcg"):
                con.append({"gate_ref": g, "scored_ref": g, "contrast": f"Gate - {comp}", "measure": m, **contrast(g, g, "Gate", comp, m)})
    for g in ("perm", "gauss"):
        for m in ("own", "c_b", "r_tau", "ndcg"):
            con.append({"gate_ref": g, "scored_ref": "text", "contrast": "PlaceboGate - realGate", "measure": m,
                        **_cross(rows, g, m, n_draws)})
    # RQ1 analogue: EV - BC under every reference (lists do not depend on the reference)
    for rname in ("ret", "text", "cat", "perm", "gauss"):
        d = (MM[rname][test, -1] - MM[rname][test, 0])
        df = pd.DataFrame({"uid": meta.uid[test].values, "own": d[:, 0], "c_b": d[:, 1], "r_tau": d[:, 2]})
        for m in ("own", "c_b", "r_tau"):
            con.append({"gate_ref": "-", "scored_ref": rname, "contrast": "EV - BC", "measure": m, **boot(user_means(df, m).values, n_draws)})
    con = pd.DataFrame(con)
    for (g, s_, c_), idx in con.groupby(["gate_ref", "scored_ref", "contrast"]).groups.items():
        con.loc[idx, "p_holm"] = holm(con.loc[idx, "p"].tolist())
    con.to_csv(out / "contrasts.csv", index=False)
    # violation rates of placebo-gated lists under R_text
    rec["cross_eval_violation"] = {g: float(rows[(rows.gate_ref == g) & (rows.scored_ref == "text") & (rows.arm == "Gate")]["viol_own"].mean())
                                   for g in ("perm", "gauss")}
    rec["violation_test"] = rows.groupby(["gate_ref", "scored_ref", "arm"])[["viol_own", "viol_c_b", "viol_r_tau"]].mean().reset_index().to_dict("records")

    # Check 3: engagement validity
    A = pd.DataFrame(AUCS); A.to_csv(out / "validity_auc_test.csv.gz", index=False)
    val3 = {}
    for col in [c for c in A.columns if c != "uid"]:
        um = user_means(A, col).values
        if len(um):
            val3[col] = boot(um, 2000)
    controls = [c for c in ("svd", "mf", "B") if c in val3]
    passing = [c for c in controls if val3[c]["ci_low"] > 0.55]
    controls_tb = [c for c in ("svd_tb", "B_tb", "mf") if c in val3]
    passing_tb = [c for c in controls_tb if val3[c]["ci_low"] > 0.55]
    def verdict(refcols, passing_):
        if not passing_:
            return {r: "inconclusive" for r in refcols}
        return {r: ("passes" if val3[r]["ci_low"] > 0.55 else "fails") for r in refcols if r in val3}
    rec["validity"] = {"auc": val3, "passing_controls": passing, "verdict": verdict(["text", "cat"], passing),
                       "passing_controls_tb": passing_tb, "verdict_tb": verdict(["text_tb", "cat_tb"], passing_tb)}
    log("validity", json.dumps(rec["validity"], default=float)[:2000])
    An = pd.DataFrame(ANCH)
    rec["anchors"] = {c: boot(user_means(An, c).values, 2000) for c in An.columns if c != "uid"}

    # Check 5 decision (placebo rule)
    dec = {}
    for comp in ("G-conf", "G-acc"):
        for m in ("own", "c_b", "r_tau"):
            real = con[(con.gate_ref == "text") & (con.contrast == f"Gate - {comp}") & (con.measure == m)].iloc[0]
            if not (real.ci_high < 0):
                continue
            pl = {}
            for g in ("perm", "gauss"):
                x = con[(con.gate_ref == g) & (con.scored_ref == g) & (con.contrast == f"Gate - {comp}") & (con.measure == m)].iloc[0]
                pl[g] = {"effect": float(x.effect), "excl0": bool(x.ci_high < 0 or x.ci_low > 0), "ratio": float(x.effect / real.effect)}
            dec[f"{comp}/{m}"] = {"real": float(real.effect), "placebo": pl}
    ag = all(v["excl0"] and v["ratio"] >= 0.75 for d in dec.values() for v in d["placebo"].values())
    rd = all((not v["excl0"]) or v["ratio"] < 0.25 for d in dec.values() for v in d["placebo"].values())
    rec["placebo_decision"] = {"cells": dec, "verdict": "reference-agnostic" if (dec and ag) else ("reference-dependent" if (dec and rd) else "mixed")}
    log("placebo decision", rec["placebo_decision"]["verdict"])
    (out / "record.json").write_text(json.dumps(rec, indent=1, default=float))
    return rec


def _cross(rows: pd.DataFrame, g: str, m: str, n_draws: int) -> Dict:
    a = rows[(rows.gate_ref == g) & (rows.scored_ref == "text") & (rows.arm == "Gate")].groupby("uid")[m].mean()
    b = rows[(rows.gate_ref == "text") & (rows.scored_ref == "text") & (rows.arm == "Gate")].groupby("uid")[m].mean()
    return boot((a - b).dropna().values, n_draws)
