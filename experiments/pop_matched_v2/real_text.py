"""Real-text (KuaiRec) and tag (KuaiRand) semantic references, validity gate, and
stricter-positive re-evaluation. Plan: EXPERIMENT_PLAN_real_text_reference.md.

Every function writes or consumes embeddings aligned to the processed items.csv row order
(sorted by item_id), so dense_reference.load_semantics can use them unchanged.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

TEXT_FIELDS = ("caption", "manual_cover_text", "topic_tag",
               "first_level_category_name", "second_level_category_name", "third_level_category_name")
EMPTY = {"", "nan", "none", "null", "[]", "{}", "unknown", "UNKNOWN"}


# ---------------------------------------------------------------------------
# Item text
# ---------------------------------------------------------------------------

def _clean(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    s = str(v).strip()
    if s.startswith("[") and s.endswith("]"):  # topic_tag lists like "['a','b']"
        s = " ".join(t.strip(" '\"") for t in s[1:-1].split(",") if t.strip(" '\""))
    return "" if s in EMPTY else s


def build_item_text(items: pd.DataFrame, captions: pd.DataFrame) -> pd.DataFrame:
    """items: processed items.csv (item_id, item_raw); captions: kuairec_caption_category.csv.
    Returns items with a 'text' column (no IDs) and coverage flags."""
    cap = captions.copy()
    cap["video_id"] = pd.to_numeric(cap["video_id"], errors="coerce")
    cap = cap.dropna(subset=["video_id"]).drop_duplicates("video_id")
    cap["video_id"] = cap["video_id"].astype("int64")
    m = items.sort_values("item_id").reset_index(drop=True).merge(
        cap, left_on="item_raw", right_on="video_id", how="left")
    fields = [f for f in TEXT_FIELDS if f in m.columns]
    m["text"] = m[fields].apply(lambda r: " | ".join(x for x in (_clean(v) for v in r) if x), axis=1)
    m["has_caption_row"] = m["video_id"].notna()
    m["has_text"] = m["text"].str.len() > 0
    return m


def encode_texts(texts: Sequence[str], model_name: str, batch_size: int = 128) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name, device="cpu")
    emb = model.encode(list(texts), batch_size=batch_size, show_progress_bar=False,
                       convert_to_numpy=True, normalize_embeddings=True)
    return emb.astype(np.float32)


def tag_embeddings(items: pd.DataFrame, column: str = "tags") -> np.ndarray:
    """Multi-hot tag vectors (l2-normalized), aligned to items sorted by item_id. Cosine between two
    such vectors is the normalized tag overlap. Items without tags get a zero vector."""
    it = items.sort_values("item_id").reset_index(drop=True)
    tag_lists: List[List[str]] = []
    for v in it[column].fillna("").astype(str):
        toks = [t for t in re.split(r"[^0-9A-Za-z_]+", v) if t]
        tag_lists.append(sorted(set(toks)))
    vocab = {t: k for k, t in enumerate(sorted({t for ts in tag_lists for t in ts}))}
    emb = np.zeros((len(it), max(1, len(vocab))), dtype=np.float32)
    for r, ts in enumerate(tag_lists):
        for t in ts:
            emb[r, vocab[t]] = 1.0
    n = np.linalg.norm(emb, axis=1, keepdims=True)
    return np.divide(emb, n, out=np.zeros_like(emb), where=n > 0)


# ---------------------------------------------------------------------------
# Validity gate (V1 category coherence, V2 history predictiveness)
# ---------------------------------------------------------------------------

def category_coherence(emb: np.ndarray, categories: Sequence, k: int = 10, n_query: int = 3000,
                       seed: int = 20261207, n_boot: int = 2000) -> Dict:
    """Share of each query item's k nearest neighbours sharing its category, vs. the chance rate."""
    cats = np.asarray(pd.Series(categories).fillna("__none__").astype(str))
    valid = np.where((cats != "__none__") & (np.linalg.norm(emb, axis=1) > 0))[0]
    rng = np.random.default_rng(seed)
    q = rng.choice(valid, size=min(n_query, len(valid)), replace=False)
    sims = emb[q] @ emb[valid].T
    for r, qi in enumerate(q):  # exclude self
        sims[r, np.where(valid == qi)[0]] = -np.inf
    nn = valid[np.argpartition(-sims, k, axis=1)[:, :k]]
    prec = (cats[nn] == cats[q][:, None]).mean(axis=1)
    counts = pd.Series(cats[valid]).value_counts()
    p = counts / counts.sum()
    base_per_q = np.array([(counts[c] - 1) / (len(valid) - 1) for c in cats[q]])
    diff = prec - base_per_q
    boots = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n_boot)])
    return {"precision": float(prec.mean()), "base_rate": float(base_per_q.mean()),
            "ratio": float(prec.mean() / max(base_per_q.mean(), 1e-12)),
            "diff_ci": [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))],
            "n_query": int(len(q)), "n_categories": int(len(counts))}


def history_auc(sem, test_pos: Dict[int, set], seen: Dict[int, set], n_items: int, n_neg: int = 50,
                seed: int = 20261207, n_boot: int = 2000) -> Dict:
    """Per-user AUC of cos(state, item) for held-out positives vs. random unseen items."""
    rng = np.random.default_rng(seed)
    all_items = np.array(sorted(sem.row))
    aucs = []
    for u, pos in test_pos.items():
        if u not in sem.state3:
            continue
        pos = [i for i in pos if i in sem.row and i not in seen.get(u, set())]
        if not pos:
            continue
        excl = seen.get(u, set()) | set(pos)
        neg = [int(i) for i in rng.choice(all_items, size=min(len(all_items), n_neg * 3), replace=False) if int(i) not in excl][:n_neg]
        if not neg:
            continue
        sp = np.array(list(sem.ref(u, pos).values())); sn = np.array(list(sem.ref(u, neg).values()))
        aucs.append(float(((sp[:, None] > sn[None, :]).mean() + 0.5 * (sp[:, None] == sn[None, :]).mean())))
    a = np.asarray(aucs)
    boots = np.array([a[rng.integers(0, len(a), len(a))].mean() for _ in range(n_boot)])
    return {"auc": float(a.mean()), "ci": [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))],
            "n_users": int(len(a))}


# ---------------------------------------------------------------------------
# C4: stricter positives from raw watch_ratio (KuaiRec)
# ---------------------------------------------------------------------------

def strict_test_positives(processed_dir: Path, big_matrix: Path, thresholds=(2.0, 1.0)) -> Dict[float, Dict[int, set]]:
    """Map processed test events back to raw (user_raw, item_raw, timestamp) and keep those whose
    raw watch_ratio >= threshold."""
    p = Path(processed_dir)
    test = pd.read_csv(p / "splits" / "test.csv")
    users = pd.read_csv(p / "users.csv")[["user_id", "user_raw"]]
    items = pd.read_csv(p / "items.csv")[["item_id", "item_raw"]]
    t = test.merge(users, on="user_id").merge(items, on="item_id")
    raw = pd.read_csv(big_matrix, usecols=["user_id", "video_id", "timestamp", "watch_ratio"])
    raw = raw.rename(columns={"user_id": "user_raw", "video_id": "item_raw"})
    raw["timestamp"] = pd.to_numeric(raw["timestamp"], errors="coerce")
    t["timestamp"] = pd.to_numeric(t["timestamp"], errors="coerce")
    j = t.merge(raw.groupby(["user_raw", "item_raw", "timestamp"], as_index=False)["watch_ratio"].max(),
                on=["user_raw", "item_raw", "timestamp"], how="left")
    out = {"match_rate_timestamp": float(j["watch_ratio"].notna().mean()), "join": "user,item,timestamp"}
    if out["match_rate_timestamp"] < 0.95:  # timestamp formats differ: fall back to (user, item), max ratio
        j = t.merge(raw.groupby(["user_raw", "item_raw"], as_index=False)["watch_ratio"].max(),
                    on=["user_raw", "item_raw"], how="left")
        out["join"] = "user,item (max watch_ratio)"
    out["match_rate"] = float(j["watch_ratio"].notna().mean())
    for th in thresholds:
        keep = j[j["watch_ratio"] >= th]
        out[th] = {int(u): set(int(i) for i in g["item_id"]) for u, g in keep.groupby("user_id")}
    return out


def strict_accuracy(arm_csv: Path, positives: Dict[int, set], k: int = 10) -> pd.DataFrame:
    from rga.eval.metrics import ndcg_at_k, recall_at_k
    df = pd.read_csv(arm_csv)
    rows = []
    for u, top in zip(df["user_id"], df["top_items"]):
        pos = positives.get(int(u))
        if not pos:
            continue
        lst = json.loads(top) if isinstance(top, str) else []
        rows.append({"user_id": int(u), "ndcg@10": ndcg_at_k(lst, pos, k), "recall@10": recall_at_k(lst, pos, k)})
    return pd.DataFrame(rows)
