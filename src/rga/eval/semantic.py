from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple
import math

import numpy as np
import pandas as pd


def load_embedding_map(index_dir: str | Path | None, processed_dir: str | Path) -> Dict[int, np.ndarray] | None:
    """Load item_id -> L2-normalized embedding map when embeddings are available."""
    if not index_dir:
        return None
    p = Path(index_dir) / "embeddings.npy"
    if not p.exists():
        return None
    items_path = Path(processed_dir) / "items.csv"
    if not items_path.exists():
        return None
    embs = np.load(p).astype(np.float32)
    norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9
    embs = embs / norms
    items_df = pd.read_csv(items_path).sort_values("item_id").reset_index(drop=True)
    if "item_id" not in items_df.columns or len(items_df) != int(embs.shape[0]):
        return None
    return {int(i): embs[r] for r, i in enumerate(items_df["item_id"].astype(int).tolist())}


def semantic_coherence(top_items: List[int], emb_map: Dict[int, np.ndarray] | None) -> float:
    """Mean pairwise cosine similarity among recommended items."""
    if emb_map is None or len(top_items) <= 1:
        return float("nan")
    vecs = [emb_map[int(i)] for i in top_items if int(i) in emb_map]
    if len(vecs) <= 1:
        return float("nan")
    X = np.vstack(vecs).astype(np.float32)
    sims = X @ X.T
    mask = ~np.eye(len(vecs), dtype=bool)
    vals = sims[mask]
    return float(np.mean(vals)) if vals.size else float("nan")


def embedding_ild(top_items: List[int], emb_map: Dict[int, np.ndarray] | None) -> float:
    """Intra-list embedding diversity: mean pairwise 1-cosine similarity."""
    coh = semantic_coherence(top_items, emb_map)
    if math.isnan(coh):
        return float("nan")
    return float(1.0 - coh)


def user_profile_embedding(user_id: int, seen_items: Set[int], emb_map: Dict[int, np.ndarray] | None) -> np.ndarray | None:
    if emb_map is None or not seen_items:
        return None
    vecs = [emb_map[int(i)] for i in seen_items if int(i) in emb_map]
    if not vecs:
        return None
    v = np.mean(np.vstack(vecs).astype(np.float32), axis=0)
    n = float(np.linalg.norm(v)) + 1e-9
    return (v / n).astype(np.float32)


def semantic_scores_to_user(top_items: List[int], user_vec: np.ndarray | None, emb_map: Dict[int, np.ndarray] | None) -> Dict[int, float]:
    if user_vec is None or emb_map is None:
        return {}
    out: Dict[int, float] = {}
    for i in top_items:
        ii = int(i)
        if ii in emb_map:
            out[ii] = float(np.dot(user_vec, emb_map[ii]))
    return out


def _normalize_dict(d: Dict[int, float]) -> Dict[int, float]:
    if not d:
        return {}
    arr = np.asarray(list(d.values()), dtype=float)
    mn, mx = float(np.nanmin(arr)), float(np.nanmax(arr))
    if not np.isfinite(mn) or not np.isfinite(mx) or mx - mn <= 1e-12:
        return {int(k): 0.0 for k in d}
    return {int(k): float((float(v) - mn) / (mx - mn)) for k, v in d.items()}


def rank_position_scores(top_items: List[int]) -> Dict[int, float]:
    """Fallback final scores from rank position: top item=1, last item≈0."""
    n = len(top_items)
    if n <= 0:
        return {}
    if n == 1:
        return {int(top_items[0]): 1.0}
    return {int(i): float((n - 1 - r) / (n - 1)) for r, i in enumerate(top_items)}


def semantic_conflict(
    top_items: List[int],
    final_scores: Dict[int, float] | None,
    semantic_scores: Dict[int, float] | None,
    threshold: float = 0.4,
) -> Tuple[float, float]:
    """Conflict between final ranking scores and semantic/user-profile scores.

    This is useful for non-hybrid baselines where ANN candidate scores are not
    available. If final scores are absent, rank-position scores are used.
    """
    if not top_items or not semantic_scores:
        return float("nan"), float("nan")
    fs = final_scores or rank_position_scores(top_items)
    fn = _normalize_dict({int(i): float(fs.get(int(i), 0.0)) for i in top_items})
    sn = _normalize_dict({int(i): float(semantic_scores.get(int(i), 0.0)) for i in top_items})
    common = [int(i) for i in top_items if int(i) in fn and int(i) in sn]
    if not common:
        return float("nan"), float("nan")
    diffs = [abs(float(fn[i]) - float(sn[i])) for i in common]
    return float(np.mean(diffs)), float(np.mean([1.0 if d >= threshold else 0.0 for d in diffs]))


def catalog_coverage(recs_per_user: Dict[int, List[int]], n_items: int | None = None) -> float:
    uniq = set()
    for recs in recs_per_user.values():
        uniq.update(int(i) for i in recs)
    if n_items is None or n_items <= 0:
        return float(len(uniq))
    return float(len(uniq) / float(n_items))


def _tokenize_feature_value(col: str, raw: object) -> Set[str]:
    if raw is None:
        return set()
    try:
        if isinstance(raw, float) and math.isnan(raw):
            return set()
    except Exception:
        pass
    s = str(raw).strip()
    if not s or s.lower() in {"nan", "none", "null", "[]", "{}"}:
        return set()
    vals: List[str] = []
    for sep in ["|", ";", ","]:
        if sep in s:
            vals = [v.strip().lower() for v in s.replace("/", " ").split(sep) if v.strip()]
            break
    if not vals:
        vals = [s.lower() if len(s) <= 80 else f"{col}=text"]
    return {f"{col}:{v}" if "=" not in v else v for v in vals if v and v != "nan"}


def item_feature_sets(processed_dir: str | Path) -> Dict[int, Set[str]]:
    """Parse item feature/category sets from processed items.csv for category diversity.

    KuaiRec feature columns may be repaired into ``item_features`` as
    ``col=value|...`` strings, while MovieLens uses genres. If item_features is
    absent/empty, fall back to other non-identifier categorical columns.
    """
    p = Path(processed_dir) / "items.csv"
    if not p.exists():
        return {}
    df = pd.read_csv(p)
    if "item_id" not in df.columns:
        return {}
    primary_cols = [c for c in ["item_features", "genres", "genre", "category", "tags"] if c in df.columns]
    fallback_cols = [c for c in df.columns if c not in {"item_id", "item_raw", "title"} and c not in primary_cols]
    out: Dict[int, Set[str]] = {}
    for _, row in df.iterrows():
        feats: Set[str] = set()
        for c in primary_cols:
            feats |= _tokenize_feature_value(c, row.get(c, ""))
        if not feats:
            for c in fallback_cols:
                feats |= _tokenize_feature_value(c, row.get(c, ""))
        out[int(row["item_id"])] = feats
    if not any(out.values()):
        return {}
    return out


def category_ild(top_items: List[int], feature_map: Dict[int, Set[str]] | None) -> float:
    """Mean pairwise Jaccard dissimilarity across item feature/category sets."""
    if not feature_map or len(top_items) <= 1:
        return float("nan")
    vals: List[float] = []
    for a_i in range(len(top_items)):
        for b_i in range(a_i + 1, len(top_items)):
            a = feature_map.get(int(top_items[a_i]), set())
            b = feature_map.get(int(top_items[b_i]), set())
            if not a and not b:
                continue
            inter = len(a & b)
            union = len(a | b)
            vals.append(1.0 - (inter / union if union else 0.0))
    return float(np.mean(vals)) if vals else float("nan")
