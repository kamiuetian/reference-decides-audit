"""Caption-only text for a non-circular category-recovery test (EXPERIMENT_PLAN_caption_only.md)."""
from __future__ import annotations

import pandas as pd

import real_text as rt

CAPTION_FIELDS = ("caption", "manual_cover_text")  # no topic tags, no category names


def caption_only_text(items: pd.DataFrame, captions: pd.DataFrame) -> pd.DataFrame:
    """Like real_text.build_item_text but with caption and cover text only. Category names that
    appear verbatim in an item's own caption text are removed, so the text never states the label."""
    cap = captions.copy()
    cap["video_id"] = pd.to_numeric(cap["video_id"], errors="coerce")
    cap = cap.dropna(subset=["video_id"]).drop_duplicates("video_id")
    cap["video_id"] = cap["video_id"].astype("int64")
    m = items.sort_values("item_id").reset_index(drop=True).merge(
        cap, left_on="item_raw", right_on="video_id", how="left")
    fields = [f for f in CAPTION_FIELDS if f in m.columns]
    names = [c for c in ("first_level_category_name", "second_level_category_name", "third_level_category_name")
             if c in m.columns]

    def row_text(r):
        t = " | ".join(x for x in (rt._clean(r[f]) for f in fields) if x)
        for c in names:
            n = rt._clean(r[c])
            if n and len(n) >= 2:
                t = t.replace(n, " ")
        return " ".join(t.split())

    m["text"] = m.apply(row_text, axis=1)
    m["has_text"] = m["text"].str.len() > 0
    return m
