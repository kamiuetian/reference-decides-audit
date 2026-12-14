from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd

from rga.encoders.texthash import TextHashEncoder
from rga.ann.index import build_index

def _gather_texts(items_df: pd.DataFrame) -> list[str]:
    texts = []
    for _, row in items_df.iterrows():
        title = str(row.get("title", ""))
        feats = str(row.get("item_features", ""))
        if title or feats:
            texts.append(f"{title} {feats}")
        else:
            texts.append(str(row.get("item_id", "")))
    return texts

def main() -> None:
    p = argparse.ArgumentParser(description="Build ANN index over item embeddings (M3, texthash)")
    p.add_argument("--processed_dir", type=str, required=True)
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--prefer_faiss", action="store_true", default=False,
                   help="Use FAISS (GPU if available) instead of brute-force")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    proc = Path(args.processed_dir)
    items = pd.read_csv(proc / "items.csv")
    # Sort by item_id to define a stable row→item_id mapping
    items = items.sort_values("item_id").reset_index(drop=True)

    enc = TextHashEncoder(dim=args.dim, seed=args.seed)
    texts = _gather_texts(items)
    embs = enc.encode_batch(texts)            # [n_items, dim]

    # L2 normalize embeddings
    norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9
    embs = (embs / norms).astype(np.float32)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save embeddings for downstream (gen_candidates)
    np.save(out_dir / "embeddings.npy", embs)
    print(f"[M3] Saved embeddings -> {out_dir / 'embeddings.npy'}")

    # Build ANN index (FAISS or brute-force) from real embeddings
    index = build_index(embs, prefer_faiss=args.prefer_faiss)
    index.save(out_dir)

    meta = {
        "encoder": "texthash",
        "dim": int(embs.shape[1]),
        "n_items": int(embs.shape[0]),
        "created": int(time.time()),
        "source": str(proc),
    }
    (out_dir / "build_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[M3] Index built at {out_dir}")

if __name__ == "__main__":
    main()
