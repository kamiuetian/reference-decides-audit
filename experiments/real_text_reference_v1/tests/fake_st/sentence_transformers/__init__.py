"""Offline stand-in for sentence_transformers used only in local tests.

Embeds text as a normalized bag of character bigrams hashed into 64 dims, so texts sharing
words (e.g. a category name) are similar, mimicking a real encoder's coarse behaviour.
"""
import hashlib

import numpy as np


class SentenceTransformer:
    def __init__(self, name, device="cpu"):
        self.name = name

    def encode(self, texts, batch_size=32, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True):
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for r, t in enumerate(texts):
            for a, b in zip(t, t[1:]):
                h = int(hashlib.md5((a + b).encode("utf-8")).hexdigest(), 16) % 64
                out[r, h] += 1.0
        if normalize_embeddings:
            n = np.linalg.norm(out, axis=1, keepdims=True)
            out = np.divide(out, n, out=np.zeros_like(out), where=n > 0)
        return out
