from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, List
import numpy as np
import re

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+", re.UNICODE)

def _tokenize(s: str, lower: bool = True) -> List[str]:
    if not isinstance(s, str):
        return []
    s = s.lower() if lower else s
    return _TOKEN_RE.findall(s)

@dataclass
class TextHashEncoder:
    dim: int = 256
    lower: bool = True
    normalize: bool = True
    seed: int = 42

    def __post_init__(self):
        # deterministic hashing if PYTHONHASHSEED is set upstream
        np.random.seed(self.seed)

    def encode_text(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for tok in _tokenize(text or "", self.lower):
            h = hash(tok)
            idx = int(h % self.dim)
            vec[idx] += 1.0
        if self.normalize:
            n = np.linalg.norm(vec) + 1e-9
            vec = vec / n
        return vec

    def encode_batch(self, texts: Iterable[str]) -> np.ndarray:
        texts = list(texts)
        arr = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            arr[i] = self.encode_text(t)
        return arr
