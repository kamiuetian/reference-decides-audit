# FINALIZE_KUAIREC_V8: resume-safe KuaiRec finalization utilities.
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple
import os
import json
import numpy as np

def _env_true(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in {"1", "true", "yes", "y"}


try:
    import faiss  # type: ignore
    _HAVE_FAISS = True
    _HAVE_FAISS_GPU = hasattr(faiss, "StandardGpuResources") and not _env_true("RGA_DISABLE_FAISS_GPU")
except Exception:
    faiss = None
    _HAVE_FAISS = False
    _HAVE_FAISS_GPU = False


@dataclass
class BruteForceANN:
    embeddings: np.ndarray  # [n_items, dim]

    def search(self, queries: np.ndarray, topk: int) -> Tuple[np.ndarray, np.ndarray]:
        # queries and embeddings must both be L2-normalized beforehand
        sims = queries @ self.embeddings.T  # [q, n]
        idx = np.argsort(-sims, axis=1)[:, :topk]
        scores = np.take_along_axis(sims, idx, axis=1)
        return idx, scores

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / "embeddings.npy", self.embeddings.astype(np.float32))
        meta = {
            "type": "bruteforce",
            "dim": int(self.embeddings.shape[1]),
            "n_items": int(self.embeddings.shape[0]),
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, in_dir: Path) -> "BruteForceANN":
        embs = np.load(in_dir / "embeddings.npy")
        return cls(embeddings=embs)


@dataclass
class FaissANN:
    index: "faiss.Index"
    dim: int

    def search(self, queries: np.ndarray, topk: int) -> Tuple[np.ndarray, np.ndarray]:
        scores, idx = self.index.search(queries.astype(np.float32), topk)
        return idx, scores

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        # Save CPU index; embeddings are stored separately by the builder
        idx_cpu = self.index
        if _HAVE_FAISS_GPU:
            idx_cpu = faiss.index_gpu_to_cpu(self.index)
        faiss.write_index(idx_cpu, str(out_dir / "index.faiss"))
        meta = {"type": "faiss", "dim": int(self.dim)}
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def from_embeddings(cls, embeddings: np.ndarray) -> "FaissANN":
        if not _HAVE_FAISS:
            raise RuntimeError("FAISS not available; cannot build FaissANN.")
        dim = embeddings.shape[1]
        idx = faiss.IndexFlatIP(dim)
        if _HAVE_FAISS_GPU:
            print("[ANN] Using FAISS-GPU (index_cpu_to_gpu).")
            res = faiss.StandardGpuResources()
            idx = faiss.index_cpu_to_gpu(res, 0, idx)
        idx.add(embeddings.astype(np.float32))
        return cls(index=idx, dim=dim)

    @classmethod
    def load(cls, in_dir: Path):
        # FINALIZE_KUAIREC_V5: robust Kaggle fallback. Some resume runs use
        # metadata saved as FAISS, while the runtime lacks faiss. If embeddings.npy
        # is present, return a BruteForceANN instead of failing the conflict sweep.
        fallback_ok = _env_true("RGA_FAISS_FALLBACK_TO_BRUTE") or _env_true("RGA_FORCE_BRUTE_ANN")
        embeddings_path = Path(in_dir) / "embeddings.npy"
        if (_env_true("RGA_FORCE_BRUTE_ANN") or not _HAVE_FAISS) and fallback_ok and embeddings_path.exists():
            print("[ANN] FAISS unavailable/disabled; loading BruteForceANN from embeddings.npy.")
            return BruteForceANN.load(Path(in_dir))
        if not _HAVE_FAISS:
            raise RuntimeError("FAISS not available; cannot load FaissANN.")
        idx = faiss.read_index(str(Path(in_dir) / "index.faiss"))
        dim = idx.d
        if _HAVE_FAISS_GPU:
            print("[ANN] Upgrading FAISS index to GPU (index_cpu_to_all_gpus).")
            idx = faiss.index_cpu_to_all_gpus(idx)
        return cls(index=idx, dim=dim)


def build_index(embeddings: np.ndarray, prefer_faiss: bool = True):
    """
    Build ANN index over already L2-normalized embeddings.
    Embeddings must be float32 and normalized BEFORE calling this.
    """
    embs = embeddings.astype(np.float32)
    if _env_true("RGA_FORCE_BRUTE_ANN"):
        print("[ANN] Building BruteForceANN index because RGA_FORCE_BRUTE_ANN=1.")
        return BruteForceANN(embeddings=embs)
    if prefer_faiss and _HAVE_FAISS:
        print("[ANN] Building FAISS index (prefer_faiss=True).")
        return FaissANN.from_embeddings(embs)
    else:
        print("[ANN] Building BruteForceANN index (FAISS not available or disabled).")
        return BruteForceANN(embeddings=embs)
