
from __future__ import annotations
from typing import Iterable, Dict, Tuple, List
import numpy as np

def ips(rewards: Iterable[float], w: Iterable[float]) -> float:
    r = np.asarray(list(rewards), dtype=float)
    w = np.asarray(list(w), dtype=float)
    if len(r) == 0: return 0.0
    return float(np.mean(w * r))

def snips(rewards: Iterable[float], w: Iterable[float]) -> float:
    r = np.asarray(list(rewards), dtype=float)
    w = np.asarray(list(w), dtype=float)
    if len(r) == 0: return 0.0
    denom = np.sum(w)
    if denom <= 0: return 0.0
    return float(np.sum(w * r) / denom)

def doubly_robust(
    rewards: Iterable[float],
    w: Iterable[float],
    q_logged: Iterable[float],
    v_target: Iterable[float],
) -> float:
    r = np.asarray(list(rewards), dtype=float)
    w = np.asarray(list(w), dtype=float)
    ql = np.asarray(list(q_logged), dtype=float)
    vt = np.asarray(list(v_target), dtype=float)
    if len(r) == 0: return 0.0
    return float(np.mean(vt + w * (r - ql)))