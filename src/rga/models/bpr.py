from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple
import numpy as np

@dataclass
class BPR:
    n_users: int
    n_items: int
    dim: int = 32
    lr: float = 0.05
    reg: float = 0.0001
    epochs: int = 1
    seed: int = 42
    device: str = "cpu"

    U: "np.ndarray" | None = None
    V: "np.ndarray" | None = None

    def fit(self, train_df) -> "BPR":
        import torch
        g = torch.Generator().manual_seed(self.seed)
        self.n_users = int(train_df["user_id"].max()) + 1
        self.n_items = int(train_df["item_id"].max()) + 1
        U = torch.randn(self.n_users, self.dim, generator=g, device=self.device) * 0.01
        V = torch.randn(self.n_items, self.dim, generator=g, device=self.device) * 0.01

        user_pos = {}
        for u, gdf in train_df.groupby("user_id"):
            user_pos[int(u)] = list(int(i) for i in gdf["item_id"].tolist())

        opt = torch.optim.Adam([U, V], lr=self.lr)
        import numpy as _np
        rng = _np.random.default_rng(self.seed)
        for _ in range(self.epochs):
            for u, pos_list in user_pos.items():
                if not pos_list:
                    continue
                i = int(rng.choice(pos_list))
                j = int(rng.integers(0, self.n_items))
                while j in pos_list:
                    j = int(rng.integers(0, self.n_items))
                u_vec = U[u]
                i_vec = V[i]
                j_vec = V[j]
                x_uij = (u_vec * (i_vec - j_vec)).sum()
                loss = -torch.log(torch.sigmoid(x_uij)) + self.reg * (u_vec.pow(2).sum() + i_vec.pow(2).sum() + j_vec.pow(2).sum())
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.U = U.detach().cpu().numpy()
        self.V = V.detach().cpu().numpy()
        return self

    def recommend(self, user_id: int, seen: Set[int], k: int) -> List[int]:
        import numpy as np
        if self.U is None or self.V is None:
            raise RuntimeError("Model not fit")
        scores = self.V @ self.U[user_id]
        scores = scores.astype(float)
        scores[list(seen)] = -1e9
        idx = np.argsort(scores)[::-1][:k]
        return [int(i) for i in idx]
