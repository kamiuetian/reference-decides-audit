from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Set, Optional
import numpy as np
import pandas as pd
import torch

@dataclass
class BPRMF:
    dim: int = 64
    lr: float = 0.01
    reg: float = 1e-4
    epochs: int = 3
    seed: int = 42
    device: str = "cpu"

    U: Optional[torch.Tensor] = None
    V: Optional[torch.Tensor] = None
    user_pos: Optional[Dict[int, Set[int]]] = None
    n_users: int = 0
    n_items: int = 0

    def fit(self, train_df: pd.DataFrame) -> "BPRMF":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        if self.device == "cuda" and not torch.cuda.is_available():
            self.device = "cpu"

        self.n_users = int(train_df["user_id"].max()) + 1
        self.n_items = int(train_df["item_id"].max()) + 1

        self.U = (torch.randn(self.n_users, self.dim, device=self.device) * 0.01).requires_grad_(True)
        self.V = (torch.randn(self.n_items, self.dim, device=self.device) * 0.01).requires_grad_(True)

        # user -> set(pos items)
        user_pos: Dict[int, Set[int]] = {}
        for u, g in train_df.groupby("user_id"):
            user_pos[int(u)] = set(int(i) for i in g["item_id"].tolist())
        self.user_pos = user_pos

        opt = torch.optim.Adam([self.U, self.V], lr=self.lr)
        rng = np.random.default_rng(self.seed)

        users = np.array(list(user_pos.keys()), dtype=np.int64)

        for ep in range(self.epochs):
            rng.shuffle(users)
            losses = []
            for u in users:
                pos_list = list(user_pos[int(u)])
                if not pos_list:
                    continue
                i = int(rng.choice(pos_list))
                j = int(rng.integers(0, self.n_items))
                while j in user_pos[int(u)]:
                    j = int(rng.integers(0, self.n_items))

                u_t = self.U[u]
                i_t = self.V[i]
                j_t = self.V[j]

                x = (u_t * (i_t - j_t)).sum()
                bpr = -torch.log(torch.sigmoid(x) + 1e-9)
                reg = self.reg * (u_t.pow(2).sum() + i_t.pow(2).sum() + j_t.pow(2).sum())
                loss = bpr + reg

                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(float(loss.detach().cpu().item()))

            print(f"[BPRMF] epoch {ep+1}/{self.epochs} loss={sum(losses)/max(1,len(losses)):.4f}")

        return self

    def recommend(self, user_id: int, seen: Set[int], k: int) -> List[int]:
        assert self.U is not None and self.V is not None
        u = self.U[int(user_id)]
        scores = (self.V @ u).detach().cpu().numpy().astype(float)
        if seen:
            scores[list(seen)] = -1e9
        idx = np.argsort(scores)[::-1][:k]
        return [int(i) for i in idx]
