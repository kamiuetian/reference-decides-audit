from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from rga.data.processed import load_processed, popularity_from_train


@dataclass
class Transition:
    user_id: int
    item_id: int
    reward: float
    user_id_next: int
    reward_parts: Dict[str, float] | None = None


def _tail_item_set(train_df, head_fraction: float = 0.1) -> set[int]:
    pop = popularity_from_train(train_df).sort_values(ascending=False)
    if pop.empty:
        return set()
    cutoff = max(1, int(np.ceil(len(pop) * float(head_fraction))))
    head = set(int(i) for i in pop.iloc[:cutoff].index.tolist())
    all_items = set(int(i) for i in pop.index.tolist())
    return all_items - head


def _row_reward(
    row,
    *,
    reward_mode: str,
    rating_weight: float,
    click_weight: float,
    like_weight: float,
    follow_weight: float,
    dwell_weight: float,
    comment_weight: float,
    forward_weight: float,
    long_view_weight: float,
    profile_weight: float,
    hate_weight: float,
    tail_bonus: float,
    tail_items: set[int],
) -> tuple[float, Dict[str, float]]:
    parts: Dict[str, float] = {}

    label = float(row.get("label", 1.0))
    rating_norm = float(row.get("rating_norm", 0.0))
    click = float(row.get("click", 0.0))
    like = float(row.get("like", 0.0))
    follow = float(row.get("follow", 0.0))
    dwell = float(row.get("play_time_norm", 0.0))
    comment = float(row.get("comment", 0.0))
    forward = float(row.get("forward", 0.0))
    long_view = float(row.get("long_view", 0.0))
    profile = float(row.get("profile_enter", 0.0))
    hate = float(row.get("hate", 0.0))
    tail = 1.0 if int(row.get("item_id", -1)) in tail_items else 0.0

    if reward_mode == "binary":
        parts["binary"] = label
        return label, parts

    if reward_mode == "explicit":
        reward = rating_norm if rating_norm > 0 else label
        parts["explicit"] = reward
        return float(reward), parts

    # shaped reward: binary success + auxiliary engagement + small long-tail bonus
    reward = label
    parts["binary"] = label

    if rating_weight and rating_norm > 0:
        parts["rating"] = rating_weight * rating_norm
        reward += parts["rating"]
    if click_weight and click > 0:
        parts["click"] = click_weight * click
        reward += parts["click"]
    if like_weight and like > 0:
        parts["like"] = like_weight * like
        reward += parts["like"]
    if follow_weight and follow > 0:
        parts["follow"] = follow_weight * follow
        reward += parts["follow"]
    if dwell_weight and dwell > 0:
        parts["dwell"] = dwell_weight * dwell
        reward += parts["dwell"]
    if comment_weight and comment > 0:
        parts["comment"] = comment_weight * comment
        reward += parts["comment"]
    if forward_weight and forward > 0:
        parts["forward"] = forward_weight * forward
        reward += parts["forward"]
    if long_view_weight and long_view > 0:
        parts["long_view"] = long_view_weight * long_view
        reward += parts["long_view"]
    if profile_weight and profile > 0:
        parts["profile_enter"] = profile_weight * profile
        reward += parts["profile_enter"]
    if hate_weight and hate > 0:
        parts["hate_penalty"] = -abs(hate_weight) * hate
        reward += parts["hate_penalty"]
    if tail_bonus and tail > 0:
        parts["tail_bonus"] = tail_bonus
        reward += tail_bonus

    return float(reward), parts


def make_bandit_dataset(
    processed_dir: str,
    recent_k: int = 3,
    reward_mode: str = "binary",
    rating_weight: float = 0.5,
    click_weight: float = 0.2,
    like_weight: float = 0.3,
    follow_weight: float = 0.4,
    dwell_weight: float = 0.2,
    comment_weight: float = 0.2,
    forward_weight: float = 0.2,
    long_view_weight: float = 0.25,
    profile_weight: float = 0.15,
    hate_weight: float = 0.3,
    tail_bonus: float = 0.0,
    head_fraction: float = 0.1,
) -> List[Transition]:
    """Create simple offline bandit transitions.

    The original implementation used a constant reward of 1.0 for every observed
    action. That is too weak for RQ2 because it does not distinguish stronger vs.
    weaker positive signals. This version supports reward shaping from preserved
    interaction attributes such as rating and dwell time.
    """
    users, items, inter, train, val, test = load_processed(processed_dir)
    train = train.sort_values(["user_id", "timestamp"])
    tail_items = _tail_item_set(train, head_fraction=head_fraction)

    trans: List[Transition] = []
    for u, g in train.groupby("user_id"):
        g = g.sort_values("timestamp").reset_index(drop=True)
        if len(g) < 2:
            continue
        for t in range(len(g) - 1):
            nxt = g.iloc[t + 1]
            a = int(nxt["item_id"])
            reward, parts = _row_reward(
                nxt,
                reward_mode=reward_mode,
                rating_weight=rating_weight,
                click_weight=click_weight,
                like_weight=like_weight,
                follow_weight=follow_weight,
                dwell_weight=dwell_weight,
                comment_weight=comment_weight,
                forward_weight=forward_weight,
                long_view_weight=long_view_weight,
                profile_weight=profile_weight,
                hate_weight=hate_weight,
                tail_bonus=tail_bonus,
                tail_items=tail_items,
            )
            trans.append(
                Transition(
                    user_id=int(u),
                    item_id=a,
                    reward=float(reward),
                    user_id_next=int(u),
                    reward_parts=parts,
                )
            )
    return trans
