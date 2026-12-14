from __future__ import annotations
import argparse, json, pickle, time
from pathlib import Path

from rga.data.processed import load_processed
from rga.models.ranker_bandit.epsilon_greedy import EpsGreedyRanker
from rga.models.ranker_bandit.behavior_cloning import BehaviorCloningRanker
from rga.models.ranker_bandit.ucb import UCBRanker
from rga.models.ranker_bandit.thompson import ThompsonSamplingRanker
from rga.models.ranker_iql.tabular_iql import TabularIQL


def main() -> None:
    training_started = time.monotonic()
    p = argparse.ArgumentParser(description="Train bandit/ranker models (M4)")
    p.add_argument("--processed_dir", type=str, required=True)
    p.add_argument("--algo", choices=["epsgreedy", "behavior_cloning", "ucb", "thompson", "iql_tabular"], required=True)
    p.add_argument("--out_path", type=str, required=True)
    p.add_argument("--epsilon", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--shuffle_transitions",
        action="store_true",
        help="Shuffle offline transitions independently in each IQL epoch using --seed.",
    )
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--tau", type=float, default=0.7)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lambda_pop", type=float, default=0.1)
    p.add_argument("--bc_recent_k", type=int, default=5)
    p.add_argument("--ucb_alpha", type=float, default=1.0)

    # RQ2: reward shaping controls
    p.add_argument("--reward_mode", choices=["binary", "explicit", "shaped"], default="binary")
    p.add_argument("--rating_weight", type=float, default=0.5)
    p.add_argument("--click_weight", type=float, default=0.2)
    p.add_argument("--like_weight", type=float, default=0.3)
    p.add_argument("--follow_weight", type=float, default=0.4)
    p.add_argument("--dwell_weight", type=float, default=0.2)
    p.add_argument("--comment_weight", type=float, default=0.2)
    p.add_argument("--forward_weight", type=float, default=0.2)
    p.add_argument("--long_view_weight", type=float, default=0.25)
    p.add_argument("--profile_weight", type=float, default=0.15)
    p.add_argument("--hate_weight", type=float, default=0.3)
    p.add_argument("--tail_bonus", type=float, default=0.0)
    p.add_argument("--head_fraction", type=float, default=0.1)

    # RQ3: conflict-aware fusion controls
    p.add_argument("--semantic_weight", type=float, default=0.25)
    p.add_argument("--conflict_penalty", type=float, default=0.15)
    p.add_argument("--rank_anchor_weight", type=float, default=0.0)
    p.add_argument("--q_score_weight", type=float, default=None)
    p.add_argument("--cf_score_weight", type=float, default=0.10)
    p.add_argument("--pop_score_weight", type=float, default=0.10)
    p.add_argument("--fallback_item_weight", type=float, default=0.65)
    p.add_argument("--fallback_user_weight", type=float, default=0.25)
    p.add_argument("--fallback_pop_weight", type=float, default=0.10)
    p.add_argument("--adaptive_blend", action="store_true", default=True)
    p.add_argument("--sparse_user_threshold", type=int, default=20)
    p.add_argument("--q_generalizer", choices=["none", "low_rank"], default="low_rank")
    p.add_argument("--generalizer_rank", type=int, default=16)
    p.add_argument("--generalizer_epochs", type=int, default=6)
    p.add_argument("--generalizer_lr", type=float, default=0.03)
    p.add_argument("--generalizer_reg", type=float, default=0.01)
    args = p.parse_args()

    if args.algo == "epsgreedy":
        _, _, _, train, _, _ = load_processed(args.processed_dir)
        model = EpsGreedyRanker(epsilon=args.epsilon, seed=args.seed).fit(train)
    elif args.algo == "behavior_cloning":
        _, _, _, train, _, _ = load_processed(args.processed_dir)
        model = BehaviorCloningRanker(recent_k=args.bc_recent_k, lambda_pop=args.lambda_pop, seed=args.seed).fit(train)
    elif args.algo == "ucb":
        reward_kwargs = dict(
            reward_mode=args.reward_mode,
            rating_weight=args.rating_weight,
            click_weight=args.click_weight,
            like_weight=args.like_weight,
            follow_weight=args.follow_weight,
            dwell_weight=args.dwell_weight,
            comment_weight=args.comment_weight,
            forward_weight=args.forward_weight,
            long_view_weight=args.long_view_weight,
            profile_weight=args.profile_weight,
            hate_weight=args.hate_weight,
            tail_bonus=args.tail_bonus,
            head_fraction=args.head_fraction,
        )
        model = UCBRanker(alpha=args.ucb_alpha, lambda_pop=args.lambda_pop, seed=args.seed).fit(args.processed_dir, **reward_kwargs)
    elif args.algo == "thompson":
        reward_kwargs = dict(
            reward_mode=args.reward_mode,
            rating_weight=args.rating_weight,
            click_weight=args.click_weight,
            like_weight=args.like_weight,
            follow_weight=args.follow_weight,
            dwell_weight=args.dwell_weight,
            comment_weight=args.comment_weight,
            forward_weight=args.forward_weight,
            long_view_weight=args.long_view_weight,
            profile_weight=args.profile_weight,
            hate_weight=args.hate_weight,
            tail_bonus=args.tail_bonus,
            head_fraction=args.head_fraction,
        )
        model = ThompsonSamplingRanker(lambda_pop=args.lambda_pop, seed=args.seed).fit(args.processed_dir, **reward_kwargs)
    else:
        model = TabularIQL(
            gamma=args.gamma,
            tau=args.tau,
            epochs=args.epochs,
            lambda_pop=args.lambda_pop,
            reward_mode=args.reward_mode,
            rating_weight=args.rating_weight,
            click_weight=args.click_weight,
            like_weight=args.like_weight,
            follow_weight=args.follow_weight,
            dwell_weight=args.dwell_weight,
            comment_weight=args.comment_weight,
            forward_weight=args.forward_weight,
            long_view_weight=args.long_view_weight,
            profile_weight=args.profile_weight,
            hate_weight=args.hate_weight,
            tail_bonus=args.tail_bonus,
            head_fraction=args.head_fraction,
            semantic_weight=args.semantic_weight,
            conflict_penalty=args.conflict_penalty,
            rank_anchor_weight=args.rank_anchor_weight,
            q_score_weight=args.q_score_weight,
            cf_score_weight=args.cf_score_weight,
            pop_score_weight=args.pop_score_weight,
            fallback_item_weight=args.fallback_item_weight,
            fallback_user_weight=args.fallback_user_weight,
            fallback_pop_weight=args.fallback_pop_weight,
            adaptive_blend=args.adaptive_blend,
            sparse_user_threshold=args.sparse_user_threshold,
            q_generalizer=args.q_generalizer,
            generalizer_rank=args.generalizer_rank,
            generalizer_epochs=args.generalizer_epochs,
            generalizer_lr=args.generalizer_lr,
            generalizer_reg=args.generalizer_reg,
            seed=args.seed,
            shuffle_transitions=args.shuffle_transitions,
        ).fit(args.processed_dir)

    Path(args.out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_path, "wb") as f:
        pickle.dump(model, f)
    training_seconds = time.monotonic() - training_started
    metadata_path = Path(args.out_path).with_suffix(".meta.json")
    metadata_path.write_text(json.dumps({
        "algorithm": args.algo,
        "training_seed": int(args.seed),
        "shuffle_transitions": bool(args.shuffle_transitions and args.algo == "iql_tabular"),
        "q_generalizer": args.q_generalizer if args.algo == "iql_tabular" else None,
        "generalizer_rank": int(args.generalizer_rank) if args.algo == "iql_tabular" else None,
        "generalizer_train_rmse": float(getattr(model, "generalizer_train_rmse", float("nan"))) if args.algo == "iql_tabular" else None,
        "training_seconds": float(training_seconds),
        "serialized_model_bytes": int(Path(args.out_path).stat().st_size),
    }, indent=2))
    print(f"[M4] saved model -> {args.out_path}")


if __name__ == "__main__":
    main()
