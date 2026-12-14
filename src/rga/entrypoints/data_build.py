from __future__ import annotations
import argparse
from pathlib import Path

from rga.data.movielens import MLConfig, build_movielens
from rga.data.kuairec import KuaiConfig, SchemaMap, build_kuairec
from rga.data.kuairand import KuaiRandConfig, build_kuairand
from rga.data.common import SplitConfig


def main() -> None:
    p = argparse.ArgumentParser(description="RGA M1: Build processed datasets + splits")
    p.add_argument("--dataset", choices=["ml-25m", "ml-32m", "movielens", "kuairec", "kuairand"], required=True,
                   help="Dataset to process")
    p.add_argument("--raw_dir", type=str, required=True, help="Path to raw dataset directory")
    p.add_argument("--processed_dir", type=str, required=True, help="Output directory for processed tables")
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--test_ratio", type=float, default=0.1)
    p.add_argument("--per_user", action="store_true", default=True, help="Use per-user temporal split")
    p.add_argument("--min_user_interactions", type=int, default=5)
    p.add_argument("--min_item_interactions", type=int, default=5)
    # MovieLens specifics
    p.add_argument("--rating_threshold", type=float, default=3.5)
    p.add_argument("--explicit", action="store_true", help="Keep explicit ratings (do not filter to implicit)")
    # KuaiRec schema overrides
    p.add_argument("--schema_user_id", type=str, default="user_id")
    p.add_argument("--schema_item_id", type=str, default="item_id")
    p.add_argument("--schema_ts", type=str, default="timestamp")
    p.add_argument("--schema_click", type=str, default="click")
    p.add_argument("--schema_like", type=str, default="like")
    p.add_argument("--schema_follow", type=str, default="follow")
    p.add_argument("--schema_dwell", type=str, default="play_time")
    # KuaiRand specifics. These can also be set via env vars in the Kaggle notebook.
    p.add_argument("--kuairand_random_only", action="store_true", default=False,
                   help="Use only random-intervention KuaiRand logs when discovered")
    p.add_argument("--kuairand_log_mode", type=str, default="all", choices=["all", "random", "standard", "standard_recent", "recent_standard"],
                   help="Which KuaiRand log files to use when auto-discovering raw logs")
    p.add_argument("--kuairand_max_rows", type=int, default=0,
                   help="Optional interaction cap for development/resume runs; 0 means use all discovered interactions")
    p.add_argument("--kuairand_max_items", type=int, default=0,
                   help="Optional item cap after positive filtering; 0 means no cap")
    # New aliases used by the resumable KuaiRand notebook.
    p.add_argument("--kuairand_max_interactions", type=int, default=None,
                   help="Alias for --kuairand_max_rows")
    p.add_argument("--kuairand_max_users", type=int, default=None,
                   help="Reserved user cap; currently handled by notebook/raw sampling if needed")
    args = p.parse_args()

    split = SplitConfig(val_ratio=args.val_ratio, test_ratio=args.test_ratio,
                        per_user=args.per_user, min_user_interactions=args.min_user_interactions)

    if args.dataset in ("ml-25m", "ml-32m", "movielens"):
        mlcfg = MLConfig(raw_dir=Path(args.raw_dir),
                         processed_dir=Path(args.processed_dir),
                         as_implicit=not args.explicit,
                         rating_threshold=args.rating_threshold,
                         min_user_interactions=args.min_user_interactions,
                         min_item_interactions=args.min_item_interactions,
                         split=split)
        build_movielens(mlcfg)
    elif args.dataset == "kuairec":
        schema = SchemaMap(user_id=args.schema_user_id, item_id=args.schema_item_id,
                           ts=args.schema_ts, click=args.schema_click,
                           like=args.schema_like, follow=args.schema_follow, dwell=args.schema_dwell)
        kcfg = KuaiConfig(raw_dir=Path(args.raw_dir),
                          processed_dir=Path(args.processed_dir),
                          schema=schema,
                          min_user_interactions=args.min_user_interactions,
                          min_item_interactions=args.min_item_interactions,
                          split=split)
        build_kuairec(kcfg)
    elif args.dataset == "kuairand":
        krcfg = KuaiRandConfig(raw_dir=Path(args.raw_dir),
                               processed_dir=Path(args.processed_dir),
                               min_user_interactions=args.min_user_interactions,
                               min_item_interactions=args.min_item_interactions,
                               split=split,
                               max_interactions=int(args.kuairand_max_interactions or args.kuairand_max_rows or 0),
                               max_items=int(args.kuairand_max_items or 0),
                               prefer_random_logs=bool(args.kuairand_random_only),
                               log_mode=str(args.kuairand_log_mode or "all"))
        build_kuairand(krcfg)
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")


if __name__ == "__main__":
    main()
