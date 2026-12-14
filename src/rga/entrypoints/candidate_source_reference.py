"""Retrieval-source ablations with an audited, unchanged full scoring reference.

This removes candidate *membership* sources, not their scoring or diagnostic
channels. The full model's ANN feature is deliberately sparse (top-neighbor
retrieval, then zero outside its support), not a dense cosine similarity.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd

from rga.data.processed import build_user_histories, seen_items_from_train, popularity_from_train


SCHEMA = "retrieval_only_candidate_source_v1"
SEMANTICS = "original_full_sparse_ann_v1"
TIE_POLICY = "full_reference_constrained_item_id_v1"
CACHED_POLICY = "cached_exact_ann_source_v1"
# Explicit numerical roundtrip tolerance; item IDs and order must match exactly.
# An ANN retrieval membership change is never accepted through this tolerance.
REPLAY_ATOL = 1e-7
CHANNELS = ("candidate_scores", "ann_scores", "cf_scores")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def reference_constrained_ann_scores(*, reference, raw_ann, embs, item_rows, item_ids, seeds, topk, seen):
    """Recover a portable top-K support while preserving all observed features.

    NumPy's unstable tied argsort can choose different exactly equal cutoff
    items across platforms. Only this mathematically identical boundary may
    be resolved against the authoritative full artifact; no off-boundary
    score or membership is changed. Unobserved ties use ascending item ID.
    The top-K domain includes seen items, as in the original ANN search.
    """
    seed_rows = [item_rows[item] for item in seeds if item in item_rows]
    if not seed_rows:
        if any(float(value) != 0. for value in reference["ann_scores"]):
            raise RuntimeError("Nonzero authoritative ANN scores without train-history embeddings")
        return {}, dict(boundary_count=0, required_boundary_count=0, forbidden_boundary_count=0,
                        unobserved_boundary_selected_count=0, runtime_boundary_membership_changes=0)
    query = embs[seed_rows].mean(axis=0, keepdims=True)
    query = query / (np.linalg.norm(query, axis=1, keepdims=True) + 1e-9)
    dense = (query.astype(np.float32) @ embs.T)[0]
    if not np.isfinite(dense).all():
        raise RuntimeError("Non-finite frozen ANN cosine scores")
    capacity = min(int(topk), len(item_ids))
    if capacity < 1 or len(raw_ann) != capacity:
        raise RuntimeError("Original ANN top-K support capacity mismatch")
    cutoff = min(float(value) for value in raw_ann.values())
    above = {int(item): float(score) for item, score in zip(item_ids, dense) if float(score) > cutoff}
    boundary = {int(item): float(score) for item, score in zip(item_ids, dense) if float(score) == cutoff}
    # Strict equality is intentional: near-cutoff numeric drift is not a tie.
    if not set(above).issubset(raw_ann) or len(above) >= capacity or len(above) + len(boundary) < capacity:
        raise RuntimeError("ANN backend does not match the exact frozen cosine top-K domain")
    required, forbidden = set(), set()
    for item, value in zip(reference["candidates"], reference["ann_scores"]):
        item, value = int(item), float(value)
        if item in seen or item not in item_rows or not np.isfinite(value):
            raise RuntimeError("Invalid authoritative full ANN candidate")
        score = float(dense[item_rows[item]])
        if value != 0.:
            if abs(value - score) > REPLAY_ATOL or score < cutoff:
                raise RuntimeError(f"Off-boundary authoritative ANN score/support mismatch for item {item}")
            if item in boundary:
                required.add(item)
        else:
            if item in above:
                raise RuntimeError(f"Off-boundary authoritative ANN zero/support mismatch for item {item}")
            if item in boundary:
                forbidden.add(item)
    slots = capacity - len(above)
    optional = sorted(set(boundary) - required - forbidden)
    if len(required) > slots or len(required) + len(optional) < slots:
        raise RuntimeError("Authoritative ANN cutoff tie constraints are infeasible")
    completion = optional[:slots - len(required)]
    chosen_boundary = required | set(completion)
    scores = {**above, **{item: boundary[item] for item in chosen_boundary}}
    if len(scores) != capacity:
        raise RuntimeError("Constrained ANN top-K capacity mismatch")
    return {item: value for item, value in scores.items() if item not in seen}, dict(
        cutoff=cutoff, boundary_count=len(boundary), required_boundary_count=len(required),
        forbidden_boundary_count=len(forbidden), unobserved_boundary_selected_count=len(completion),
        runtime_boundary_membership_changes=len(set(scores) ^ set(raw_ann)),
    )


def select_source_membership(source_scores, pop_ranked, seen, capacity):
    """Select only the retained retriever, with the original popularity fallback."""
    from rga.entrypoints.gen_candidates import _topk_dict
    selected = _topk_dict(source_scores, int(capacity), seen)
    labels = ["retained_source"] * len(selected)
    selected_set = set(selected)
    for item in pop_ranked:
        if len(selected) >= capacity:
            break
        item = int(item)
        if item in seen or item in selected_set:
            continue
        selected.append(item)
        selected_set.add(item)
        labels.append("pop_fallback")
    available = (set(source_scores) | set(pop_ranked)) - set(seen)
    if len(selected) != min(int(capacity), len(available)):
        raise RuntimeError("Retained-source pool did not meet its available-item capacity")
    if len(selected) != len(set(selected)) or set(selected) & set(seen):
        raise RuntimeError("Duplicate or seen item in retained-source pool")
    for item, label in zip(selected, labels):
        if label == "retained_source" and item not in source_scores:
            raise RuntimeError("Removed retriever contributed candidate membership")
        if label == "pop_fallback" and item not in pop_ranked:
            raise RuntimeError("Undeclared candidate fallback")
    return selected, labels


def validate_full_replay(reference, picked, arrays, confidence, history_len, *, atol=REPLAY_ATOL):
    """Fail closed on full-reference membership, feature or history drift."""
    user = int(reference["user_id"])
    original = [int(i) for i in reference["candidates"]]
    if original != list(picked):
        raise RuntimeError(f"Full-reference replay membership/order mismatch for user {user}")
    if len(original) != len(set(original)):
        raise RuntimeError(f"Duplicate full-reference candidates for user {user}")
    errors = {}
    for channel in CHANNELS:
        expected = np.asarray(reference[channel], dtype=float)
        actual = np.asarray(arrays[channel], dtype=float)
        if expected.ndim != 1 or expected.shape != (len(original),) or actual.shape != expected.shape:
            raise RuntimeError(f"Full-reference replay {channel} shape mismatch for user {user}")
        if not np.isfinite(expected).all() or not np.isfinite(actual).all():
            raise RuntimeError(f"Non-finite full-reference {channel} for user {user}")
        error = float(np.max(np.abs(expected - actual))) if len(original) else 0.0
        errors[channel] = error
        if error > float(atol):
            raise RuntimeError(f"Full-reference replay {channel} mismatch for user {user}: {error}")
    if not np.isfinite(confidence) or abs(float(reference["ann_confidence"]) - confidence) > float(atol):
        raise RuntimeError(f"Full-reference ANN confidence mismatch for user {user}")
    if int(reference["history_len"]) != int(history_len):
        raise RuntimeError(f"Full-reference train history mismatch for user {user}")
    return errors


def cached_ann_scores(reference, cached, *, pop_ranked, seen, capacity, neighbors):
    """Recover the cached ANN channel without mistaking fallback zeros for support.

    The ANN-only generator writes every retrieved ANN item first (at most
    `neighbors`), followed by popularity fallback with explicit zero padding.
    This KuaiRec cache must have a strictly positive ANN prefix. Replaying all
    original full features exactly subsequently verifies its normalization.
    """
    if int(cached["user_id"]) != int(reference["user_id"]):
        raise RuntimeError("Cached ANN source user order/identity mismatch")
    items = [int(item) for item in cached["candidates"]]
    if len(items) != len(set(items)) or len(items) > capacity or set(items) & set(seen):
        raise RuntimeError("Invalid cached ANN source candidate membership")
    values = {}
    for key in CHANNELS:
        array = np.asarray(cached[key], dtype=float)
        if array.shape != (len(items),) or not np.isfinite(array).all():
            raise RuntimeError(f"Invalid cached ANN source {key}")
        values[key] = array
    if not np.array_equal(values["candidate_scores"], values["ann_scores"]) or np.any(values["cf_scores"] != 0.):
        raise RuntimeError("Cached source is not an unmodified ANN-only artifact")
    ann = {}
    fallback_started = False
    for item, score in zip(items, values["ann_scores"]):
        if score == 0.:
            fallback_started = True
        else:
            if score < 0. or fallback_started:
                raise RuntimeError("Cached ANN source lacks a strictly positive retrieved prefix")
            ann[item] = float(score)
    if len(ann) > int(neighbors):
        raise RuntimeError("Cached ANN source exceeds the original neighbor support")
    expected_items, labels = select_source_membership(ann, pop_ranked, seen, capacity)
    if items != expected_items:
        raise RuntimeError("Cached ANN source ordering/popularity fallback does not replay")
    if int(cached["history_len"]) != int(reference["history_len"]):
        raise RuntimeError("Cached ANN source history mismatch")
    confidence = float(cached["ann_confidence"])
    if not np.isfinite(confidence) or confidence != float(reference["ann_confidence"]):
        raise RuntimeError("Cached ANN source confidence mismatch")
    for item, score in zip(reference["candidates"], reference["ann_scores"]):
        if float(score) != ann.get(int(item), 0.):
            raise RuntimeError("Cached ANN source does not exactly preserve full-reference ANN features")
    return ann, confidence, {
        "source": "immutable_ann_only_candidate_cache",
        "cached_ann_support_count": len(ann), "cached_pop_fallback_count": labels.count("pop_fallback"),
        "ann_normalization_min": min(ann.values()) if ann else None,
        "ann_normalization_max": max(ann.values()) if ann else None,
        "cached_support_outside_full_count": len(set(ann) - set(reference["candidates"])),
        "full_ann_exact_match": True,
    }


def original_scoring_parameters(config, history_len, confidence):
    """Original hybrid weights, with the original sparse/dense switch."""
    return dict(
        conflict_penalty=float(config["conflict_penalty"]),
        sparse_user=int(history_len) < int(config["sparse_user_threshold"]),
        ann_confidence=float(confidence), ann_conf_floor=float(config["ann_conf_floor"]),
        **{name: config.get(name) for name in (
            "ann_weight_sparse", "cf_weight_sparse", "pop_weight_sparse",
            "ann_weight_dense", "cf_weight_dense", "pop_weight_dense",
        )},
    )


def original_quotas(config, sparse, confidence, has_ann):
    suffix = "sparse" if sparse else "dense"
    ann, cf, pop = (int(config[f"{source}_quota_{suffix}"]) for source in ("ann", "cf", "pop"))
    floor = float(config["ann_conf_floor"])
    if config["hybrid_strategy"] == "adaptive" and (confidence < floor or not has_ann):
        released = ann if not has_ann else int(round(ann * max(0., floor - confidence) / max(floor, 1e-6)))
        ann = max(0, ann - released)
        gain = int(round(released * float(config["cf_release_share"])))
        cf += gain
        pop += max(0, released - gain)
    return ann, cf, pop


def make_retrieval_only_record(reference, chosen, labels, mode, ann, cf, merged, confidence, history_len):
    """Use exactly stored values on reference overlaps after successful replay."""
    scores = {"ann_scores": ann, "cf_scores": cf, "candidate_scores": merged}
    authoritative = {
        channel: dict(zip(reference["candidates"], reference[channel])) for channel in CHANNELS
    }
    arrays = {
        channel: [float(authoritative[channel].get(i, scores[channel].get(i, 0.))) for i in chosen]
        for channel in CHANNELS
    }
    if not all(np.isfinite(values).all() for values in arrays.values()):
        raise RuntimeError("Non-finite retrieval-only scoring channel")
    return {
        "user_id": int(reference["user_id"]), "candidates": chosen, **arrays,
        "conflict_reference_scores": list(arrays["ann_scores"]),
        "conflict_reference_semantics": SEMANTICS,
        "ann_confidence": float(reference["ann_confidence"]), "history_len": int(history_len),
        "retrieval_only_mode": mode,
        "candidate_membership_sources": [mode if label == "retained_source" else label for label in labels],
    }


def generate_retrieval_only(args):
    from rga.entrypoints.gen_candidates import (
        _load_index, _load_cf_model, _ann_seed_scores, _cf_seed_scores,
        _merge_hybrid_candidates, _hybrid_candidate_scores,
    )
    if args.mode not in {"ann", "cf"} or not all((args.retrieval_only_reference_candidates, args.retrieval_only_reference_meta)):
        raise ValueError("Retrieval-only ablations require mode ann/cf and both reference paths")
    started = time.monotonic()
    expected = json.loads(args.candidate_config_json)
    if expected.get("conflict_reference_semantics") != SEMANTICS:
        raise ValueError("Retrieval-only scoring semantics must be explicitly bound in the candidate config")
    policy = expected.get("ann_cutoff_tie_policy")
    if policy not in {TIE_POLICY, CACHED_POLICY}:
        raise ValueError("The full-reference constrained ANN cutoff policy must be bound in the candidate config")
    use_cache = policy == CACHED_POLICY
    ann_source_path = ann_source_meta_path = None
    ann_source_meta = {}
    if use_cache:
        if not all((getattr(args, "retrieval_only_ann_source_candidates", None),
                    getattr(args, "retrieval_only_ann_source_meta", None))):
            raise ValueError("Cached ANN policy requires immutable source candidate and metadata paths; no recomputation fallback")
        ann_source_path = Path(args.retrieval_only_ann_source_candidates)
        ann_source_meta_path = Path(args.retrieval_only_ann_source_meta)
        if file_sha256(ann_source_path) != expected.get("retrieval_only_ann_source_sha256"):
            raise RuntimeError("Cached ANN source SHA-256 mismatch")
        ann_source_meta = json.loads(ann_source_meta_path.read_text(encoding="utf-8"))
        if (
            ann_source_meta.get("variant") != expected.get("retrieval_only_ann_source_variant")
            or not expected.get("retrieval_only_ann_source_variant")
            or ann_source_meta.get("candidate_config_hash") != expected.get("retrieval_only_ann_source_config_hash")
            or not expected.get("retrieval_only_ann_source_config_hash")
            or ann_source_meta.get("mode") != "ann"
        ):
            raise RuntimeError("Cached ANN source metadata identity mismatch")
    reference_path = Path(args.retrieval_only_reference_candidates)
    reference_meta_path = Path(args.retrieval_only_reference_meta)
    reference_sha = file_sha256(reference_path)
    if reference_sha != expected.get("retrieval_only_reference_sha256"):
        raise RuntimeError("Authoritative full-reference candidate SHA-256 mismatch")
    reference_meta = json.loads(reference_meta_path.read_text(encoding="utf-8"))
    reference_variant = expected.get("retrieval_only_reference_variant")
    if not reference_variant or reference_meta.get("variant") != reference_variant:
        raise RuntimeError("Authoritative full-reference variant mismatch")
    config = reference_meta.get("expected_candidate_config") or reference_meta
    if config.get("mode") != "hybrid":
        raise ValueError("Original reference must use hybrid candidate generation")
    if int(args.per_user_topN) != int(config["per_user_topN"]):
        raise ValueError("Retrieval-only capacity must equal the original full capacity")
    if use_cache:
        for key in ("recent_k", "per_item_neighbors", "per_user_topN"):
            if int(ann_source_meta.get(key, -1)) != int(config[key]):
                raise RuntimeError(f"Cached ANN source differs from full retrieval configuration: {key}")
        if int(config["per_user_topN"]) < int(config["per_item_neighbors"]):
            raise RuntimeError("Cached ANN pool may truncate the original ANN scoring support")
        for key in ("index_dir", "processed_dir"):
            if ann_source_meta.get(key) != reference_meta.get(key):
                raise RuntimeError(f"Cached ANN source/full frozen artifact location mismatch: {key}")
    proc, index_dir = Path(args.processed_dir), Path(args.index_dir)
    cf_path = Path(args.cf_model_path or reference_meta.get("cf_model_path") or "")
    if not cf_path.is_file():
        raise FileNotFoundError("Frozen full-reference CF model required; retraining is prohibited")
    input_paths = {
        "train": proc / "splits/train.csv", "users": proc / "users.csv", "items": proc / "items.csv",
        "embeddings": index_dir / "embeddings.npy", "index_meta": index_dir / "meta.json",
        "cf_model": cf_path, "reference_meta": reference_meta_path,
    }
    if (index_dir / "index.faiss").is_file():
        input_paths["index_faiss"] = index_dir / "index.faiss"
    if use_cache:
        input_paths["ann_source_candidates"] = ann_source_path
        input_paths["ann_source_meta"] = ann_source_meta_path
    input_hashes = {name: file_sha256(path) for name, path in input_paths.items()}
    users = pd.read_csv(input_paths["users"])["user_id"].astype(int).tolist()
    if len(users) != len(set(users)):
        raise RuntimeError("Duplicate expected users")
    if use_cache and int(ann_source_meta.get("n_users", -1)) != len(users):
        raise RuntimeError("Cached ANN source does not cover the expected users")
    # No validation/test data are read for candidate generation or reference replay.
    train = pd.read_csv(input_paths["train"])
    histories, seen = build_user_histories(train), seen_items_from_train(train)
    popularity = popularity_from_train(train).to_dict()
    pop_ranked = [int(i) for i in sorted(popularity, key=lambda i: (-popularity[i], i))]
    maximum = max(popularity.values()) if popularity else 1.
    pop_scores = {
        i: float(popularity[i]) / maximum
        for i in pop_ranked[:max(int(config["per_user_topN"]) * 3, 500)]
    }
    model = _load_cf_model(str(cf_path))
    if use_cache:
        index = None
        runtime_meta = {"runtime_index_type": "cached_ann_source_no_index_search"}
    else:
        index, runtime_meta = _load_index(index_dir)
    embs = np.load(input_paths["embeddings"])
    items = pd.read_csv(input_paths["items"]).sort_values("item_id").reset_index(drop=True)
    if len(items) != len(embs) or items["item_id"].duplicated().any() or not np.isfinite(embs).all():
        raise RuntimeError("Frozen embedding/item mapping invalid")
    item_ids = items["item_id"].astype(int).to_numpy()
    item_rows = {int(item): row for row, item in enumerate(item_ids)}
    out_dir = Path(args.log_dir) / args.exp_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "candidates.jsonl"
    partial = out_dir / "candidates.jsonl.partial"
    per_user = []
    visited = set()
    with reference_path.open(encoding="utf-8") as source, partial.open("w", encoding="utf-8") as output, \
            (ann_source_path.open(encoding="utf-8") if use_cache else nullcontext(None)) as cached_source:
        for line in source:
            reference = json.loads(line)
            user = int(reference["user_id"])
            if user in visited or user not in users:
                raise RuntimeError(f"Unexpected/duplicate reference user {user}")
            visited.add(user)
            history, user_seen = histories.get(user, []), seen.get(user, set())
            if use_cache:
                line = next(cached_source, None)
                if line is None:
                    raise RuntimeError("Cached ANN source ended before the full reference")
                ann, confidence, tie_audit = cached_ann_scores(
                    reference, json.loads(line), pop_ranked=pop_ranked, seen=user_seen,
                    capacity=int(config["per_user_topN"]), neighbors=int(config["per_item_neighbors"]),
                )
            else:
                ann, confidence = _ann_seed_scores(
                    index=index, embs=embs, itemid_to_row=item_rows, row_to_itemid=item_ids,
                    seeds=list(history[-int(config["recent_k"]):]),
                    per_item_neighbors=int(config["per_item_neighbors"]),
                )
                ann, tie_audit = reference_constrained_ann_scores(
                    reference=reference, raw_ann=ann, embs=embs, item_rows=item_rows,
                    item_ids=item_ids, seeds=list(history[-int(config["recent_k"]):]),
                    topk=int(config["per_item_neighbors"]), seen=user_seen,
                )
            cf = _cf_seed_scores(
                model, user, list(history[-int(config["cf_recent_k"]):]), user_seen,
                recommend_topn=max(int(config["cf_recommend_topn"]), int(config["per_user_topN"]) * 3),
            )
            parameters = original_scoring_parameters(config, len(history), confidence)
            merged = _hybrid_candidate_scores(ann_scores=ann, cf_scores=cf, pop_scores=pop_scores, **parameters)
            # Full retrieval is already frozen. Replay its scoring on those
            # authoritative IDs, not a new platform-dependent retrieval order.
            replay = [int(item) for item in reference["candidates"]]
            arrays = {channel: [float(scores.get(item, 0.)) for item in replay] for channel, scores in (
                ("candidate_scores", merged), ("ann_scores", ann), ("cf_scores", cf),
            )}
            errors = validate_full_replay(reference, replay, arrays, confidence, len(history), atol=0. if use_cache else REPLAY_ATOL)
            chosen, labels = select_source_membership(ann if args.mode == "ann" else cf, pop_ranked, user_seen, args.per_user_topN)
            record = make_retrieval_only_record(reference, chosen, labels, args.mode, ann, cf, merged, confidence, len(history))
            output.write(json.dumps(record) + "\n")
            per_user.append({
                "user_id": user, "full_replay_passed": True, "max_abs_errors": errors,
                "candidate_count": len(chosen), "retained_source_count": labels.count("retained_source"),
                "pop_fallback_count": labels.count("pop_fallback"),
                "reference_overlap_count": len(set(chosen) & set(reference["candidates"])),
                "nonzero_conflict_reference_count": int(np.count_nonzero(record["conflict_reference_scores"])),
                "membership_proof_passed": True,
                "ann_cutoff_tie_resolution": tie_audit,
            })
            if len(per_user) % 500 == 0:
                print(f"[M3 source audit] replayed and validated {len(per_user)}/{len(users)} users", flush=True)
        if use_cache and next(cached_source, None) is not None:
            raise RuntimeError("Cached ANN source contains unexpected extra users")
    if visited != set(users) or int(reference_meta["n_users"]) != len(visited):
        raise RuntimeError("Full-reference replay did not cover all expected users")
    for name, path in input_paths.items():
        if file_sha256(path) != input_hashes[name]:
            raise RuntimeError(f"Frozen input changed during generation: {name}")
    if file_sha256(reference_path) != reference_sha:
        raise RuntimeError("Authoritative full-reference candidates changed during generation")
    candidate_sha = file_sha256(partial)
    audit = {
        "schema_version": SCHEMA, "status": "passed", "passed": True, "all_users_passed": True,
        "conflict_reference_semantics": SEMANTICS,
        "ann_cutoff_tie_policy": policy,
        "full_replay_scope": "authoritative_full_ids_all_scoring_channels",
        "reference_variant": reference_variant, "reference_candidate_content_sha256": reference_sha,
        "reference_candidate_config_hash": reference_meta["candidate_config_hash"],
        "candidate_content_sha256": candidate_sha, "candidate_config_hash": args.candidate_config_hash,
        "retained_retrieval_source": args.mode,
        "removed_retrieval_source": "ann" if args.mode == "cf" else "cf",
        "popularity_fallback_allowed": True, "all_membership_proofs_passed": True,
        "n_users": len(users), "expected_users": len(users), "validated_users": len(per_user),
        "full_replay_atol": 0. if use_cache else REPLAY_ATOL, "full_replay_rtol": 0.,
        "frozen_input_sha256": input_hashes,
        "runtime_index_type": runtime_meta.get("runtime_index_type", runtime_meta.get("type")),
        "validation_labels_accessed": False, "test_labels_accessed": False,
        "zero_conflict_reference_users": sum(row["nonzero_conflict_reference_count"] == 0 for row in per_user),
        "per_user": per_user,
    }
    if use_cache:
        audit.update(
            ann_source_variant=expected["retrieval_only_ann_source_variant"],
            ann_source_candidate_content_sha256=expected["retrieval_only_ann_source_sha256"],
            ann_source_candidate_config_hash=expected["retrieval_only_ann_source_config_hash"],
            ann_source_support_semantics="strictly_positive_ann_prefix_excluding_popularity_zero_padding",
            ann_source_numeric_recomputation=False,
        )
    meta = {
        **expected, "schema_version": "rq23_config_guard_v8", "expected_candidate_config": expected,
        "candidate_config_hash": args.candidate_config_hash, "variant": args.variant_name,
        "rq23_preset": args.preset_name, "dataset_profile": args.dataset_profile,
        "n_users": len(users), "mode": args.mode, "per_user_topN": int(args.per_user_topN),
        "candidate_min_count": min(row["candidate_count"] for row in per_user),
        "candidate_max_count": max(row["candidate_count"] for row in per_user),
        "candidate_source_audit_schema": SCHEMA, "candidate_content_sha256": candidate_sha,
        "reference_candidate_content_sha256": reference_sha,
        "reference_candidate_config_hash": reference_meta["candidate_config_hash"],
        "generation_seconds": time.monotonic() - started, "timestamp": int(time.time()),
        "processed_dir": str(proc), "index_dir": str(index_dir), "cf_model_path": str(cf_path),
    }
    # No accepted artifact is published until every user and frozen-input check passes.
    os.replace(partial, out_path)
    (out_dir / "candidates_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out_dir / "candidate_source_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[M3 source audit] PASS {len(users)} users; original full scoring preserved; {args.mode}-only retrieval -> {out_path}", flush=True)
