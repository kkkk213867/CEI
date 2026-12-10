#!/usr/bin/env python3
"""Paired AP inference for the locked CEI internal, temporal, and external tests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


KEYS_INTERNAL = ["chem_key", "endpoint", "common_document_id", "target_a", "target_b"]
KEYS_EXTERNAL = ["chem_key", "endpoint", "document_key", "target_a", "target_b", "fold"]
SEEDS = (11, 23, 37, 53, 71)


def ensemble(paths: list[Path], columns: dict[str, str], keys: list[str]) -> pd.DataFrame:
    merged = None
    for run, path in enumerate(paths):
        frame = pd.read_parquet(path, columns=keys + ["label", *columns.values()])
        if frame.duplicated(keys).any():
            raise ValueError(f"duplicate prediction key in {path}")
        frame = frame.rename(columns={value: f"{name}__{run}" for name, value in columns.items()})
        keep = keys + ["label"] + [f"{name}__{run}" for name in columns]
        merged = frame[keep] if merged is None else merged.merge(
            frame[keep], on=keys, how="inner", validate="one_to_one", suffixes=("", "_new"))
        if "label_new" in merged:
            if not np.array_equal(merged.label.to_numpy(), merged.label_new.to_numpy()):
                raise ValueError(f"label mismatch in {path}")
            merged = merged.drop(columns="label_new")
    assert merged is not None
    for name in columns:
        values = [f"{name}__{run}" for run in range(len(paths))]
        merged[name] = merged[values].mean(axis=1)
        merged = merged.drop(columns=values)
    return merged


def external_ensemble(current: Path, previous: Path) -> pd.DataFrame:
    current_frame = pd.read_parquet(
        current, columns=KEYS_EXTERNAL + ["label", "second_order", "relational_logodds"]
    ).rename(columns={"second_order": "multiview_direct",
                      "relational_logodds": "final_relational"})
    previous_frame = pd.read_parquet(
        previous, columns=KEYS_EXTERNAL + ["label", "relational_logodds"]
    ).rename(columns={"relational_logodds": "previous_relational"})
    merged = current_frame.merge(previous_frame, on=KEYS_EXTERNAL, how="inner",
                                 validate="one_to_one", suffixes=("", "_previous"))
    if not np.array_equal(merged.label.to_numpy(), merged.label_previous.to_numpy()):
        raise ValueError("BindingDB label mismatch")
    merged = merged.drop(columns="label_previous")
    keys = ["chem_key", "endpoint", "document_key", "target_a", "target_b"]
    score_cols = ["multiview_direct", "final_relational", "previous_relational"]
    label_check = merged.groupby(keys, observed=True).label.nunique()
    if label_check.max() != 1:
        raise ValueError("BindingDB fold labels disagree")
    return merged.groupby(keys, observed=True, as_index=False).agg(
        label=("label", "first"), **{name: (name, "mean") for name in score_cols})


def weighted_ap(y: np.ndarray, score: np.ndarray, row_weight: np.ndarray) -> float:
    """Exact weighted AP, aggregating tied score thresholds as sklearn does."""
    order = np.argsort(-score, kind="mergesort")
    sorted_score = score[order]
    starts = np.r_[0, np.flatnonzero(sorted_score[1:] != sorted_score[:-1]) + 1]
    weights = row_weight[order]
    positives = weights * y[order]
    group_weight = np.add.reduceat(weights, starts)
    group_positive = np.add.reduceat(positives, starts)
    present = group_weight > 0
    group_weight = group_weight[present]
    group_positive = group_positive[present]
    total_positive = group_positive.sum()
    if total_positive <= 0:
        return np.nan
    cum_positive = np.cumsum(group_positive)
    cum_weight = np.cumsum(group_weight)
    return float(np.sum((group_positive / total_positive) * (cum_positive / cum_weight)))


def paired_bootstrap(frame: pd.DataFrame, block: str, candidate: str, reference: str,
                     replicates: int, seed: int) -> dict:
    y = frame.label.to_numpy(dtype=np.int8)
    candidate_score = frame[candidate].to_numpy(dtype=float)
    reference_score = frame[reference].to_numpy(dtype=float)
    codes, blocks = pd.factorize(frame[block].astype(str), sort=True)
    n_blocks = len(blocks)
    rng = np.random.default_rng(seed)
    delta = np.empty(replicates, dtype=np.float64)
    valid = 0
    for _ in range(replicates):
        sampled = rng.integers(0, n_blocks, size=n_blocks)
        counts = np.bincount(sampled, minlength=n_blocks).astype(np.float64)
        weights = counts[codes]
        cand_ap = weighted_ap(y, candidate_score, weights)
        ref_ap = weighted_ap(y, reference_score, weights)
        if np.isfinite(cand_ap) and np.isfinite(ref_ap):
            delta[valid] = cand_ap - ref_ap
            valid += 1
    delta = delta[:valid]
    point_candidate = float(average_precision_score(y, candidate_score))
    point_reference = float(average_precision_score(y, reference_score))
    return {
        "block": block, "candidate": candidate, "reference": reference,
        "rows": int(len(frame)), "positives": int(y.sum()), "blocks": int(n_blocks),
        "candidate_ap": point_candidate, "reference_ap": point_reference,
        "point_delta_ap": point_candidate - point_reference,
        "bootstrap_mean_delta_ap": float(delta.mean()),
        "ci95_low": float(np.quantile(delta, 0.025)),
        "ci95_high": float(np.quantile(delta, 0.975)),
        "probability_delta_le_zero": float(np.mean(delta <= 0)),
        "valid_replicates": int(valid), "requested_replicates": int(replicates),
        "resampling": "paired block bootstrap with identical indices for both models",
    }


def internal_run_deltas(root: Path) -> pd.DataFrame:
    rows = []
    for fold in range(5):
        for seed in (11, 23, 37):
            path = root / f"results/cei/chemistry/fold{fold}_seed{seed}/predictions.parquet"
            frame = pd.read_parquet(path, columns=["label", "direct_symmetric_full", "pair_edit_logodds"])
            rows.append({
                "fold": fold, "seed": seed,
                "multiview_direct_ap": average_precision_score(frame.label, frame.direct_symmetric_full),
                "final_relational_ap": average_precision_score(frame.label, frame.pair_edit_logodds),
            })
    result = pd.DataFrame(rows)
    result["delta_ap"] = result.final_relational_ap - result.multiview_direct_ap
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--fault-after-analyses", type=int)
    args = parser.parse_args()
    root, out = args.repo_root.resolve(), args.output_dir.resolve()
    if out != root and root not in out.parents:
        raise SystemExit("output escapes repository")
    out.mkdir(parents=True, exist_ok=True)

    run_deltas = internal_run_deltas(root)
    run_deltas.to_csv(out / "internal_15_paired_runs.csv", index=False)

    internal_paths = [
        root / f"results/cei/chemistry/fold{fold}_seed{seed}/predictions.parquet"
        for fold in range(5) for seed in (11, 23, 37)
    ]
    # A row belongs to one fold but appears under three seeds.  Ensemble within
    # its fold before pooling the five mutually exclusive test folds.
    internal_parts = []
    for fold in range(5):
        paths = [root / f"results/cei/chemistry/fold{fold}_seed{seed}/predictions.parquet"
                 for seed in (11, 23, 37)]
        internal_parts.append(ensemble(paths, {
            "multiview_direct": "direct_symmetric_full",
            "final_relational": "pair_edit_logodds"}, KEYS_INTERNAL))
    internal = pd.concat(internal_parts, ignore_index=True)

    temporal = ensemble([
        root / f"results/cei/temporal/seed{seed}/predictions.parquet"
        for seed in SEEDS], {
            "final_relational": "pair_edit_logodds",
            "multiview_direct": "direct_symmetric_full",
            "frequency_prior": "target_pair_prior"}, KEYS_INTERNAL)
    previous_temporal = ensemble([
        root / f"results/previous/temporal/seed{seed}/predictions.parquet"
        for seed in SEEDS], {"previous_relational": "pair_edit_logodds"}, KEYS_INTERNAL)
    temporal = temporal.merge(previous_temporal[KEYS_INTERNAL + ["label", "previous_relational"]],
                              on=KEYS_INTERNAL, validate="one_to_one", suffixes=("", "_previous"))
    if not np.array_equal(temporal.label, temporal.label_previous):
        raise ValueError("temporal labels disagree")
    temporal = temporal.drop(columns="label_previous")

    external = external_ensemble(
        root / "results/bindingdb_cei/external_predictions.parquet",
        root / "results/bindingdb_previous/external_predictions.parquet")

    analyses = []
    analyses.append(("internal", internal, "chem_key", "final_relational", "multiview_direct"))
    for block in ("common_document_id", "chem_key"):
        for reference in ("previous_relational", "multiview_direct", "frequency_prior"):
            analyses.append(("temporal", temporal, block, "final_relational", reference))
    for reference in ("previous_relational", "multiview_direct"):
        analyses.append(("bindingdb", external, "document_key", "final_relational", reference))

    partial_path = out / "partial_results.json"
    rows = json.loads(partial_path.read_text()) if partial_path.exists() else []
    completed = {(row["dataset"], row["block"], row["candidate"], row["reference"])
                 for row in rows}
    completed_this_run = 0
    for index, (dataset, frame, block, candidate, reference) in enumerate(analyses):
        key = (dataset, block, candidate, reference)
        if key in completed:
            print(f"skip completed {key}", flush=True)
            continue
        result = paired_bootstrap(frame, block, candidate, reference,
                                  args.replicates, args.seed + index)
        result["dataset"] = dataset
        rows.append(result)
        partial_path.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
        print(json.dumps(result, sort_keys=True), flush=True)
        completed_this_run += 1
        if (args.fault_after_analyses is not None
                and completed_this_run >= args.fault_after_analyses):
            raise RuntimeError("intentional fault after durable bootstrap analysis")
    table = pd.DataFrame(rows)
    table.to_csv(out / "paired_block_bootstrap.csv", index=False)
    witness = {
        "status": "complete", "seed": args.seed, "replicates": args.replicates,
        "internal_fixed_seeds": [11, 23, 37], "temporal_ensemble_seeds": list(SEEDS),
        "same_resampling_indices_within_each_comparison": True,
        "results": rows,
    }
    (out / "witness.json").write_text(json.dumps(witness, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
