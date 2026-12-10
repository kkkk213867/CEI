#!/usr/bin/env python3
"""Evaluate locked reversal predictors on independent BindingDB documents."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


KEYS = ["chem_key", "endpoint", "target_a", "target_b"]


def parse_specs(values: list[str]) -> dict[str, list[Path]]:
    result = {}
    for value in values:
        name, path = value.split("=", 1)
        result[name] = [Path(item) for item in path.split(",")]
    return result


def metrics(y: np.ndarray, score: np.ndarray) -> dict:
    order = np.argsort(-score)
    prevalence = float(y.mean())
    row = {"rows": len(y), "positives": int(y.sum()), "prevalence": prevalence,
           "average_precision": float(average_precision_score(y, score)),
           "roc_auc": float(roc_auc_score(y, score))}
    for fraction in (0.01, 0.05):
        count = max(1, int(np.ceil(len(y) * fraction)))
        precision = float(y[order[:count]].mean())
        row[f"precision_top_{int(100*fraction)}pct"] = precision
        row[f"enrichment_top_{int(100*fraction)}pct"] = precision / prevalence
    return row


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--external-pairs", required=True, type=Path)
    p.add_argument("--old", action="append", required=True,
                   help="FOLD=path[,path...] to original direct-model predictions")
    p.add_argument("--new", action="append", required=True,
                   help="FOLD=path[,path...] to locked candidate predictions")
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--repo-root", required=True, type=Path)
    p.add_argument("--bootstrap", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=20261120)
    p.add_argument("--fault-after-bootstrap", type=int)
    args = p.parse_args()

    root, out = args.repo_root.resolve(), args.output_dir.resolve()
    if out != root and root not in out.parents:
        raise SystemExit("output escapes repository")
    out.mkdir(parents=True, exist_ok=True)
    old_specs, new_specs = parse_specs(args.old), parse_specs(args.new)
    if set(old_specs) != set(new_specs):
        raise SystemExit("old/new fold specifications differ")

    external = pd.read_parquet(args.external_pairs)
    external = external.loc[external.novel_vs_chembl_document].copy()
    joined_folds = []
    for fold in sorted(old_specs):
        old_members = []
        for member, path in enumerate(old_specs[fold]):
            frame = pd.read_parquet(path)
            frame = (frame.groupby(KEYS, as_index=False)
                     .agg(old_direct=("direct_symmetric_full", "mean"),
                          training_only_q99=("training_only_q99", "first")))
            frame["member"] = member
            old_members.append(frame)
        old = (pd.concat(old_members, ignore_index=True).groupby(KEYS, as_index=False)
               .agg(old_direct=("old_direct", "mean"),
                    training_only_q99=("training_only_q99", "first"),
                    ensemble_members=("member", "nunique")))
        if not old.ensemble_members.eq(len(old_specs[fold])).all():
            raise SystemExit(f"incomplete old ensemble coverage in fold {fold}")
        old = old.drop(columns="ensemble_members")

        new_members = []
        for member, path in enumerate(new_specs[fold]):
            frame = pd.read_parquet(path)
            frame = (frame.groupby(KEYS, as_index=False)
                     .agg(second_order=("direct_symmetric_full", "mean"),
                          relational_logodds=("pair_edit_logodds", "mean")))
            frame["member"] = member
            new_members.append(frame)
        new = (pd.concat(new_members, ignore_index=True).groupby(KEYS, as_index=False)
               .agg(second_order=("second_order", "mean"),
                    relational_logodds=("relational_logodds", "mean"),
                    ensemble_members=("member", "nunique")))
        if not new.ensemble_members.eq(len(new_specs[fold])).all():
            raise SystemExit(f"incomplete new ensemble coverage in fold {fold}")
        new = new.drop(columns="ensemble_members")
        joined = external.merge(old.merge(new, on=KEYS, validate="one_to_one"), on=KEYS)
        joined["fold"] = int(fold)
        joined_folds.append(joined)
    joined = pd.concat(joined_folds, ignore_index=True).drop_duplicates(["document_key"] + KEYS)
    joined["label"] = (
        joined.sign_reversal.astype(bool)
        & joined[["eta_a", "eta_b"]].abs().min(axis=1).ge(0.5)
        & joined.abs_delta_eta.gt(joined.training_only_q99)
    ).astype(np.int8)
    joined.to_parquet(out / "external_predictions.parquet", index=False)

    y = joined.label.to_numpy(dtype=np.int8)
    rows = []
    for name in ("old_direct", "second_order", "relational_logodds"):
        row = metrics(y, joined[name].to_numpy(dtype=float))
        row["model"] = name
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)

    documents = np.array(sorted(joined.document_key.unique()))
    doc_index = pd.Series(np.arange(len(documents)), index=documents)
    row_doc = joined.document_key.map(doc_index).to_numpy(dtype=np.int32)
    old_score = joined.old_direct.to_numpy(dtype=float)
    new_score = joined.relational_logodds.to_numpy(dtype=float)
    state_path = out / "bootstrap_state.npz"
    if state_path.exists():
        state = np.load(state_path)
        deltas = state["deltas"].astype(float).tolist()
    else:
        deltas = []
    rng = np.random.default_rng(args.seed)
    # Advance deterministically to the first unfinished replicate.
    if deltas:
        rng.multinomial(len(documents), np.full(len(documents), 1 / len(documents)), size=len(deltas))
    start = len(deltas)
    for index in range(start, args.bootstrap):
        counts = rng.multinomial(len(documents), np.full(len(documents), 1 / len(documents)))
        weights = counts[row_doc]
        present = weights > 0
        if y[present].min() == y[present].max():
            delta = np.nan
        else:
            old_ap = average_precision_score(y[present], old_score[present], sample_weight=weights[present])
            new_ap = average_precision_score(y[present], new_score[present], sample_weight=weights[present])
            delta = new_ap - old_ap
        deltas.append(delta)
        completed = index + 1
        if completed % 250 == 0:
            np.savez_compressed(state_path, deltas=np.asarray(deltas, dtype=np.float64))
        if args.fault_after_bootstrap is not None and completed - start >= args.fault_after_bootstrap:
            np.savez_compressed(state_path, deltas=np.asarray(deltas, dtype=np.float64))
            raise RuntimeError("intentional fault after durable bootstrap batch")
    np.savez_compressed(state_path, deltas=np.asarray(deltas, dtype=np.float64))
    delta = np.asarray(deltas, dtype=float)
    finite = delta[np.isfinite(delta)]
    summary = {
        "rows": int(len(joined)), "documents": int(len(documents)),
        "unique_cycle_target_pairs": int(len(joined.drop_duplicates(KEYS))),
        "positives": int(y.sum()), "bootstrap_replicates": int(len(finite)),
        "ap_delta_relational_vs_old": float(average_precision_score(y, new_score)
                                               - average_precision_score(y, old_score)),
        "ap_delta_ci95": [float(x) for x in np.quantile(finite, [0.025, 0.975])],
        "ap_delta_positive_fraction": float((finite > 0).mean()),
    }
    (out / "witness.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
