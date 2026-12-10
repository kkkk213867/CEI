#!/usr/bin/env python3
"""Unified GraphCliff/CEI comparison and paired block inference."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


SEEDS = (11, 23, 37)
KEYS = ["chem_key", "endpoint", "common_document_id", "target_a", "target_b"]


def load_bootstrap(script: Path):
    spec = importlib.util.spec_from_file_location("paired_bootstrap_module", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.paired_bootstrap


def enrich(y, score):
    n = max(1, int(np.ceil(len(y) * 0.01)))
    return float(np.asarray(y)[np.argsort(-np.asarray(score))[:n]].mean() / np.mean(y))


def metric(y, score):
    return {"average_precision": float(average_precision_score(y, score)),
            "roc_auc": float(roc_auc_score(y, score)),
            "enrichment_top_1pct": enrich(y, score)}


def ensemble(paths: list[Path], source: dict[str, str]) -> pd.DataFrame:
    merged = None
    for i, path in enumerate(paths):
        frame = pd.read_parquet(path, columns=KEYS + ["label", *source.values()])
        frame = frame.rename(columns={column: f"{name}_{i}" for name, column in source.items()})
        merged = frame if merged is None else merged.merge(
            frame, on=KEYS + ["label"], validate="one_to_one")
    for name in source:
        cols = [f"{name}_{i}" for i in range(len(paths))]
        merged[name] = merged[cols].mean(axis=1)
        merged = merged.drop(columns=cols)
    return merged


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--replicates", type=int, default=10_000)
    a = p.parse_args()
    root, out = a.repo_root.resolve(), a.output_dir.resolve()
    if out != root and root not in out.parents:
        raise SystemExit("output escapes repository")
    out.mkdir(parents=True, exist_ok=True)
    paired_bootstrap = load_bootstrap(root / "scripts/paired_bootstrap.py")

    run_rows, internal_parts = [], []
    for fold in range(5):
        graph_paths = [root / f"results/graphcliff/chemistry/fold{fold}_seed{s}/predictions.parquet"
                       for s in SEEDS]
        cei_paths = [root / f"results/cei/chemistry/fold{fold}_seed{s}/predictions.parquet"
                     for s in SEEDS]
        graph = ensemble(graph_paths, {"graphcliff_regression": "graphcliff_regression",
                                       "graphcliff_direct": "graphcliff_direct"})
        cei = ensemble(cei_paths, {"cei": "pair_edit_logodds"})
        merged = graph.merge(cei, on=KEYS + ["label"], validate="one_to_one")
        merged["fold"] = fold
        internal_parts.append(merged)
        for seed in SEEDS:
            gm = pd.read_csv(root / f"results/graphcliff/chemistry/fold{fold}_seed{seed}/metrics.csv")
            cm = pd.read_csv(root / f"results/cei/chemistry/fold{fold}_seed{seed}/metrics.csv")
            for model, table, row_name in [
                ("GraphCliff-Regression", gm, "GraphCliff-Regression"),
                ("GraphCliff-Direct", gm, "GraphCliff-Direct"),
                ("CEI", cm, "pair_edit_logodds")]:
                row = table.set_index("model").loc[row_name]
                run_rows.append({"dataset": "chemistry", "fold": fold, "seed": seed,
                                 "model": model, "average_precision": row.average_precision,
                                 "roc_auc": row.roc_auc,
                                 "enrichment_top_1pct": row.enrichment_top_1pct})
    internal = pd.concat(internal_parts, ignore_index=True)

    temporal_graph = ensemble([
        root / f"results/graphcliff/temporal/seed{s}/predictions.parquet" for s in SEEDS],
        {"graphcliff_regression": "graphcliff_regression", "graphcliff_direct": "graphcliff_direct"})
    temporal_cei = ensemble([
        root / f"results/cei/temporal/seed{s}/predictions.parquet" for s in SEEDS],
        {"cei": "pair_edit_logodds"})
    temporal = temporal_graph.merge(temporal_cei, on=KEYS + ["label"], validate="one_to_one")
    for seed in SEEDS:
        gm = pd.read_csv(root / f"results/graphcliff/temporal/seed{seed}/metrics.csv").set_index("model")
        cm = pd.read_csv(root / f"results/cei/temporal/seed{seed}/metrics.csv").set_index("model")
        for model, row in [("GraphCliff-Regression", gm.loc["GraphCliff-Regression"]),
                           ("GraphCliff-Direct", gm.loc["GraphCliff-Direct"]),
                           ("CEI", cm.loc["pair_edit_logodds"])]:
            run_rows.append({"dataset": "temporal", "fold": -1, "seed": seed, "model": model,
                             "average_precision": row.average_precision, "roc_auc": row.roc_auc,
                             "enrichment_top_1pct": row.enrichment_top_1pct})

    # The external protocol assigns each replicated pair to the corresponding
    # chemistry-fold model.  Average the three pre-fixed seeds within each fold.
    graph_external_parts = []
    for fold in range(5):
        part = ensemble([
            root / f"results/graphcliff/chemistry/fold{fold}_seed{s}/predictions.parquet"
            for s in SEEDS], {"graphcliff_regression": "graphcliff_regression",
                              "graphcliff_direct": "graphcliff_direct"})
        part["fold"] = fold
        graph_external_parts.append(part)
    graph_external = pd.concat(graph_external_parts, ignore_index=True)
    external = pd.read_parquet(
        root / "results/bindingdb_cei/external_predictions.parquet",
        columns=["chem_key", "endpoint", "document_key", "target_a", "target_b", "fold",
                 "label", "relational_logodds"])
    join_keys = ["chem_key", "endpoint", "target_a", "target_b", "fold"]
    graph_external = graph_external.groupby(join_keys, observed=True, as_index=False).agg(
        graphcliff_regression=("graphcliff_regression", "mean"),
        graphcliff_direct=("graphcliff_direct", "mean"))
    external = external.merge(
        graph_external[join_keys + ["graphcliff_regression", "graphcliff_direct"]],
        on=join_keys, how="inner", validate="many_to_one")
    external = external.rename(columns={"relational_logodds": "cei"})
    external.to_parquet(out / "bindingdb_graphcliff_predictions.parquet", index=False)

    runs = pd.DataFrame(run_rows)
    runs.to_csv(out / "unified_run_metrics.csv", index=False)
    summary = runs.groupby(["dataset", "model"], observed=True)[
        ["average_precision", "roc_auc", "enrichment_top_1pct"]].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.reset_index().to_csv(out / "unified_summary.csv", index=False)
    external_metrics = []
    for model in ("graphcliff_regression", "graphcliff_direct", "cei"):
        external_metrics.append({"model": model, **metric(external.label, external[model])})
    pd.DataFrame(external_metrics).to_csv(out / "bindingdb_metrics.csv", index=False)

    bootstrap_rows = []
    comparisons = []
    for reference in ("graphcliff_regression", "graphcliff_direct"):
        comparisons.append(("chemistry", internal, "chem_key", reference))
        comparisons.append(("temporal_document", temporal, "common_document_id", reference))
        comparisons.append(("temporal_chemistry", temporal, "chem_key", reference))
        comparisons.append(("bindingdb", external, "document_key", reference))
    for index, (dataset, frame, block, reference) in enumerate(comparisons):
        result = paired_bootstrap(frame, block, "cei", reference, a.replicates, 20261220 + index)
        result["dataset"] = dataset
        bootstrap_rows.append(result)
        print(json.dumps(result, sort_keys=True), flush=True)
    pd.DataFrame(bootstrap_rows).to_csv(out / "paired_bootstrap_vs_graphcliff.csv", index=False)
    witness = {
        "status": "complete", "fixed_seeds": list(SEEDS), "replicates": a.replicates,
        "official_graphcliff_commit": "d18857db0303346c0be715a56febf71da1768592",
        "released_pretrained_weights_used": False,
        "bindingdb_rows": len(external), "bindingdb_documents": int(external.document_key.nunique()),
        "bootstrap": bootstrap_rows,
    }
    (out / "witness.json").write_text(json.dumps(witness, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
