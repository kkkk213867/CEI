#!/usr/bin/env python3
"""Aggregate the fixed 5-fold x 3-seed representation and relation controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


SEEDS = (11, 23, 37)
METRICS = ("average_precision", "roc_auc", "enrichment_top_1pct")


def read_row(path: Path, model: str) -> dict:
    table = pd.read_csv(path).set_index("model")
    row = table.loc[model]
    return {name: float(row[name]) for name in METRICS}


def paired(pivot: pd.DataFrame, candidate: str, reference: str) -> list[dict]:
    rows = []
    for metric in METRICS:
        cand = pivot[(metric, candidate)].to_numpy(float)
        ref = pivot[(metric, reference)].to_numpy(float)
        delta = cand - ref
        half = float(t.ppf(0.975, len(delta)-1) * delta.std(ddof=1) / np.sqrt(len(delta)))
        rows.append({
            "candidate": candidate, "reference": reference, "metric": metric,
            "candidate_mean": float(cand.mean()), "reference_mean": float(ref.mean()),
            "mean_delta": float(delta.mean()), "ci95_low": float(delta.mean()-half),
            "ci95_high": float(delta.mean()+half), "favorable_runs": int((delta > 0).sum()),
            "runs": len(delta),
        })
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    root, out = a.repo_root.resolve(), a.output_dir.resolve()
    if out != root and root not in out.parents:
        raise SystemExit("output escapes repository")
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for fold in range(5):
        for seed in SEEDS:
            paths = {
                "previous_second_order": (root / f"results/previous/chemistry/fold{fold}_seed{seed}/metrics.csv", "direct_symmetric_full"),
                "previous_relational": (root / f"results/previous/chemistry/fold{fold}_seed{seed}/metrics.csv", "pair_edit_logodds"),
                "capacity_single": (root / f"results/controls/capacity_single/fold{fold}_seed{seed}/metrics.csv", "direct_symmetric_full"),
                "simple_multiset": (root / f"results/controls/simple_multiset/fold{fold}_seed{seed}/metrics.csv", "direct_symmetric_full"),
                "multiview_geometry": (root / f"results/cei/chemistry/fold{fold}_seed{seed}/metrics.csv", "direct_symmetric_full"),
                "relation_only": (root / f"results/controls/relation_only/fold{fold}_seed{seed}/metrics.csv", "pair_edit_prior"),
                "no_support_gate": (root / f"results/controls/no_support_gate/fold{fold}_seed{seed}/metrics.csv", "pair_edit_logodds"),
                "final_cei": (root / f"results/cei/chemistry/fold{fold}_seed{seed}/metrics.csv", "pair_edit_logodds"),
            }
            for name, (path, model) in paths.items():
                rows.append({"fold": fold, "seed": seed, "model": name,
                             **read_row(path, model)})
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "e2_paired_run_metrics.csv", index=False)
    summary = runs.groupby("model", observed=True)[list(METRICS)].agg(["mean", "std"])
    summary.columns = [f"{x}_{y}" for x, y in summary.columns]
    summary.reset_index().to_csv(out / "e2_summary.csv", index=False)
    pivot = runs.pivot(index=["fold", "seed"], columns="model", values=list(METRICS))
    comparisons = [
        ("multiview_geometry", "capacity_single"),
        ("multiview_geometry", "simple_multiset"),
        ("multiview_geometry", "previous_second_order"),
        ("final_cei", "relation_only"),
        ("final_cei", "no_support_gate"),
        ("final_cei", "multiview_geometry"),
        ("final_cei", "previous_relational"),
    ]
    paired_rows = []
    for candidate, reference in comparisons:
        paired_rows.extend(paired(pivot, candidate, reference))
    paired_table = pd.DataFrame(paired_rows)
    paired_table.to_csv(out / "e2_paired_differences.csv", index=False)
    witness = {
        "status": "complete", "folds": 5, "fixed_seeds": list(SEEDS), "paired_runs": 15,
        "capacity_control": "one 1456-bit chiral Morgan-r2 view x five D4 invariant blocks (7280 dimensions)",
        "geometry_free_control": "seven-view 1456-dimensional corner encoding x four sorted corner order statistics plus mean (7280 dimensions)",
        "comparisons": paired_rows,
    }
    (out / "witness.json").write_text(json.dumps(witness, indent=2, sort_keys=True) + "\n")
    print(json.dumps(witness, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
