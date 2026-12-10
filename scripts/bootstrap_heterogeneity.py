#!/usr/bin/env python3
"""Cluster-bootstrap comparison of cross-target and same-target eta reversals."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def cluster_counts(frame: pd.DataFrame, outcome: pd.Series) -> np.ndarray:
    temp = pd.DataFrame({"cluster": frame.chem_key, "outcome": outcome.astype(int)})
    return temp.groupby("cluster", observed=True).outcome.agg(["sum", "size"]).to_numpy(dtype=float)


def bootstrap_rates(counts: np.ndarray, rng: np.random.Generator, draws: int) -> np.ndarray:
    result = np.empty(draws)
    n = len(counts)
    for i in range(draws):
        sample = counts[rng.integers(0, n, size=n)]
        result[i] = sample[:, 0].sum() / sample[:, 1].sum()
    return result


def ci(values: np.ndarray) -> list[float]:
    return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]


def stable_hash(*values: object) -> str:
    return hashlib.sha1("||".join(map(str, values)).encode()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cross-pairs", required=True, type=Path)
    p.add_argument("--same-target", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--repo-root", required=True, type=Path)
    p.add_argument("--draws", type=int, default=5000)
    p.add_argument("--seed", type=int, default=20261119)
    a = p.parse_args()
    root, out = a.repo_root.resolve(), a.output_dir.resolve()
    if out != root and root not in out.parents:
        raise SystemExit("output escapes repository")
    out.mkdir(parents=True, exist_ok=True)
    cross = pd.read_parquet(a.cross_pairs)
    same = pd.read_csv(a.same_target)
    same["strong_reversal_tau_0.5"] = (same.eta_min <= -0.5) & (same.eta_max >= 0.5)
    rng = np.random.default_rng(a.seed)
    rows = []
    summary = {}
    for endpoint in sorted(set(cross.endpoint) & set(same.endpoint)):
        x = cross.loc[cross.endpoint.eq(endpoint)].copy()
        s = same.loc[same.endpoint.eq(endpoint)].copy()
        x_counts = cluster_counts(x, x["strong_reversal_tau_0.5"])
        s_counts = cluster_counts(s, s["strong_reversal_tau_0.5"])
        x_boot = bootstrap_rates(x_counts, rng, a.draws)
        s_boot = bootstrap_rates(s_counts, rng, a.draws)
        difference = x_boot - s_boot
        ratio = x_boot / np.maximum(s_boot, 1e-12)
        row = {
            "endpoint": endpoint,
            "cross_pairs": len(x), "cross_chemistry_clusters": len(x_counts),
            "cross_reversals": int(x["strong_reversal_tau_0.5"].sum()),
            "cross_rate": float(x["strong_reversal_tau_0.5"].mean()),
            "cross_rate_ci_low": ci(x_boot)[0], "cross_rate_ci_high": ci(x_boot)[1],
            "same_target_groups": len(s), "same_target_chemistry_clusters": len(s_counts),
            "same_target_reversals": int(s["strong_reversal_tau_0.5"].sum()),
            "same_target_rate": float(s["strong_reversal_tau_0.5"].mean()),
            "rate_difference": float(x["strong_reversal_tau_0.5"].mean() - s["strong_reversal_tau_0.5"].mean()),
            "rate_difference_ci_low": ci(difference)[0], "rate_difference_ci_high": ci(difference)[1],
            "rate_ratio": float(x["strong_reversal_tau_0.5"].mean() / max(s["strong_reversal_tau_0.5"].mean(), 1e-12)),
            "rate_ratio_ci_low": ci(ratio)[0], "rate_ratio_ci_high": ci(ratio)[1],
        }
        rows.append(row)
        summary[endpoint] = row

    # Outcome-independent, deterministic one-pair-per-chemistry and vertex-
    # disjoint sensitivity subset.
    cross["selection_hash"] = [stable_hash(r.chem_key, r.common_document_id, r.target_a, r.target_b)
                               for r in cross.itertuples()]
    one = cross.sort_values("selection_hash").drop_duplicates("chem_key")
    used, selected = set(), []
    for index, row in one.sort_values("selection_hash").iterrows():
        molecules = {row.m00_smiles, row.m10_smiles, row.m01_smiles, row.m11_smiles}
        if molecules.isdisjoint(used):
            used.update(molecules)
            selected.append(index)
    independent = one.loc[selected].copy()
    sensitivity = independent.groupby("endpoint", observed=True).agg(
        independent_pairs=("chem_key", "size"),
        reversals=("strong_reversal_tau_0.5", "sum"),
        reversal_rate=("strong_reversal_tau_0.5", "mean"),
        documents=("common_document_id", "nunique"),
    ).reset_index()
    pd.DataFrame(rows).to_csv(out / "table_bootstrap_reversal_rates.csv", index=False)
    sensitivity.to_csv(out / "table_vertex_disjoint_sensitivity.csv", index=False)
    (out / "summary.json").write_text(json.dumps({"seed": a.seed, "draws": a.draws,
        "endpoint_results": summary, "vertex_disjoint_pairs": int(len(independent))}, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"endpoint_results": summary,
                      "vertex_disjoint_pairs": int(len(independent))}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
