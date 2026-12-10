#!/usr/bin/env python3
"""Noise/provenance audit for repeated target-conditioned DTCs (tables only)."""

from __future__ import annotations

import argparse
import itertools
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--assay-cycles", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--repo-root", required=True, type=Path)
    return p.parse_args()


def atomic_text(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(prefix=path.name, dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def pair_rows(frame: pd.DataFrame, keys: list[str], unit: str) -> list[dict]:
    rows: list[dict] = []
    for group_key, group in frame.groupby(keys, observed=True, sort=False):
        values = group.sort_values(["target_id", "assay_chembl_id"]).to_dict("records")
        for left, right in itertools.combinations(values, 2):
            if unit == "cross_target" and left["target_id"] == right["target_id"]:
                continue
            if unit == "same_target" and left["target_id"] != right["target_id"]:
                continue
            base = dict(zip(keys, group_key if isinstance(group_key, tuple) else (group_key,)))
            rows.append({**base, "unit": unit,
                         "target_a": left["target_id"], "target_b": right["target_id"],
                         "assay_a": left["assay_chembl_id"], "assay_b": right["assay_chembl_id"],
                         "eta_a": left["eta"], "eta_b": right["eta"],
                         "abs_delta_eta": abs(left["eta"] - right["eta"]),
                         "m00_smiles": left["m00_smiles"], "m10_smiles": left["m10_smiles"],
                         "m01_smiles": left["m01_smiles"], "m11_smiles": left["m11_smiles"]})
    return rows


def greedy_vertex_disjoint(frame: pd.DataFrame) -> pd.Series:
    used: set[str] = set()
    chosen = []
    order = frame.sort_values(["abs_delta_eta", "chem_key"], ascending=[False, True])
    for index, row in order.iterrows():
        molecules = {row.m00_smiles, row.m10_smiles, row.m01_smiles, row.m11_smiles}
        if molecules.isdisjoint(used):
            used.update(molecules)
            chosen.append(index)
    return frame.index.isin(chosen)


def main() -> None:
    a = parse_args()
    root, out = a.repo_root.resolve(), a.output_dir.resolve()
    if out != root and root not in out.parents:
        raise SystemExit("output escapes repository")
    out.mkdir(parents=True, exist_ok=True)
    cycles = pd.read_parquet(a.assay_cycles)
    cycles = cycles.loc[(~cycles.partition_ambiguous) & cycles.eta_join_error.le(1e-6)].copy()

    # Same-target different-assay pairs approximate provenance + measurement
    # heterogeneity and define endpoint-specific empirical thresholds.
    same_target = (
        cycles.groupby(["chem_key", "endpoint", "target_id"], observed=True)
        .agg(n_assays=("assay_chembl_id", "nunique"), eta_min=("eta", "min"),
             eta_max=("eta", "max"))
        .reset_index()
    )
    same_target = same_target.loc[same_target.n_assays >= 2].copy()
    # One conservative maximum assay-to-assay span per chemistry/target avoids
    # combinatorial pseudoreplication from targets with many assay records.
    same_target["abs_delta_eta"] = same_target.eta_max - same_target.eta_min
    thresholds = {}
    for endpoint, group in same_target.groupby("endpoint", observed=True):
        thresholds[str(endpoint)] = {
            "q95_abs_delta_eta": float(group.abs_delta_eta.quantile(0.95)),
            "q99_abs_delta_eta": float(group.abs_delta_eta.quantile(0.99)),
            "median_abs_delta_eta": float(group.abs_delta_eta.median()),
            "n_pairs": int(len(group)),
        }

    documented = cycles.loc[cycles.common_document_ids.fillna("").ne("")].copy()
    documented["common_document_id"] = documented.common_document_ids.str.split(";")
    documented = documented.explode("common_document_id")
    # One robust eta per chemistry/endpoint/document/target; retain a real assay
    # identifier for traceability.
    panel = (
        documented.sort_values("assay_chembl_id")
        .groupby(["chem_key", "endpoint", "common_document_id", "target_id"], observed=True)
        .agg(eta=("eta", "median"), assay_chembl_id=("assay_chembl_id", "first"),
             target_name=("target_name", "first"), m00_smiles=("m00_smiles", "first"),
             m10_smiles=("m10_smiles", "first"), m01_smiles=("m01_smiles", "first"),
             m11_smiles=("m11_smiles", "first"), max_corner_mad=("max_corner_mad", "max"),
             n_replicated_corners=("n_replicated_corners", "max"))
        .reset_index()
    )
    cross = pd.DataFrame(pair_rows(panel, ["chem_key", "endpoint", "common_document_id"], "cross_target"))
    if cross.empty:
        raise SystemExit("no same-document cross-target pairs")
    cross["sign_reversal"] = np.sign(cross.eta_a) * np.sign(cross.eta_b) < 0
    for tau in (0.3, 0.5, 0.7):
        cross[f"strong_reversal_tau_{tau:.1f}"] = cross.sign_reversal & (cross[["eta_a", "eta_b"]].abs().min(axis=1) >= tau)
    cross["empirical_q99"] = cross.endpoint.map(lambda x: thresholds.get(str(x), {}).get("q99_abs_delta_eta", np.nan))
    cross["noise_qualified_reversal"] = cross["strong_reversal_tau_0.5"] & cross.abs_delta_eta.gt(cross.empirical_q99)
    qualified = cross.loc[cross.noise_qualified_reversal].copy()
    qualified["vertex_disjoint"] = greedy_vertex_disjoint(qualified)

    endpoint_table = cross.groupby("endpoint", observed=True).agg(
        target_pairs=("chem_key", "size"), unique_chemistries=("chem_key", "nunique"),
        documents=("common_document_id", "nunique"),
        median_abs_delta_eta=("abs_delta_eta", "median"),
        strong_reversal_tau_0_5=("strong_reversal_tau_0.5", "sum"),
        noise_qualified_reversal=("noise_qualified_reversal", "sum"),
    ).reset_index()
    doc_counts = qualified.groupby("common_document_id", observed=True).size().sort_values(ascending=False)
    summary = {
        "same_target_empirical_thresholds": thresholds,
        "same_document_panel_rows": int(len(panel)),
        "same_document_cross_target_pairs": int(len(cross)),
        "same_document_unique_chemistries": int(cross.chem_key.nunique()),
        "same_document_documents": int(cross.common_document_id.nunique()),
        "strong_reversal_tau_0_5_pairs": int(cross["strong_reversal_tau_0.5"].sum()),
        "noise_qualified_reversal_pairs": int(len(qualified)),
        "noise_qualified_unique_chemistries": int(qualified.chem_key.nunique()),
        "noise_qualified_vertex_disjoint_pairs": int(qualified.vertex_disjoint.sum()),
        "top_document_share_of_qualified": float(doc_counts.iloc[0] / len(qualified)) if len(qualified) else None,
        "warning": "The same-target assay distribution is a conservative empirical comparator, not identified pure assay noise. Target-family and publication-block holdouts remain required.",
    }
    same_target.to_csv(out / "same_target_assay_pairs.csv", index=False)
    cross.to_parquet(out / "same_document_cross_target_pairs.parquet", index=False)
    qualified.to_csv(out / "noise_qualified_reversals.csv", index=False)
    endpoint_table.to_csv(out / "table_endpoint_audit.csv", index=False)
    atomic_text(out / "summary.json", json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
