#!/usr/bin/env python3
"""Build leakage-aware target-conditioned eta benchmark manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


def hash_fold(value: object, folds: int = 5) -> int:
    return int(hashlib.sha1(str(value).encode()).hexdigest()[:12], 16) % folds


def balanced_group_folds(frame: pd.DataFrame, column: str, folds: int = 5) -> dict[str, int]:
    counts = frame.groupby(column, observed=True).size().sort_values(ascending=False)
    loads = [0] * folds
    assignment = {}
    for group, size in counts.items():
        fold = min(range(folds), key=lambda x: (loads[x], x))
        assignment[str(group)] = fold
        loads[fold] += int(size)
    return assignment


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--assay-cycles", required=True, type=Path)
    p.add_argument("--target-metadata", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--repo-root", required=True, type=Path)
    a = p.parse_args()
    root, out = a.repo_root.resolve(), a.output_dir.resolve()
    if out != root and root not in out.parents:
        raise SystemExit("output escapes repository")
    out.mkdir(parents=True, exist_ok=True)
    cycles = pd.read_parquet(a.assay_cycles)
    cycles = cycles.loc[(~cycles.partition_ambiguous) & cycles.eta_join_error.le(1e-6)
                        & cycles.common_document_ids.fillna("").ne("")].copy()
    cycles["document_id"] = cycles.common_document_ids.str.split(";")
    cycles = cycles.explode("document_id")
    panel = (
        cycles.sort_values("assay_chembl_id")
        .groupby(["chem_key", "endpoint", "document_id", "target_id"], observed=True)
        .agg(eta=("eta", "median"), target_name=("target_name", "first"),
             assay_chembl_id=("assay_chembl_id", "first"),
             m00_smiles=("m00_smiles", "first"), m10_smiles=("m10_smiles", "first"),
             m01_smiles=("m01_smiles", "first"), m11_smiles=("m11_smiles", "first"),
             edit1_key=("edit1_key", "first"), edit2_key=("edit2_key", "first"),
             n_replicated_corners=("n_replicated_corners", "max"),
             max_corner_mad=("max_corner_mad", "max"))
        .reset_index()
    )
    group_cols = ["chem_key", "endpoint", "document_id"]
    panel["n_targets_in_panel"] = panel.groupby(group_cols, observed=True).target_id.transform("nunique")
    panel = panel.loc[panel.n_targets_in_panel >= 2].copy()
    metadata = pd.read_parquet(a.target_metadata)
    panel = panel.merge(metadata, on="target_id", how="left", suffixes=("", "_meta"), validate="many_to_one")
    panel["target_family"] = (
        "L3:" + panel.protein_class_l3.fillna("")
    )
    missing_l3 = panel.protein_class_l3.isna()
    panel.loc[missing_l3, "target_family"] = "L2:" + panel.loc[missing_l3, "protein_class_l2"].fillna("")
    missing_l2 = missing_l3 & panel.protein_class_l2.isna()
    panel.loc[missing_l2, "target_family"] = "L1:" + panel.loc[missing_l2, "protein_class_l1"].fillna("UNCLASSIFIED")

    panel["fold_chemistry"] = panel.chem_key.map(hash_fold)
    family_map = balanced_group_folds(panel, "target_family")
    target_map = balanced_group_folds(panel, "target_id")
    document_map = balanced_group_folds(panel, "document_id")
    panel["fold_family"] = panel.target_family.map(lambda x: family_map[str(x)])
    panel["fold_target"] = panel.target_id.map(lambda x: target_map[str(x)])
    panel["fold_document"] = panel.document_id.map(lambda x: document_map[str(x)])
    panel["row_id"] = [hashlib.sha1(f"{r.chem_key}|{r.endpoint}|{r.document_id}|{r.target_id}".encode()).hexdigest()[:24]
                       for r in panel.itertuples()]

    overlap = panel.groupby("chem_key", observed=True).fold_chemistry.nunique().max()
    if overlap != 1:
        raise SystemExit("chemistry fold leakage")
    if panel.groupby("target_family", observed=True).fold_family.nunique().max() != 1:
        raise SystemExit("family fold leakage")
    if panel.groupby("document_id", observed=True).fold_document.nunique().max() != 1:
        raise SystemExit("document fold leakage")

    protocol_rows = []
    for fold in range(5):
        definitions = {
            "chemistry": panel.fold_chemistry.eq(fold),
            "target": panel.fold_target.eq(fold),
            "family": panel.fold_family.eq(fold),
            "document": panel.fold_document.eq(fold),
            "chemistry_family": panel.fold_chemistry.eq(fold) & panel.fold_family.eq(fold),
            "chemistry_target": panel.fold_chemistry.eq(fold) & panel.fold_target.eq(fold),
            "chemistry_family_document": (panel.fold_chemistry.eq(fold)
                                            & panel.fold_family.eq(fold)
                                            & panel.fold_document.eq(fold)),
        }
        for protocol, test in definitions.items():
            if protocol == "chemistry_family":
                train = panel.fold_chemistry.ne(fold) & panel.fold_family.ne(fold)
            elif protocol == "chemistry_target":
                train = panel.fold_chemistry.ne(fold) & panel.fold_target.ne(fold)
            elif protocol == "chemistry_family_document":
                train = (panel.fold_chemistry.ne(fold) & panel.fold_family.ne(fold)
                         & panel.fold_document.ne(fold))
            else:
                train = ~test
            protocol_rows.append({"protocol": protocol, "fold": fold,
                                  "train_rows": int(train.sum()), "test_rows": int(test.sum()),
                                  "test_chemistries": int(panel.loc[test, "chem_key"].nunique()),
                                  "test_targets": int(panel.loc[test, "target_id"].nunique()),
                                  "test_families": int(panel.loc[test, "target_family"].nunique()),
                                  "test_documents": int(panel.loc[test, "document_id"].nunique())})
    protocols = pd.DataFrame(protocol_rows)
    panel.to_parquet(out / "panel_benchmark.parquet", index=False)
    protocols.to_csv(out / "table_protocol_sizes.csv", index=False)
    (out / "family_fold_map.json").write_text(json.dumps(family_map, indent=2, sort_keys=True) + "\n")
    (out / "target_fold_map.json").write_text(json.dumps(target_map, indent=2, sort_keys=True) + "\n")
    (out / "document_fold_map.json").write_text(json.dumps(document_map, indent=2, sort_keys=True) + "\n")
    witness = {"rows": int(len(panel)), "chemistries": int(panel.chem_key.nunique()),
               "targets": int(panel.target_id.nunique()), "families": int(panel.target_family.nunique()),
               "documents": int(panel.document_id.nunique()), "endpoints": panel.endpoint.value_counts().to_dict(),
               "protocol_min_test_rows": protocols.groupby("protocol").test_rows.min().to_dict()}
    (out / "witness.json").write_text(json.dumps(witness, indent=2, sort_keys=True) + "\n")
    print(json.dumps(witness, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
