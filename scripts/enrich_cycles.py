#!/usr/bin/env python3
"""Enrich assay-local DTCs with provenance and replicate diagnostics.

Inputs are read-only. Use the matched curated ChEMBL release to attach
measurement provenance and align the interaction sign across assays.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


CORNERS = ("00", "10", "01", "11")


def args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--cycles", required=True, type=Path)
    p.add_argument("--measurements", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--repo-root", required=True, type=Path)
    p.add_argument("--source-label", default="unspecified")
    return p.parse_args()


def inside(path: Path, root: Path) -> Path:
    path, root = path.resolve(), root.resolve()
    if path != root and root not in path.parents:
        raise SystemExit(f"output escapes repository: {path}")
    return path


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name, dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(value)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def docset(value: object) -> set[str]:
    if pd.isna(value) or str(value).strip() == "":
        return set()
    return {x for x in str(value).split(";") if x}


def common_docs(row: pd.Series) -> str:
    sets = [docset(row[f"document_ids_{corner}"]) for corner in CORNERS]
    if any(not x for x in sets):
        return ""
    return ";".join(sorted(set.intersection(*sets)))


def chemistry_and_sign(row: pd.Series) -> tuple[str, str, int]:
    smiles = [row[f"m{x}_smiles"] for x in CORNERS]
    structure = "||".join(sorted(smiles))
    chem_key = hashlib.sha1(structure.encode()).hexdigest()
    positive = tuple(sorted((row.m00_smiles, row.m11_smiles)))
    negative = tuple(sorted((row.m10_smiles, row.m01_smiles)))
    low, high = sorted((positive, negative))
    partition = hashlib.sha1("||".join((*low, "::", *high)).encode()).hexdigest()
    return chem_key, partition, (1 if positive == low else -1)


def reversal_summary(frame: pd.DataFrame, group: list[str]) -> pd.DataFrame:
    out = (
        frame.groupby(group, observed=True)
        .agg(n_targets=("target_id", "nunique"), eta_min=("eta", "min"),
             eta_max=("eta", "max"), n_assays=("assay_chembl_id", "nunique"),
             max_eta_join_error=("eta_join_error", "max"))
        .reset_index()
    )
    out = out.loc[out.n_targets >= 2].copy()
    for tau in (0.3, 0.5, 0.7):
        out[f"reversal_tau_{tau:.1f}"] = (out.eta_min <= -tau) & (out.eta_max >= tau)
    return out


def main() -> None:
    a = args()
    out = inside(a.output_dir, a.repo_root)
    out.mkdir(parents=True, exist_ok=True)
    cycles = pd.read_parquet(a.cycles)
    keep = ["track_id", "compound_id", "canonical_smiles", "pactivity", "pactivity_mad",
            "pactivity_range", "n_measurements", "n_documents", "document_ids"]
    measurements = pd.read_parquet(a.measurements, columns=keep)
    if measurements.duplicated(["track_id", "compound_id"]).any():
        raise SystemExit("measurement join is not many-to-one")

    enriched = cycles.copy()
    for corner in CORNERS:
        right = measurements.rename(columns={
            "compound_id": f"m{corner}_id",
            "canonical_smiles": f"source_smiles_{corner}",
            **{c: f"{c}_{corner}" for c in keep if c not in ("track_id", "compound_id", "canonical_smiles")},
        })
        enriched = enriched.merge(right, on=["track_id", f"m{corner}_id"], how="left", validate="many_to_one")

    missing_join = enriched[[f"pactivity_{x}" for x in CORNERS]].isna().any(axis=1)
    joined = enriched.loc[~missing_join].copy()
    derived = joined.pactivity_11 - joined.pactivity_10 - joined.pactivity_01 + joined.pactivity_00
    joined["eta_join_error"] = (derived - joined.delta).abs()

    keys = joined.apply(chemistry_and_sign, axis=1)
    joined["chem_key"] = [x[0] for x in keys]
    joined["partition_key"] = [x[1] for x in keys]
    joined["orientation_factor"] = [x[2] for x in keys]
    joined["eta"] = joined.delta * joined.orientation_factor
    joined["common_document_ids"] = joined.apply(common_docs, axis=1)
    joined["n_replicated_corners"] = sum((joined[f"n_measurements_{x}"] > 1).astype(int) for x in CORNERS)
    joined["max_corner_mad"] = joined[[f"pactivity_mad_{x}" for x in CORNERS]].max(axis=1)
    joined["max_corner_range"] = joined[[f"pactivity_range_{x}" for x in CORNERS]].max(axis=1)

    # Multiple square partitions for the same exact four compounds are unsafe.
    partition_count = joined.groupby("chem_key", observed=True).partition_key.nunique()
    ambiguous = set(partition_count[partition_count > 1].index)
    joined["partition_ambiguous"] = joined.chem_key.isin(ambiguous)
    safe = joined.loc[(~joined.partition_ambiguous) & joined.eta_join_error.le(1e-6)].copy()

    all_repeated = reversal_summary(safe, ["chem_key", "endpoint"])

    # Document-level panel: all four corners in an assay share the document, and
    # the same document contains qualifying cycles for >=2 targets.
    documented = safe.loc[safe.common_document_ids.ne("")].copy()
    documented["common_document_id"] = documented.common_document_ids.str.split(";")
    documented = documented.explode("common_document_id")
    doc_target = (
        documented.groupby(["chem_key", "endpoint", "common_document_id", "target_id"], observed=True)
        .agg(eta=("eta", "median"), assay_chembl_id=("assay_chembl_id", "first"),
             eta_join_error=("eta_join_error", "max"), max_corner_mad=("max_corner_mad", "max"),
             max_corner_range=("max_corner_range", "max"), n_replicated_corners=("n_replicated_corners", "max"))
        .reset_index()
    )
    same_document = reversal_summary(doc_target, ["chem_key", "endpoint", "common_document_id"])

    # Empirical same-target, different-assay heterogeneity as a conservative
    # provenance/noise comparator.
    same_target = (
        safe.groupby(["chem_key", "endpoint", "target_id"], observed=True)
        .agg(n_assays=("assay_chembl_id", "nunique"), eta_min=("eta", "min"), eta_max=("eta", "max"))
        .reset_index()
    )
    same_target = same_target.loc[same_target.n_assays >= 2].copy()
    same_target["eta_span"] = same_target.eta_max - same_target.eta_min

    summary = {
        "status": "provenance_enrichment",
        "source_label": a.source_label,
        "cycle_rows": int(len(cycles)), "measurement_join_missing_rows": int(missing_join.sum()),
        "joined_rows": int(len(joined)), "max_eta_join_error": float(joined.eta_join_error.max()),
        "eta_join_mismatch_rows_gt_1e_6": int((joined.eta_join_error > 1e-6).sum()),
        "partition_ambiguous_chemistries": int(len(ambiguous)),
        "safe_exact_chemistries": int(safe.chem_key.nunique()),
        "repeated_cycle_endpoint_groups": int(len(all_repeated)),
        "same_document_multi_target_groups": int(len(same_document)),
        "same_document_unique_chemistries": int(same_document.chem_key.nunique()),
        "same_target_multi_assay_groups": int(len(same_target)),
        "same_target_eta_span_quantiles": ({str(q): float(same_target.eta_span.quantile(q)) for q in (0.5, 0.9, 0.95, 0.99)} if len(same_target) else {}),
        "all_reversal_counts": {f"tau_{t:.1f}": int(all_repeated[f"reversal_tau_{t:.1f}"].sum()) for t in (0.3, 0.5, 0.7)},
        "same_document_reversal_counts": {f"tau_{t:.1f}": int(same_document[f"reversal_tau_{t:.1f}"].sum()) for t in (0.3, 0.5, 0.7)},
        "replicate_coverage": {
            "assay_cycles_with_any_replicated_corner": int((safe.n_replicated_corners > 0).sum()),
            "assay_cycles_with_four_replicated_corners": int((safe.n_replicated_corners == 4).sum()),
        },
    }
    safe.to_parquet(out / "assay_cycles_enriched.parquet", index=False)
    all_repeated.to_csv(out / "repeated_cycles.csv", index=False)
    same_document.to_csv(out / "same_document_cycles.csv", index=False)
    same_target.to_csv(out / "same_target_multi_assay.csv", index=False)
    atomic_text(out / "summary.json", json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
