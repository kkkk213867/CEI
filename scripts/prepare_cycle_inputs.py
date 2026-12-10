#!/usr/bin/env python3
"""Create deterministic per-assay inputs for NonadditivityAnalysis."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--curated", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--repo-root", required=True, type=Path)
    p.add_argument("--min-compounds", type=int, default=100)
    a = p.parse_args()
    root, output = a.repo_root.resolve(), a.output_dir.resolve()
    if output != root and root not in output.parents:
        raise SystemExit("output escapes repository")
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_parquet(a.curated)
    rows = []
    for track_id, group in frame.groupby("track_id", sort=True):
        group = group.sort_values(["compound_id", "canonical_smiles"], kind="stable")
        if len(group) < a.min_compounds:
            continue
        assay_id = int(group.assay_id.iloc[0])
        endpoint = str(group.standard_type.iloc[0])
        path = output / f"A{assay_id}_{endpoint}.tsv"
        group[["compound_id", "canonical_smiles", "pactivity"]].rename(columns={
            "compound_id": "Compound_ID", "canonical_smiles": "SMILES",
            "pactivity": "pActivity"}).to_csv(path, sep="\t", index=False, float_format="%.10g")
        rows.append({
            "track_id": track_id, "assay_id": assay_id,
            "assay_chembl_id": group.assay_chembl_id.iloc[0], "endpoint": endpoint,
            "target_id": group.target_id.iloc[0], "target_name": group.target_name.iloc[0],
            "n_compounds": int(len(group)), "input_file": str(path.relative_to(root)),
            "sha256": digest(path),
        })
    manifest = pd.DataFrame(rows).sort_values(["n_compounds", "track_id"], ascending=[False, True])
    manifest.to_csv(output / "manifest.csv", index=False)
    witness = {"n_tracks": int(len(manifest)), "n_compounds_sum": int(manifest.n_compounds.sum()),
               "largest_track": int(manifest.n_compounds.max()), "min_compounds": a.min_compounds}
    (output / "witness.json").write_text(json.dumps(witness, indent=2, sort_keys=True) + "\n")
    print(json.dumps(witness, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
