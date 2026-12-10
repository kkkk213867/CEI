#!/usr/bin/env python3
"""Exploratory read-only audit of exact DTC chemistry recurring across targets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


COLS = [
    "cycle_id", "track_id", "m00_smiles", "m10_smiles", "m01_smiles",
    "m11_smiles", "edit1_key", "edit2_key", "edit_pair_key",
    "molecule_set_key", "delta", "assay_chembl_id", "endpoint", "target_id",
    "target_name", "strict_independent",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--cycles", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--repo-root", type=Path, default=Path.cwd())
    return p.parse_args()


def require_output_inside_repo(output: Path, repo: Path) -> None:
    output, repo = output.resolve(), repo.resolve()
    if output != repo and repo not in output.parents:
        raise SystemExit(f"output escapes repository: {output} not under {repo}")


def sha256_file(path: Path, chunk: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while data := fh.read(chunk):
            digest.update(data)
    return digest.hexdigest()


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name, dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def structure_key(row: pd.Series) -> str:
    """Exact chemistry identity, independent of assay-local molecule IDs."""
    return "||".join(sorted((row.m00_smiles, row.m10_smiles,
                             row.m01_smiles, row.m11_smiles)))


def signed_partition(row: pd.Series) -> tuple[str, int]:
    """Return a structure-only canonical diagonal partition and eta sign.

    eta assigns a positive sign to corners 00/11 and a negative sign to 10/01.
    Axis exchange and 180-degree rotation preserve this partition. A one-axis
    inversion exchanges the diagonals and therefore flips eta; lexicographic
    ordering makes that correction deterministic across targets.
    """
    positive = tuple(sorted((row.m00_smiles, row.m11_smiles)))
    negative = tuple(sorted((row.m10_smiles, row.m01_smiles)))
    if positive == negative:
        return "degenerate", 0
    low, high = sorted((positive, negative))
    signature = "||".join((*low, "::", *high))
    return signature, (1 if positive == low else -1)


def main() -> None:
    args = parse_args()
    cycles, out = args.cycles.resolve(), args.output_dir.resolve()
    require_output_inside_repo(out, args.repo_root)
    out.mkdir(parents=True, exist_ok=True)

    available = set(pq.ParquetFile(cycles).schema_arrow.names)
    missing = sorted(set(COLS) - available)
    if missing:
        raise SystemExit(f"missing columns: {missing}")
    df = pd.read_parquet(cycles, columns=COLS)
    df = df.dropna(subset=["molecule_set_key", "edit_pair_key", "target_id", "endpoint", "delta"]).copy()
    df["chem_key"] = df.apply(structure_key, axis=1)
    partition = df.apply(signed_partition, axis=1)
    df["orientation_signature"] = [x[0] for x in partition]
    df["orientation_factor"] = [x[1] for x in partition]
    df["eta_aligned"] = df.delta * df.orientation_factor

    # A fixed four-structure set should imply one unsigned diagonal partition.
    # More than one means the same four compounds were connected as different
    # squares and cannot be pooled without inspecting transformations.
    orient = df.groupby("chem_key", observed=True).orientation_signature.nunique()
    ambiguous_keys = set(orient[orient > 1].index)
    ambiguous_keys.update(df.loc[df.orientation_factor == 0, "chem_key"])
    df["orientation_ambiguous"] = df.chem_key.isin(ambiguous_keys)

    agg = (
        df.groupby(["chem_key", "endpoint", "target_id"], observed=True)
        .agg(target_name=("target_name", "first"), eta=("eta_aligned", "median"),
             eta_min=("eta_aligned", "min"), eta_max=("eta_aligned", "max"),
             n_rows=("eta_aligned", "size"), n_assays=("assay_chembl_id", "nunique"),
             n_tracks=("track_id", "nunique"),
             strict_independent=("strict_independent", "all"),
             orientation_ambiguous=("orientation_ambiguous", "any"))
        .reset_index()
    )
    agg["eta_range"] = agg.eta_max - agg.eta_min
    valid = agg.loc[~agg.orientation_ambiguous].copy()
    cycle_endpoint = (
        valid.groupby(["chem_key", "endpoint"], observed=True)
        .agg(n_targets=("target_id", "nunique"), eta_min=("eta", "min"),
             eta_max=("eta", "max"),
             max_within_target_range=("eta_range", "max"),
             all_strict_independent=("strict_independent", "all"))
        .reset_index()
    )
    multi = cycle_endpoint.loc[cycle_endpoint.n_targets >= 2].copy()
    for tau in (0.3, 0.5, 0.7):
        multi[f"reversal_tau_{tau:.1f}"] = (multi.eta_min <= -tau) & (multi.eta_max >= tau)

    endpoint_summary = (
        multi.groupby("endpoint", observed=True)
        .agg(chemistry_cycles=("chem_key", "nunique"),
             cycle_target_units=("n_targets", "sum"),
             ge3_targets=("n_targets", lambda x: int((x >= 3).sum())),
             reversal_tau_0_5=("reversal_tau_0.5", "sum"))
        .reset_index().sort_values("chemistry_cycles", ascending=False)
    )
    summary = {
        "status": "exploratory_not_independent",
        "input": str(cycles), "input_sha256": sha256_file(cycles),
        "rows_loaded": int(len(df)),
        "unique_chemistry_keys": int(df.chem_key.nunique()),
        "orientation_ambiguous_keys": int(len(ambiguous_keys)),
        "orientation_ambiguous_fraction": float(len(ambiguous_keys) / max(df.chem_key.nunique(), 1)),
        "cycle_target_endpoint_units": int(len(agg)),
        "multi_target_cycle_endpoints_ge2": int(len(multi)),
        "multi_target_cycle_endpoints_ge3": int((multi.n_targets >= 3).sum()),
        "max_targets": int(multi.n_targets.max()) if len(multi) else 0,
        "strong_reversal_counts": {f"tau_{t:.1f}": int(multi[f"reversal_tau_{t:.1f}"].sum()) for t in (0.3, 0.5, 0.7)},
        "warning": "Rows may share assays, documents, molecules and series. Strict reconstruction, multiplicity control and replicate-noise filtering are required before inference.",
    }
    atomic_text(out / "summary.json", json.dumps(summary, indent=2, sort_keys=True) + "\n")
    atomic_text(out / "endpoint_summary.csv", endpoint_summary.to_csv(index=False))
    atomic_text(out / "multi_target_cycles.csv", multi.to_csv(index=False))
    atomic_text(out / "cycle_target_units.csv", agg.to_csv(index=False))
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
