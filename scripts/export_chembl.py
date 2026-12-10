#!/usr/bin/env python3
"""Read-only ChEMBL37 Ki/IC50 export with assay and document provenance."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


UNIT_TO_MOLAR = {"M": 1.0, "mM": 1e-3, "uM": 1e-6, "µM": 1e-6,
                 "nM": 1e-9, "pM": 1e-12, "fM": 1e-15}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--db", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--repo-root", required=True, type=Path)
    p.add_argument("--min-track-compounds", type=int, default=100)
    p.add_argument("--min-heavy", type=int, default=8)
    p.add_argument("--max-heavy", type=int, default=55)
    p.add_argument("--max-duplicate-range", type=float, default=1.0)
    p.add_argument("--limit-tracks", type=int)
    return p.parse_args()


def contained(path: Path, root: Path) -> Path:
    path, root = path.resolve(), root.resolve()
    if path != root and root not in path.parents:
        raise SystemExit(f"output escapes repository: {path}")
    return path


def atomic_text(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(prefix=path.name, dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def mad(series: pd.Series) -> float:
    values = series.to_numpy(dtype=float)
    return float(np.median(np.abs(values - np.median(values))))


def joined(series: pd.Series) -> str:
    return ";".join(sorted({str(x) for x in series if pd.notna(x)}))


def query(min_track_compounds: int, limit: int | None) -> tuple[str, list[int]]:
    limit_sql = "LIMIT ?" if limit is not None else ""
    sql = f"""
    WITH candidate_tracks AS (
      SELECT act.assay_id, act.standard_type,
             COUNT(DISTINCT cs.canonical_smiles) AS n_smiles
      FROM activities act
      JOIN assays ass ON ass.assay_id=act.assay_id
      JOIN target_dictionary td ON td.tid=ass.tid
      JOIN compound_structures cs ON cs.molregno=act.molregno
      WHERE act.standard_type IN ('Ki','IC50')
        AND act.standard_relation='=' AND act.standard_value>0
        AND act.standard_units IN ('M','mM','uM','µM','nM','pM','fM')
        AND ass.confidence_score=9 AND td.target_type='SINGLE PROTEIN'
        AND cs.canonical_smiles IS NOT NULL
      GROUP BY act.assay_id, act.standard_type
      HAVING COUNT(DISTINCT cs.canonical_smiles) >= ?
      ORDER BY n_smiles DESC, act.assay_id, act.standard_type
      {limit_sql}
    )
    SELECT act.activity_id, act.assay_id, ass.chembl_id AS assay_chembl_id,
      ass.tid, td.chembl_id AS target_id, td.pref_name AS target_name,
      td.organism AS target_organism, td.target_type,
      csq.accession AS uniprot_accession, csq.sequence AS protein_sequence,
      act.molregno, md.chembl_id AS molecule_id, cs.canonical_smiles,
      cs.standard_inchi_key, cp.heavy_atoms, cp.mw_freebase, cp.alogp,
      act.standard_type, act.standard_relation, act.standard_value,
      act.standard_units, act.pchembl_value, act.doc_id AS activity_document_id,
      ass.doc_id AS assay_document_id, d.chembl_id AS document_chembl_id,
      d.doi, d.pubmed_id, d.patent_id, d.year AS publication_year,
      d.journal, d.title AS document_title, d.doc_type,
      act.data_validity_comment, act.potential_duplicate,
      ass.confidence_score, ass.assay_type, ass.assay_test_type,
      ass.assay_category, ass.assay_organism, ass.description AS assay_description,
      ass.bao_format, ass.assay_group
    FROM candidate_tracks cand
    JOIN activities act ON act.assay_id=cand.assay_id AND act.standard_type=cand.standard_type
    JOIN assays ass ON ass.assay_id=act.assay_id
    JOIN target_dictionary td ON td.tid=ass.tid
    LEFT JOIN target_components tc ON tc.tid=td.tid
    LEFT JOIN component_sequences csq ON csq.component_id=tc.component_id
    JOIN molecule_dictionary md ON md.molregno=act.molregno
    JOIN compound_structures cs ON cs.molregno=act.molregno
    LEFT JOIN compound_properties cp ON cp.molregno=act.molregno
    LEFT JOIN docs d ON d.doc_id=COALESCE(act.doc_id, ass.doc_id)
    WHERE act.standard_relation='=' AND act.standard_value>0
      AND act.standard_units IN ('M','mM','uM','µM','nM','pM','fM')
      AND ass.confidence_score=9 AND td.target_type='SINGLE PROTEIN'
      AND cs.canonical_smiles IS NOT NULL
    ORDER BY act.assay_id, act.standard_type, cs.canonical_smiles, act.activity_id
    """
    params = [min_track_compounds] + ([] if limit is None else [limit])
    return sql, params


def main() -> None:
    a = parse_args()
    output = contained(a.output_dir, a.repo_root)
    output.mkdir(parents=True, exist_ok=True)
    db = a.db.resolve()
    started = datetime.now().astimezone()
    connection = sqlite3.connect(f"file:{db}?mode=ro&immutable=1", uri=True, timeout=120)
    connection.execute("PRAGMA query_only=ON")
    connection.execute("PRAGMA temp_store=MEMORY")
    sql, params = query(a.min_track_compounds, a.limit_tracks)
    raw = pd.read_sql_query(sql, connection, params=params)
    connection.close()

    raw["molar_value"] = raw.standard_value * raw.standard_units.map(UNIT_TO_MOLAR)
    raw["pactivity"] = -np.log10(raw.molar_value)
    raw["pchembl_abs_error"] = (raw.pactivity - raw.pchembl_value).abs()
    raw["track_id"] = raw.assay_id.astype(str) + "__" + raw.standard_type
    raw.to_parquet(output / "raw_measurements.parquet", index=False)

    valid = (np.isfinite(raw.pactivity)
             & raw.heavy_atoms.between(a.min_heavy, a.max_heavy, inclusive="both")
             & raw.data_validity_comment.fillna("").str.strip().eq("")
             & (raw.pchembl_value.isna() | raw.pchembl_abs_error.le(0.051)))
    excluded = raw.loc[~valid, ["activity_id", "track_id"]].copy()
    excluded["reason"] = "failed_numeric_heavy_validity_or_pchembl_filter"
    excluded.to_csv(output / "measurement_exclusions.csv", index=False)
    frame = raw.loc[valid].copy()

    keys = ["track_id", "assay_id", "assay_chembl_id", "standard_type",
            "target_id", "canonical_smiles"]
    curated = frame.groupby(keys, dropna=False, sort=True).agg(
        pactivity=("pactivity", "median"), pactivity_mad=("pactivity", mad),
        pactivity_min=("pactivity", "min"), pactivity_max=("pactivity", "max"),
        n_measurements=("pactivity", "size"), n_documents=("activity_document_id", "nunique"),
        activity_ids=("activity_id", joined), molecule_ids=("molecule_id", joined),
        document_ids=("activity_document_id", joined),
        document_chembl_ids=("document_chembl_id", joined), dois=("doi", joined),
        pubmed_ids=("pubmed_id", joined), patent_ids=("patent_id", joined),
        publication_years=("publication_year", joined),
        heavy_atoms=("heavy_atoms", "median"), standard_inchi_key=("standard_inchi_key", "first"),
        target_name=("target_name", "first"), target_organism=("target_organism", "first"),
        uniprot_accession=("uniprot_accession", "first"), protein_sequence=("protein_sequence", "first"),
        assay_type=("assay_type", "first"), assay_test_type=("assay_test_type", "first"),
        assay_category=("assay_category", "first"), assay_organism=("assay_organism", "first"),
        assay_description=("assay_description", "first"), bao_format=("bao_format", "first"),
        assay_group=("assay_group", "first"),
    ).reset_index()
    curated["pactivity_range"] = curated.pactivity_max - curated.pactivity_min
    curated["duplicate_conflict"] = curated.pactivity_range.gt(a.max_duplicate_range)
    curated["compound_id"] = curated.track_id + "__" + curated.standard_inchi_key.fillna(
        curated.canonical_smiles.map(lambda x: hashlib.sha1(x.encode()).hexdigest()[:20]))
    curated.to_parquet(output / "curated_measurements_all.parquet", index=False)
    main = curated.loc[~curated.duplicate_conflict].copy()
    main.to_parquet(output / "curated_measurements.parquet", index=False)

    track = main.groupby(["track_id", "assay_id", "assay_chembl_id", "standard_type",
                           "target_id", "target_name"], observed=True).agg(
        n_compounds=("canonical_smiles", "size"),
        n_duplicate_groups=("n_measurements", lambda x: int((x > 1).sum())),
        median_duplicate_mad=("pactivity_mad", "median"),
        publication_years=("publication_years", joined),
        document_ids=("document_ids", joined),
    ).reset_index()
    track.to_csv(output / "track_summary.csv", index=False)
    witness = {
        "started_at": started.isoformat(), "finished_at": datetime.now().astimezone().isoformat(),
        "db_path": str(db), "db_bytes": db.stat().st_size,
        "raw_rows": int(len(raw)), "valid_rows": int(valid.sum()),
        "excluded_rows": int((~valid).sum()), "curated_groups_all": int(len(curated)),
        "curated_groups_main": int(len(main)), "duplicate_conflicts": int(curated.duplicate_conflict.sum()),
        "tracks": int(main.track_id.nunique()), "targets": int(main.target_id.nunique()),
        "endpoints": main.standard_type.value_counts().to_dict(),
    }
    atomic_text(output / "export_witness.json", json.dumps(witness, indent=2, sort_keys=True) + "\n")
    print(json.dumps(witness, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
