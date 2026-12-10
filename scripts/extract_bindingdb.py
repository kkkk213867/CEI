#!/usr/bin/env python3
"""Extract independent BindingDB measurements that replicate ChEMBL37 cycles."""

from __future__ import annotations

import argparse
import json
import math
import re
import zipfile
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


VALUE_RE = re.compile(r"^[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?$")


def normalize_document_key(key: str) -> str:
    """Normalize cross-database DOI, PMID and patent formatting differences."""
    key = str(key).strip().lower()
    if ":" not in key:
        return key
    kind, value = key.split(":", 1)
    value = value.strip()
    if kind == "doi":
        value = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", value)
        value = re.sub(r"\s+", "", value)
    elif kind == "pmid":
        digits = re.sub(r"\D", "", value.removesuffix(".0"))
        value = digits or value
    elif kind == "patent":
        value = re.sub(r"[^a-z0-9]", "", value)
    return f"{kind}:{value}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bindingdb-zip", required=True, type=Path)
    p.add_argument("--panel", required=True, type=Path)
    p.add_argument("--chembl-measurements", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--repo-root", required=True, type=Path)
    p.add_argument("--chunk-size", type=int, default=100_000)
    p.add_argument("--fault-after-chunks", type=int)
    args = p.parse_args()

    root = args.repo_root.resolve()
    out = args.output_dir.resolve()
    if out != root and root not in out.parents:
        raise SystemExit("output escapes repository")
    out.mkdir(parents=True, exist_ok=True)
    chunks_dir = out / "matched_chunks"
    chunks_dir.mkdir(exist_ok=True)
    checkpoint_path = out / "checkpoint.json"

    panel_cols = ["chem_key", "endpoint", "target_id", "uniprot_accession",
                  "m00_smiles", "m10_smiles", "m01_smiles", "m11_smiles"]
    panel = pd.read_parquet(args.panel, columns=panel_cols).drop_duplicates(
        ["chem_key", "endpoint", "target_id"])
    cycles = panel.drop_duplicates(["chem_key", "endpoint"])[
        ["chem_key", "endpoint", "m00_smiles", "m10_smiles", "m01_smiles", "m11_smiles"]
    ].copy()
    chembl = pd.read_parquet(
        args.chembl_measurements,
        columns=["canonical_smiles", "standard_inchi_key", "dois", "pubmed_ids", "patent_ids"],
    )
    smiles_to_key = (chembl.dropna(subset=["canonical_smiles", "standard_inchi_key"])
                     .drop_duplicates("canonical_smiles")
                     .set_index("canonical_smiles").standard_inchi_key)
    for corner in ("m00", "m10", "m01", "m11"):
        cycles[f"{corner}_inchi"] = cycles[f"{corner}_smiles"].map(smiles_to_key)
    cycles = cycles.dropna(subset=[f"{c}_inchi" for c in ("m00", "m10", "m01", "m11")])
    key_set = set(cycles[[f"{c}_inchi" for c in ("m00", "m10", "m01", "m11")]].to_numpy().ravel())
    target_map = (panel.dropna(subset=["uniprot_accession"])
                  .drop_duplicates("uniprot_accession")
                  .set_index("uniprot_accession").target_id)
    target_set = set(target_map.index.astype(str))
    def split_values(series: pd.Series, lower: bool = False) -> set[str]:
        values: set[str] = set()
        for cell in series.dropna().astype(str):
            for value in re.split(r"[;,|]", cell):
                value = value.strip().lower() if lower else value.strip()
                if value and value.lower() != "nan":
                    values.add(value)
        return values

    known_dois = split_values(chembl.dois, lower=True)
    known_pmids = {value.removesuffix(".0") for value in split_values(chembl.pubmed_ids)}
    known_patents = split_values(chembl.patent_ids, lower=True)
    known_document_keys = {
        normalize_document_key(key)
        for key in ({"doi:" + value for value in known_dois}
                    | {"pmid:" + value for value in known_pmids}
                    | {"patent:" + value for value in known_patents})
    }

    usecols = [
        "BindingDB Reactant_set_id", "Ligand InChI Key", "Ki (nM)", "IC50 (nM)",
        "Curation/DataSource", "Article DOI", "BindingDB Entry DOI", "PMID",
        "Patent Number", "Date of publication", "Date in BindingDB",
        "Number of Protein Chains in Target (>1 implies a multichain complex)",
        "UniProt (SwissProt) Primary ID of Target Chain 1",
        "UniProt (TrEMBL) Primary ID of Target Chain 1",
    ]
    state = {"processed_rows": 0, "completed_chunks": 0}
    if checkpoint_path.exists():
        state.update(json.loads(checkpoint_path.read_text()))

    with zipfile.ZipFile(args.bindingdb_zip) as archive:
        member = archive.namelist()[0]
        with archive.open(member) as handle:
            reader = pd.read_csv(handle, sep="\t", usecols=usecols, dtype=str,
                                 chunksize=args.chunk_size, low_memory=False)
            row_start = 0
            new_chunks = 0
            for frame in reader:
                row_stop = row_start + len(frame)
                if row_stop <= int(state["processed_rows"]):
                    row_start = row_stop
                    continue
                ligand = frame["Ligand InChI Key"].astype(str)
                swiss = frame["UniProt (SwissProt) Primary ID of Target Chain 1"].fillna("")
                trembl = frame["UniProt (TrEMBL) Primary ID of Target Chain 1"].fillna("")
                accession = swiss.where(swiss.ne(""), trembl).astype(str).str.split().str[0]
                source = frame["Curation/DataSource"].fillna("").astype(str)
                chain_count = pd.to_numeric(
                    frame["Number of Protein Chains in Target (>1 implies a multichain complex)"],
                    errors="coerce",
                ).fillna(1)
                keep = (ligand.isin(key_set) & accession.isin(target_set)
                        & chain_count.eq(1) & ~source.str.contains("ChEMBL", case=False, na=False))
                hit = frame.loc[keep].copy()
                hit["uniprot_accession"] = accession.loc[keep].to_numpy()
                hit["target_id"] = hit.uniprot_accession.map(target_map)
                records = []
                for endpoint, column in (("Ki", "Ki (nM)"), ("IC50", "IC50 (nM)")):
                    part = hit.loc[hit[column].fillna("").map(lambda x: bool(VALUE_RE.match(str(x).strip())))].copy()
                    if part.empty:
                        continue
                    values = pd.to_numeric(part[column], errors="coerce")
                    part = part.loc[values.gt(0) & np.isfinite(values)].copy()
                    values = pd.to_numeric(part[column], errors="coerce")
                    part["endpoint"] = endpoint
                    part["pactivity"] = 9.0 - np.log10(values.to_numpy(dtype=float))
                    records.append(part)
                matched = pd.concat(records, ignore_index=True) if records else hit.iloc[:0].copy()
                if not matched.empty:
                    doi = matched["Article DOI"].fillna("").astype(str).str.strip().str.lower()
                    pmid = matched["PMID"].fillna("").astype(str).str.strip()
                    patent = matched["Patent Number"].fillna("").astype(str).str.strip()
                    entry = matched["BindingDB Entry DOI"].fillna("").astype(str).str.strip().str.lower()
                    rsid = matched["BindingDB Reactant_set_id"].astype(str)
                    matched["document_key"] = np.where(
                        doi.ne(""), "doi:" + doi,
                        np.where(pmid.ne(""), "pmid:" + pmid,
                                 np.where(patent.ne(""), "patent:" + patent,
                                          np.where(entry.ne(""), "entry:" + entry, "rsid:" + rsid))))
                    matched["document_key"] = matched.document_key.map(normalize_document_key)
                    matched["novel_vs_chembl_document"] = (~doi.isin(known_dois) & ~pmid.isin(known_pmids))
                    keep_cols = ["Ligand InChI Key", "target_id", "uniprot_accession", "endpoint",
                                 "pactivity", "document_key", "novel_vs_chembl_document",
                                 "Curation/DataSource", "Date of publication", "Date in BindingDB"]
                    matched[keep_cols].to_parquet(
                        chunks_dir / f"chunk_{int(state['completed_chunks']):05d}.parquet", index=False)
                    state["completed_chunks"] = int(state["completed_chunks"]) + 1
                state["processed_rows"] = row_stop
                checkpoint_path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
                row_start = row_stop
                new_chunks += 1
                if args.fault_after_chunks is not None and new_chunks >= args.fault_after_chunks:
                    raise RuntimeError("intentional fault after durable chunks")

    chunk_files = sorted(chunks_dir.glob("chunk_*.parquet"))
    matched = pd.concat([pd.read_parquet(path) for path in chunk_files], ignore_index=True)
    matched = matched.drop_duplicates()
    matched["document_key"] = matched.document_key.map(normalize_document_key)
    # Recompute novelty after resume so checkpointed chunks use the same strict
    # ChEMBL document exclusion logic (DOI, PMID, and patent identifiers).
    matched["novel_vs_chembl_document"] = ~matched.document_key.isin(known_document_keys)
    matched.to_parquet(out / "matched_measurements.parquet", index=False)

    corner_map = []
    for row in cycles.itertuples(index=False):
        for corner in ("m00", "m10", "m01", "m11"):
            corner_map.append({"chem_key": row.chem_key, "endpoint": row.endpoint,
                               "corner": corner, "Ligand InChI Key": getattr(row, f"{corner}_inchi")})
    corner_map = pd.DataFrame(corner_map)
    joined = matched.merge(corner_map, on=["Ligand InChI Key", "endpoint"], how="inner")
    agg = (joined.groupby(["chem_key", "endpoint", "document_key", "target_id", "corner"], observed=True)
           .agg(pactivity=("pactivity", "median"), n_measurements=("pactivity", "size"),
                novel_vs_chembl_document=("novel_vs_chembl_document", "all"))
           .reset_index())
    wide = agg.pivot_table(index=["chem_key", "endpoint", "document_key", "target_id",
                                        "novel_vs_chembl_document"],
                           columns="corner", values="pactivity", aggfunc="first").reset_index()
    required = ["m00", "m10", "m01", "m11"]
    if set(required).issubset(wide.columns):
        complete = wide.dropna(subset=required).copy()
        complete["eta"] = complete.m00 + complete.m11 - complete.m10 - complete.m01
    else:
        complete = pd.DataFrame(columns=list(wide.columns) + ["eta"])
    complete.to_parquet(out / "replicated_cycles.parquet", index=False)

    pair_rows = []
    for key, group in complete.groupby(["chem_key", "endpoint", "document_key"], observed=True):
        for left, right in combinations(group.itertuples(index=False), 2):
            a, b = sorted((left.target_id, right.target_id))
            eta_by_target = {left.target_id: left.eta, right.target_id: right.eta}
            pair_rows.append({"chem_key": key[0], "endpoint": key[1], "document_key": key[2],
                              "target_a": a, "target_b": b,
                              "eta_a": eta_by_target[a], "eta_b": eta_by_target[b],
                              "novel_vs_chembl_document": bool(left.novel_vs_chembl_document
                                                                and right.novel_vs_chembl_document)})
    pairs = pd.DataFrame(pair_rows)
    if not pairs.empty:
        pairs["sign_reversal"] = pairs.eta_a * pairs.eta_b < 0
        pairs["strong_reversal_tau_0.5"] = (pairs.sign_reversal
                                             & pairs[["eta_a", "eta_b"]].abs().min(axis=1).ge(0.5))
        pairs["abs_delta_eta"] = (pairs.eta_a - pairs.eta_b).abs()
    pairs.to_parquet(out / "replicated_pairs.parquet", index=False)
    summary = {
        "bindingdb_rows_processed": int(state["processed_rows"]),
        "matched_measurements": int(len(matched)),
        "matched_novel_document_measurements": int(matched.novel_vs_chembl_document.sum()),
        "candidate_cycles": int(len(cycles)),
        "complete_replicated_cycles": int(len(complete)),
        "complete_novel_document_cycles": int(complete.novel_vs_chembl_document.sum()) if len(complete) else 0,
        "replicated_target_pairs": int(len(pairs)),
        "replicated_novel_document_pairs": int(pairs.novel_vs_chembl_document.sum()) if len(pairs) else 0,
    }
    (out / "witness.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
