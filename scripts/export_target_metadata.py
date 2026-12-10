#!/usr/bin/env python3
"""Export ChEMBL target sequences and protein-class hierarchy read-only."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--db", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--repo-root", required=True, type=Path)
    a = p.parse_args()
    root, out = a.repo_root.resolve(), a.output_dir.resolve()
    if out != root and root not in out.parents:
        raise SystemExit("output escapes repository")
    out.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(f"file:{a.db.resolve()}?mode=ro&immutable=1", uri=True)
    conn.execute("PRAGMA query_only=ON")
    targets = pd.read_sql_query("""
      SELECT td.chembl_id AS target_id, td.pref_name AS target_name,
             td.organism, cs.accession, cs.sequence, cc.protein_class_id
      FROM target_dictionary td
      JOIN target_components tc ON tc.tid=td.tid
      JOIN component_sequences cs ON cs.component_id=tc.component_id
      LEFT JOIN component_class cc ON cc.component_id=cs.component_id
      WHERE td.target_type='SINGLE PROTEIN'
    """, conn)
    classes = pd.read_sql_query("SELECT * FROM protein_classification", conn)
    docs = pd.read_sql_query("""
      SELECT doc_id, chembl_id AS document_chembl_id, doi, pubmed_id, patent_id,
             year AS publication_year, journal, title, doc_type
      FROM docs
    """, conn)
    conn.close()

    lookup = classes.set_index("protein_class_id").to_dict("index")
    def chain(class_id: object) -> dict:
        if pd.isna(class_id):
            return {}
        result = {}
        current = int(class_id)
        seen = set()
        while current in lookup and current not in seen:
            seen.add(current)
            node = lookup[current]
            result[int(node["class_level"])] = node["pref_name"]
            parent = node["parent_id"]
            if pd.isna(parent):
                break
            current = int(parent)
        return result

    records = []
    for target_id, group in targets.groupby("target_id", observed=True):
        candidates = []
        for row in group.itertuples(index=False):
            hierarchy = chain(row.protein_class_id)
            candidates.append((max(hierarchy, default=-1), hierarchy, row))
        _, hierarchy, row = max(candidates, key=lambda x: x[0])
        record = {"target_id": target_id, "target_name": row.target_name,
                  "organism": row.organism, "uniprot_accession": row.accession,
                  "protein_sequence": row.sequence}
        for level in range(1, 8):
            record[f"protein_class_l{level}"] = hierarchy.get(level)
        records.append(record)
    metadata = pd.DataFrame(records).sort_values("target_id")
    metadata.to_parquet(out / "target_metadata.parquet", index=False)
    docs.to_parquet(out / "document_metadata.parquet", index=False)
    witness = {"targets": int(len(metadata)), "with_sequence": int(metadata.protein_sequence.notna().sum()),
               "with_level1": int(metadata.protein_class_l1.notna().sum()),
               "with_level3": int(metadata.protein_class_l3.notna().sum()),
               "documents": int(len(docs))}
    (out / "witness.json").write_text(json.dumps(witness, indent=2, sort_keys=True) + "\n")
    print(json.dumps(witness, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
