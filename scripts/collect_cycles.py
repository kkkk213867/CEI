#!/usr/bin/env python3
"""Canonicalize NAA output and attach assay metadata."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


def reverse(edit: str) -> str:
    left, right = edit.split(">>", 1)
    return f"{right}>>{left}"


def undirected(edit: str) -> str:
    return min(edit, reverse(edit))


def stable(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:24]


def canonical(row: pd.Series, track: str) -> dict:
    c1 = (str(row.Compound1), str(row.SMILES1), float(row.Prop_Cpd1))
    c2 = (str(row.Compound2), str(row.SMILES2), float(row.Prop_Cpd2))
    c3 = (str(row.Compound3), str(row.SMILES3), float(row.Prop_Cpd3))
    c4 = (str(row.Compound4), str(row.SMILES4), float(row.Prop_Cpd4))
    t1, t2 = str(row.Transformation1), str(row.Transformation2)
    if (c1[1], c1[0]) <= (c3[1], c3[0]):
        m00, m11, neighbors = c1, c3, [(t1, c2), (t2, c4)]
    else:
        m00, m11, neighbors = c3, c1, [(reverse(t2), c2), (reverse(t1), c4)]
    neighbors.sort(key=lambda item: (undirected(item[0]), item[1][1], item[1][0]))
    (e1, m10), (e2, m01) = neighbors
    eta = m11[2] - m10[2] - m01[2] + m00[2]
    molecules = sorted([m00[0], m10[0], m01[0], m11[0]])
    pair = "||".join(sorted([undirected(e1), undirected(e2)]))
    identity = f"{track}|{'|'.join(molecules)}|{pair}"
    return {
        "cycle_id": stable(identity), "track_id": track,
        "m00_id": m00[0], "m10_id": m10[0], "m01_id": m01[0], "m11_id": m11[0],
        "m00_smiles": m00[1], "m10_smiles": m10[1], "m01_smiles": m01[1], "m11_smiles": m11[1],
        "y00": m00[2], "y10": m10[2], "y01": m01[2], "y11": m11[2],
        "edit1": e1, "edit2": e2, "edit1_key": undirected(e1), "edit2_key": undirected(e2),
        "edit_pair_key": pair, "delta": eta,
        "package_nonadditivity": float(row.Nonadditivity),
        "delta_abs_error": abs(eta - float(row.Nonadditivity)),
        "molecule_set_key": "|".join(molecules),
    }


def independent(frame: pd.DataFrame) -> pd.Series:
    used, chosen = set(), []
    for index, row in frame.sort_values("cycle_id").iterrows():
        molecules = {row.m00_id, row.m10_id, row.m01_id, row.m11_id}
        if molecules.isdisjoint(used):
            used.update(molecules)
            chosen.append(index)
    return frame.index.isin(chosen)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--outputs-root", required=True, type=Path)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--repo-root", required=True, type=Path)
    a = p.parse_args()
    root, output = a.repo_root.resolve(), a.output_dir.resolve()
    for path in (a.outputs_root.resolve(), a.manifest.resolve(), output):
        if path != root and root not in path.parents:
            raise SystemExit(f"path outside repository: {path}")
    output.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(a.manifest).set_index("track_id")
    frames, summaries = [], []
    for path in sorted(a.outputs_root.glob("*/NAA_output.csv")):
        match = manifest.loc[manifest.input_file.map(lambda x: Path(x).stem).eq(path.parent.name)]
        if len(match) != 1:
            raise ValueError(f"cannot map {path.parent.name}")
        track, metadata = str(match.index[0]), match.iloc[0]
        raw = pd.read_csv(path)
        records = pd.DataFrame(canonical(row, track) for _, row in raw.iterrows())
        if records.empty:
            summaries.append({"track_id": track, "raw_cycles": 0, "canonical_cycles": 0})
            continue
        records = records.sort_values(["molecule_set_key", "edit_pair_key", "cycle_id"]).drop_duplicates("molecule_set_key")
        records["strict_independent"] = independent(records)
        for col in ("assay_id", "assay_chembl_id", "endpoint", "target_id", "target_name"):
            records[col] = metadata[col]
        frames.append(records)
        summaries.append({"track_id": track, "raw_cycles": int(len(raw)),
                          "canonical_cycles": int(len(records)),
                          "strict_vertex_disjoint_cycles": int(records.strict_independent.sum()),
                          "max_delta_abs_error": float(records.delta_abs_error.max())})
    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not combined.empty:
        combined.to_parquet(output / "dtcs.parquet", index=False)
    pd.DataFrame(summaries).to_csv(output / "dtc_track_summary.csv", index=False)
    witness = {"completed_tracks": len(summaries), "total_cycles": int(len(combined)),
               "max_delta_abs_error": float(combined.delta_abs_error.max()) if len(combined) else None}
    (output / "witness.json").write_text(json.dumps(witness, indent=2, sort_keys=True) + "\n")
    print(json.dumps(witness, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
