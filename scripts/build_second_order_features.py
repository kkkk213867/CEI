#!/usr/bin/env python3
"""Build resumable DTC-symmetry-invariant second-order corner features."""

from __future__ import annotations

import argparse
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, Lipinski, rdMolDescriptors
from scipy import sparse


COLS = ("m00_smiles", "m10_smiles", "m01_smiles", "m11_smiles")


def encode(smiles: str, bits: int) -> tuple[np.ndarray, np.ndarray]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"invalid SMILES: {smiles}")
    bv = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=bits)
    fp = np.zeros(bits, dtype=np.float32)
    DataStructs.ConvertToNumpyArray(bv, fp)
    desc = np.array([
        Descriptors.MolWt(mol), Crippen.MolLogP(mol), rdMolDescriptors.CalcTPSA(mol),
        Lipinski.NumHDonors(mol), Lipinski.NumHAcceptors(mol),
        Lipinski.NumRotatableBonds(mol), Lipinski.RingCount(mol),
        rdMolDescriptors.CalcFractionCSP3(mol), mol.GetNumHeavyAtoms(),
    ], dtype=np.float32)
    return fp, desc


def invariant_blocks(a: np.ndarray, b: np.ndarray, c: np.ndarray,
                     d: np.ndarray) -> list[np.ndarray]:
    return [
        np.abs(a + d - b - c),
        a * d + b * c,
        0.25 * (a * b + a * c + b * d + c * d),
        0.5 * (np.abs(a - d) + np.abs(b - c)),
        0.25 * (np.abs(a - b) + np.abs(a - c) + np.abs(b - d) + np.abs(c - d)),
    ]


def features(task: tuple[str, str, str, str, int]) -> np.ndarray:
    *smiles, bits = task
    values = [encode(s, bits) for s in smiles]
    fps = [x[0] for x in values]
    desc = [x[1] for x in values]
    return np.concatenate(invariant_blocks(*fps) + invariant_blocks(*desc)).astype(np.float32)


def digest(values: list[str]) -> str:
    return hashlib.sha256("\n".join(values).encode()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--repo-root", type=Path, required=True)
    p.add_argument("--bits", type=int, default=512)
    p.add_argument("--chunk-size", type=int, default=256)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--max-chemistries", type=int)
    p.add_argument("--fault-after-chunks", type=int)
    a = p.parse_args()
    root, out = a.repo_root.resolve(), a.output_dir.resolve()
    if out != root and root not in out.parents:
        raise SystemExit("output escapes repository")
    if a.workers < 1 or a.chunk_size < 1:
        raise SystemExit("workers and chunk-size must be positive")
    out.mkdir(parents=True, exist_ok=True)
    chunk_dir = out / "chunks"; chunk_dir.mkdir(exist_ok=True)
    RDLogger.DisableLog("rdApp.*")
    panel = pd.read_parquet(a.panel, columns=["row_id", "chem_key", *COLS]).reset_index(drop=True)
    chemistry = panel.drop_duplicates("chem_key").sort_values("chem_key").reset_index(drop=True)
    if a.max_chemistries is not None:
        chemistry = chemistry.head(a.max_chemistries).copy()
    keys = chemistry.chem_key.astype(str).tolist()
    width = 5 * (a.bits + 9)
    paths: list[Path] = []
    completed = 0
    pool = Pool(a.workers) if a.workers > 1 else None
    try:
        for start in range(0, len(chemistry), a.chunk_size):
            stop = min(start + a.chunk_size, len(chemistry))
            cid = start // a.chunk_size
            path = chunk_dir / f"chunk_{cid:05d}.npz"
            meta_path = chunk_dir / f"chunk_{cid:05d}.json"
            expected = keys[start:stop]
            valid = False
            if path.exists() and meta_path.exists():
                meta = json.loads(meta_path.read_text())
                valid = meta.get("shape") == [stop - start, width] and meta.get("keys_sha256") == digest(expected)
            if not valid:
                tasks = [tuple(getattr(row, col) for col in COLS) + (a.bits,)
                         for row in chemistry.iloc[start:stop].itertuples(index=False)]
                arrays = ([features(x) for x in tasks] if pool is None
                          else list(pool.imap(features, tasks, chunksize=8)))
                matrix = sparse.csr_matrix(np.vstack(arrays), dtype=np.float32)
                temp = chunk_dir / f"chunk_{cid:05d}.tmp.npz"
                sparse.save_npz(temp, matrix, compressed=True); temp.replace(path)
                meta_path.write_text(json.dumps({"shape": list(matrix.shape),
                                                  "keys_sha256": digest(expected)}) + "\n")
            paths.append(path); completed += 1
            if a.fault_after_chunks is not None and completed >= a.fault_after_chunks:
                raise RuntimeError("intentional fault after durable chunk")
    finally:
        if pool is not None:
            pool.close(); pool.join()

    matrix = sparse.vstack([sparse.load_npz(x) for x in paths], format="csr")
    complete = a.max_chemistries is None or len(chemistry) == panel.chem_key.nunique()
    if complete:
        lookup = pd.Series(np.arange(len(chemistry)), index=chemistry.chem_key)
        row_index = panel.chem_key.map(lookup).to_numpy()
        if np.isnan(row_index).any():
            raise SystemExit("chemistry expansion produced missing rows")
        sparse.save_npz(out / "cycle_edit_features.npz", matrix[row_index.astype(np.int64)], compressed=True)
        np.save(out / "row_ids.npy", panel.row_id.astype(str).to_numpy(dtype=str))
    witness = {
        "status": "ok", "chemistries": len(chemistry), "panel_rows": len(panel),
        "shape": list(matrix.shape), "feature_count": width, "complete_panel": complete,
        "keys_sha256": digest(keys), "blocks": ["abs_nonadditivity", "diagonal_cooccurrence",
        "edge_cooccurrence", "diagonal_distance", "edge_distance"],
    }
    (out / "witness.json").write_text(json.dumps(witness, indent=2, sort_keys=True) + "\n")
    print("WITNESS " + json.dumps(witness), flush=True)


if __name__ == "__main__":
    main()
