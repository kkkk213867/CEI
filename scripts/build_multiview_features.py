#!/usr/bin/env python3
"""Build resumable multi-view, DTC-symmetry-invariant cycle features."""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, Lipinski, MACCSkeys, rdMolDescriptors
from scipy import sparse


COLS = ("m00_smiles", "m10_smiles", "m01_smiles", "m11_smiles")


@functools.lru_cache(maxsize=16_384)
def encode(smiles: str, bits: int) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"invalid SMILES: {smiles}")
    vectors = [
        AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=bits, useChirality=True)
        for radius in (1, 2, 3)
    ]
    vectors.extend([
        rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(mol, nBits=bits),
        rdMolDescriptors.GetHashedTopologicalTorsionFingerprintAsBitVect(mol, nBits=bits),
        MACCSkeys.GenMACCSKeys(mol),
    ])
    arrays = []
    for vector in vectors:
        arr = np.zeros(len(vector), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(vector, arr)
        arrays.append(arr)
    desc = np.asarray([
        Descriptors.MolWt(mol), Crippen.MolLogP(mol), rdMolDescriptors.CalcTPSA(mol),
        Lipinski.NumHDonors(mol), Lipinski.NumHAcceptors(mol),
        Lipinski.NumRotatableBonds(mol), Lipinski.RingCount(mol),
        rdMolDescriptors.CalcFractionCSP3(mol), mol.GetNumHeavyAtoms(),
    ], dtype=np.float32)
    return np.concatenate([*arrays, desc])


def invariant_blocks(a: np.ndarray, b: np.ndarray, c: np.ndarray,
                     d: np.ndarray) -> np.ndarray:
    return np.concatenate([
        np.abs(a + d - b - c),
        a * d + b * c,
        0.25 * (a * b + a * c + b * d + c * d),
        0.5 * (np.abs(a - d) + np.abs(b - c)),
        0.25 * (np.abs(a - b) + np.abs(a - c) + np.abs(b - d) + np.abs(c - d)),
    ]).astype(np.float32)


def simple_multiset_blocks(a: np.ndarray, b: np.ndarray, c: np.ndarray,
                           d: np.ndarray) -> np.ndarray:
    """Capacity-matched corner aggregation that discards cycle topology.

    Sorting each feature coordinate makes the result invariant to every corner
    permutation (not merely the D4 cycle symmetries).  Consequently this is a
    deliberately geometry-free control with the same five-block width.
    """
    corners = np.stack([a, b, c, d], axis=0)
    ordered = np.sort(corners, axis=0)
    return np.concatenate([ordered[0], ordered[1], ordered[2], ordered[3],
                           corners.mean(axis=0)]).astype(np.float32)


@functools.lru_cache(maxsize=16_384)
def encode_capacity_single(smiles: str, width: int) -> np.ndarray:
    """One wide chiral Morgan view, matching the seven-view effective width."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"invalid SMILES: {smiles}")
    vector = AllChem.GetMorganFingerprintAsBitVect(
        mol, 2, nBits=width, useChirality=True)
    array = np.zeros(width, dtype=np.float32)
    DataStructs.ConvertToNumpyArray(vector, array)
    return array


def features(task: tuple[str, str, str, str, int, str]) -> np.ndarray:
    *smiles, bits, variant = task
    molecule_width = 5 * bits + 167 + 9
    if variant == "capacity_single":
        corners = [encode_capacity_single(value, molecule_width) for value in smiles]
        return invariant_blocks(*corners)
    corners = [encode(value, bits) for value in smiles]
    if variant == "simple_multiset":
        return simple_multiset_blocks(*corners)
    return invariant_blocks(*corners)


def digest(values: list[str]) -> str:
    return hashlib.sha256("\n".join(values).encode()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--repo-root", type=Path, required=True)
    p.add_argument("--bits", type=int, default=256)
    p.add_argument("--variant", choices=("geometry", "capacity_single", "simple_multiset"),
                   default="geometry")
    p.add_argument("--chunk-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--max-chemistries", type=int)
    p.add_argument("--fault-after-chunks", type=int)
    a = p.parse_args()

    root, out = a.repo_root.resolve(), a.output_dir.resolve()
    if out != root and root not in out.parents:
        raise SystemExit("output escapes repository")
    if a.workers < 1 or a.chunk_size < 1 or a.bits < 64:
        raise SystemExit("invalid resource or fingerprint setting")
    out.mkdir(parents=True, exist_ok=True)
    chunk_dir = out / "chunks"
    chunk_dir.mkdir(exist_ok=True)
    RDLogger.DisableLog("rdApp.*")

    panel = pd.read_parquet(a.panel, columns=["row_id", "chem_key", *COLS]).reset_index(drop=True)
    chemistry = panel.drop_duplicates("chem_key").sort_values("chem_key").reset_index(drop=True)
    total_chemistries = len(chemistry)
    if a.max_chemistries is not None:
        chemistry = chemistry.head(a.max_chemistries).copy()
    keys = chemistry.chem_key.astype(str).tolist()
    molecule_width = 5 * a.bits + 167 + 9
    width = 5 * molecule_width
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
                valid = (meta.get("shape") == [stop - start, width]
                         and meta.get("keys_sha256") == digest(expected))
            if not valid:
                tasks = [tuple(getattr(row, col) for col in COLS) + (a.bits, a.variant)
                         for row in chemistry.iloc[start:stop].itertuples(index=False)]
                arrays = ([features(x) for x in tasks] if pool is None
                          else list(pool.imap(features, tasks, chunksize=4)))
                matrix = sparse.csr_matrix(np.vstack(arrays), dtype=np.float32)
                temp = chunk_dir / f"chunk_{cid:05d}.tmp.npz"
                sparse.save_npz(temp, matrix, compressed=True)
                temp.replace(path)
                meta_path.write_text(json.dumps({"shape": list(matrix.shape),
                                                  "keys_sha256": digest(expected)}) + "\n")
            paths.append(path)
            completed += 1
            if a.fault_after_chunks is not None and completed >= a.fault_after_chunks:
                raise RuntimeError("intentional fault after durable multiview chunk")
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    matrix = sparse.vstack([sparse.load_npz(x) for x in paths], format="csr")
    complete = len(chemistry) == total_chemistries
    if complete:
        lookup = pd.Series(np.arange(len(chemistry)), index=chemistry.chem_key)
        row_index = panel.chem_key.map(lookup).to_numpy()
        if np.isnan(row_index).any():
            raise SystemExit("chemistry expansion produced missing rows")
        sparse.save_npz(out / "cycle_edit_features.npz",
                        matrix[row_index.astype(np.int64)], compressed=True)
        np.save(out / "row_ids.npy", panel.row_id.astype(str).to_numpy(dtype=str))
    witness = {
        "status": "ok", "chemistries": len(chemistry), "total_chemistries": total_chemistries,
        "panel_rows": len(panel), "shape": list(matrix.shape), "feature_count": width,
        "bits_per_hashed_view": a.bits, "complete_panel": complete,
        "keys_sha256": digest(keys), "variant": a.variant,
        "views": (["wide_chiral_morgan_r2"] if a.variant == "capacity_single" else
                  ["chiral_morgan_r1", "chiral_morgan_r2", "chiral_morgan_r3",
                   "hashed_atom_pair", "hashed_topological_torsion", "maccs", "descriptors"]),
        "blocks": (["sorted_corner_1", "sorted_corner_2", "sorted_corner_3",
                    "sorted_corner_4", "corner_mean"] if a.variant == "simple_multiset" else
                   ["abs_nonadditivity", "diagonal_cooccurrence", "edge_cooccurrence",
                    "diagonal_distance", "edge_distance"]),
    }
    (out / "witness.json").write_text(json.dumps(witness, indent=2, sort_keys=True) + "\n")
    print("WITNESS " + json.dumps(witness), flush=True)


if __name__ == "__main__":
    main()
