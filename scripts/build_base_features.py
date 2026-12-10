#!/usr/bin/env python3
"""Build cached sparse chemistry and protein features for the panel benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, Lipinski, rdMolDescriptors
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize


AA = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {a: i for i, a in enumerate(AA)}


def mol_features(smiles: str, bits: int) -> tuple[np.ndarray, np.ndarray]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"invalid SMILES: {smiles}")
    bitvector = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=bits)
    fp = np.zeros(bits, dtype=np.float32)
    DataStructs.ConvertToNumpyArray(bitvector, fp)
    desc = np.array([
        Descriptors.MolWt(mol), Crippen.MolLogP(mol), rdMolDescriptors.CalcTPSA(mol),
        Lipinski.NumHDonors(mol), Lipinski.NumHAcceptors(mol), Lipinski.NumRotatableBonds(mol),
        Lipinski.RingCount(mol), rdMolDescriptors.CalcFractionCSP3(mol), mol.GetNumHeavyAtoms(),
    ], dtype=np.float32)
    return fp, desc


def sequence_features(sequence: str) -> np.ndarray:
    sequence = "" if pd.isna(sequence) else str(sequence).upper()
    single = np.zeros(20, dtype=np.float32)
    di = np.zeros(400, dtype=np.float32)
    valid = [AA_INDEX[x] for x in sequence if x in AA_INDEX]
    for index in valid:
        single[index] += 1
    for left, right in zip(valid, valid[1:]):
        di[left * 20 + right] += 1
    if single.sum():
        single /= single.sum()
    if di.sum():
        di /= di.sum()
    return np.concatenate([single, di, np.array([np.log1p(len(valid))], dtype=np.float32)])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--repo-root", required=True, type=Path)
    p.add_argument("--bits", type=int, default=512)
    p.add_argument("--limit-rows", type=int)
    a = p.parse_args()
    root, out = a.repo_root.resolve(), a.output_dir.resolve()
    if out != root and root not in out.parents:
        raise SystemExit("output escapes repository")
    out.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(a.benchmark)
    if a.limit_rows is not None:
        panel = panel.head(a.limit_rows).copy()
    RDLogger.DisableLog("rdApp.*")

    smiles_columns = ["m00_smiles", "m10_smiles", "m01_smiles", "m11_smiles"]
    unique_smiles = sorted(set().union(*(set(panel[c]) for c in smiles_columns)))
    molecule_cache = {smi: mol_features(smi, a.bits) for smi in unique_smiles}
    sequences = panel[["target_id", "protein_sequence"]].drop_duplicates("target_id").reset_index(drop=True)
    vectorizer = HashingVectorizer(analyzer="char", ngram_range=(3, 5), n_features=8192,
                                   alternate_sign=False, norm="l2", lowercase=False)
    hashed = vectorizer.transform(sequences.protein_sequence.fillna(""))
    components = min(64, max(2, len(sequences) - 1))
    svd = TruncatedSVD(n_components=components, random_state=20261119)
    homology = normalize(svd.fit_transform(hashed)).astype(np.float32)
    sequence_cache = {
        row.target_id: np.concatenate([sequence_features(row.protein_sequence), homology[index]])
        for index, row in enumerate(sequences.itertuples())
    }

    chem_rows, target_rows = [], []
    for row in panel.itertuples(index=False):
        fps, desc = zip(*(molecule_cache[getattr(row, c)] for c in smiles_columns))
        fp_diff = fps[0] + fps[3] - fps[1] - fps[2]
        fp_mean = (fps[0] + fps[1] + fps[2] + fps[3]) * 0.25
        desc_diff = desc[0] + desc[3] - desc[1] - desc[2]
        desc_mean = (desc[0] + desc[1] + desc[2] + desc[3]) * 0.25
        endpoint = np.array([float(row.endpoint == "IC50"), float(row.endpoint == "Ki")], dtype=np.float32)
        chem_rows.append(np.concatenate([fp_diff, fp_mean, desc_diff, desc_mean, endpoint]))
        target_rows.append(sequence_cache[row.target_id])
    chem = sparse.csr_matrix(np.vstack(chem_rows), dtype=np.float32)
    target = sparse.csr_matrix(np.vstack(target_rows), dtype=np.float32)
    sparse.save_npz(out / "chemistry_features.npz", chem, compressed=True)
    sparse.save_npz(out / "target_features.npz", target, compressed=True)
    np.save(out / "row_ids.npy", panel.row_id.to_numpy(dtype=str))
    schema = {"rows": len(panel), "unique_molecules": len(unique_smiles),
              "unique_targets": len(sequence_cache), "morgan_bits": a.bits,
              "chemistry_shape": list(chem.shape), "target_shape": list(target.shape),
              "chemistry_blocks": ["signed_four_corner_morgan", "mean_four_corner_morgan",
                                   "signed_physchem", "mean_physchem", "endpoint"],
              "target_blocks": ["amino_acid_composition", "dipeptide_composition", "log_length",
                                f"protein_3_5mer_svd_{components}"]}
    (out / "feature_schema.json").write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n")
    print(json.dumps(schema, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
