#!/usr/bin/env python3
"""Fault-injection/unit witness for DTC corner canonicalization."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd


def load_pilot_module():
    path = Path(__file__).with_name("audit_cycle_orientation.py")
    spec = importlib.util.spec_from_file_location("cross_target_pilot", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def transform(coord: tuple[int, int], rotation: int, reflect: bool) -> tuple[int, int]:
    x, y = coord
    if reflect:
        x = 1 - x
    for _ in range(rotation):
        x, y = 1 - y, x
    return x, y


def main() -> None:
    pilot = load_pilot_module()
    structures = {(0, 0): "A", (1, 0): "B", (0, 1): "C", (1, 1): "D"}
    values = {"A": 1.0, "B": 2.0, "C": 3.0, "D": 7.0}
    aligned = []
    for reflect in (False, True):
        for rotation in range(4):
            new = {transform(coord, rotation, reflect): smi for coord, smi in structures.items()}
            row = pd.Series({
                "m00_smiles": new[(0, 0)], "m10_smiles": new[(1, 0)],
                "m01_smiles": new[(0, 1)], "m11_smiles": new[(1, 1)],
            })
            raw_eta = values[row.m11_smiles] - values[row.m10_smiles] - values[row.m01_smiles] + values[row.m00_smiles]
            _, factor = pilot.signed_partition(row)
            aligned.append(raw_eta * factor)
    assert len(aligned) == 8
    assert max(aligned) - min(aligned) < 1e-12, aligned

    # Inject an invalid alternate diagonal connection for the same four objects;
    # its unsigned partition must differ and be detectable as ambiguous.
    valid = pd.Series({"m00_smiles": "A", "m10_smiles": "B", "m01_smiles": "C", "m11_smiles": "D"})
    invalid = pd.Series({"m00_smiles": "A", "m10_smiles": "B", "m01_smiles": "D", "m11_smiles": "C"})
    assert pilot.signed_partition(valid)[0] != pilot.signed_partition(invalid)[0]
    print("orientation-witness-ok: 8 symmetries invariant; alternate diagonal detected")


if __name__ == "__main__":
    main()
