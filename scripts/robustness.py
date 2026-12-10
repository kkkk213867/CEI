#!/usr/bin/env python3
"""Noise-label, chemistry-reuse, and source-concentration audit for CEI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from sklearn.metrics import average_precision_score, roc_auc_score


SEEDS = (11, 23, 37)
PRED_KEYS = ["chem_key", "endpoint", "common_document_id", "target_a", "target_b"]
SMILES = ["m00_smiles", "m10_smiles", "m01_smiles", "m11_smiles"]


def safe_ap(y: pd.Series, score: pd.Series) -> float:
    return float(average_precision_score(y, score)) if y.nunique() > 1 else float(y.mean())


def stratum_metrics(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    rows = []
    for value, group in frame.groupby(column, observed=True, dropna=False):
        final_ap = safe_ap(group.label, group.final_relational)
        direct_ap = safe_ap(group.label, group.multiview_direct)
        rows.append({
            "stratifier": column, "stratum": str(value), "rows": len(group),
            "cycles": group.chem_key.nunique(), "positives": int(group.label.sum()),
            "prevalence": float(group.label.mean()), "final_ap": final_ap,
            "direct_ap": direct_ap, "delta_ap": final_ap - direct_ap,
        })
    return pd.DataFrame(rows)


def load_oof(root: Path) -> pd.DataFrame:
    parts = []
    for fold in range(5):
        merged = None
        for run, seed in enumerate(SEEDS):
            path = root / f"results/cei/chemistry/fold{fold}_seed{seed}/predictions.parquet"
            frame = pd.read_parquet(path, columns=PRED_KEYS + [
                "label", "direct_symmetric_full", "pair_edit_logodds"])
            frame = frame.rename(columns={
                "direct_symmetric_full": f"direct_{run}",
                "pair_edit_logodds": f"final_{run}"})
            merged = frame if merged is None else merged.merge(
                frame, on=PRED_KEYS + ["label"], how="inner", validate="one_to_one")
        merged["multiview_direct"] = merged[[f"direct_{i}" for i in range(3)]].mean(axis=1)
        merged["final_relational"] = merged[[f"final_{i}" for i in range(3)]].mean(axis=1)
        merged["fold"] = fold
        parts.append(merged[PRED_KEYS + ["label", "multiview_direct", "final_relational", "fold"]])
    return pd.concat(parts, ignore_index=True)


def noise_tables(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    configurations = {
        "q95": root / "results/noise_q95/chemistry",
        "q99": root / "results/cei/chemistry",
        "q99.5": root / "results/noise_q995/chemistry",
    }
    metrics_rows, event_rows = [], []
    for label, base in configurations.items():
        for fold in range(5):
            for seed in SEEDS:
                run = base / f"fold{fold}_seed{seed}"
                metrics = pd.read_csv(run / "metrics.csv").set_index("model")
                witness = json.loads((run / "witness.json").read_text())
                model = "pair_edit_logodds"
                metrics_rows.append({
                    "noise_quantile": label, "fold": fold, "seed": seed,
                    "average_precision": float(metrics.loc[model, "average_precision"]),
                    "roc_auc": float(metrics.loc[model, "roc_auc"]),
                    "enrichment_top_1pct": float(metrics.loc[model, "enrichment_top_1pct"]),
                    "train_positives": witness["train_positives"],
                    "validation_positives": witness["validation_positives"],
                    "test_positives": witness["test_positives"],
                })
            # Labels are deterministic across seeds, so count each OOF fold once.
            seed11_run = base / f"fold{fold}_seed11"
            pred = pd.read_parquet(seed11_run / "predictions.parquet")
            seed11_witness = json.loads((seed11_run / "witness.json").read_text())
            thresholds = seed11_witness.get(
                "training_only_noise_threshold", seed11_witness.get("training_only_q99", {}))
            for endpoint, group in pred.groupby("endpoint", observed=True):
                pair_key = group[["target_a", "target_b"]].astype(str).agg("||".join, axis=1)
                positive_by_pair = group.assign(_pair=pair_key).groupby("_pair", observed=True).label.sum()
                positive_counts = positive_by_pair[positive_by_pair > 0]
                shares = positive_counts / max(positive_counts.sum(), 1)
                event_rows.append({
                    "noise_quantile": label, "fold": fold, "endpoint": endpoint,
                    "training_threshold": float(thresholds[str(endpoint)]),
                    "rows": len(group), "events": int(group.label.sum()),
                    "prevalence": float(group.label.mean()),
                    "target_pairs": int(pair_key.nunique()),
                    "target_pairs_with_events": int((positive_by_pair > 0).sum()),
                    "effective_positive_target_pairs": float(
                        1.0 / np.sum(np.square(shares))) if len(shares) else 0.0,
                    "max_target_pair_event_share": float(shares.max()) if len(shares) else 0.0,
                })
    return pd.DataFrame(metrics_rows), pd.DataFrame(event_rows)


def add_reuse(panel: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    RDLogger.DisableLog("rdApp.*")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048,
                                                           includeChirality=True)
    chemistry = panel.drop_duplicates("chem_key").set_index("chem_key")
    all_smiles = pd.unique(chemistry[SMILES].to_numpy().ravel()).tolist()
    fingerprints = {}
    for smiles in all_smiles:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"invalid SMILES: {smiles}")
        fingerprints[smiles] = generator.GetFingerprint(mol)

    reuse_rows = []
    for fold in range(5):
        valid_fold = (fold + 1) % 5
        train_cycles = chemistry.loc[~chemistry.fold_chemistry.isin([fold, valid_fold])]
        test_cycles = chemistry.loc[chemistry.fold_chemistry.eq(fold)]
        train_molecules = set(train_cycles[SMILES].to_numpy().ravel())
        train_fps = [fingerprints[value] for value in sorted(train_molecules)]
        test_molecules = pd.unique(test_cycles[SMILES].to_numpy().ravel())
        similarity = {}
        for smiles in test_molecules:
            similarity[smiles] = (1.0 if smiles in train_molecules else
                                  float(max(DataStructs.BulkTanimotoSimilarity(
                                      fingerprints[smiles], train_fps))))
        train_series = (train_cycles.edit1_key.astype(str) + "||" +
                        train_cycles.edit2_key.astype(str)).value_counts()
        for chem_key, row in test_cycles.iterrows():
            corners = [row[value] for value in SMILES]
            sims = [similarity[value] for value in corners]
            series = str(row.edit1_key) + "||" + str(row.edit2_key)
            reuse_rows.append({
                "chem_key": chem_key, "fold": fold,
                "shared_molecule_count": len(set(corners) & train_molecules),
                "minimum_corner_max_tanimoto": min(sims),
                "mean_corner_max_tanimoto": float(np.mean(sims)),
                "training_series_support": int(train_series.get(series, 0)),
                "series_key": series,
            })
    reuse = pd.DataFrame(reuse_rows)
    result = predictions.merge(reuse, on=["chem_key", "fold"], how="left", validate="many_to_one")
    if result.shared_molecule_count.isna().any():
        raise ValueError("reuse join failed")
    result["shared_molecule_stratum"] = result.shared_molecule_count.astype(int).astype(str)
    result["similarity_stratum"] = pd.cut(
        result.minimum_corner_max_tanimoto,
        bins=[-0.001, 0.4, 0.6, 0.8, 0.95, 0.999999, 1.001],
        labels=["<=0.4", "0.4-0.6", "0.6-0.8", "0.8-0.95", "0.95-<1", "exact-1"],
        include_lowest=True)
    result["series_support_stratum"] = pd.cut(
        result.training_series_support,
        bins=[-1, 0, 4, 19, np.inf], labels=["0", "1-4", "5-19", "20+"],
        include_lowest=True)
    return result


def concentration_tables(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    overall_final = safe_ap(frame.label, frame.final_relational)
    overall_direct = safe_ap(frame.label, frame.multiview_direct)
    rows = []
    for document, group in frame.groupby("common_document_id", observed=True):
        keep = frame.common_document_id != document
        final_without = safe_ap(frame.loc[keep, "label"], frame.loc[keep, "final_relational"])
        direct_without = safe_ap(frame.loc[keep, "label"], frame.loc[keep, "multiview_direct"])
        rows.append({
            "document_id": document, "rows": len(group), "cycles": group.chem_key.nunique(),
            "positives": int(group.label.sum()), "positive_share": float(group.label.sum()/frame.label.sum()),
            "gain_without_document": final_without - direct_without,
            "gain_influence": (overall_final - overall_direct) - (final_without - direct_without),
        })
    documents = pd.DataFrame(rows).sort_values("positives", ascending=False)
    series = frame.groupby("series_key", observed=True).agg(
        rows=("label", "size"), cycles=("chem_key", "nunique"), positives=("label", "sum"),
        training_support=("training_series_support", "max")).reset_index()
    series = series.sort_values("positives", ascending=False)
    positive_total = max(int(frame.label.sum()), 1)
    summary = {
        "overall_final_ap": overall_final, "overall_direct_ap": overall_direct,
        "overall_delta_ap": overall_final - overall_direct,
        "documents": int(frame.common_document_id.nunique()),
        "series": int(frame.series_key.nunique()),
        "positive_share_top_documents": {
            str(k): float(documents.head(k).positives.sum() / positive_total) for k in (1, 5, 10)},
        "positive_share_top_series": {
            str(k): float(series.head(k).positives.sum() / positive_total) for k in (1, 5, 10)},
        "max_abs_document_gain_influence": float(documents.gain_influence.abs().max()),
    }
    return documents, series, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root, out = args.repo_root.resolve(), args.output_dir.resolve()
    if out != root and root not in out.parents:
        raise SystemExit("output escapes repository")
    out.mkdir(parents=True, exist_ok=True)

    noise_metrics, event_counts = noise_tables(root)
    noise_metrics.to_csv(out / "noise_quantile_run_metrics.csv", index=False)
    event_counts.to_csv(out / "noise_quantile_endpoint_heterogeneity.csv", index=False)
    noise_summary = noise_metrics.groupby("noise_quantile", observed=True).agg(
        runs=("average_precision", "size"), average_precision_mean=("average_precision", "mean"),
        average_precision_std=("average_precision", "std"), roc_auc_mean=("roc_auc", "mean"),
        enrichment_top_1pct_mean=("enrichment_top_1pct", "mean"),
        test_positives_mean=("test_positives", "mean")).reset_index()
    noise_summary.to_csv(out / "noise_quantile_summary.csv", index=False)

    panel = pd.read_parquet(root / "data/processed/panel_benchmark/panel_benchmark.parquet",
                            columns=["chem_key", "fold_chemistry", "edit1_key", "edit2_key", *SMILES])
    predictions = load_oof(root)
    reuse = add_reuse(panel, predictions)
    reuse.to_parquet(out / "oof_predictions_with_reuse.parquet", index=False)
    strata = pd.concat([
        stratum_metrics(reuse, "shared_molecule_stratum"),
        stratum_metrics(reuse, "similarity_stratum"),
        stratum_metrics(reuse, "series_support_stratum")], ignore_index=True)
    strata.to_csv(out / "chemical_reuse_strata.csv", index=False)
    documents, series, concentration = concentration_tables(reuse)
    documents.to_csv(out / "document_concentration.csv", index=False)
    series.to_csv(out / "series_concentration.csv", index=False)

    witness = {
        "status": "complete", "fixed_seeds": list(SEEDS),
        "thresholds_train_partition_only": True,
        "similarity_definition": "minimum across four corners of each corner's maximum Morgan-r2 Tanimoto to a training molecule",
        "exact_reuse_definition": "number of distinct test-cycle corner SMILES present in the actual training partition",
        "noise_summary": noise_summary.to_dict("records"),
        "source_concentration": concentration,
    }
    (out / "witness.json").write_text(json.dumps(witness, indent=2, sort_keys=True) + "\n")
    print(json.dumps(witness, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
