#!/usr/bin/env python3
"""Run leakage-aware target-conditioned eta baselines for one protocol fold."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error


def masks(panel: pd.DataFrame, protocol: str, fold: int, valid_fold: int):
    columns = {"chemistry": ["fold_chemistry"], "target": ["fold_target"], "family": ["fold_family"],
               "document": ["fold_document"],
               "chemistry_family": ["fold_chemistry", "fold_family"],
               "chemistry_target": ["fold_chemistry", "fold_target"],
               "chemistry_family_document": ["fold_chemistry", "fold_family", "fold_document"]}[protocol]
    test = np.logical_and.reduce([panel[c].eq(fold) for c in columns])
    valid = np.logical_and.reduce([panel[c].eq(valid_fold) for c in columns])
    train = np.logical_and.reduce([~panel[c].isin([fold, valid_fold]) for c in columns])
    return train, valid, test


def fallback_means(train: pd.DataFrame, test: pd.DataFrame, keys: list[str]) -> np.ndarray:
    endpoint = train.groupby("endpoint", observed=True).eta.mean()
    means = train.groupby(keys, observed=True).eta.mean()
    index = pd.MultiIndex.from_frame(test[keys]) if len(keys) > 1 else test[keys[0]]
    values = means.reindex(index).to_numpy()
    fallback = test.endpoint.map(endpoint).to_numpy()
    return np.where(np.isfinite(values), values, fallback)


def sequence_support_predictions(panel: pd.DataFrame, y: np.ndarray, train_idx: np.ndarray,
                                 query_idx: np.ndarray, target_features: sparse.csr_matrix) -> dict[str, np.ndarray]:
    """Transfer eta from other targets measured on the exact chemistry cycle."""
    train = panel.iloc[train_idx]
    endpoint_mean = train.groupby("endpoint", observed=True).eta.mean().to_dict()
    support: dict[tuple[str, str], dict[str, list[float]]] = {}
    for index, row in zip(train_idx, panel.iloc[train_idx].itertuples(index=False)):
        support.setdefault((row.chem_key, row.endpoint), {}).setdefault(row.target_id, []).append(float(y[index]))
    target_vectors = {}
    for target, group in panel.groupby("target_id", observed=True):
        vector = target_features.getrow(group.index[0]).toarray().ravel().astype(np.float64)
        norm = np.linalg.norm(vector)
        target_vectors[target] = vector / norm if norm else vector
    outputs = {"sequence_support_nn1": [], "sequence_support_nn3": [], "sequence_support_kernel": []}
    for index, row in zip(query_idx, panel.iloc[query_idx].itertuples(index=False)):
        candidates = support.get((row.chem_key, row.endpoint), {})
        candidates = {target: float(np.mean(values)) for target, values in candidates.items()
                      if target != row.target_id}
        fallback = float(endpoint_mean.get(row.endpoint, 0.0))
        if not candidates:
            for values in outputs.values():
                values.append(fallback)
            continue
        targets = list(candidates)
        values = np.array([candidates[target] for target in targets])
        similarities = np.array([target_vectors[row.target_id] @ target_vectors[target] for target in targets])
        order = np.argsort(-similarities)
        outputs["sequence_support_nn1"].append(float(values[order[:1]].mean()))
        outputs["sequence_support_nn3"].append(float(values[order[:3]].mean()))
        centered = 10.0 * (similarities - similarities.max())
        weights = np.exp(centered)
        outputs["sequence_support_kernel"].append(float(np.sum(weights * values) / weights.sum()))
    return {name: np.asarray(values) for name, values in outputs.items()}


def metrics(panel: pd.DataFrame, truth: np.ndarray, prediction: np.ndarray) -> dict:
    error = np.abs(truth - prediction)
    temp = panel[["target_id", "target_family", "chem_key"]].copy()
    temp["error"] = error
    correlation = spearmanr(truth, prediction).statistic if len(truth) > 2 else np.nan
    return {"mae": float(mean_absolute_error(truth, prediction)),
            "rmse": float(mean_squared_error(truth, prediction) ** 0.5),
            "spearman": float(correlation),
            "macro_target_mae": float(temp.groupby("target_id").error.mean().mean()),
            "macro_family_mae": float(temp.groupby("target_family").error.mean().mean()),
            "macro_chemistry_mae": float(temp.groupby("chem_key").error.mean().mean())}


def reversal_metrics(panel: pd.DataFrame, truth: np.ndarray, prediction: np.ndarray) -> dict:
    frame = panel[["chem_key", "endpoint", "document_id", "target_id"]].copy()
    frame["truth"], frame["prediction"] = truth, prediction
    true_labels, pred_labels = [], []
    for _, group in frame.groupby(["chem_key", "endpoint", "document_id"], observed=True):
        for left, right in itertools.combinations(group.itertuples(index=False), 2):
            true_labels.append((left.truth * right.truth < 0) and min(abs(left.truth), abs(right.truth)) >= 0.5)
            pred_labels.append((left.prediction * right.prediction < 0) and min(abs(left.prediction), abs(right.prediction)) >= 0.5)
    if not true_labels:
        return {"pair_count": 0, "reversal_precision": None, "reversal_recall": None, "reversal_f1": None}
    true = np.asarray(true_labels, dtype=bool)
    pred = np.asarray(pred_labels, dtype=bool)
    tp, fp, fn = int((true & pred).sum()), int((~true & pred).sum()), int((true & ~pred).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"pair_count": len(true), "true_reversals": int(true.sum()),
            "predicted_reversals": int(pred.sum()), "reversal_precision": precision,
            "reversal_recall": recall,
            "reversal_f1": (2 * precision * recall / (precision + recall) if precision + recall else 0.0)}


def one_hot(values: pd.Series) -> tuple[sparse.csr_matrix, np.ndarray]:
    categories = {value: index for index, value in enumerate(sorted(values.astype(str).unique()))}
    codes = values.astype(str).map(categories).to_numpy(dtype=np.int32)
    rows = np.arange(len(values), dtype=np.int32)
    matrix = sparse.csr_matrix((np.ones(len(values), dtype=np.float32), (rows, codes)),
                               shape=(len(values), len(categories)))
    return matrix, codes


def block_interaction(base: sparse.csr_matrix, codes: np.ndarray, blocks: int) -> sparse.csr_matrix:
    base = base.tocsr()
    repeated_codes = np.repeat(codes.astype(np.int64), np.diff(base.indptr))
    indices = base.indices.astype(np.int64) + repeated_codes * base.shape[1]
    return sparse.csr_matrix((base.data.copy(), indices, base.indptr.copy()),
                             shape=(base.shape[0], blocks * base.shape[1]))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark", required=True, type=Path)
    p.add_argument("--features", required=True, type=Path)
    p.add_argument("--extra-target-features", type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--repo-root", required=True, type=Path)
    p.add_argument("--protocol", choices=["chemistry", "target", "family", "document", "chemistry_target", "chemistry_family", "chemistry_family_document"], required=True)
    p.add_argument("--fold", type=int, choices=range(5), required=True)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--cpus", type=int, default=16)
    a = p.parse_args()
    root, out = a.repo_root.resolve(), a.output_dir.resolve()
    if out != root and root not in out.parents:
        raise SystemExit("output escapes repository")
    out.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(a.benchmark).reset_index(drop=True)
    row_ids = np.load(a.features / "row_ids.npy")
    if not np.array_equal(row_ids.astype(str), panel.row_id.to_numpy(dtype=str)):
        raise SystemExit("feature row order mismatch")
    x_chem = sparse.load_npz(a.features / "chemistry_features.npz")
    x_target = sparse.load_npz(a.features / "target_features.npz")
    if a.extra_target_features is not None:
        x_target = sparse.hstack([x_target, sparse.load_npz(a.extra_target_features)], format="csr")
    x_target_similarity = x_target
    target_onehot, target_codes = one_hot(panel.target_id)
    family_onehot, family_codes = one_hot(panel.target_family)
    x_target_model = sparse.hstack([x_target, target_onehot, family_onehot], format="csr")
    x_full = sparse.hstack([x_chem, x_target_model], format="csr")
    x_target_endpoint = sparse.hstack([x_target_model, x_chem[:, -2:]], format="csr")
    train_mask, valid_mask, test_mask = masks(panel, a.protocol, a.fold, (a.fold + 1) % 5)
    train_idx, valid_idx, test_idx = np.flatnonzero(train_mask), np.flatnonzero(valid_mask), np.flatnonzero(test_mask)
    if min(len(train_idx), len(valid_idx), len(test_idx)) == 0:
        raise SystemExit("empty train/validation/test split")
    y = panel.eta.to_numpy(dtype=np.float64)
    train, valid, test = panel.iloc[train_idx], panel.iloc[valid_idx], panel.iloc[test_idx]
    predictions: dict[str, np.ndarray] = {}
    predictions["zero"] = np.zeros(len(test_idx))
    predictions["endpoint_mean"] = fallback_means(train, test, ["endpoint"])
    predictions["target_mean"] = fallback_means(train, test, ["endpoint", "target_id"])
    predictions["family_mean"] = fallback_means(train, test, ["endpoint", "target_family"])
    predictions["chemistry_mean"] = fallback_means(train, test, ["endpoint", "chem_key"])
    predictions.update(sequence_support_predictions(panel, y, train_idx, test_idx, x_target_similarity))

    feature_sets = {"ridge_chemistry": x_chem, "ridge_target": x_target_endpoint, "ridge_full": x_full}
    selected_alpha = {}
    for name, matrix in feature_sets.items():
        candidates = []
        for alpha in (1.0, 10.0, 100.0):
            model = Ridge(alpha=alpha, solver="lsqr", tol=1e-4)
            model.fit(matrix[train_idx], y[train_idx])
            score = mean_absolute_error(y[valid_idx], model.predict(matrix[valid_idx]))
            candidates.append((score, alpha, model))
        _, alpha, model = min(candidates, key=lambda x: x[0])
        selected_alpha[name] = alpha
        predictions[name] = model.predict(matrix[test_idx])

    signed_cycle = x_chem[:, :512].tocsr()
    interaction_sets = {
        "ridge_target_interaction": sparse.hstack([
            x_chem, target_onehot, family_onehot,
            block_interaction(signed_cycle, target_codes, target_onehot.shape[1])], format="csr"),
        "ridge_family_interaction": sparse.hstack([
            x_chem, family_onehot,
            block_interaction(signed_cycle, family_codes, family_onehot.shape[1])], format="csr"),
    }
    for name, matrix in interaction_sets.items():
        candidates = []
        for alpha in (100.0, 1000.0, 10000.0):
            model = Ridge(alpha=alpha, solver="lsqr", tol=2e-4)
            model.fit(matrix[train_idx], y[train_idx])
            score = mean_absolute_error(y[valid_idx], model.predict(matrix[valid_idx]))
            candidates.append((score, alpha, model))
        _, alpha, model = min(candidates, key=lambda x: x[0])
        selected_alpha[name] = alpha
        predictions[name] = model.predict(matrix[test_idx])

    for name, matrix in (("lightgbm_chemistry", x_chem), ("lightgbm_full", x_full)):
        model = LGBMRegressor(objective="huber", n_estimators=1200, learning_rate=0.035,
            num_leaves=63, min_child_samples=80, max_bin=127, subsample=0.85,
            subsample_freq=1, colsample_bytree=0.75, reg_lambda=5.0,
            random_state=a.seed, bagging_seed=a.seed, feature_fraction_seed=a.seed,
            data_random_seed=a.seed, n_jobs=a.cpus,
            deterministic=True, force_col_wise=True, verbosity=-1)
        model.fit(matrix[train_idx], y[train_idx], eval_set=[(matrix[valid_idx], y[valid_idx])],
                  eval_metric="l1", callbacks=[early_stopping(60, verbose=False), log_evaluation(0)])
        predictions[name] = model.predict(matrix[test_idx])

    rows = []
    prediction_table = test[["row_id", "chem_key", "endpoint", "document_id", "target_id", "target_family", "eta"]].copy()
    for name, prediction in predictions.items():
        result = {"model": name, "protocol": a.protocol, "fold": a.fold, "seed": a.seed,
                  "train_rows": len(train_idx), "validation_rows": len(valid_idx), "test_rows": len(test_idx)}
        result.update(metrics(test, y[test_idx], prediction))
        result.update(reversal_metrics(test, y[test_idx], prediction))
        rows.append(result)
        prediction_table[name] = prediction
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    prediction_table.to_parquet(out / "predictions.parquet", index=False)
    witness = {"protocol": a.protocol, "fold": a.fold, "seed": a.seed,
               "train_rows": len(train_idx), "validation_rows": len(valid_idx),
               "test_rows": len(test_idx), "selected_ridge_alpha": selected_alpha,
               "best_mae_model": min(rows, key=lambda x: x["mae"])["model"]}
    (out / "witness.json").write_text(json.dumps(witness, indent=2, sort_keys=True) + "\n")
    print(json.dumps(witness, indent=2, sort_keys=True))
    print(pd.DataFrame(rows).sort_values("mae")[["model", "mae", "macro_family_mae", "reversal_f1"]].to_string(index=False))


if __name__ == "__main__":
    main()
