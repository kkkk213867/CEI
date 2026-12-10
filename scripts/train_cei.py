#!/usr/bin/env python3
"""Direct, symmetry-preserving prediction of noise-qualified target-pair reversals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRanker, early_stopping, log_evaluation
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             precision_recall_curve, roc_auc_score)


def one_hot_pair(left: pd.Series, right: pd.Series) -> sparse.csr_matrix:
    categories = {value: i for i, value in enumerate(sorted(set(left.astype(str)) | set(right.astype(str))))}
    rows = np.repeat(np.arange(len(left), dtype=np.int32), 2)
    cols = np.column_stack([left.astype(str).map(categories), right.astype(str).map(categories)]).ravel()
    return sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                             shape=(len(left), len(categories)))


def pair_identity(left: pd.Series, right: pd.Series) -> sparse.csr_matrix:
    keys = ["||".join(sorted((str(a), str(b)))) for a, b in zip(left, right)]
    categories = {value: i for i, value in enumerate(sorted(set(keys)))}
    rows = np.arange(len(keys), dtype=np.int32)
    cols = np.array([categories[value] for value in keys], dtype=np.int32)
    return sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                             shape=(len(keys), len(categories)))


def tuned_threshold(y: np.ndarray, score: np.ndarray,
                    beta: float = 1.0) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y, score)
    beta_sq = beta ** 2
    f_beta = ((1.0 + beta_sq) * precision * recall
              / np.maximum(beta_sq * precision + recall, 1e-12))
    if not len(thresholds):
        return 0.5, float(f_beta[0])
    index = int(np.nanargmax(f_beta[:-1]))
    return float(thresholds[index]), float(f_beta[index])


def matched_fraction_threshold(score: np.ndarray, selected_fraction: float) -> float:
    """Choose a test threshold without assuming validation/test calibration matches."""
    count = min(len(score), max(1, int(np.ceil(len(score) * selected_fraction))))
    return float(np.sort(score)[-count])


def platt_calibrate(valid_score: np.ndarray, valid_y: np.ndarray,
                    test_score: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Fit a validation-only logistic calibration head on score logits."""
    valid_score = np.clip(valid_score, 1e-6, 1 - 1e-6)
    test_score = np.clip(test_score, 1e-6, 1 - 1e-6)
    valid_logit = np.log(valid_score / (1.0 - valid_score)).reshape(-1, 1)
    test_logit = np.log(test_score / (1.0 - test_score)).reshape(-1, 1)
    calibrator = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
    calibrator.fit(valid_logit, valid_y)
    return (calibrator.predict_proba(valid_logit)[:, 1],
            calibrator.predict_proba(test_logit)[:, 1],
            float(calibrator.coef_[0, 0]), float(calibrator.intercept_[0]))


def evaluate(name: str, y: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    probability_score = np.clip(score, 1e-7, 1 - 1e-7)
    pred = score >= threshold
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    order = np.argsort(-score)
    top_metrics = {}
    prevalence = float(y.mean())
    for fraction in (0.01, 0.05):
        count = max(1, int(np.ceil(len(y) * fraction)))
        top_precision = float(y[order[:count]].mean())
        top_metrics[f"precision_top_{int(fraction * 100)}pct"] = top_precision
        top_metrics[f"enrichment_top_{int(fraction * 100)}pct"] = top_precision / prevalence if prevalence else None
    return {
        "model": name,
        "rows": len(y),
        "positives": int(y.sum()),
        "prevalence": prevalence,
        "average_precision": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "brier": float(brier_score_loss(y, probability_score)),
        "log_loss": float(log_loss(y, probability_score)),
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        **top_metrics,
    }


def fit_classifier(matrix: sparse.csr_matrix, labels: np.ndarray,
                   train_idx: np.ndarray, valid_idx: np.ndarray,
                   seed: int, cpus: int, scales: tuple[float, ...],
                   sample_weight: np.ndarray | None = None):
    candidates = []
    for scale in scales:
        model = LGBMClassifier(
            objective="binary", n_estimators=1200, learning_rate=0.035,
            num_leaves=63, min_child_samples=80, max_bin=127,
            subsample=0.85, subsample_freq=1, colsample_bytree=0.75,
            reg_lambda=5.0, scale_pos_weight=scale,
            random_state=seed, bagging_seed=seed,
            feature_fraction_seed=seed, data_random_seed=seed,
            n_jobs=cpus, deterministic=True, force_col_wise=True, verbosity=-1,
        )
        train_weight = None if sample_weight is None else sample_weight[train_idx]
        model.fit(matrix[train_idx], labels[train_idx], sample_weight=train_weight,
                  eval_set=[(matrix[valid_idx], labels[valid_idx])],
                  eval_metric="average_precision",
                  callbacks=[early_stopping(60, verbose=False), log_evaluation(0)])
        valid_score = model.predict_proba(matrix[valid_idx])[:, 1]
        candidates.append((average_precision_score(labels[valid_idx], valid_score), scale, model))
    _, selected_scale, model = max(candidates, key=lambda item: item[0])
    return model, float(selected_scale)


def offline_cliff_severity(frame: pd.DataFrame, labels: np.ndarray) -> np.ndarray:
    """Train-only local label contradiction, inspired by CliffLoss severity.

    A row is severe when either edit recurs for the same target pair/endpoint but
    neighboring cycles mostly carry the opposite event label.  Leave-one-out
    statistics prevent a row from manufacturing its own severity signal.
    """
    work = frame.copy()
    work["_label"] = labels.astype(np.float64)
    pair = ["||".join(sorted((str(a), str(b))))
            for a, b in zip(work.target_a, work.target_b)]
    work["_context"] = pd.Series(pair, index=work.index) + "||" + work.endpoint.astype(str)
    scores = []
    supports = []
    for edit_col in ("edit1_key", "edit2_key"):
        key = work["_context"] + "||" + work[edit_col].astype(str)
        count = key.map(key.value_counts()).to_numpy(dtype=np.float64)
        total = key.map(pd.Series(work._label.to_numpy(), index=key).groupby(level=0).sum())
        total = total.to_numpy(dtype=np.float64)
        denom = np.maximum(count - 1.0, 1.0)
        loo_rate = (total - work._label.to_numpy()) / denom
        contradiction = np.where(work._label.to_numpy() > 0.5, 1.0 - loo_rate, loo_rate)
        contradiction[count <= 1.0] = 0.0
        scores.append(contradiction)
        supports.append(np.log1p(np.maximum(count - 1.0, 0.0)))
    raw = 0.5 * (scores[0] * supports[0] + scores[1] * supports[1])
    positive = raw[raw > 0]
    normalizer = np.quantile(positive, 0.95) if len(positive) else 1.0
    return np.clip(raw / max(float(normalizer), 1e-8), 0.0, 2.0)


def fit_ranker(matrix: sparse.csr_matrix, labels: np.ndarray,
               train_idx: np.ndarray, valid_idx: np.ndarray,
               group_keys: np.ndarray, seed: int, cpus: int):
    def grouped(index: np.ndarray):
        order = np.argsort(group_keys[index], kind="stable")
        sorted_idx = index[order]
        _, counts = np.unique(group_keys[sorted_idx], return_counts=True)
        return sorted_idx, counts.tolist()

    train_sorted, train_group = grouped(train_idx)
    valid_sorted, valid_group = grouped(valid_idx)
    model = LGBMRanker(
        objective="lambdarank", metric="ndcg", n_estimators=1200,
        learning_rate=0.035, num_leaves=63, min_child_samples=80, max_bin=127,
        subsample=0.85, subsample_freq=1, colsample_bytree=0.75,
        reg_lambda=5.0, random_state=seed, bagging_seed=seed,
        feature_fraction_seed=seed, data_random_seed=seed, n_jobs=cpus,
        deterministic=True, force_col_wise=True, verbosity=-1,
        label_gain=[0, 1], lambdarank_truncation_level=100,
    )
    model.fit(matrix[train_sorted], labels[train_sorted], group=train_group,
              eval_set=[(matrix[valid_sorted], labels[valid_sorted])],
              eval_group=[valid_group], eval_at=[10, 50, 100],
              callbacks=[early_stopping(60, verbose=False), log_evaluation(0)])
    return model


def smoothed_pair_prior(train: pd.DataFrame, query: pd.DataFrame, strength: float = 20.0) -> np.ndarray:
    train = train.copy()
    query = query.copy()
    for frame in (train, query):
        frame["pair_key"] = ["||".join(sorted((str(a), str(b)))) for a, b in zip(frame.target_a, frame.target_b)]
        frame["prior_key"] = frame.pair_key + "||" + frame.endpoint.astype(str)
    global_rate = float(train.label.mean())
    stats = train.groupby("prior_key", observed=True).label.agg(["sum", "count"])
    rates = (stats["sum"] + strength * global_rate) / (stats["count"] + strength)
    return query.prior_key.map(rates).fillna(global_rate).to_numpy(dtype=np.float64)


def smoothed_transformation_prior(train: pd.DataFrame, query: pd.DataFrame,
                                  strength: float) -> np.ndarray:
    """Symmetric train-only empirical-Bayes prior over the two cycle edits."""
    left = train[["edit1_key", "label"]].rename(columns={"edit1_key": "edit_key"})
    right = train[["edit2_key", "label"]].rename(columns={"edit2_key": "edit_key"})
    pooled = pd.concat([left, right], ignore_index=True)
    global_rate = float(train.label.mean())
    stats = pooled.groupby("edit_key", observed=True).label.agg(["sum", "count"])
    rates = (stats["sum"] + strength * global_rate) / (stats["count"] + strength)
    score_left = query.edit1_key.map(rates).fillna(global_rate).to_numpy(dtype=np.float64)
    score_right = query.edit2_key.map(rates).fillna(global_rate).to_numpy(dtype=np.float64)
    return 0.5 * (score_left + score_right)


def smoothed_pair_transformation_prior(train: pd.DataFrame, query: pd.DataFrame,
                                       strength: float) -> np.ndarray:
    """Train-only empirical Bayes risk for target-pair-conditioned edits."""
    train = train.copy()
    query = query.copy()
    for frame in (train, query):
        pair = ["||".join(sorted((str(a), str(b))))
                for a, b in zip(frame.target_a, frame.target_b)]
        frame["pair_endpoint"] = pd.Series(pair, index=frame.index) + "||" + frame.endpoint.astype(str)
        frame["pair_edit1"] = frame.pair_endpoint + "||" + frame.edit1_key.astype(str)
        frame["pair_edit2"] = frame.pair_endpoint + "||" + frame.edit2_key.astype(str)
    left = train[["pair_edit1", "label"]].rename(columns={"pair_edit1": "key"})
    right = train[["pair_edit2", "label"]].rename(columns={"pair_edit2": "key"})
    pooled = pd.concat([left, right], ignore_index=True)
    global_rate = float(train.label.mean())
    stats = pooled.groupby("key", observed=True).label.agg(["sum", "count"])
    rates = (stats["sum"] + strength * global_rate) / (stats["count"] + strength)
    score_left = query.pair_edit1.map(rates).fillna(global_rate).to_numpy(dtype=np.float64)
    score_right = query.pair_edit2.map(rates).fillna(global_rate).to_numpy(dtype=np.float64)
    return 0.5 * (score_left + score_right)


def pair_edit_posterior(train: pd.DataFrame, query: pd.DataFrame,
                        strength: float) -> tuple[np.ndarray, np.ndarray]:
    """Return empirical-Bayes probability and effective local support."""
    train = train.copy()
    query = query.copy()
    for frame in (train, query):
        pair = ["||".join(sorted((str(a), str(b))))
                for a, b in zip(frame.target_a, frame.target_b)]
        frame["_context"] = pd.Series(pair, index=frame.index) + "||" + frame.endpoint.astype(str)
        frame["_key1"] = frame._context + "||" + frame.edit1_key.astype(str)
        frame["_key2"] = frame._context + "||" + frame.edit2_key.astype(str)
    pooled = pd.concat([
        train[["_key1", "label"]].rename(columns={"_key1": "key"}),
        train[["_key2", "label"]].rename(columns={"_key2": "key"}),
    ], ignore_index=True)
    global_rate = float(train.label.mean())
    stats = pooled.groupby("key", observed=True).label.agg(["sum", "count"])
    rates = (stats["sum"] + strength * global_rate) / (stats["count"] + strength)
    p1 = query._key1.map(rates).fillna(global_rate).to_numpy(dtype=np.float64)
    p2 = query._key2.map(rates).fillna(global_rate).to_numpy(dtype=np.float64)
    n1 = query._key1.map(stats["count"]).fillna(0).to_numpy(dtype=np.float64)
    n2 = query._key2.map(stats["count"]).fillna(0).to_numpy(dtype=np.float64)
    return 0.5 * (p1 + p2), 0.5 * (n1 + n2)


def hierarchical_pair_edit_posterior(
    train: pd.DataFrame,
    query: pd.DataFrame,
    exact_strength: float,
    family_strength: float,
    edit_strength: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Train-only hierarchical EB over exact-pair, family-pair and edit levels.

    Each level is shrunk toward the posterior from the broader level.  The
    returned effective support is defined so the existing support gate equals
    the fraction of information learned beyond the global event rate.
    """
    train = train.copy()
    query = query.copy()
    global_rate = float(train.label.mean())

    def prepare(frame: pd.DataFrame, edit_col: str) -> pd.DataFrame:
        exact_pair = ["||".join(sorted((str(a), str(b))))
                      for a, b in zip(frame.target_a, frame.target_b)]
        family_pair = ["||".join(sorted((str(a), str(b))))
                       for a, b in zip(frame._family_a, frame._family_b)]
        out = pd.DataFrame(index=frame.index)
        out["edit_key"] = frame.endpoint.astype(str) + "||" + frame[edit_col].astype(str)
        out["family_key"] = (pd.Series(family_pair, index=frame.index) + "||"
                             + out.edit_key)
        out["exact_key"] = (pd.Series(exact_pair, index=frame.index) + "||"
                            + out.edit_key)
        if "label" in frame:
            out["label"] = frame.label.to_numpy(dtype=np.float64)
        return out

    def side(edit_col: str) -> tuple[np.ndarray, np.ndarray]:
        tr = prepare(train, edit_col)
        qu = prepare(query, edit_col)

        edit_stats = tr.groupby("edit_key", observed=True).label.agg(["sum", "count"])
        edit_post = ((edit_stats["sum"] + edit_strength * global_rate)
                     / (edit_stats["count"] + edit_strength))
        qu_edit_post = qu.edit_key.map(edit_post).fillna(global_rate).to_numpy(dtype=float)
        qu_edit_n = qu.edit_key.map(edit_stats["count"]).fillna(0).to_numpy(dtype=float)

        tr_edit_prior = tr.edit_key.map(edit_post).fillna(global_rate).to_numpy(dtype=float)
        family_stats = tr.assign(_prior=tr_edit_prior).groupby("family_key", observed=True).agg(
            label_sum=("label", "sum"), count=("label", "size"), prior=("_prior", "first"))
        family_post = ((family_stats.label_sum + family_strength * family_stats.prior)
                       / (family_stats["count"] + family_strength))
        qu_family_post = qu.family_key.map(family_post).to_numpy(dtype=float)
        qu_family_post = np.where(np.isfinite(qu_family_post), qu_family_post, qu_edit_post)
        qu_family_n = qu.family_key.map(family_stats["count"]).fillna(0).to_numpy(dtype=float)

        tr_family_prior = tr.family_key.map(family_post).to_numpy(dtype=float)
        tr_family_prior = np.where(np.isfinite(tr_family_prior), tr_family_prior,
                                   tr_edit_prior)
        exact_stats = tr.assign(_prior=tr_family_prior).groupby("exact_key", observed=True).agg(
            label_sum=("label", "sum"), count=("label", "size"), prior=("_prior", "first"))
        exact_post = ((exact_stats.label_sum + exact_strength * exact_stats.prior)
                      / (exact_stats["count"] + exact_strength))
        qu_post = qu.exact_key.map(exact_post).to_numpy(dtype=float)
        qu_post = np.where(np.isfinite(qu_post), qu_post, qu_family_post)
        qu_exact_n = qu.exact_key.map(exact_stats["count"]).fillna(0).to_numpy(dtype=float)

        residual_global_weight = (
            exact_strength / (qu_exact_n + exact_strength)
            * family_strength / (qu_family_n + family_strength)
            * edit_strength / (qu_edit_n + edit_strength)
        )
        reliability = np.clip(1.0 - residual_global_weight, 0.0, 1.0 - 1e-9)
        effective_support = exact_strength * reliability / np.maximum(1.0 - reliability, 1e-9)
        return qu_post, effective_support

    p1, n1 = side("edit1_key")
    p2, n2 = side("edit2_key")
    return 0.5 * (p1 + p2), 0.5 * (n1 + n2)


def percentile_rank(values: np.ndarray) -> np.ndarray:
    """Deterministic within-candidate ranking, scaled to (0, 1]."""
    return pd.Series(values).rank(method="average", pct=True).to_numpy(dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", required=True, type=Path)
    parser.add_argument("--same-target-noise", required=True, type=Path,
                        help="Same-target repeated-assay spans used to estimate fold-local q99 thresholds")
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--extra-chemistry-features", type=Path,
                        help="Optional directory with row-aligned cycle_edit_features.npz")
    parser.add_argument("--extra-target-features", type=Path,
                        help="Optional row-aligned sparse target representation")
    parser.add_argument("--extra-pair-features", type=Path,
                        help="Optional pair-row-aligned sparse transfer representation")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--fold", type=int, choices=range(5), default=0)
    parser.add_argument("--protocol", choices=("chemistry", "family", "chemistry_family", "temporal"),
                        default="chemistry")
    parser.add_argument("--document-metadata", type=Path,
                        help="Document metadata with publication_year for temporal protocol")
    parser.add_argument("--train-year-max", type=int, default=2019)
    parser.add_argument("--valid-year-max", type=int, default=2021)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--cpus", type=int, default=32)
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--regression-predictions", type=Path)
    parser.add_argument("--enable-cascade", action="store_true",
                        help="Train sign-then-strength curriculum/cascade candidates")
    parser.add_argument("--enable-transformation-fusion", action="store_true",
                        help="Fuse the direct score with a train-only symmetric edit prior")
    parser.add_argument("--enable-pair-edit-fusion", action="store_true",
                        help="Fuse direct scores with a train-only target-pair-conditioned edit prior")
    parser.add_argument("--fixed-pair-edit-weight", type=float,
                        help="Lock direct-model weight for independent confirmation")
    parser.add_argument("--fixed-pair-edit-strength", type=float,
                        help="Lock empirical-Bayes strength for independent confirmation")
    parser.add_argument("--enable-lambdarank", action="store_true",
                        help="Train a target-pair query-wise LambdaRank branch and validation-selected fusion")
    parser.add_argument("--enable-cliff-reweight", action="store_true",
                        help="Train direct model with train-only local-contradiction sample weights")
    parser.add_argument("--fixed-cliff-lambda", type=float,
                        help="Lock CliffLoss-style severity weight for confirmation")
    parser.add_argument("--enable-pair-edit-logodds", action="store_true",
                        help="Support-adaptive empirical-Bayes log-odds correction")
    parser.add_argument("--enable-hierarchical-pair-edit-logodds", action="store_true",
                        help="Hierarchical exact/family/global edit empirical-Bayes correction")
    parser.add_argument("--fixed-hierarchical-family-strength", type=float)
    parser.add_argument("--fixed-hierarchical-edit-strength", type=float)
    parser.add_argument("--fixed-logodds-alpha", type=float,
                        help="Lock relational log-odds strength for confirmation")
    parser.add_argument("--fixed-logodds-prior-strength", type=float,
                        help="Lock empirical-Bayes prior strength for confirmation")
    parser.add_argument("--logodds-gate-power", type=float, default=1.0,
                        help="Temper relational correction by powered empirical support reliability")
    parser.add_argument("--logodds-ap-tolerance", type=float, default=0.0,
                        help="Prefer the smallest relational correction within this relative AP tolerance")
    parser.add_argument("--enable-logodds-calibration", action="store_true",
                        help="Fit a validation-only Platt calibration head on the selected score")
    parser.add_argument("--enable-quantile-threshold", action="store_true",
                        help="Transfer validation-selected positive fraction instead of an absolute threshold")
    parser.add_argument("--candidate-threshold-beta", type=float, default=1.0,
                        help="Validation F-beta used only for relational candidate thresholding")
    parser.add_argument("--noise-quantile", type=float, default=0.99,
                        help="Fold-local same-target noise quantile used to construct labels")
    args = parser.parse_args()

    if not 0.5 < args.noise_quantile < 1.0:
        raise SystemExit("--noise-quantile must be between 0.5 and 1")

    root, out = args.repo_root.resolve(), args.output_dir.resolve()
    if out != root and root not in out.parents:
        raise SystemExit("output escapes repository")
    out.mkdir(parents=True, exist_ok=True)

    panel_cols = ["row_id", "chem_key", "endpoint", "document_id", "target_id",
                  "edit1_key", "edit2_key",
                  "target_family", "fold_chemistry", "fold_family"]
    panel = pd.read_parquet(args.panel, columns=panel_cols).reset_index(drop=True)
    row_ids = np.load(args.features / "row_ids.npy")
    if not np.array_equal(row_ids.astype(str), panel.row_id.astype(str).to_numpy()):
        raise SystemExit("feature row order mismatch")
    pairs = pd.read_parquet(args.pairs).copy()
    # The stored label was constructed with a global empirical threshold.  It is
    # permitted only for deterministic smoke sampling; all fitted/evaluated
    # labels below are reconstructed with training-chemistry noise data.
    pairs["label"] = pairs.noise_qualified_reversal.astype(np.int8)
    if args.max_rows is not None:
        # Deterministic stratified truncation for fault/smoke checks only.
        positives = pairs.loc[pairs.label.eq(1)]
        negatives = pairs.loc[pairs.label.eq(0)].head(max(0, args.max_rows - len(positives)))
        pairs = pd.concat([positives, negatives]).head(args.max_rows).sample(frac=1, random_state=args.seed).reset_index(drop=True)

    chem_rows = panel.drop_duplicates("chem_key").set_index("chem_key")
    target_rows = panel.drop_duplicates("target_id").set_index("target_id")
    missing_chem = sorted(set(pairs.chem_key) - set(chem_rows.index))
    missing_targets = sorted((set(pairs.target_a) | set(pairs.target_b)) - set(target_rows.index))
    if missing_chem or missing_targets:
        raise SystemExit(f"feature join failure: missing_chem={len(missing_chem)}, missing_targets={len(missing_targets)}")

    chem_index = chem_rows.loc[pairs.chem_key, "row_id"].map(pd.Series(panel.index, index=panel.row_id)).to_numpy()
    target_index_a = target_rows.loc[pairs.target_a, "row_id"].map(pd.Series(panel.index, index=panel.row_id)).to_numpy()
    target_index_b = target_rows.loc[pairs.target_b, "row_id"].map(pd.Series(panel.index, index=panel.row_id)).to_numpy()
    if np.isnan(chem_index).any() or np.isnan(target_index_a).any() or np.isnan(target_index_b).any():
        raise SystemExit("row index join produced missing values")
    chem_index = chem_index.astype(np.int64)
    target_index_a = target_index_a.astype(np.int64)
    target_index_b = target_index_b.astype(np.int64)

    x_chem_all = sparse.load_npz(args.features / "chemistry_features.npz").tocsr()
    if args.extra_chemistry_features is not None:
        extra_row_ids = np.load(args.extra_chemistry_features / "row_ids.npy")
        if not np.array_equal(extra_row_ids.astype(str), panel.row_id.astype(str).to_numpy()):
            raise SystemExit("extra chemistry feature row order mismatch")
        extra_chemistry = sparse.load_npz(
            args.extra_chemistry_features / "cycle_edit_features.npz").tocsr()
        if extra_chemistry.shape[0] != x_chem_all.shape[0]:
            raise SystemExit("extra chemistry feature row count mismatch")
        x_chem_all = sparse.hstack([x_chem_all, extra_chemistry], format="csr")
    x_target_all = sparse.load_npz(args.features / "target_features.npz").tocsr()
    if args.extra_target_features is not None:
        extra_target = sparse.load_npz(args.extra_target_features).tocsr()
        if extra_target.shape[0] != x_target_all.shape[0]:
            raise SystemExit("extra target feature row count mismatch")
        x_target_all = sparse.hstack([x_target_all, extra_target], format="csr")
    x_chem = x_chem_all[chem_index]
    target_a = x_target_all[target_index_a]
    target_b = x_target_all[target_index_b]
    target_mean = (target_a + target_b) * 0.5
    target_absdiff = target_a - target_b
    target_absdiff.data = np.abs(target_absdiff.data)
    target_product = target_a.multiply(target_b)
    target_onehot = one_hot_pair(pairs.target_a, pairs.target_b)
    family_a = pairs.target_a.map(target_rows.target_family)
    family_b = pairs.target_b.map(target_rows.target_family)
    pairs["_family_a"] = family_a.to_numpy()
    pairs["_family_b"] = family_b.to_numpy()
    family_onehot = one_hot_pair(family_a, family_b)
    pair_onehot = pair_identity(pairs.target_a, pairs.target_b)
    x_full = sparse.hstack([x_chem, target_mean, target_absdiff, target_product,
                            target_onehot, family_onehot, pair_onehot], format="csr")
    if args.extra_pair_features is not None:
        extra_pair = sparse.load_npz(args.extra_pair_features).tocsr()
        if extra_pair.shape[0] != len(pairs):
            raise SystemExit("extra pair feature row count mismatch")
        x_full = sparse.hstack([x_full, extra_pair], format="csr")

    chem_fold = pairs.chem_key.map(chem_rows.fold_chemistry).to_numpy(dtype=np.int8)
    family_fold_a = pairs.target_a.map(target_rows.fold_family).to_numpy(dtype=np.int8)
    family_fold_b = pairs.target_b.map(target_rows.fold_family).to_numpy(dtype=np.int8)
    valid_fold = (args.fold + 1) % 5
    chem_test = chem_fold == args.fold
    chem_valid = chem_fold == valid_fold
    chem_train = ~np.isin(chem_fold, [args.fold, valid_fold])
    family_test = (family_fold_a == args.fold) & (family_fold_b == args.fold)
    family_valid = (family_fold_a == valid_fold) & (family_fold_b == valid_fold)
    family_train = (~np.isin(family_fold_a, [args.fold, valid_fold])
                    & ~np.isin(family_fold_b, [args.fold, valid_fold]))
    if args.protocol == "chemistry":
        train_mask, valid_mask, test_mask = chem_train, chem_valid, chem_test
    elif args.protocol == "family":
        train_mask, valid_mask, test_mask = family_train, family_valid, family_test
    elif args.protocol == "chemistry_family":
        train_mask = chem_train & family_train
        valid_mask = chem_valid & family_valid
        test_mask = chem_test & family_test
    else:
        if args.document_metadata is None:
            raise SystemExit("temporal protocol requires --document-metadata")
        documents = pd.read_parquet(args.document_metadata,
                                    columns=["doc_id", "publication_year"])
        year_by_doc = pd.Series(documents.publication_year.to_numpy(),
                                index=documents.doc_id.astype(str))
        pair_year = pairs.common_document_id.astype(str).map(year_by_doc)
        train_mask = pair_year.le(args.train_year_max).fillna(False).to_numpy()
        train_chemistry = set(pairs.loc[train_mask, "chem_key"])
        valid_mask = (pair_year.gt(args.train_year_max)
                      & pair_year.le(args.valid_year_max)
                      & ~pairs.chem_key.isin(train_chemistry)).fillna(False).to_numpy()
        seen_chemistry = train_chemistry | set(pairs.loc[valid_mask, "chem_key"])
        test_mask = (pair_year.gt(args.valid_year_max)
                     & ~pairs.chem_key.isin(seen_chemistry)).fillna(False).to_numpy()
    train_idx, valid_idx, test_idx = map(np.flatnonzero, (train_mask, valid_mask, test_mask))
    noise = pd.read_csv(args.same_target_noise)
    required_noise = {"chem_key", "endpoint", "abs_delta_eta"}
    if not required_noise.issubset(noise.columns):
        raise SystemExit(f"same-target noise table lacks {sorted(required_noise - set(noise.columns))}")
    noise_chem_fold = noise.chem_key.map(chem_rows.fold_chemistry)
    noise_family_fold = noise.target_id.map(target_rows.fold_family)
    if args.protocol == "chemistry":
        noise_train_mask = ~noise_chem_fold.isin([args.fold, valid_fold])
    elif args.protocol == "family":
        noise_train_mask = ~noise_family_fold.isin([args.fold, valid_fold])
    elif args.protocol == "chemistry_family":
        noise_train_mask = (~noise_chem_fold.isin([args.fold, valid_fold])
                            & ~noise_family_fold.isin([args.fold, valid_fold]))
    else:
        chemistry_document = chem_rows.document_id.astype(str).map(year_by_doc)
        year_by_chemistry = pd.Series(chemistry_document.to_numpy(), index=chem_rows.index)
        noise_year = noise.chem_key.map(year_by_chemistry)
        noise_train_mask = noise_year.le(args.train_year_max)
    noise_train = noise.loc[noise_train_mask.fillna(False)].copy()
    noise_threshold = noise_train.groupby(
        "endpoint", observed=True).abs_delta_eta.quantile(args.noise_quantile)
    event_threshold = pairs.endpoint.map(noise_threshold)
    if event_threshold.isna().any():
        missing = sorted(pairs.loc[event_threshold.isna(), "endpoint"].astype(str).unique())
        raise SystemExit(f"no training-only noise threshold for endpoints: {missing}")
    y = (
        pairs.sign_reversal.astype(bool)
        & pairs[["eta_a", "eta_b"]].abs().min(axis=1).ge(0.5)
        & pairs.abs_delta_eta.gt(event_threshold)
    ).to_numpy(dtype=np.int8)
    pairs["label"] = y
    pairs["edit1_key"] = pairs.chem_key.map(chem_rows.edit1_key)
    pairs["edit2_key"] = pairs.chem_key.map(chem_rows.edit2_key)
    if pairs[["edit1_key", "edit2_key"]].isna().any(axis=None):
        raise SystemExit("cycle edit join produced missing values")
    if min(y[train_idx].sum(), y[valid_idx].sum(), y[test_idx].sum()) == 0:
        raise SystemExit("a split contains no positive reversals")

    outputs: list[dict] = []
    prediction_table = pairs.iloc[test_idx][["chem_key", "endpoint", "common_document_id",
                                             "target_a", "target_b", "label"]].copy()
    prediction_table["training_only_noise_threshold"] = event_threshold.iloc[test_idx].to_numpy()
    # Preserve the historical field for downstream q99 consumers only when its
    # semantics are exact.
    if args.noise_quantile == 0.99:
        prediction_table["training_only_q99"] = event_threshold.iloc[test_idx].to_numpy()
    prior_valid = smoothed_pair_prior(pairs.iloc[train_idx], pairs.iloc[valid_idx])
    prior_test = smoothed_pair_prior(pairs.iloc[train_idx], pairs.iloc[test_idx])
    threshold, _ = tuned_threshold(y[valid_idx], prior_valid)
    outputs.append(evaluate("target_pair_prior", y[test_idx], prior_test, threshold))
    prediction_table["target_pair_prior"] = prior_test

    validation_scores: dict[str, np.ndarray] = {}
    test_scores: dict[str, np.ndarray] = {}
    for name, matrix in (("direct_chemistry", x_chem), ("direct_symmetric_full", x_full)):
        ratio = float((y[train_idx] == 0).sum() / (y[train_idx] == 1).sum())
        model, selected_scale = fit_classifier(
            matrix, y, train_idx, valid_idx, args.seed, args.cpus,
            (1.0, ratio ** 0.5, ratio),
        )
        valid_score = model.predict_proba(matrix[valid_idx])[:, 1]
        test_score = model.predict_proba(matrix[test_idx])[:, 1]
        threshold, valid_f1 = tuned_threshold(y[valid_idx], valid_score)
        row = evaluate(name, y[test_idx], test_score, threshold)
        row["selected_scale_pos_weight"] = selected_scale
        row["validation_f1_at_selected_threshold"] = valid_f1
        outputs.append(row)
        prediction_table[name] = test_score
        validation_scores[name] = valid_score
        test_scores[name] = test_score

    if args.enable_cliff_reweight:
        severity = np.zeros(len(pairs), dtype=np.float64)
        severity[train_idx] = offline_cliff_severity(
            pairs.iloc[train_idx], y[train_idx])
        lambdas = ((args.fixed_cliff_lambda,) if args.fixed_cliff_lambda is not None
                   else (0.25, 0.5, 1.0, 2.0, 4.0))
        candidates = []
        ratio = float((y[train_idx] == 0).sum() / (y[train_idx] == 1).sum())
        for cliff_lambda in lambdas:
            weights = 1.0 + cliff_lambda * severity
            model, selected_scale = fit_classifier(
                x_full, y, train_idx, valid_idx, args.seed, args.cpus,
                (1.0, ratio ** 0.5, ratio), sample_weight=weights)
            valid_score = model.predict_proba(x_full[valid_idx])[:, 1]
            candidates.append((average_precision_score(y[valid_idx], valid_score),
                               cliff_lambda, selected_scale, model, valid_score))
        _, cliff_lambda, selected_scale, model, valid_score = max(
            candidates, key=lambda item: (item[0], -item[1]))
        test_score = model.predict_proba(x_full[test_idx])[:, 1]
        threshold, valid_f1 = tuned_threshold(y[valid_idx], valid_score)
        row = evaluate("cliff_reweighted_symmetric_full", y[test_idx], test_score, threshold)
        row["selected_cliff_lambda"] = float(cliff_lambda)
        row["selected_scale_pos_weight"] = selected_scale
        row["validation_f1_at_selected_threshold"] = valid_f1
        row["train_severity_nonzero_fraction"] = float((severity[train_idx] > 0).mean())
        outputs.append(row)
        prediction_table["cliff_reweighted_symmetric_full"] = test_score

    if args.enable_lambdarank:
        pair_keys = np.array([
            "||".join(sorted((str(a), str(b)))) + "||" + str(e)
            for a, b, e in zip(pairs.target_a, pairs.target_b, pairs.endpoint)
        ])
        ranker = fit_ranker(x_full, y, train_idx, valid_idx, pair_keys,
                            args.seed, args.cpus)
        rank_valid = ranker.predict(x_full[valid_idx])
        rank_test = ranker.predict(x_full[test_idx])
        direct_valid_rank = percentile_rank(validation_scores["direct_symmetric_full"])
        direct_test_rank = percentile_rank(test_scores["direct_symmetric_full"])
        rank_valid_pct = percentile_rank(rank_valid)
        rank_test_pct = percentile_rank(rank_test)
        candidates = []
        for direct_weight in (0.0, 0.25, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0):
            score = direct_weight * direct_valid_rank + (1.0 - direct_weight) * rank_valid_pct
            candidates.append((average_precision_score(y[valid_idx], score), direct_weight, score))
        _, direct_weight, fusion_valid = max(candidates, key=lambda item: (item[0], item[1]))
        fusion_test = direct_weight * direct_test_rank + (1.0 - direct_weight) * rank_test_pct

        threshold, valid_f1 = tuned_threshold(y[valid_idx], rank_valid)
        row = evaluate("target_pair_lambdarank", y[test_idx], rank_test, threshold)
        row["validation_f1_at_selected_threshold"] = valid_f1
        outputs.append(row)
        prediction_table["target_pair_lambdarank"] = rank_test

        threshold, valid_f1 = tuned_threshold(y[valid_idx], fusion_valid)
        row = evaluate("direct_lambdarank_fusion", y[test_idx], fusion_test, threshold)
        row["selected_direct_weight"] = direct_weight
        row["validation_f1_at_selected_threshold"] = valid_f1
        row["score_semantics"] = "validation-selected pointwise-listwise rank fusion"
        outputs.append(row)
        prediction_table["direct_lambdarank_fusion"] = fusion_test

    if args.enable_transformation_fusion:
        train_frame = pairs.iloc[train_idx]
        valid_frame = pairs.iloc[valid_idx]
        test_frame = pairs.iloc[test_idx]
        direct_valid_rank = percentile_rank(validation_scores["direct_symmetric_full"])
        direct_test_rank = percentile_rank(test_scores["direct_symmetric_full"])
        fusion_candidates = []
        prior_cache = {}
        for strength in (2.0, 5.0, 10.0, 20.0):
            prior_valid = smoothed_transformation_prior(train_frame, valid_frame, strength)
            prior_test = smoothed_transformation_prior(train_frame, test_frame, strength)
            prior_cache[strength] = (prior_valid, prior_test)
            prior_valid_rank = percentile_rank(prior_valid)
            for direct_weight in (0.80, 0.90, 0.95, 0.975, 1.0):
                score = (direct_weight * direct_valid_rank
                         + (1.0 - direct_weight) * prior_valid_rank)
                fusion_candidates.append((average_precision_score(y[valid_idx], score),
                                          direct_weight, strength, score))
        _, direct_weight, strength, fusion_valid = max(
            fusion_candidates, key=lambda item: (item[0], item[1], -item[2]))
        prior_valid, prior_test = prior_cache[strength]
        prior_test_rank = percentile_rank(prior_test)
        fusion_test = (direct_weight * direct_test_rank
                       + (1.0 - direct_weight) * prior_test_rank)

        prior_threshold, prior_valid_f1 = tuned_threshold(y[valid_idx], prior_valid)
        row = evaluate("transformation_prior", y[test_idx], prior_test, prior_threshold)
        row["selected_prior_strength"] = strength
        row["validation_f1_at_selected_threshold"] = prior_valid_f1
        outputs.append(row)
        prediction_table["transformation_prior"] = prior_test

        threshold, valid_f1 = tuned_threshold(y[valid_idx], fusion_valid)
        row = evaluate("transformation_rank_fusion", y[test_idx], fusion_test, threshold)
        row["selected_direct_weight"] = direct_weight
        row["selected_prior_strength"] = strength
        row["validation_f1_at_selected_threshold"] = valid_f1
        row["score_semantics"] = "within_candidate_rank_not_calibrated_probability"
        outputs.append(row)
        prediction_table["transformation_rank_fusion"] = fusion_test

    if args.enable_pair_edit_fusion:
        train_frame = pairs.iloc[train_idx]
        valid_frame = pairs.iloc[valid_idx]
        test_frame = pairs.iloc[test_idx]
        direct_valid_rank = percentile_rank(validation_scores["direct_symmetric_full"])
        direct_test_rank = percentile_rank(test_scores["direct_symmetric_full"])
        fusion_candidates = []
        prior_cache = {}
        strengths = ((args.fixed_pair_edit_strength,) if args.fixed_pair_edit_strength is not None
                     else (1.0, 2.0, 5.0, 10.0, 20.0))
        weights = ((args.fixed_pair_edit_weight,) if args.fixed_pair_edit_weight is not None
                   else (0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 1.0))
        for strength in strengths:
            prior_valid = smoothed_pair_transformation_prior(train_frame, valid_frame, strength)
            prior_test = smoothed_pair_transformation_prior(train_frame, test_frame, strength)
            prior_cache[strength] = (prior_valid, prior_test)
            prior_valid_rank = percentile_rank(prior_valid)
            for direct_weight in weights:
                score = direct_weight * direct_valid_rank + (1.0 - direct_weight) * prior_valid_rank
                fusion_candidates.append((average_precision_score(y[valid_idx], score),
                                          direct_weight, strength, score))
        _, direct_weight, strength, fusion_valid = max(
            fusion_candidates, key=lambda item: (item[0], item[1], -item[2]))
        prior_valid, prior_test = prior_cache[strength]
        prior_test_rank = percentile_rank(prior_test)
        fusion_test = direct_weight * direct_test_rank + (1.0 - direct_weight) * prior_test_rank

        prior_threshold, prior_valid_f1 = tuned_threshold(y[valid_idx], prior_valid)
        row = evaluate("pair_edit_prior", y[test_idx], prior_test, prior_threshold)
        row["selected_prior_strength"] = strength
        row["validation_f1_at_selected_threshold"] = prior_valid_f1
        outputs.append(row)
        prediction_table["pair_edit_prior"] = prior_test

        threshold, valid_f1 = tuned_threshold(y[valid_idx], fusion_valid)
        row = evaluate("pair_edit_rank_fusion", y[test_idx], fusion_test, threshold)
        row["selected_direct_weight"] = direct_weight
        row["selected_prior_strength"] = strength
        row["validation_f1_at_selected_threshold"] = valid_f1
        row["score_semantics"] = "within-candidate rank fused with train-only relational risk"
        outputs.append(row)
        prediction_table["pair_edit_rank_fusion"] = fusion_test

    if args.enable_pair_edit_logodds:
        train_frame = pairs.iloc[train_idx]
        valid_frame = pairs.iloc[valid_idx]
        test_frame = pairs.iloc[test_idx]
        direct_valid = np.clip(validation_scores["direct_symmetric_full"], 1e-6, 1 - 1e-6)
        direct_test = np.clip(test_scores["direct_symmetric_full"], 1e-6, 1 - 1e-6)
        global_rate = float(y[train_idx].mean())
        base_logodds = np.log(global_rate / max(1.0 - global_rate, 1e-12))
        strengths = ((args.fixed_logodds_prior_strength,)
                     if args.fixed_logodds_prior_strength is not None else (1.0, 2.0, 5.0, 10.0))
        alphas = ((args.fixed_logodds_alpha,)
                  if args.fixed_logodds_alpha is not None else (0.1, 0.25, 0.5, 0.75, 1.0))
        candidates = []
        cache = {}
        for strength in strengths:
            prior_valid, support_valid = pair_edit_posterior(train_frame, valid_frame, strength)
            prior_test, support_test = pair_edit_posterior(train_frame, test_frame, strength)
            cache[strength] = (prior_valid, support_valid, prior_test, support_test)
            valid_correction = (np.log(np.clip(prior_valid, 1e-6, 1 - 1e-6)
                                       / np.clip(1.0 - prior_valid, 1e-6, 1.0)) - base_logodds)
            valid_direct_logit = np.log(direct_valid / (1.0 - direct_valid))
            for alpha in alphas:
                gate = (support_valid / (support_valid + strength)) ** args.logodds_gate_power
                score = 1.0 / (1.0 + np.exp(-(valid_direct_logit + alpha * gate * valid_correction)))
                candidates.append((average_precision_score(y[valid_idx], score),
                                   alpha, strength, score))
        best_ap = max(item[0] for item in candidates)
        eligible = [item for item in candidates
                    if item[0] >= best_ap * (1.0 - args.logodds_ap_tolerance)]
        _, alpha, strength, fusion_valid = min(
            eligible, key=lambda item: (item[1], -item[0], item[2]))
        prior_valid, support_valid, prior_test, support_test = cache[strength]
        test_correction = (np.log(np.clip(prior_test, 1e-6, 1 - 1e-6)
                                  / np.clip(1.0 - prior_test, 1e-6, 1.0)) - base_logodds)
        test_direct_logit = np.log(direct_test / (1.0 - direct_test))
        test_gate = (support_test / (support_test + strength)) ** args.logodds_gate_power
        fusion_test = 1.0 / (1.0 + np.exp(-(test_direct_logit + alpha * test_gate * test_correction)))
        threshold, valid_f1 = tuned_threshold(
            y[valid_idx], fusion_valid, args.candidate_threshold_beta)
        row = evaluate("pair_edit_logodds", y[test_idx], fusion_test, threshold)
        row["selected_logodds_alpha"] = float(alpha)
        row["selected_prior_strength"] = float(strength)
        row["logodds_gate_power"] = float(args.logodds_gate_power)
        row["validation_f1_at_selected_threshold"] = valid_f1
        row["validation_threshold_beta"] = args.candidate_threshold_beta
        row["test_supported_fraction"] = float((support_test > 0).mean())
        outputs.append(row)
        prediction_table["pair_edit_logodds"] = fusion_test

        if args.enable_quantile_threshold:
            selected_fraction = float((fusion_valid >= threshold).mean())
            quantile_threshold = matched_fraction_threshold(fusion_test, selected_fraction)
            row = evaluate("pair_edit_logodds_quantile", y[test_idx],
                           fusion_test, quantile_threshold)
            row["selected_logodds_alpha"] = float(alpha)
            row["selected_prior_strength"] = float(strength)
            row["logodds_gate_power"] = float(args.logodds_gate_power)
            row["validation_selected_fraction"] = selected_fraction
            row["test_supported_fraction"] = float((support_test > 0).mean())
            outputs.append(row)

        if args.enable_logodds_calibration:
            calibrated_valid, calibrated_test, slope, intercept = platt_calibrate(
                fusion_valid, y[valid_idx], fusion_test)
            calibrated_threshold, calibrated_valid_f1 = tuned_threshold(
                y[valid_idx], calibrated_valid, args.candidate_threshold_beta)
            row = evaluate("pair_edit_logodds_calibrated", y[test_idx],
                           calibrated_test, calibrated_threshold)
            row["selected_logodds_alpha"] = float(alpha)
            row["selected_prior_strength"] = float(strength)
            row["logodds_gate_power"] = float(args.logodds_gate_power)
            row["calibration_slope"] = slope
            row["calibration_intercept"] = intercept
            row["validation_f1_at_selected_threshold"] = calibrated_valid_f1
            row["validation_threshold_beta"] = args.candidate_threshold_beta
            row["test_supported_fraction"] = float((support_test > 0).mean())
            outputs.append(row)
            prediction_table["pair_edit_logodds_calibrated"] = calibrated_test

    if args.enable_hierarchical_pair_edit_logodds:
        train_frame = pairs.iloc[train_idx]
        valid_frame = pairs.iloc[valid_idx]
        test_frame = pairs.iloc[test_idx]
        direct_valid = np.clip(validation_scores["direct_symmetric_full"], 1e-6, 1 - 1e-6)
        direct_test = np.clip(test_scores["direct_symmetric_full"], 1e-6, 1 - 1e-6)
        global_rate = float(y[train_idx].mean())
        base_logodds = np.log(global_rate / max(1.0 - global_rate, 1e-12))
        exact_strength = (args.fixed_logodds_prior_strength
                          if args.fixed_logodds_prior_strength is not None else 1.0)
        alphas = ((args.fixed_logodds_alpha,)
                  if args.fixed_logodds_alpha is not None else (0.1, 0.25, 0.5))
        family_strengths = ((args.fixed_hierarchical_family_strength,)
                            if args.fixed_hierarchical_family_strength is not None
                            else (1.0, 5.0, 20.0))
        edit_strengths = ((args.fixed_hierarchical_edit_strength,)
                          if args.fixed_hierarchical_edit_strength is not None
                          else (5.0, 20.0, 100.0))
        valid_direct_logit = np.log(direct_valid / (1.0 - direct_valid))
        candidates = []
        cache = {}
        for family_strength in family_strengths:
            for edit_strength in edit_strengths:
                prior_valid, support_valid = hierarchical_pair_edit_posterior(
                    train_frame, valid_frame, exact_strength, family_strength, edit_strength)
                prior_test, support_test = hierarchical_pair_edit_posterior(
                    train_frame, test_frame, exact_strength, family_strength, edit_strength)
                cache[(family_strength, edit_strength)] = (
                    prior_valid, support_valid, prior_test, support_test)
                correction = (np.log(np.clip(prior_valid, 1e-6, 1 - 1e-6)
                                     / np.clip(1.0 - prior_valid, 1e-6, 1.0)) - base_logodds)
                gate = support_valid / (support_valid + exact_strength)
                for alpha in alphas:
                    score = 1.0 / (1.0 + np.exp(-(valid_direct_logit + alpha * gate * correction)))
                    candidates.append((average_precision_score(y[valid_idx], score),
                                       alpha, family_strength, edit_strength, score))
        _, alpha, family_strength, edit_strength, fusion_valid = max(
            candidates, key=lambda item: (item[0], -item[1], item[2], item[3]))
        _, _, prior_test, support_test = cache[(family_strength, edit_strength)]
        test_correction = (np.log(np.clip(prior_test, 1e-6, 1 - 1e-6)
                                  / np.clip(1.0 - prior_test, 1e-6, 1.0)) - base_logodds)
        test_direct_logit = np.log(direct_test / (1.0 - direct_test))
        test_gate = support_test / (support_test + exact_strength)
        fusion_test = 1.0 / (1.0 + np.exp(-(test_direct_logit + alpha * test_gate * test_correction)))
        threshold, valid_f1 = tuned_threshold(y[valid_idx], fusion_valid,
                                              args.candidate_threshold_beta)
        row = evaluate("hierarchical_pair_edit_logodds", y[test_idx], fusion_test, threshold)
        row["selected_logodds_alpha"] = float(alpha)
        row["selected_prior_strength"] = float(exact_strength)
        row["selected_family_strength"] = float(family_strength)
        row["selected_edit_strength"] = float(edit_strength)
        row["validation_f1_at_selected_threshold"] = valid_f1
        row["test_supported_fraction"] = float((support_test > 0).mean())
        outputs.append(row)
        prediction_table["hierarchical_pair_edit_logodds"] = fusion_test

    if args.enable_cascade:
        sign = pairs.sign_reversal.astype(np.int8).to_numpy()
        sign_ratio = float((sign[train_idx] == 0).sum() / (sign[train_idx] == 1).sum())
        sign_model, sign_scale = fit_classifier(
            x_full, sign, train_idx, valid_idx, args.seed, args.cpus,
            (1.0, sign_ratio ** 0.5),
        )
        conditional_train = train_idx[sign[train_idx] == 1]
        conditional_valid = valid_idx[sign[valid_idx] == 1]
        conditional_ratio = float((y[conditional_train] == 0).sum()
                                  / (y[conditional_train] == 1).sum())
        strength_model, strength_scale = fit_classifier(
            x_full, y, conditional_train, conditional_valid, args.seed, args.cpus,
            (1.0, conditional_ratio ** 0.5, conditional_ratio),
        )
        cascade_valid = (sign_model.predict_proba(x_full[valid_idx])[:, 1]
                         * strength_model.predict_proba(x_full[valid_idx])[:, 1])
        cascade_test = (sign_model.predict_proba(x_full[test_idx])[:, 1]
                        * strength_model.predict_proba(x_full[test_idx])[:, 1])
        threshold, valid_f1 = tuned_threshold(y[valid_idx], cascade_valid)
        row = evaluate("cascade_sign_then_strength", y[test_idx], cascade_test, threshold)
        row["selected_sign_scale_pos_weight"] = sign_scale
        row["selected_strength_scale_pos_weight"] = strength_scale
        row["validation_f1_at_selected_threshold"] = valid_f1
        outputs.append(row)
        prediction_table["cascade_sign_then_strength"] = cascade_test

        blend_candidates = []
        direct_valid = validation_scores["direct_symmetric_full"]
        direct_test = test_scores["direct_symmetric_full"]
        for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
            score = alpha * direct_valid + (1.0 - alpha) * cascade_valid
            blend_candidates.append((average_precision_score(y[valid_idx], score), alpha, score))
        _, alpha, blend_valid = max(blend_candidates, key=lambda item: item[0])
        blend_test = alpha * direct_test + (1.0 - alpha) * cascade_test
        threshold, valid_f1 = tuned_threshold(y[valid_idx], blend_valid)
        row = evaluate("curriculum_blend", y[test_idx], blend_test, threshold)
        row["selected_direct_weight"] = alpha
        row["validation_f1_at_selected_threshold"] = valid_f1
        outputs.append(row)
        prediction_table["curriculum_blend"] = blend_test

    if args.regression_predictions is not None:
        reg = pd.read_parquet(args.regression_predictions)
        reg["document_key"] = reg.document_id.astype(str)
        lookup = reg.set_index(["chem_key", "endpoint", "document_key", "target_id"])
        doc = pairs.iloc[test_idx].common_document_id.astype(str)
        key_a = pd.MultiIndex.from_arrays([pairs.iloc[test_idx].chem_key, pairs.iloc[test_idx].endpoint,
                                           doc, pairs.iloc[test_idx].target_a])
        key_b = pd.MultiIndex.from_arrays([pairs.iloc[test_idx].chem_key, pairs.iloc[test_idx].endpoint,
                                           doc, pairs.iloc[test_idx].target_b])
        for column in ("lightgbm_chemistry", "lightgbm_full"):
            eta_a = lookup[column].reindex(key_a).to_numpy()
            eta_b = lookup[column].reindex(key_b).to_numpy()
            valid = np.isfinite(eta_a) & np.isfinite(eta_b)
            if valid.sum() != len(test_idx):
                print(f"warning: {column} regression join coverage {valid.sum()}/{len(test_idx)}")
                continue
            score = -eta_a * eta_b
            hard = ((eta_a * eta_b < 0) & (np.minimum(np.abs(eta_a), np.abs(eta_b)) >= 0.5)).astype(float)
            row = evaluate(f"regression_{column}", y[test_idx], score, 0.25)
            row["hard_event_f1"] = evaluate("hard", y[test_idx], hard, 0.5)["f1"]
            outputs.append(row)
            prediction_table[f"regression_score_{column}"] = score

    metrics = pd.DataFrame(outputs).sort_values("average_precision", ascending=False)
    metrics.to_csv(out / "metrics.csv", index=False)
    prediction_table.to_parquet(out / "predictions.parquet", index=False)
    witness = {
        "fold": args.fold,
        "protocol": args.protocol,
        "seed": args.seed,
        "train_rows": len(train_idx),
        "validation_rows": len(valid_idx),
        "test_rows": len(test_idx),
        "train_positives": int(y[train_idx].sum()),
        "validation_positives": int(y[valid_idx].sum()),
        "test_positives": int(y[test_idx].sum()),
        "noise_threshold_source_rows": int(len(noise_train)),
        "noise_quantile": float(args.noise_quantile),
        "training_only_noise_threshold": {
            str(k): float(v) for k, v in noise_threshold.items()},
        "chemistry_features": list(x_chem.shape),
        "full_features": list(x_full.shape),
        "best_model": str(metrics.iloc[0].model),
    }
    (out / "witness.json").write_text(json.dumps(witness, indent=2, sort_keys=True) + "\n")
    print(json.dumps(witness, indent=2, sort_keys=True))
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
