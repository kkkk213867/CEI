#!/usr/bin/env python3
"""Leakage-audited GraphCliff regression and direct-event baselines for CEI."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import sparse
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torch_geometric.nn import SAGPooling, SAGEConv
from torch_geometric.nn import global_max_pool as gmp, global_mean_pool as gap


SMILES = ("m00_smiles", "m10_smiles", "m01_smiles", "m11_smiles")
ACTIVITY = ("y00", "y10", "y01", "y11")
PAIR_KEYS = ["chem_key", "endpoint", "common_document_id", "target_a", "target_b"]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def top_enrichment(y: np.ndarray, score: np.ndarray, fraction: float = 0.01) -> float:
    count = max(1, int(np.ceil(len(y) * fraction)))
    base = float(y.mean())
    return float(y[np.argsort(-score, kind="mergesort")[:count]].mean() / base) if base else np.nan


def metrics(y: np.ndarray, score: np.ndarray, name: str) -> dict:
    return {
        "model": name, "average_precision": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "enrichment_top_1pct": top_enrichment(y, score),
    }


def split_masks(panel: pd.DataFrame, pairs: pd.DataFrame, protocol: str, fold: int,
                documents: Path | None, train_year_max: int, valid_year_max: int):
    valid_fold = (fold + 1) % 5
    if protocol == "chemistry":
        panel_train = ~panel.fold_chemistry.isin([fold, valid_fold]).to_numpy()
        panel_valid = panel.fold_chemistry.eq(valid_fold).to_numpy()
        panel_test = panel.fold_chemistry.eq(fold).to_numpy()
        fold_by_chem = panel.drop_duplicates("chem_key").set_index("chem_key").fold_chemistry
        pair_fold = pairs.chem_key.map(fold_by_chem)
        pair_train = ~pair_fold.isin([fold, valid_fold]).to_numpy()
        pair_valid = pair_fold.eq(valid_fold).to_numpy()
        pair_test = pair_fold.eq(fold).to_numpy()
        year_by_doc = None
    else:
        if documents is None:
            raise ValueError("temporal protocol requires document metadata")
        docs = pd.read_parquet(documents, columns=["doc_id", "publication_year"])
        year_by_doc = pd.Series(docs.publication_year.to_numpy(), index=docs.doc_id.astype(str))
        panel_year = panel.document_id.astype(str).map(year_by_doc)
        panel_train = panel_year.le(train_year_max).fillna(False).to_numpy()
        train_chem = set(panel.loc[panel_train, "chem_key"])
        panel_valid = (panel_year.gt(train_year_max) & panel_year.le(valid_year_max)
                       & ~panel.chem_key.isin(train_chem)).fillna(False).to_numpy()
        seen = train_chem | set(panel.loc[panel_valid, "chem_key"])
        panel_test = (panel_year.gt(valid_year_max)
                      & ~panel.chem_key.isin(seen)).fillna(False).to_numpy()
        pair_year = pairs.common_document_id.astype(str).map(year_by_doc)
        pair_train = pair_year.le(train_year_max).fillna(False).to_numpy()
        train_pair_chem = set(pairs.loc[pair_train, "chem_key"])
        pair_valid = (pair_year.gt(train_year_max) & pair_year.le(valid_year_max)
                      & ~pairs.chem_key.isin(train_pair_chem)).fillna(False).to_numpy()
        seen_pair = train_pair_chem | set(pairs.loc[pair_valid, "chem_key"])
        pair_test = (pair_year.gt(valid_year_max)
                     & ~pairs.chem_key.isin(seen_pair)).fillna(False).to_numpy()
    return (panel_train, panel_valid, panel_test,
            pair_train, pair_valid, pair_test, year_by_doc)


def event_labels(panel: pd.DataFrame, pairs: pd.DataFrame, noise_path: Path,
                 protocol: str, fold: int, year_by_doc: pd.Series | None,
                 train_year_max: int, quantile: float) -> tuple[np.ndarray, dict]:
    valid_fold = (fold + 1) % 5
    chem = panel.drop_duplicates("chem_key").set_index("chem_key")
    noise = pd.read_csv(noise_path)
    if protocol == "chemistry":
        noise_fold = noise.chem_key.map(chem.fold_chemistry)
        mask = ~noise_fold.isin([fold, valid_fold])
    else:
        assert year_by_doc is not None
        chemistry_year = chem.document_id.astype(str).map(year_by_doc)
        noise_year = noise.chem_key.map(pd.Series(chemistry_year.to_numpy(), index=chem.index))
        mask = noise_year.le(train_year_max)
    threshold = noise.loc[mask.fillna(False)].groupby(
        "endpoint", observed=True).abs_delta_eta.quantile(quantile)
    row_threshold = pairs.endpoint.map(threshold)
    if row_threshold.isna().any():
        raise ValueError("missing endpoint noise threshold")
    y = (pairs.sign_reversal.astype(bool)
         & pairs[["eta_a", "eta_b"]].abs().min(axis=1).ge(0.5)
         & pairs.abs_delta_eta.gt(row_threshold)).to_numpy(dtype=np.int8)
    return y, {str(k): float(v) for k, v in threshold.items()}


def activity_frame(panel: pd.DataFrame, enriched_path: Path) -> pd.DataFrame:
    columns = ["chem_key", "endpoint", "target_id", "assay_chembl_id",
               "orientation_factor", *ACTIVITY]
    enriched = pd.read_parquet(enriched_path, columns=columns)
    keys = ["chem_key", "endpoint", "target_id", "assay_chembl_id"]
    result = panel.merge(enriched, on=keys, how="left", validate="one_to_one")
    if result[list(ACTIVITY)].isna().any(axis=None):
        raise ValueError("activity join failed")
    return result


def explode_activity(frame: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for smiles, activity in zip(SMILES, ACTIVITY):
        parts.append(frame[[smiles, "target_id", "endpoint", activity]].rename(
            columns={smiles: "smiles", activity: "activity"}))
    observations = pd.concat(parts, ignore_index=True)
    return observations.groupby(["smiles", "target_id", "endpoint"], observed=True,
                                as_index=False).activity.median()


class ActivityDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, graphs: dict, target_vectors: dict,
                 endpoint_index: dict[str, int], mean: float, std: float):
        self.frame = frame.reset_index(drop=True)
        self.graphs = graphs
        self.target_vectors = target_vectors
        self.endpoint_index = endpoint_index
        self.mean, self.std = mean, std

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        return (self.graphs[row.smiles], self.target_vectors[row.target_id],
                self.endpoint_index[str(row.endpoint)],
                np.float32((row.activity - self.mean) / self.std))


def collate_activity(batch):
    graphs, targets, endpoints, labels = zip(*batch)
    xs, edges, attrs, batch_index = [], [], [], []
    offset = 0
    for graph_index, graph in enumerate(graphs):
        xs.append(graph.x)
        edges.append(graph.edge_index + offset)
        attrs.append(graph.edge_attr)
        batch_index.append(torch.full((graph.x.size(0),), graph_index, dtype=torch.long))
        offset += graph.x.size(0)
    return {
        "x": torch.cat(xs), "edge_index": torch.cat(edges, dim=1),
        "edge_attr": torch.cat(attrs), "batch": torch.cat(batch_index),
        "target": torch.tensor(np.stack(targets), dtype=torch.float32),
        "endpoint": torch.tensor(endpoints, dtype=torch.long),
        "y": torch.tensor(labels, dtype=torch.float32).view(-1, 1),
    }


class ConditionalGraphCliff(nn.Module):
    def __init__(self, atom_encoder, graph_encoder, target_dim: int,
                 hidden: int, edge_dim: int, dropout: float):
        super().__init__()
        self.atom_encoder = atom_encoder
        self.encoder = graph_encoder
        self.sagpool = SAGPooling(hidden, ratio=0.8, GNN=SAGEConv)
        self.target_projection = nn.Sequential(
            nn.Linear(target_dim, 64), nn.LayerNorm(64), nn.ReLU(), nn.Dropout(dropout))
        self.endpoint_embedding = nn.Embedding(2, 8)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden + 64 + 8, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden, 1))
        self.edge_dim = edge_dim

    def encode(self, x, edge_index, edge_attr, batch):
        x = self.encoder(self.atom_encoder(x), edge_index, edge_attr)
        x, edge_index, _, batch, _, _ = self.sagpool(x, edge_index, edge_attr, batch)
        return torch.cat([gmp(x, batch), gap(x, batch)], dim=1)

    def forward(self, x, edge_index, edge_attr, batch, target, endpoint):
        graph = self.encode(x, edge_index, edge_attr, batch)
        return self.head(torch.cat([
            graph, self.target_projection(target), self.endpoint_embedding(endpoint)], dim=1))


def move(batch: dict, device: torch.device) -> dict:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


@torch.no_grad()
def regression_eval(model, loader, device) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    ys, preds = [], []
    for batch in loader:
        batch = move(batch, device)
        pred = model(batch["x"], batch["edge_index"], batch["edge_attr"], batch["batch"],
                     batch["target"], batch["endpoint"])
        ys.append(batch["y"].cpu().numpy().ravel())
        preds.append(pred.cpu().numpy().ravel())
    y, pred = np.concatenate(ys), np.concatenate(preds)
    return y, pred, float(np.sqrt(np.mean(np.square(y - pred))))


def train_regressor(model, train_loader, valid_loader, device, output: Path,
                    epochs: int, patience: int, learning_rate: float,
                    fault_after_epochs: int | None) -> tuple[nn.Module, list[dict]]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    last_path, best_path = output / "graphcliff_last.pt", output / "graphcliff_best.pt"
    start, best_rmse, wait, history = 0, np.inf, 0, []
    if last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start, best_rmse, wait, history = (state["epoch"] + 1, state["best_rmse"],
                                            state["wait"], state["history"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    for epoch in range(start, epochs):
        model.train()
        losses = []
        for batch in train_loader:
            batch = move(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                pred = model(batch["x"], batch["edge_index"], batch["edge_attr"],
                             batch["batch"], batch["target"], batch["endpoint"])
                loss = nn.functional.mse_loss(pred, batch["y"])
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
        _, _, valid_rmse = regression_eval(model, valid_loader, device)
        history.append({"epoch": epoch, "train_mse": float(np.mean(losses)),
                        "valid_rmse_normalized": valid_rmse})
        if valid_rmse < best_rmse - 1e-4:
            best_rmse, wait = valid_rmse, 0
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "valid_rmse": valid_rmse}, best_path)
        else:
            wait += 1
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "epoch": epoch, "best_rmse": best_rmse, "wait": wait,
                    "history": history}, last_path)
        print(json.dumps(history[-1]), flush=True)
        if fault_after_epochs is not None and epoch + 1 >= fault_after_epochs:
            raise RuntimeError("intentional fault after durable GraphCliff checkpoint")
        if wait >= patience:
            break
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=False)["model"])
    return model, history


@torch.no_grad()
def encode_smiles(model, graphs: dict, device: torch.device, batch_size: int) -> dict[str, np.ndarray]:
    class GraphDataset(Dataset):
        def __init__(self, values): self.values = values
        def __len__(self): return len(self.values)
        def __getitem__(self, index): return self.values[index], graphs[self.values[index]]
    def collate(items):
        names, values = zip(*items)
        dummy = [(graph, np.zeros(1, np.float32), 0, np.float32(0)) for graph in values]
        packed = collate_activity(dummy)
        return names, packed
    loader = DataLoader(GraphDataset(sorted(graphs)), batch_size=batch_size, shuffle=False,
                        num_workers=0, collate_fn=collate)
    result = {}
    model.eval()
    for names, batch in loader:
        batch = move(batch, device)
        embedding = model.encode(batch["x"], batch["edge_index"], batch["edge_attr"],
                                 batch["batch"]).float().cpu().numpy()
        result.update(zip(names, embedding))
    return result


def invariant_cycle(a, b, c, d):
    return np.concatenate([
        np.abs(a + d - b - c), a * d + b * c,
        0.25 * (a * b + a * c + b * d + c * d),
        0.5 * (np.abs(a - d) + np.abs(b - c)),
        0.25 * (np.abs(a - b) + np.abs(a - c) + np.abs(b - d) + np.abs(c - d)),
    ]).astype(np.float32)


class ArrayDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, indices: np.ndarray):
        self.x, self.y, self.indices = x, y, indices
    def __len__(self): return len(self.indices)
    def __getitem__(self, index):
        row = self.indices[index]
        return torch.from_numpy(self.x[row]), torch.tensor(self.y[row], dtype=torch.float32)


class DirectHead(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, 512), nn.LayerNorm(512), nn.ReLU(),
                                 nn.Dropout(0.2), nn.Linear(512, 128), nn.ReLU(),
                                 nn.Dropout(0.1), nn.Linear(128, 1))
    def forward(self, x): return self.net(x).squeeze(1)


@torch.no_grad()
def direct_predict(model, x, indices, device, batch_size):
    model.eval(); values = []
    dummy = np.zeros(len(x), dtype=np.int8)
    loader = DataLoader(ArrayDataset(x, dummy, indices), batch_size=batch_size,
                        shuffle=False, num_workers=0)
    for batch, _ in loader:
        values.append(torch.sigmoid(model(batch.to(device))).cpu().numpy())
    return np.concatenate(values)


def train_direct(x, y, train_idx, valid_idx, device, output, epochs, batch_size):
    model = DirectHead(x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    positive_weight = float(np.sqrt((y[train_idx] == 0).sum() / (y[train_idx] == 1).sum()))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(positive_weight, device=device))
    generator = torch.Generator().manual_seed(1729)
    loader = DataLoader(ArrayDataset(x, y, train_idx), batch_size=batch_size, shuffle=True,
                        generator=generator, num_workers=0, pin_memory=device.type == "cuda")
    best_ap, wait, history = -np.inf, 0, []
    best_path = output / "direct_best.pt"
    for epoch in range(epochs):
        model.train(); losses = []
        for batch, label in loader:
            batch, label = batch.to(device), label.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch), label)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); losses.append(float(loss.detach().cpu()))
        score = direct_predict(model, x, valid_idx, device, batch_size * 2)
        ap = float(average_precision_score(y[valid_idx], score))
        history.append({"epoch": epoch, "train_bce": float(np.mean(losses)), "valid_ap": ap})
        if ap > best_ap + 1e-5:
            best_ap, wait = ap, 0
            torch.save({"model": model.state_dict(), "valid_ap": ap}, best_path)
        else: wait += 1
        if wait >= 5: break
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=False)["model"])
    return model, history


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--same-target-noise", type=Path, required=True)
    parser.add_argument("--enriched-cycles", type=Path, required=True)
    parser.add_argument("--target-features", type=Path, required=True)
    parser.add_argument("--target-feature-row-ids", type=Path, required=True)
    parser.add_argument("--document-metadata", type=Path)
    parser.add_argument("--protocol", choices=("chemistry", "temporal"), default="chemistry")
    parser.add_argument("--fold", type=int, default=0, choices=range(5))
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--train-year-max", type=int, default=2019)
    parser.add_argument("--valid-year-max", type=int, default=2021)
    parser.add_argument("--noise-quantile", type=float, default=0.99)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--direct-batch-size", type=int, default=2048)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--fault-after-epochs", type=int)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()

    root, output = args.repo_root.resolve(), args.output_dir.resolve()
    if output != root and root not in output.parents:
        raise SystemExit("output escapes repository")
    output.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)

    panel_columns = ["row_id", "chem_key", "endpoint", "document_id", "target_id",
                     "assay_chembl_id", "fold_chemistry", *SMILES]
    panel = pd.read_parquet(args.panel, columns=panel_columns).reset_index(drop=True)
    pairs = pd.read_parquet(args.pairs).copy()
    masks = split_masks(panel, pairs, args.protocol, args.fold, args.document_metadata,
                        args.train_year_max, args.valid_year_max)
    panel_train, panel_valid, panel_test, pair_train, pair_valid, pair_test, years = masks
    y, thresholds = event_labels(panel, pairs, args.same_target_noise, args.protocol,
                                 args.fold, years, args.train_year_max, args.noise_quantile)
    train_idx, valid_idx, test_idx = map(np.flatnonzero, (pair_train, pair_valid, pair_test))
    if min(y[train_idx].sum(), y[valid_idx].sum(), y[test_idx].sum()) == 0:
        raise ValueError("event split has no positives")

    activity_panel = activity_frame(panel, args.enriched_cycles)
    train_activity = explode_activity(activity_panel.loc[panel_train])
    valid_activity = explode_activity(activity_panel.loc[panel_valid])
    if args.audit_only:
        audit = {
            "status": "audit_ok", "protocol": args.protocol, "fold": args.fold,
            "seed": args.seed, "released_pretrained_weights_used": False,
            "panel_rows": len(panel), "unique_chemistries": int(panel.chem_key.nunique()),
            "unique_molecules": int(pd.unique(panel[list(SMILES)].to_numpy().ravel()).size),
            "train_activity_observations": len(train_activity),
            "valid_activity_observations": len(valid_activity),
            "train_pairs": len(train_idx), "valid_pairs": len(valid_idx),
            "test_pairs": len(test_idx), "test_positives": int(y[test_idx].sum()),
            "training_only_thresholds": thresholds,
        }
        (output / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
        print(json.dumps(audit, indent=2, sort_keys=True))
        return
    if not torch.cuda.is_available():
        raise SystemExit("GraphCliff baseline requires an audited CUDA device")
    device = torch.device("cuda")

    official = root / "third_party/GraphCliff"
    sys.path.insert(0, str(official))
    from dataset_utils import smiles_to_graph
    from model import AtomEncoder, GraphCliffEncoder

    activity_mean = float(train_activity.activity.mean())
    activity_std = float(train_activity.activity.std())
    all_smiles = pd.unique(panel[list(SMILES)].to_numpy().ravel())
    graphs = {value: smiles_to_graph(value, 0.0) for value in all_smiles}
    example = next(iter(graphs.values()))

    row_ids = np.load(args.target_feature_row_ids).astype(str)
    if not np.array_equal(row_ids, panel.row_id.astype(str).to_numpy()):
        raise ValueError("target feature row order mismatch")
    target_matrix = sparse.load_npz(args.target_features).tocsr()
    first_target = panel.reset_index().drop_duplicates("target_id").set_index("target_id")["index"]
    target_vectors = {target: target_matrix[index].toarray().ravel().astype(np.float32)
                      for target, index in first_target.items()}
    endpoint_index = {name: index for index, name in enumerate(sorted(panel.endpoint.unique()))}

    train_dataset = ActivityDataset(train_activity, graphs, target_vectors, endpoint_index,
                                    activity_mean, activity_std)
    valid_dataset = ActivityDataset(valid_activity, graphs, target_vectors, endpoint_index,
                                    activity_mean, activity_std)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              generator=generator, num_workers=args.workers,
                              collate_fn=collate_activity, pin_memory=True,
                              persistent_workers=args.workers > 0)
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size * 2, shuffle=False,
                              num_workers=args.workers, collate_fn=collate_activity,
                              pin_memory=True, persistent_workers=args.workers > 0)
    model = ConditionalGraphCliff(
        AtomEncoder(example.x.shape[1], args.hidden, 0.1),
        GraphCliffEncoder(args.hidden, example.edge_attr.shape[1], args.layers,
                          groups=4, mid_K=3, dropout=0.1),
        target_matrix.shape[1], args.hidden, example.edge_attr.shape[1], 0.1).to(device)
    model, regression_history = train_regressor(
        model, train_loader, valid_loader, device, output, args.epochs, args.patience,
        3e-4, args.fault_after_epochs)

    embeddings = encode_smiles(model, graphs, device, args.batch_size * 2)
    chemistry = activity_panel.drop_duplicates("chem_key").set_index("chem_key")
    cycle_features = {key: invariant_cycle(*(embeddings[row[value]] for value in SMILES))
                      for key, row in chemistry.iterrows()}
    cycle_matrix = np.stack([cycle_features[key] for key in pairs.chem_key])
    target_a = np.stack([target_vectors[value] for value in pairs.target_a])
    target_b = np.stack([target_vectors[value] for value in pairs.target_b])
    endpoint_onehot = np.zeros((len(pairs), len(endpoint_index)), dtype=np.float32)
    endpoint_onehot[np.arange(len(pairs)),
                    pairs.endpoint.map(endpoint_index).to_numpy(dtype=np.int64)] = 1
    direct_x = np.concatenate([cycle_matrix, 0.5 * (target_a + target_b),
                               np.abs(target_a - target_b), target_a * target_b,
                               endpoint_onehot], axis=1).astype(np.float32)
    direct_model, direct_history = train_direct(
        direct_x, y, train_idx, valid_idx, device, output, 30, args.direct_batch_size)
    direct_score = direct_predict(direct_model, direct_x, test_idx, device,
                                  args.direct_batch_size * 2)

    # Predict each test panel row's four activities with the same fold-local model.
    test_panel = activity_panel.loc[panel_test].copy()
    test_obs_parts = []
    for corner, smiles in enumerate(SMILES):
        part = test_panel[["chem_key", "endpoint", "document_id", "target_id",
                           "orientation_factor", smiles]].copy()
        part = part.rename(columns={smiles: "smiles"})
        part["corner"] = corner
        test_obs_parts.append(part)
    test_obs = pd.concat(test_obs_parts, ignore_index=True)
    dummy = test_obs.assign(activity=0.0)[["smiles", "target_id", "endpoint", "activity"]]
    test_loader = DataLoader(ActivityDataset(dummy, graphs, target_vectors, endpoint_index,
                                             activity_mean, activity_std),
                             batch_size=args.batch_size * 2, shuffle=False, num_workers=0,
                             collate_fn=collate_activity)
    _, normalized_prediction, _ = regression_eval(model, test_loader, device)
    test_obs["activity_prediction"] = normalized_prediction * activity_std + activity_mean
    pivot = test_obs.pivot_table(
        index=["chem_key", "endpoint", "document_id", "target_id", "orientation_factor"],
        columns="corner", values="activity_prediction", aggfunc="mean").reset_index()
    pivot["eta_prediction"] = pivot.orientation_factor * (pivot[0] + pivot[3] - pivot[1] - pivot[2])
    pivot["document_id"] = pivot.document_id.astype(str)
    eta_map = pivot.set_index(
        ["chem_key", "endpoint", "document_id", "target_id"]).eta_prediction
    test_pairs = pairs.iloc[test_idx]
    eta_a = np.array([eta_map.loc[(row.chem_key, row.endpoint,
                                   str(row.common_document_id), row.target_a)]
                      for row in test_pairs.itertuples()], dtype=float)
    eta_b = np.array([eta_map.loc[(row.chem_key, row.endpoint,
                                   str(row.common_document_id), row.target_b)]
                      for row in test_pairs.itertuples()], dtype=float)
    regression_score = -eta_a * eta_b

    prediction = test_pairs[PAIR_KEYS].copy()
    prediction["label"] = y[test_idx]
    prediction["graphcliff_regression"] = regression_score
    prediction["graphcliff_direct"] = direct_score
    prediction["eta_a_prediction"] = eta_a
    prediction["eta_b_prediction"] = eta_b
    prediction.to_parquet(output / "predictions.parquet", index=False)
    table = pd.DataFrame([
        metrics(y[test_idx], regression_score, "GraphCliff-Regression"),
        metrics(y[test_idx], direct_score, "GraphCliff-Direct")])
    table.to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(regression_history).to_csv(output / "regression_history.csv", index=False)
    pd.DataFrame(direct_history).to_csv(output / "direct_history.csv", index=False)
    witness = {
        "status": "complete", "official_graphcliff_commit": "d18857db0303346c0be715a56febf71da1768592",
        "released_pretrained_weights_used": False, "protocol": args.protocol,
        "fold": args.fold, "seed": args.seed, "noise_quantile": args.noise_quantile,
        "training_only_thresholds": thresholds, "train_pairs": len(train_idx),
        "valid_pairs": len(valid_idx), "test_pairs": len(test_idx),
        "train_activity_observations": len(train_activity),
        "valid_activity_observations": len(valid_activity),
        "graphcliff_embedding_width": int(next(iter(embeddings.values())).shape[0]),
        "direct_feature_width": int(direct_x.shape[1]),
        "hidden_size": args.hidden, "batch_size": args.batch_size,
        "maximum_epochs": args.epochs, "early_stopping_patience": args.patience,
        "metrics": table.to_dict("records"),
    }
    (output / "witness.json").write_text(json.dumps(witness, indent=2, sort_keys=True) + "\n")
    print(json.dumps(witness, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
