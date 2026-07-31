import copy

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from torch import nn

from retrieval_router.config import POSITIVE_THRESHOLD, ROUTER_SEEDS
from retrieval_router.features import prepare_fold


class Router(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, values):
        return self.layers(values).squeeze(1)


def inner_split(rows, indices):
    groups = sorted({rows[index]["group_id"] for index in indices})
    rng = np.random.default_rng(42)
    rng.shuffle(groups)
    validation_groups = set(groups[: max(1, round(0.15 * len(groups)))])
    train = []
    validation = []
    for position, index in enumerate(indices):
        if rows[index]["group_id"] in validation_groups:
            validation.append(position)
        else:
            train.append(position)
    return np.asarray(train), np.asarray(validation)


def fit_model(train_x, train_y, validation_x, validation_y, seed, epochs=100):
    torch.manual_seed(seed)
    device = torch.device("cpu")
    model = Router(train_x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_function = nn.MSELoss()

    train_x = torch.from_numpy(train_x).float()
    train_y = torch.from_numpy(train_y).float()
    validation_x = torch.from_numpy(validation_x).float().to(device)
    validation_y = torch.from_numpy(validation_y).float().to(device)

    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    patience = 0
    for epoch in range(epochs):
        model.train()
        generator = torch.Generator().manual_seed(seed + epoch)
        order = torch.randperm(len(train_x), generator=generator)
        for start in range(0, len(order), 128):
            batch = order[start : start + 128]
            prediction = model(train_x[batch].to(device))
            loss = loss_function(prediction, train_y[batch].to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            loss = loss_function(model(validation_x), validation_y).item()
        if loss < best_loss:
            best_loss = loss
            best_state = copy.deepcopy(model.state_dict())
            patience = 0
        else:
            patience += 1
            if patience == 10:
                break
    return {name: value.cpu() for name, value in best_state.items()}


def predict(state, values):
    device = torch.device("cpu")
    model = Router(values.shape[1]).to(device)
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        tensor = torch.from_numpy(values).float().to(device)
        return model(tensor).cpu().numpy()


def prediction_metrics(target, prediction):
    positive = target > POSITIVE_THRESHOLD
    pearson = 0.0
    if np.std(target) > 0 and np.std(prediction) > 0:
        pearson = float(np.corrcoef(target, prediction)[0, 1])
    roc_auc = None
    if len(np.unique(positive)) == 2:
        roc_auc = float(roc_auc_score(positive, prediction))
    return {
        "mae": float(mean_absolute_error(target, prediction)),
        "rmse": float(root_mean_squared_error(target, prediction)),
        "r2": float(r2_score(target, prediction)),
        "pearson": pearson,
        "roc_auc": roc_auc,
        "average_precision": float(average_precision_score(positive, prediction)),
        "positive_rate": float(positive.mean()),
    }


def run_oof(rows, query_embeddings, gate, seeds=None, epochs=100):
    seeds = ROUTER_SEEDS if seeds is None else seeds
    target_name = "delta1" if gate == "gate1" else "delta2"
    target = np.asarray([row["labels"][target_name] for row in rows], dtype="float32")
    folds = sorted({row["fold"] for row in rows})
    fold_data = {
        fold: prepare_fold(rows, query_embeddings, fold, gate) for fold in folds
    }
    predictions = np.empty((len(seeds), len(rows)), dtype="float32")

    for seed_index, seed in enumerate(seeds):
        for fold in folds:
            train_indices, dev_indices, train_x, dev_x = fold_data[fold]
            inner_train, inner_validation = inner_split(rows, train_indices)
            state = fit_model(
                train_x[inner_train],
                target[train_indices][inner_train],
                train_x[inner_validation],
                target[train_indices][inner_validation],
                seed,
                epochs=epochs,
            )
            predictions[seed_index, dev_indices] = predict(state, dev_x)
            print(f"{gate} seed={seed} fold={fold} completed")

    ensemble = predictions.mean(axis=0)
    return ensemble, prediction_metrics(target, ensemble)


def action_outcome(base, advanced):
    difference = advanced - base
    return {
        "queries": len(difference),
        "gain": int((difference > POSITIVE_THRESHOLD).sum()),
        "loss": int((difference < -POSITIVE_THRESHOLD).sum()),
        "tie": int((np.abs(difference) <= POSITIVE_THRESHOLD).sum()),
        "base_mean": float(base.mean()),
        "advanced_mean": float(advanced.mean()),
        "oracle": float(np.maximum(base, advanced).mean()),
    }


def evaluate_routes(rows, gate1, gate2, costs):
    bm25 = np.asarray([row["labels"]["bm25_ndcg"] for row in rows])
    dense = np.asarray([row["labels"]["dense_ndcg"] for row in rows])
    rewrite = np.asarray([row["labels"]["rewrite_ndcg"] for row in rows])
    configs = {
        "dense_default": (0.0, None),
        "selective_rewrite": (0.0, 0.05),
        "quality_first": (0.02, 0.0),
    }
    output = {}
    for name, (threshold1, threshold2) in configs.items():
        selected = np.full(len(rows), "bm25", dtype=object)
        use_dense = gate1 > threshold1
        selected[use_dense] = "dense"
        if threshold2 is not None:
            use_rewrite = use_dense & (gate2 > threshold2)
            selected[use_rewrite] = "rewrite"

        scores = np.where(selected == "bm25", bm25, dense)
        scores = np.where(selected == "rewrite", rewrite, scores)
        rates = {
            action: float((selected == action).mean())
            for action in ["bm25", "dense", "rewrite"]
        }
        reach_dense = rates["dense"] + rates["rewrite"]
        latency = costs["bm25"] + reach_dense * costs["dense"]
        latency += rates["rewrite"] * (costs["api"] + costs["rewrite_local"])
        output[name] = {
            "threshold1": threshold1,
            "threshold2": threshold2,
            "nDCG@10": float(scores.mean()),
            "action_rates": rates,
            "estimated_mean_latency_ms": float(latency),
        }
    return output
