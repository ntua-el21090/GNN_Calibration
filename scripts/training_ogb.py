import random
import os
import csv
from datetime import datetime
import numpy as np
from typing import Tuple, Dict, Optional, Any
import json

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import TUDataset

try:
    from ogb.graphproppred import PygGraphPropPredDataset, Evaluator
except Exception:
    PygGraphPropPredDataset = None  # type: ignore
    Evaluator = None  # type: ignore
# Supported datasets (to catch typos early)
ALLOWED_DATASETS = {"MUTAG", "PROTEINS", "NCI1", "ENZYMES", "DD", "IMDB-BINARY", "ogbg-molhiv", "ogbg-ppa"}

# For OGB datasets, these values are standard.
# You may override via config keys: ogb_root, ogb_split
DEFAULT_OGB_ROOT = "../data/ogb"
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, SAGEConv, GINConv, GATConv, global_mean_pool


# 1. Configuration

CONFIG_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs", "training.txt"))

with open(CONFIG_PATH, "r") as f:
    CONFIG = json.load(f)

# 2. Seeding

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# 3. Dataset load & split


def is_ogb_dataset(name: str) -> bool:
    return str(name).lower().startswith("ogbg-")


def load_dataset_and_split(
    name: str,
    tu_root: str = "../data",
    ogb_root: str = DEFAULT_OGB_ROOT,
    seed: int = 42,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
) -> tuple[Any, list[int], list[int], list[int], Optional[Any]]:
    """Load dataset and return (dataset, train_idx, val_idx, test_idx, evaluator).

    - TU datasets: random split using `split_dataset`.
    - OGB graph property datasets: official split via `dataset.get_idx_split()` and an Evaluator.
    """
    name = str(name)
    if is_ogb_dataset(name):
        if PygGraphPropPredDataset is None or Evaluator is None:
            raise ImportError(
                "OGB is not installed. Install with: pip install ogb"
            )
        dataset = PygGraphPropPredDataset(name=name, root=ogb_root)
        split_idx = dataset.get_idx_split()
        train_idx = split_idx["train"].tolist()
        val_idx = split_idx["valid"].tolist()
        test_idx = split_idx["test"].tolist()
        evaluator = Evaluator(name=name)
        return dataset, train_idx, val_idx, test_idx, evaluator

    # TU datasets
    dataset = TUDataset(root=tu_root, name=name)
    train_idx, val_idx, test_idx = split_dataset(
        dataset,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )
    return dataset, train_idx, val_idx, test_idx, None

def split_dataset(dataset, train_ratio=0.6, val_ratio=0.2, seed=42):
    """Returns train/val/test index lists."""
    num_graphs = len(dataset)
    indices = list(range(num_graphs))
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)

    train_end = int(train_ratio * num_graphs)
    val_end = int((train_ratio + val_ratio) * num_graphs)

    train_idx = indices[:train_end]
    val_idx = indices[train_end:val_end]
    test_idx = indices[val_end:]

    return train_idx, val_idx, test_idx


def materialize_subset_with_metadata(dataset, indices):
    """Materialize a subset as a list of Data objects with persistent metadata.

    NOTE: For InMemoryDataset, `dataset[i]` returns a new Data object each time.
    So attaching attributes to a previously fetched object does NOT persist.
    We therefore create the Data objects once, attach metadata, and pass the list
    directly to the DataLoader.
    Also injects constant node features if missing.
    """
    data_list = []
    for orig_id in indices:
        g = dataset[int(orig_id)]

        # Some datasets may not provide node features (x can be None or have 0 features).
        # Provide a constant 1D feature per node so models can always run.
        if getattr(g, "x", None) is None or (hasattr(g.x, "size") and g.x.size(-1) == 0):
            g.x = torch.ones((int(g.num_nodes), 1), dtype=torch.float)

        # original dataset index as a tensor so Batch can concatenate it
        g.graph_id = torch.tensor([int(orig_id)], dtype=torch.long)

        num_nodes = int(g.num_nodes)
        num_edges = int(g.num_edges)
        avg_degree = (2.0 * num_edges / num_nodes) if num_nodes > 0 else 0.0
        density = (2.0 * num_edges / (num_nodes * (num_nodes - 1))) if num_nodes > 1 else 0.0

        g.graph_stats = torch.tensor([num_nodes, num_edges, avg_degree, density], dtype=torch.float)
        data_list.append(g)

    return data_list


# 4. GNN Models

class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, dropout=0.5):
        super().__init__()
        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(in_channels, hidden_channels))
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
        if num_layers > 1:
            self.convs.append(GCNConv(hidden_channels, hidden_channels))

        self.lin = nn.Linear(hidden_channels, out_channels)
        self.dropout = dropout

    def encode(self, x, edge_index, batch):
        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = global_mean_pool(x, batch)
        return x

    def forward(self, x, edge_index, batch, return_embedding: bool = False):
        h = self.encode(x, edge_index, batch)
        logits = self.lin(h)
        if return_embedding:
            return logits, h
        return logits


class GraphSAGE(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, dropout=0.5):
        super().__init__()
        self.convs = nn.ModuleList()
        self.convs.append(SAGEConv(in_channels, hidden_channels))
        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels))
        if num_layers > 1:
            self.convs.append(SAGEConv(hidden_channels, hidden_channels))

        self.lin = nn.Linear(hidden_channels, out_channels)
        self.dropout = dropout

    def encode(self, x, edge_index, batch):
        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = global_mean_pool(x, batch)
        return x

    def forward(self, x, edge_index, batch, return_embedding: bool = False):
        h = self.encode(x, edge_index, batch)
        logits = self.lin(h)
        if return_embedding:
            return logits, h
        return logits


# GAT model implementation
class GAT(torch.nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels,
        num_layers=2,
        dropout=0.5,
        heads: int = 8,
    ):
        super().__init__()
        self.dropout = dropout
        self.heads = heads

        self.convs = nn.ModuleList()

        # First GAT layer: in -> hidden (with multi-head attention)
        self.convs.append(
            GATConv(
                in_channels,
                hidden_channels,
                heads=heads,
                concat=True,
                dropout=dropout,
            )
        )

        # Hidden GAT layers keep feature dim = hidden_channels * heads (because concat=True)
        for _ in range(num_layers - 1):
            self.convs.append(
                GATConv(
                    hidden_channels * heads,
                    hidden_channels,
                    heads=heads,
                    concat=True,
                    dropout=dropout,
                )
            )

        self.lin = nn.Linear(hidden_channels * heads, out_channels)

    def encode(self, x, edge_index, batch):
        for conv in self.convs:
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = conv(x, edge_index)
            x = F.elu(x)
        x = global_mean_pool(x, batch)
        return x

    def forward(self, x, edge_index, batch, return_embedding: bool = False):
        h = self.encode(x, edge_index, batch)
        logits = self.lin(h)
        if return_embedding:
            return logits, h
        return logits


class GIN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, dropout=0.5):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList()

        # First layer
        nn1 = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, hidden_channels),
        )
        self.convs.append(GINConv(nn1))

        # Middle layers
        for _ in range(num_layers - 2):
            nn_k = nn.Sequential(
                nn.Linear(hidden_channels, hidden_channels),
                nn.ReLU(),
                nn.Linear(hidden_channels, hidden_channels),
            )
            self.convs.append(GINConv(nn_k))

        # Optional last GIN layer
        if num_layers > 1:
            nn_last = nn.Sequential(
                nn.Linear(hidden_channels, hidden_channels),
                nn.ReLU(),
                nn.Linear(hidden_channels, hidden_channels),
            )
            self.convs.append(GINConv(nn_last))

        self.lin = nn.Linear(hidden_channels, out_channels)

    def encode(self, x, edge_index, batch):
        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = global_mean_pool(x, batch)
        return x

    def forward(self, x, edge_index, batch, return_embedding: bool = False):
        h = self.encode(x, edge_index, batch)
        logits = self.lin(h)
        if return_embedding:
            return logits, h
        return logits
    

def build_model(model_name, 
                in_channels,
                hidden_channels,
                num_classes,
                num_layers,
                dropout,
                config: dict | None = None) -> nn.Module:
    config = config or {}
    model_name = model_name.lower()
    if model_name == "gcn":
        return GCN(in_channels,hidden_channels, num_classes, num_layers, dropout)
    elif model_name == "graphsage":
        return GraphSAGE(in_channels, hidden_channels, num_classes, num_layers, dropout)
    elif model_name == "gat":
        # default heads=8; can be overridden by providing `gat_heads` in config
        heads = int(config.get("gat_heads", 8)) if isinstance(config, dict) else 8
        return GAT(in_channels, hidden_channels, num_classes, num_layers, dropout, heads=heads)
    elif model_name == "gin":
        return GIN(in_channels, hidden_channels, num_classes, num_layers, dropout)
    else: 
        raise ValueError(f"Unknown model name: {model_name}")
    

# 5. Training and Evaluation

def train_one_epoch(model, loader, optimizer, device, task_type: str):
    model.train()
    total_loss = 0.0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        out = model(batch.x, batch.edge_index, batch.batch) #logits per graph
        loss, _, _ = compute_loss_and_outputs(out, batch.y, task_type)
        loss.backward()
        optimizer.step()
        total_loss += float(loss) * batch.num_graphs

    return total_loss/len(loader.dataset)

@torch.no_grad()
def evaluate(model, loader, device, task_type: str, evaluator: Optional[Any] = None) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0

    # For TU: accuracy
    correct = 0

    # For OGB: evaluator metric
    y_true_list = []
    y_pred_list = []

    for batch in loader:
        batch = batch.to(device)
        logits = model(batch.x, batch.edge_index, batch.batch)
        loss, probs, preds = compute_loss_and_outputs(logits, batch.y, task_type)
        total_loss += float(loss) * batch.num_graphs

        if evaluator is None:
            # TU accuracy (single-label multiclass)
            if preds.dim() > 1:
                p = preds.view(-1)
            else:
                p = preds
            y = batch.y
            if y.dim() > 1:
                y = y.view(-1)
            correct += int((p == y.long()).sum())
        else:
            # OGB metrics expect numpy arrays
            # For binary/multilabel: provide probabilities as y_pred.
            # For multiclass: provide class predictions.
            y_true_list.append(batch.y.detach().cpu())
            if ("binary" in task_type.lower()) or ("multilabel" in task_type.lower()):
                y_pred_list.append(probs.detach().cpu())
            else:
                y_pred_list.append(preds.detach().cpu())

    avg_loss = total_loss / len(loader.dataset)

    if evaluator is None:
        metric = correct / len(loader.dataset)
        return avg_loss, metric

    y_true = torch.cat(y_true_list, dim=0).numpy()
    y_pred = torch.cat(y_pred_list, dim=0).numpy()

    # Evaluator expects dict keys 'y_true' and 'y_pred'
    result = evaluator.eval({"y_true": y_true, "y_pred": y_pred})
    # Take the single metric value
    metric = float(next(iter(result.values())))
    return avg_loss, metric

@torch.no_grad()
def collect_logits_and_probs(model, loader, device, task_type: str) -> Dict[str, np.ndarray]:
    """
    Collects logits, probabilities, predictions, labels per graph.
    Returns a dict with numpy arrays.
    """
    model.eval()
    all_logits = []
    all_probs = []
    all_preds = []
    all_labels = []
    all_embeddings = []
    all_graph_ids = []
    all_graph_stats = []

    for batch in loader:
        batch = batch.to(device)
        out, emb = model(batch.x, batch.edge_index, batch.batch, return_embedding=True)
        _, probs, _ = compute_loss_and_outputs(out, batch.y, task_type)
        
        all_logits.append(out.cpu().numpy())
        all_probs.append(probs.cpu().numpy())
        # Store predictions in a consistent way
        if ("binary" in task_type.lower()) or ("multilabel" in task_type.lower()):
            preds = (probs >= 0.5).long()
            all_preds.append(preds.cpu().numpy())
        else:
            all_preds.append(out.argmax(dim=1).cpu().numpy())
        all_labels.append(batch.y.cpu().numpy())
        all_embeddings.append(emb.cpu().numpy())
        all_graph_ids.append(batch.graph_id.cpu().numpy())
        all_graph_stats.append(batch.graph_stats.cpu().numpy())

    logits = np.concatenate(all_logits, axis=0)
    probs = np.concatenate(all_probs, axis=0)
    preds = np.concatenate(all_preds, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    embeddings = np.concatenate(all_embeddings, axis=0)
    graph_ids = np.concatenate(all_graph_ids, axis=0)
    graph_stats = np.concatenate(all_graph_stats, axis=0)

    return {
        "logits": logits, 
        "probs": probs, 
        "preds": preds, 
        "labels": labels,
        "embeddings": embeddings,
        "graph_ids": graph_ids,
        "graph_stats": graph_stats,
    }
# Helper functions for task specification and loss

def infer_task_spec(dataset: Any) -> tuple[str, int, int]:
    """Infer (task_type, num_classes, num_tasks).

    For TU datasets, we assume multi-class single-task classification.
    For OGB, PygGraphPropPredDataset exposes `task_type`, `num_classes`, and `num_tasks`.
    """
    if hasattr(dataset, "task_type"):
        task_type = str(getattr(dataset, "task_type"))
        num_classes = int(getattr(dataset, "num_classes", 2) or 2)
        num_tasks = int(getattr(dataset, "num_tasks", 1) or 1)
        return task_type, num_classes, num_tasks

    # TU default: single-task multi-class
    task_type = "multiclass"
    num_classes = int(getattr(dataset, "num_classes", 2) or 2)
    num_tasks = 1
    return task_type, num_classes, num_tasks


def compute_loss_and_outputs(logits: torch.Tensor, y: torch.Tensor, task_type: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (loss, probs, preds).

    Supports:
    - binary classification / multilabel classification: BCEWithLogitsLoss with unlabeled mask (y == -1)
    - multiclass classification: CrossEntropyLoss
    """
    task_type_l = task_type.lower()

    # OGB graph datasets use y shape [B, num_tasks] (float) with missing labels marked as -1.
    if "binary" in task_type_l or "multilabel" in task_type_l:
        # Ensure float
        y_f = y.float()
        mask = (y_f != -1).float()
        # If all labels missing in a batch, avoid NaNs by returning zero loss (rare)
        if mask.sum() == 0:
            loss = torch.zeros((), device=logits.device)
        else:
            loss = F.binary_cross_entropy_with_logits(logits, y_f, reduction="none")
            loss = (loss * mask).sum() / mask.sum()

        probs = torch.sigmoid(logits)
        preds = (probs >= 0.5).long()
        return loss, probs, preds

    # Default: multiclass single-label
    # Make sure y is 1D long
    if y.dim() > 1:
        y = y.view(-1)
    y_l = y.long()
    loss = F.cross_entropy(logits, y_l)
    probs = F.softmax(logits, dim=1)
    preds = probs.argmax(dim=1, keepdim=False)
    return loss, probs, preds


# 6. Main training pipeline

def main(config):
    set_seed(config["seed"])

    dataset_name = str(config["dataset_name"])
    if dataset_name not in ALLOWED_DATASETS:
        raise ValueError(
            f"Unknown/unsupported dataset_name={dataset_name}. Allowed: {sorted(ALLOWED_DATASETS)}"
        )

    tu_root = str(config.get("tu_root", "../data"))
    ogb_root = str(config.get("ogb_root", DEFAULT_OGB_ROOT))

    # Define experiment ID based on seed
    experiment_id = f"exp_{int(config['seed'])}"

    # Define project root directory (one level above this script)
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

    # Monitoring directory and log file
    monitoring_dir = os.path.join(root_dir, "monitoring")
    os.makedirs(monitoring_dir, exist_ok=True)
    log_path = os.path.join(monitoring_dir, "training_logs.csv")

    # Training outputs directory for this experiment
    model_name = config["model_name"]
    outputs_root_dir = os.path.join(root_dir, "training_outputs")
    experiment_output_dir = os.path.join(
        root_dir,
        outputs_root_dir,
        str(model_name).upper(),
        str(dataset_name).upper(),
        str(experiment_id),
    )
    os.makedirs(experiment_output_dir, exist_ok=True)

    device = torch.device(config["device"])
    # load dataset and split
    dataset, train_idx, val_idx, test_idx, evaluator = load_dataset_and_split(
        dataset_name,
        tu_root=tu_root,
        ogb_root=ogb_root,
        seed=config["seed"],
        train_ratio=0.6,
        val_ratio=0.2,
    )
    print(f"Loaded dataset {dataset_name} with {len(dataset)} graphs.")

    task_type, num_classes, num_tasks = infer_task_spec(dataset)

    # Model input dimension
    in_channels = int(getattr(dataset, "num_node_features", 0) or 0)
    if in_channels == 0:
        # We will inject constant features in `materialize_subset_with_metadata`
        in_channels = 1

    # For binary/multilabel, we train a head per task (OGB standard)
    out_dim = int(num_tasks) if (("binary" in task_type.lower()) or ("multilabel" in task_type.lower())) else int(num_classes)

    # materialize subsets as lists with persistent metadata
    train_dataset = materialize_subset_with_metadata(dataset, train_idx)
    val_dataset = materialize_subset_with_metadata(dataset, val_idx)
    test_dataset = materialize_subset_with_metadata(dataset, test_idx)

    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
    print("Metadata attached: graph_id and graph_stats")

    # Dataloaders
    train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config["batch_size"], shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=config["batch_size"], shuffle=False)

    # Model
    model = build_model(
        model_name=config["model_name"],
        in_channels=in_channels,
        hidden_channels=config["hidden_channels"],
        num_classes=out_dim,
        num_layers=config["num_layers"],
        dropout=config["dropout"],
        config=config,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr = config["lr"],
        weight_decay = config["weight_decay"]
    )

    # training loop 
    best_val_loss = float("inf")
    patience = config["early_stopping_patience"]
    patience_counter = 0
    best_state_dict = None

    for epoch in range(1, config["max_epochs"]+1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device, task_type)
        val_loss, val_metric = evaluate(model, val_loader, device, task_type, evaluator=evaluator)

        print(f"Epoch: {epoch:03d}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Metric: {val_metric:.4f}")

        # Early stopping    
        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state_dict = model.state_dict()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    # load best model
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
        
    # evaluate on test set
    test_loss, test_metric = evaluate(model, test_loader, device, task_type, evaluator=evaluator)
    print(f"Test Loss: {test_loss:.4f}, Test Metric: {test_metric:.4f}")

    # collect logits/probs for calibration (to be used later on)
    train_outputs = collect_logits_and_probs(model, train_loader, device, task_type)
    val_outputs = collect_logits_and_probs(model, val_loader, device, task_type)
    test_outputs = collect_logits_and_probs(model, test_loader, device, task_type)

    output_file_path = os.path.join(
        experiment_output_dir,
        f"outputs_{dataset_name}_{config['model_name']}.npz"
    )
    np.savez(
        output_file_path,
        train=train_outputs,
        val=val_outputs,
        test=test_outputs
    )
    print(f"Saved logits and probs to {output_file_path}")

    # Append experiment information to monitoring/training_logs.csv
    log_row = {
        "experiment_id": experiment_id,
        "dataset_name": dataset_name,
        "task_type": task_type,
        "ogb_metric": "" if evaluator is None else str(next(iter(evaluator.eval({"y_true": np.zeros((1,1)), "y_pred": np.zeros((1,1))}).keys()))),
        "gnn_type": config["model_name"],
        "max_epochs": config["max_epochs"],
        "patience": config["early_stopping_patience"],
        "loss": test_loss,
        "accuracy": test_metric,
        "hidden_layers": config["hidden_channels"],
        "num_layers": config["num_layers"],
        "dropout": config["dropout"],
        "batch_size": config["batch_size"],
        "lr": config["lr"],
        "weight_decay": config["weight_decay"],
        "seed": config["seed"],
    }

    file_exists = os.path.isfile(log_path)
    if file_exists:
        with open(log_path, "r", newline="") as csvfile:
            existing_fieldnames = next(csv.reader(csvfile))
    else:
        existing_fieldnames = list(log_row.keys())

    with open(log_path, "a", newline="") as csvfile:
        writer = csv.DictWriter(
            csvfile,
            fieldnames=existing_fieldnames,
            extrasaction="ignore",
            restval="",
        )
        if not file_exists:
            writer.writeheader()
        writer.writerow(log_row)

    print(f"Appended training log to {log_path}")

if __name__ == "__main__":
    main(CONFIG)