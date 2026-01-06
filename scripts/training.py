import random
import os
import csv
from datetime import datetime
import numpy as np
from typing import Tuple, Dict
import json

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, SAGEConv, GINConv, global_mean_pool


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

def load_tu_dataset(name, root: str = "../data") -> TUDataset:
    dataset = TUDataset(root=root, name=name)
    return dataset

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
    """
    data_list = []
    for orig_id in indices:
        g = dataset[int(orig_id)]

        # original dataset index as a tensor so Batch can concatenate it
        g.graph_id = torch.tensor([int(orig_id)], dtype=torch.long)

        num_nodes = int(g.num_nodes)
        num_edges = int(g.num_edges)
        avg_degree = (2.0 * num_edges / num_nodes) if num_nodes > 0 else 0.0
        density = (2.0 * num_edges / (num_nodes * (num_nodes - 1))) if num_nodes > 1 else 0.0

        g.graph_stats = torch.tensor([num_nodes, num_edges, avg_degree, density], dtype=torch.float)
        data_list.append(g)

    return data_list

def attach_graph_metadata(subset, original_indices):
    """
    Attach graph_id (original dataset index) and simple structural stats to each graph.
    graph_stats = [num_nodes, num_edges, avg_degree, density]
    """
    for local_i, orig_id in enumerate(original_indices):
        g = subset[local_i]
        # original dataset index
        g.graph_id = int(orig_id)

        num_nodes = int(g.num_nodes)
        num_edges = int(g.num_edges)
        avg_degree = (2.0 * num_edges / num_nodes) if num_nodes > 0 else 0.0
        density = (2.0 * num_edges / (num_nodes * (num_nodes - 1))) if num_nodes > 1 else 0.0

        g.graph_stats = torch.tensor([num_nodes, num_edges, avg_degree, density], dtype=torch.float)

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
                dropout) -> nn.Module:
    model_name = model_name.lower()
    if model_name == "gcn":
        return GCN(in_channels,hidden_channels, num_classes, num_layers, dropout)
    elif model_name == "graphsage":
        return GraphSAGE(in_channels, hidden_channels, num_classes, num_layers, dropout)
    elif model_name == "gin":
        return GIN(in_channels, hidden_channels, num_classes, num_layers, dropout)
    else: 
        raise ValueError(f"Unknown model name: {model_name}")
    

# 5. Training and Evaluation

def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        out = model(batch.x, batch.edge_index, batch.batch) #logits per graph
        loss = F.cross_entropy(out, batch.y)
        loss.backward()
        optimizer.step()
        total_loss += float(loss) * batch.num_graphs

    return total_loss/len(loader.dataset)

@torch.no_grad()
def evaluate(model, loader, device) -> Tuple[float, float]:
    """
    Returns: (average_loss, accuracy)
    """  

    model.eval()
    total_loss = 0.0
    correct = 0 

    for batch in loader:
        batch = batch.to(device)
        out = model(batch.x, batch.edge_index, batch.batch) # [num_graphs, num_classes]
        loss = F.cross_entropy(out, batch.y)
        total_loss += float(loss) * batch.num_graphs 

        preds = out.argmax(dim=1)
        correct += int((preds == batch.y).sum())

    avg_loss = total_loss / len(loader.dataset)
    accuracy = correct / len(loader.dataset)
    return avg_loss, accuracy

@torch.no_grad()
def collect_logits_and_probs(model, loader, device) -> Dict[str, np.ndarray]:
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
        probs = F.softmax(out, dim=1)
        
        all_logits.append(out.cpu().numpy())
        all_probs.append(probs.cpu().numpy())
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


# 6. Main training pipeline

def main(config):
    set_seed(config["seed"])

    # Define experiment ID based on current date and time
    now = datetime.now()
    experiment_id = now.strftime("exp_%d%m%y_%H%M")

    # Define project root directory (one level above this script)
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

    # Monitoring directory and log file
    monitoring_dir = os.path.join(root_dir, "monitoring")
    os.makedirs(monitoring_dir, exist_ok=True)
    log_path = os.path.join(monitoring_dir, "training_logs.csv")

    # Training outputs directory for this experiment
    dataset_name = config["dataset_name"]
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
    # load dataset
    dataset = load_tu_dataset(dataset_name)
    print(f"Loaded dataset {dataset_name} with {len(dataset)} graphs.")

    num_classes = dataset.num_classes
    in_channels = dataset.num_node_features

    # split dataset (indices only)
    train_idx, val_idx, test_idx = split_dataset(
        dataset,
        train_ratio=0.6,
        val_ratio=0.2,
        seed=config["seed"],
    )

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
        num_classes=num_classes,
        num_layers=config["num_layers"],
        dropout=config["dropout"]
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
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, device)

        print(f"Epoch: {epoch:03d}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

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
    test_loss, test_acc = evaluate(model, test_loader, device)
    print(f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}")

    # collect logits/probs for calibration (to be used later on)
    train_outputs = collect_logits_and_probs(model, train_loader, device)
    val_outputs = collect_logits_and_probs(model, val_loader, device)
    test_outputs = collect_logits_and_probs(model, test_loader, device)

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
        "gnn_type": config["model_name"],
        "max_epochs": config["max_epochs"],
        "patience": config["early_stopping_patience"],
        "loss": test_loss,
        "accuracy": test_acc,
        "hidden_layers": config["hidden_channels"],
        "num_layers": config["num_layers"],
        "dropout": config["dropout"],
        "batch_size": config["batch_size"],
        "lr": config["lr"],
        "weight_decay": config["weight_decay"],
        "seed": config["seed"],
    }

    file_exists = os.path.isfile(log_path)
    with open(log_path, "a", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=list(log_row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(log_row)

    print(f"Appended training log to {log_path}")

if __name__ == "__main__":
    main(CONFIG)