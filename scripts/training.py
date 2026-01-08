import random
import os
import sys
import csv
import numpy as np
from typing import Tuple, Dict
import json

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

# Ensure repo root is on PYTHONPATH so `src.*` imports work when running this file directly.
_ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from src.data.tu import load_tu_dataset, split_dataset, materialize_subset_with_metadata
from src.models.gnn_backbones import build_model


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


# 5. Training and Evaluation

def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        out = model(batch.x, batch.edge_index, batch.batch)  # [num_graphs, num_classes]
        loss = F.cross_entropy(out, batch.y)
        loss.backward()
        optimizer.step()
        total_loss += float(loss) * batch.num_graphs

    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, device) -> Tuple[float, float]:
    """Returns: (average_loss, accuracy)"""
    model.eval()
    total_loss = 0.0
    correct = 0

    for batch in loader:
        batch = batch.to(device)
        out = model(batch.x, batch.edge_index, batch.batch)  # [num_graphs, num_classes]
        loss = F.cross_entropy(out, batch.y)
        total_loss += float(loss) * batch.num_graphs

        preds = out.argmax(dim=1)
        correct += int((preds == batch.y).sum())

    avg_loss = total_loss / len(loader.dataset)
    accuracy = correct / len(loader.dataset)
    return avg_loss, accuracy


@torch.no_grad()
def collect_logits_and_probs(model, loader, device) -> Dict[str, np.ndarray]:
    """Collects logits, probabilities, predictions, labels per graph."""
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

    experiment_id = f"exp_{int(config['seed'])}"

    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

    monitoring_dir = os.path.join(root_dir, "monitoring")
    os.makedirs(monitoring_dir, exist_ok=True)
    log_path = os.path.join(monitoring_dir, "training_logs.csv")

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

    # Load dataset
    dataset = load_tu_dataset(dataset_name)
    print(f"Loaded dataset {dataset_name} with {len(dataset)} graphs.")

    num_classes = dataset.num_classes
    in_channels = dataset.num_node_features

    # Split indices
    train_idx, val_idx, test_idx = split_dataset(
        dataset,
        train_ratio=0.6,
        val_ratio=0.2,
        seed=config["seed"],
    )

    # Materialize subsets as lists with persistent metadata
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
        dropout=config["dropout"],
        config=config,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"],
    )

    # Training loop + early stopping
    best_val_loss = float("inf")
    patience = config["early_stopping_patience"]
    patience_counter = 0
    best_state_dict = None

    for epoch in range(1, config["max_epochs"] + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, device)

        print(
            f"Epoch: {epoch:03d}, Train Loss: {train_loss:.4f}, "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}"
        )

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state_dict = model.state_dict()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    # Evaluate on test
    test_loss, test_acc = evaluate(model, test_loader, device)
    print(f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}")

    # Collect logits/probs for later calibration
    train_outputs = collect_logits_and_probs(model, train_loader, device)
    val_outputs = collect_logits_and_probs(model, val_loader, device)
    test_outputs = collect_logits_and_probs(model, test_loader, device)

    output_file_path = os.path.join(
        experiment_output_dir,
        f"outputs_{dataset_name}_{config['model_name']}.npz",
    )
    np.savez(
        output_file_path,
        train=train_outputs,
        val=val_outputs,
        test=test_outputs,
    )
    print(f"Saved logits and probs to {output_file_path}")

    # Append experiment info to monitoring/training_logs.csv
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