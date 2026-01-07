import os
import json
import sys 
import numpy as np
import torch
from torch_geometric.data import Data
import copy
import torch.nn as nn
import torch.nn.functional as F
import csv

from datetime import datetime


# Helper: reproducibility
def set_global_seed(seed: int, deterministic: bool = True) -> None:
    """Best-effort reproducibility across numpy/torch."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        # Deterministic behavior where possible (may impact speed).
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            # Older torch versions may not support this.
            pass

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.calibrators.gog_temperature_gnn import GoGTemperatureGNN
from src.gog.knn import knn_cosine_graph, knn_hybrid_cosine_graph, knn_cross_hybrid_edges, make_undirected, mutual_knn
from src.gog.features import build_gog_node_features, build_gog_node_features_v2, build_gog_node_features_gats
from src.io.experiment_io import (
    get_experiment_dir,
    find_npz_in_experiment_dir,
    load_experiment_outputs,
)
from scripts.initial_analysis import reliability_diagram, moving_average_calibration

CONFIG_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs", "gog_calibration.txt"))

def log_gog_results(
    root_dir: str,
    experiment_id: str,
    dataset: str,
    gnn_type: str,
    method: str,          # "uncalibrated" | "TS" | "GoG"
    nll: float,
    brier: float,
    ece: float,
    k: int,
    seed: int,
    split_aware: bool,
    lambda_T: float,
    neighbor_use_edge_weight: bool,
    calibrator_gnn_type: str,
):
    # Store logs under: monitoring/<GNN_TYPE>/<DATASET>/gog_calibration_logs.csv
    monitoring_dir = os.path.join(root_dir, "monitoring", gnn_type.upper(), dataset.upper())
    os.makedirs(monitoring_dir, exist_ok=True)

    csv_path = os.path.join(monitoring_dir, "gog_calibration_logs.csv")
    file_exists = os.path.isfile(csv_path)

    with open(csv_path, mode="a", newline="") as f:
        writer = csv.writer(f)

        if not file_exists:
            writer.writerow([
                "experiment_id",
                "dataset",
                "gnn_type",
                "method",
                "nll",
                "brier",
                "ece",
                "k",
                "seed",
                "split_aware",
                "lambda_T",
                "neighbor_use_edge_weight",
                "calibrator_gnn_type",
                "timestamp",
            ])

        writer.writerow([
            experiment_id,
            dataset,
            gnn_type,
            method,
            f"{nll:.6f}",
            f"{brier:.6f}",
            f"{ece:.6f}",
            k,
            seed,
            int(bool(split_aware)),
            f"{float(lambda_T):.6f}",
            int(bool(neighbor_use_edge_weight)),
            str(calibrator_gnn_type),
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        ])


#  Merge splits into global arrays

def merge_splits(train, val, test):
    def cat(key):
        return np.concatenate([train[key], val[key], test[key]], axis=0)

    merged = {
        "embeddings": cat("embeddings"),
        "logits": cat("logits"),
        "probs": cat("probs"),
        "labels": cat("labels"),
        "graph_ids": cat("graph_ids"),
        "graph_stats": cat("graph_stats"),
    }

    n_train = len(train["labels"])
    n_val = len(val["labels"])
    n_test = len(test["labels"])
    N = n_train + n_val + n_test

    train_mask = np.zeros(N, dtype=bool)
    val_mask = np.zeros(N, dtype=bool)
    test_mask = np.zeros(N, dtype=bool)

    train_mask[:n_train] = True
    val_mask[n_train:n_train + n_val] = True
    test_mask[n_train + n_val:] = True

    return merged, train_mask, val_mask, test_mask

def probs_from_logits_torch(logits: torch.Tensor) -> torch.Tensor:
    return F.softmax(logits, dim=1)

def nll_torch(probs: torch.Tensor, labels: torch.Tensor) -> float:
    eps = 1e-12
    p = probs[torch.arange(labels.shape[0], device=labels.device), labels]
    return float((-torch.log(p + eps)).mean().detach().cpu())

def brier_torch(probs: torch.Tensor, labels: torch.Tensor, num_classes: int) -> float:
    y_onehot = F.one_hot(labels, num_classes=num_classes).float()
    return float(((probs - y_onehot) ** 2).sum(dim=1).mean().detach().cpu())

def ece_numpy(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    acc = (preds == labels).astype(np.float32)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    N = len(labels)

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        in_bin = (conf > lo) & (conf <= hi)
        if in_bin.any():
            acc_bin = acc[in_bin].mean()
            conf_bin = conf[in_bin].mean()
            ece += (in_bin.sum() / N) * abs(acc_bin - conf_bin)
    return float(ece)


# --- Split-aware helper: knn_cross_cosine_edges ---
def knn_cross_cosine_edges(query: np.ndarray, ref: np.ndarray, k: int):
    """
    Directed edges from ref -> query (messages ref -> query).
    query: (Nq, D) (e.g., test)
    ref:   (Nr, D) (e.g., train+val)
    Returns:
      edge_index_local: (2, Nq*k) with src in [0, Nr), dst in [0, Nq)
      edge_weight: (Nq*k,) cosine similarity clipped to [0,1]
    """
    if k <= 0:
        raise ValueError("k must be > 0")

    q = query / (np.linalg.norm(query, axis=1, keepdims=True) + 1e-12)
    r = ref / (np.linalg.norm(ref, axis=1, keepdims=True) + 1e-12)

    sims = r @ q.T  # (Nr, Nq)
    Nr, Nq = sims.shape
    k_eff = min(k, Nr)

    topk_idx = np.argpartition(-sims, kth=k_eff - 1, axis=0)[:k_eff, :]  # (k_eff, Nq)
    topk_sims = np.take_along_axis(sims, topk_idx, axis=0)
    order = np.argsort(-topk_sims, axis=0)
    topk_idx = np.take_along_axis(topk_idx, order, axis=0)
    topk_sims = np.take_along_axis(topk_sims, order, axis=0)

    src = topk_idx.reshape(-1)                 # ref indices
    dst = np.repeat(np.arange(Nq), k_eff)      # query indices
    w = np.clip(topk_sims.reshape(-1), 0.0, 1.0).astype(np.float32)

    edge_index = np.stack([src, dst], axis=0).astype(np.int64)
    return edge_index, w

class TemperatureScaler(nn.Module):
    def __init__(self, init_T: float = 1.0):
        super().__init__()
        # optimize log_T to ensure T>0
        self.log_T = nn.Parameter(torch.log(torch.tensor([init_T], dtype=torch.float)))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        T = torch.exp(self.log_T)  # positive
        return logits / T


def fit_temperature_scaling(logits_val: torch.Tensor, labels_val: torch.Tensor, max_iter: int = 200) -> float:
    """
    Fits a single scalar temperature T on validation logits by minimizing NLL.
    Returns T (float).
    """
    scaler = TemperatureScaler(init_T=1.0).to(logits_val.device)

    optimizer = torch.optim.LBFGS([scaler.log_T], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        scaled = scaler(logits_val)
        loss = F.cross_entropy(scaled, labels_val)
        loss.backward()
        return loss

    optimizer.step(closure)

    T = float(torch.exp(scaler.log_T).detach().cpu().item())
    return T


def main():
    if not os.path.isfile(CONFIG_PATH):
        raise FileNotFoundError(f"[ERROR] Missing config file: {CONFIG_PATH}")

    with open(CONFIG_PATH, "r") as f:
        cfg = json.load(f)

    for k in ["experiment_id", "root_dir", "split_aware", "lambda_T"]:
        if k not in cfg:
            raise KeyError(f"[ERROR] Missing required key in gog_calibration config: '{k}'")

    experiment_id = cfg["experiment_id"]
    root_dir = cfg["root_dir"]

    # --- Reproducibility ---
    seed = int(cfg.get("seed", 0))
    set_global_seed(seed, deterministic=True)

    # --- Device (respect config) ---
    cfg_device = str(cfg.get("device", "cpu")).lower()
    if cfg_device.startswith("cuda"):
        if torch.cuda.is_available():
            device = torch.device(cfg_device)
        else:
            device = torch.device("cpu")
    else:
        device = torch.device("cpu")

    # 1) Locate npz
    dataset_name = str(cfg["dataset_name"])
    gnn_type = str(cfg["model_name"])
    exp_dir = get_experiment_dir(
        root_dir,
        experiment_id,
        dataset_name=dataset_name,
        model_name=gnn_type,
    )
    npz_path = find_npz_in_experiment_dir(exp_dir)
    # infer dataset & gnn_type from filename
    # e.g. outputs_PROTEINS_gin.npz
    # seed and device are set earlier from cfg
    print(f"[OK] Found outputs: {npz_path}")

    # 2) Load outputs
    train, val, test = load_experiment_outputs(npz_path)
    print("[OK] Loaded splits:", { "train": len(train["labels"]), "val": len(val["labels"]), "test": len(test["labels"]) })

    # 3) Sanity check keys (must have these for GoG)
    required = ["logits", "probs", "preds", "labels", "embeddings", "graph_ids", "graph_stats"]
    for split_name, split in [("train", train), ("val", val), ("test", test)]:
        missing = [k for k in required if k not in split]
        if missing:
            raise KeyError(f"[ERROR] Split '{split_name}' missing keys: {missing}")

    print("[OK] Keys check passed (logits/probs/labels/embeddings/graph_ids/graph_stats).")
    print("[INFO] Shapes:")
    print("  train embeddings:", train["embeddings"].shape, "logits:", train["logits"].shape)
    print("  val   embeddings:", val["embeddings"].shape, "logits:", val["logits"].shape)
    print("  test  embeddings:", test["embeddings"].shape, "logits:", test["logits"].shape)

    # 4) Merge graph sets and create nodes
    merged, train_mask, val_mask, test_mask = merge_splits(train, val, test)
    print ("[OK] Merged splits")
    print("  Total graphs:", merged["embeddings"].shape[0])
    print("  Train / Val / Test sizes:",
        train_mask.sum(), val_mask.sum(), test_mask.sum())
    
    assert train_mask.sum() == len(train["labels"])
    assert val_mask.sum() == len(val["labels"])
    assert test_mask.sum() == len(test["labels"])
    assert not np.any(train_mask & val_mask)
    assert not np.any(train_mask & test_mask)
    assert not np.any(val_mask & test_mask)

    print("[OK] Masks sanity check passed")

    # 5) Build GoG edges
    gog_k = int(cfg["gog_k"])
    split_aware = bool(cfg["split_aware"])
    gog_graph_mode = str(cfg.get("gog_graph_mode", "hybrid")).lower()  # "embedding" | "hybrid"
    gog_sim_alpha = float(cfg.get("gog_sim_alpha", 0.5))
    gog_sim_prob_topk = cfg.get("gog_sim_prob_topk", 10)
    gog_sim_threshold = float(cfg.get("gog_sim_threshold", 0.0))

    idx_trainval = np.where(train_mask | val_mask)[0]
    idx_test = np.where(test_mask)[0]

    if split_aware:
        # (a) train/val-only subgraph (local ids 0..N_tv-1)
        emb_tv = merged["embeddings"][idx_trainval]
        probs_tv = merged["probs"][idx_trainval]

        if gog_graph_mode == "embedding":
            edge_index_tv, edge_weight_tv = knn_cosine_graph(emb_tv, k=gog_k)
        elif gog_graph_mode == "hybrid":
            edge_index_tv, edge_weight_tv = knn_hybrid_cosine_graph(
                emb_tv,
                probs_tv,
                k=gog_k,
                alpha=gog_sim_alpha,
                prob_topk=gog_sim_prob_topk,
                sim_threshold=gog_sim_threshold,
            )
        else:
            raise ValueError(f"[ERROR] Unknown gog_graph_mode={gog_graph_mode}. Use 'embedding' or 'hybrid'.")

        if cfg["use_mutual_knn"]:
            edge_index_tv, edge_weight_tv = mutual_knn(edge_index_tv, edge_weight_tv)

        # make undirected
        edge_index_tv, edge_weight_tv = make_undirected(edge_index_tv, edge_weight_tv, normalize=False)

        # map train/val edges to GLOBAL ids for inference graph
        edge_index_tv_global = np.stack([
            idx_trainval[edge_index_tv[0]],
            idx_trainval[edge_index_tv[1]],
        ], axis=0).astype(np.int64)
        edge_weight_tv_global = edge_weight_tv.astype(np.float32)

        # (b) directed edges train/val -> test (no leakage test -> train/val)
        emb_test = merged["embeddings"][idx_test]
        probs_test = merged["probs"][idx_test]

        if gog_graph_mode == "embedding":
            edge_index_cross_local, edge_weight_cross = knn_cross_cosine_edges(
                query=emb_test,   # test
                ref=emb_tv,       # train+val
                k=gog_k
            )
        else:
            edge_index_cross_local, edge_weight_cross = knn_cross_hybrid_edges(
                query_embeddings=emb_test,
                ref_embeddings=emb_tv,
                query_probs=probs_test,
                ref_probs=probs_tv,
                k=gog_k,
                alpha=gog_sim_alpha,
                prob_topk=gog_sim_prob_topk,
                sim_threshold=gog_sim_threshold,
            )

        src_global = idx_trainval[edge_index_cross_local[0]]
        dst_global = idx_test[edge_index_cross_local[1]]
        edge_index_cross_global = np.stack([src_global, dst_global], axis=0).astype(np.int64)

        # inference graph edges: tv<->tv (undirected) + tv->test (directed)
        edge_index = np.concatenate([edge_index_tv_global, edge_index_cross_global], axis=1)
        edge_weight = np.concatenate([edge_weight_tv_global, edge_weight_cross.astype(np.float32)], axis=0)

        print("[INFO] Split-aware GoG enabled")
        print(f"[INFO]   train/val nodes: {len(idx_trainval)} | test nodes: {len(idx_test)}")
        print(f"[INFO]   train/val edges (undirected): {edge_index_tv_global.shape[1]} | cross edges (tv->test): {edge_index_cross_global.shape[1]}")
    else:
        if gog_graph_mode == "embedding":
            edge_index, edge_weight = knn_cosine_graph(merged["embeddings"], k=gog_k)
        elif gog_graph_mode == "hybrid":
            edge_index, edge_weight = knn_hybrid_cosine_graph(
                merged["embeddings"],
                merged["probs"],
                k=gog_k,
                alpha=gog_sim_alpha,
                prob_topk=gog_sim_prob_topk,
                sim_threshold=gog_sim_threshold,
            )
        else:
            raise ValueError(f"[ERROR] Unknown gog_graph_mode={gog_graph_mode}. Use 'embedding' or 'hybrid'.")

        if cfg["use_mutual_knn"]:
            edge_index, edge_weight = mutual_knn(edge_index, edge_weight)

        edge_index, edge_weight = make_undirected(edge_index, edge_weight, normalize=False)

    print("[OK] GoG edges built")
    print("  edge_index shape:", edge_index.shape)
    print("  edge_weight shape:", edge_weight.shape)

    num_nodes = merged["embeddings"].shape[0]
    num_edges = edge_index.shape[1]

    assert edge_index.shape[0] == 2
    assert num_edges > 0
    assert edge_index.max() < num_nodes
    assert edge_index.min() >= 0

    avg_degree = num_edges / num_nodes
    print(f"[INFO] GoG avg degree ≈ {avg_degree:.2f}")

    # ---- Distance-to-(train+val) features (GATS-style factor) ----
    tv_mask_global = (train_mask | val_mask)
    sim_max_tv = np.zeros(num_nodes, dtype=np.float32)
    sim_sum_tv = np.zeros(num_nodes, dtype=np.float32)
    sim_cnt_tv = np.zeros(num_nodes, dtype=np.float32)

    def _accumulate(dst_idx: np.ndarray, w: np.ndarray):
        if dst_idx.size == 0:
            return
        np.maximum.at(sim_max_tv, dst_idx, w)
        np.add.at(sim_sum_tv, dst_idx, w)
        np.add.at(sim_cnt_tv, dst_idx, 1.0)

    if split_aware:
        # train/val subgraph edges (global ids) contribute to train/val nodes
        _accumulate(edge_index_tv_global[1], edge_weight_tv_global.astype(np.float32))
        # cross edges train/val -> test contribute to test nodes
        _accumulate(edge_index_cross_global[1], edge_weight_cross.astype(np.float32))
    else:
        # consider ONLY edges coming from train/val sources
        src_all = edge_index[0]
        dst_all = edge_index[1]
        w_all = edge_weight.astype(np.float32)
        mask_src_tv = tv_mask_global[src_all]
        _accumulate(dst_all[mask_src_tv], w_all[mask_src_tv])

    sim_mean_tv = sim_sum_tv / np.maximum(sim_cnt_tv, 1.0)
    sim_to_trainval = np.stack([sim_max_tv, sim_mean_tv], axis=1)

    #6) Build GoG node features 

    topk_probs = int(cfg["gog_topk_probs"])
    feature_version = int(cfg["feature_version"])
    neighbor_use_edge_weight = bool(cfg["neighbor_use_edge_weight"])
    lambda_T = float(cfg["lambda_T"])
    calibrator_gnn_type = str(cfg["calibrator_gnn_type"])
    use_graph_stats = bool(cfg.get("use_graph_stats_features", True))
    gog_topk_logits = int(cfg.get("gog_topk_logits", 2))

    if feature_version == 1:
        X = build_gog_node_features(
            merged["probs"],
            topk=topk_probs,
        )
    elif feature_version == 2:
        X = build_gog_node_features_v2(
            merged["probs"],
            edge_index=edge_index,                 # numpy (2,E)
            topk=topk_probs,
            edge_weight=edge_weight,               # numpy (E,)
            use_edge_weight=neighbor_use_edge_weight,
        )
    elif feature_version == 3:
        X = build_gog_node_features_gats(
            probs=merged["probs"],
            logits=merged["logits"],
            edge_index=edge_index,
            topk_probs=topk_probs,
            topk_logits=gog_topk_logits,
            edge_weight=edge_weight,
            use_edge_weight=neighbor_use_edge_weight,
            sim_to_trainval=sim_to_trainval,
            graph_stats=(merged["graph_stats"] if use_graph_stats else None),
        )
    else:
        raise ValueError(f"[ERROR] Unknown feature_version={feature_version}. Use 1, 2, or 3.")

    print(f"[INFO] Features: version={feature_version} | use_edge_weight={neighbor_use_edge_weight}")

    print("[OK] GoG node features built")
    print("  X shape:", X.shape)
    print("  Feature stats:")
    print("    min:", X.min(axis=0))
    print("    max:", X.max(axis=0))

    assert X.shape[0] == merged["probs"].shape[0]
    assert not np.isnan(X).any()
    assert not np.isinf(X).any()

    print("[OK] Node feature sanity check passed")

    # ---- Feature normalization (fit on train+val only) ----
    idx_norm = np.where(train_mask | val_mask)[0]
    feat_mean = X[idx_norm].mean(axis=0, keepdims=True)
    feat_std = X[idx_norm].std(axis=0, keepdims=True) + 1e-12
    X = (X - feat_mean) / feat_std

    # ---- Feature clipping (post z-score) ----
    # Helps stabilize calibration by limiting extreme standardized feature values.
    # Default is symmetric clipping; configure via config keys if present.
    clip_value = float(cfg.get("feature_clip_value", 5.0))
    clip_mode = str(cfg.get("feature_clip_mode", "all")).lower()  # "all" | "neighbor_only" | "none"

    if clip_mode not in {"all", "neighbor_only", "none"}:
        raise ValueError(f"[ERROR] feature_clip_mode must be one of {{'all','neighbor_only','none'}}, got: {clip_mode}")

    if clip_mode == "all":
        X = np.clip(X, -clip_value, clip_value)
    elif clip_mode == "neighbor_only":
        # For feature_version=2, neighbor-relative features are the last 4 dims:
        # [neighbor_mean_conf, neighbor_mean_ent, neighbor_agreement, conf_gap]
        if feature_version != 2:
            raise ValueError("[ERROR] feature_clip_mode='neighbor_only' requires feature_version=2")
        if X.shape[1] < 4:
            raise ValueError("[ERROR] Unexpected feature dimension for neighbor_only clipping")
        X[:, -4:] = np.clip(X[:, -4:], -clip_value, clip_value)
    else:
        # "none"
        pass

    # 7) Build PyG Data object for GoG

    data = Data(
        x=torch.tensor(X, dtype=torch.float),
        edge_index=torch.tensor(edge_index, dtype=torch.long),
        edge_weight=torch.tensor(edge_weight, dtype=torch.float),
    )

    # masks
    data.train_mask = torch.tensor(train_mask, dtype=torch.bool)
    data.val_mask = torch.tensor(val_mask, dtype=torch.bool)
    data.test_mask = torch.tensor(test_mask, dtype=torch.bool)

    # labels + logits (we'll scale logits using per-node temperature)
    data.y = torch.tensor(merged["labels"], dtype=torch.long)
    data.logits = torch.tensor(merged["logits"], dtype=torch.float)

    print("[OK] GoG Data object created")
    print(data)
    print("  x:", data.x.shape)
    print("  edge_index:", data.edge_index.shape)
    print("  y:", data.y.shape)
    print("  logits:", data.logits.shape)
    print("  masks:", data.train_mask.sum().item(), data.val_mask.sum().item(), data.test_mask.sum().item())

    assert data.x.shape[0] == data.y.shape[0] == data.logits.shape[0]
    assert data.edge_index.max().item() < data.x.shape[0]
    assert data.edge_index.min().item() >= 0

    # masks sanity
    assert data.train_mask.sum().item() == train_mask.sum()
    assert data.val_mask.sum().item() == val_mask.sum()
    assert data.test_mask.sum().item() == test_mask.sum()

    print("[OK] GoG Data sanity check passed")

    # TS baseline: fit global T on VAL only 
    with torch.no_grad():
        logits_val = data.logits[data.val_mask]
        labels_val = data.y[data.val_mask]

    T_ts = fit_temperature_scaling(logits_val, labels_val, max_iter=int(cfg["ts_max_iter"]))
    print(f"[TS] Learned temperature T = {T_ts:.6f}")

    # 8) Initialize calibrator GNN 

    # Use device selected from config (see above)
    data = data.to(device)

    # Split-aware: train calibrator on train+val-only graph to prevent test leakage
    if split_aware:
        idx_tv_torch = torch.tensor(idx_trainval, dtype=torch.long, device=device)

        data_train = Data(
            x=data.x[idx_tv_torch],
            edge_index=torch.tensor(edge_index_tv, dtype=torch.long, device=device),  # local tv ids
            edge_weight=torch.tensor(edge_weight_tv, dtype=torch.float, device=device),
        )

        train_mask_tv = torch.tensor(train_mask[idx_trainval], dtype=torch.bool, device=device)
        val_mask_tv = torch.tensor(val_mask[idx_trainval], dtype=torch.bool, device=device)
        test_mask_tv = torch.zeros(idx_tv_torch.numel(), dtype=torch.bool, device=device)

        data_train.train_mask = train_mask_tv
        data_train.val_mask = val_mask_tv
        data_train.test_mask = test_mask_tv
        data_train.y = data.y[idx_tv_torch]
        data_train.logits = data.logits[idx_tv_torch]

        data_for_train = data_train
    else:
        data_for_train = data

    calibrator = GoGTemperatureGNN(
        in_dim=data.x.shape[1],
        hidden_dim=int(cfg["calibrator_hidden_dim"]),
        gnn_type=str(cfg["calibrator_gnn_type"]),
        dropout=float(cfg["calibrator_dropout"]),
        T0=float(cfg["calibrator_T0"]),
    ).to(device)

    # Forward sanity check
    with torch.no_grad():
        T = calibrator(data_for_train)

    print("[OK] Calibrator forward pass")
    print("  T shape:", T.shape)
    print("  T stats: min =", T.min().item(), ", max =", T.max().item())

    assert T.shape[0] == data_for_train.x.shape[0]
    assert torch.all(T > 0)

    print("[OK] Temperature sanity check passed")

    # 9) Train calibrator on val split only (post-hoc) 
    lr = float(cfg["calibrator_lr"])
    weight_decay = float(cfg["calibrator_weight_decay"])
    max_epochs = int(cfg["calibrator_max_epochs"])
    patience = int(cfg["calibrator_patience"])

    optimizer = torch.optim.Adam(calibrator.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0

    # ---- Truly post-hoc: use ONLY validation nodes as labeled calibration data ----
    calib_frac = float(cfg.get("calib_train_frac", 0.8))
    calib_frac = max(0.1, min(0.9, calib_frac))

    calib_idx = torch.where(data_for_train.val_mask)[0]
    if calib_idx.numel() < 2:
        raise ValueError("[ERROR] Need at least 2 validation nodes for post-hoc calibration split")

    g = torch.Generator(device=device)
    g.manual_seed(seed)
    perm = calib_idx[torch.randperm(calib_idx.numel(), generator=g)]

    n_calib_train = int(round(calib_frac * float(calib_idx.numel())))
    n_calib_train = max(1, min(n_calib_train, calib_idx.numel() - 1))

    calib_train_idx = perm[:n_calib_train]
    calib_es_idx = perm[n_calib_train:]

    calib_train_mask = torch.zeros_like(data_for_train.val_mask)
    calib_es_mask = torch.zeros_like(data_for_train.val_mask)
    calib_train_mask[calib_train_idx] = True
    calib_es_mask[calib_es_idx] = True

    print(f"[INFO] Post-hoc calibration split: calib_train={calib_train_mask.sum().item()} | calib_es={calib_es_mask.sum().item()}")

    for epoch in range(1, max_epochs + 1):
        calibrator.train()
        optimizer.zero_grad()

        T = calibrator(data_for_train)  # (N,)
        scaled_logits = data_for_train.logits / T.unsqueeze(1)  # (N, C)

        # ---- TRAIN loss ----
        ce_loss = F.cross_entropy(
            scaled_logits[calib_train_mask],
            data_for_train.y[calib_train_mask]
        )

        # ---- Laplacian smoothness on log(T) ----
        logT = torch.log(T + 1e-12)
        src, dst = data_for_train.edge_index
        w = (
            data_for_train.edge_weight
            if hasattr(data_for_train, "edge_weight") and data_for_train.edge_weight is not None
            else torch.ones_like(src, dtype=logT.dtype)
        )
        smooth_loss = torch.mean(w * (logT[src] - logT[dst]) ** 2)

        # ---- TS anchoring (log-T prior towards global TS) ----
        lambda_ts = float(cfg["lambda_ts"])

        logT = torch.log(T + 1e-12)
        logT_ts = torch.log(torch.tensor(T_ts, device=logT.device))

        ts_anchor_loss = torch.mean((logT - logT_ts) ** 2)

        loss = ce_loss + lambda_T * smooth_loss + lambda_ts * ts_anchor_loss
        loss.backward()
        optimizer.step()

        # VAL NLL for early stopping
        with torch.no_grad():
            val_logits = scaled_logits[calib_es_mask]
            val_labels = data_for_train.y[calib_es_mask]
            val_loss_val = float(F.cross_entropy(val_logits, val_labels).cpu())

        # Compute current VAL ECE (for monitoring; not used for optimization)
        with torch.no_grad():
            probs_val_cal = probs_from_logits_torch(scaled_logits[calib_es_mask])
            labels_val_now = data_for_train.y[calib_es_mask]
            val_ece_cal = ece_numpy(
                probs_val_cal.detach().cpu().numpy(),
                labels_val_now.detach().cpu().numpy(),
                n_bins=int(cfg["ece_n_bins"])
            )

        if val_loss_val < best_val_loss - 1e-6:
            best_val_loss = val_loss_val
            best_state = copy.deepcopy(calibrator.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"[Calib] Epoch {epoch:03d} | val NLL: {val_loss_val:.6f} | "
                f"val ECE: {val_ece_cal:.6f} | best NLL: {best_val_loss:.6f}"
            )

        if patience_counter >= patience:
            print(f"[Calib] Early stopping at epoch {epoch} (best val NLL: {best_val_loss:.6f})")
            break

    # load best calibrator
    if best_state is not None:
        calibrator.load_state_dict(best_state)
        print("[OK] Loaded best calibrator state")

    # make plots

    # Store outputs under: training_outputs/<GNN_TYPE>/<DATASET>/<EXPERIMENT_ID>/gog_calibration
    plots_dir = os.path.join(
        root_dir,
        "training_outputs",
        gnn_type.upper(),
        dataset_name.upper(),
        experiment_id,
        "gog_calibration",
    )
    os.makedirs(plots_dir, exist_ok=True)


    # 10) Evaluate on test 
    calibrator.eval()
    with torch.no_grad():
        T = calibrator(data)  # (N,)
        scaled_logits = data.logits / T.unsqueeze(1)
        probs_cal = probs_from_logits_torch(scaled_logits)
        probs_uncal = probs_from_logits_torch(data.logits)
        probs_ts = probs_from_logits_torch(data.logits / T_ts)  # temperature scaling probs

    # Select test subset
    test_idx = data.test_mask
    labels_test = data.y[test_idx]
    probs_uncal_test = probs_uncal[test_idx]
    probs_cal_test = probs_cal[test_idx]
    probs_ts_test = probs_ts[test_idx]

    num_classes = data.logits.shape[1]

    # NLL/Brier (torch)
    nll_uncal = nll_torch(probs_uncal_test, labels_test)
    nll_cal = nll_torch(probs_cal_test, labels_test)
    nll_ts = nll_torch(probs_ts_test, labels_test)

    brier_uncal = brier_torch(probs_uncal_test, labels_test, num_classes)
    brier_cal = brier_torch(probs_cal_test, labels_test, num_classes)
    brier_ts = brier_torch(probs_ts_test, labels_test, num_classes)

    # ECE (numpy)
    ece_uncal = ece_numpy(probs_uncal_test.cpu().numpy(), labels_test.cpu().numpy(), n_bins=int(cfg["ece_n_bins"]))
    ece_cal = ece_numpy(probs_cal_test.cpu().numpy(), labels_test.cpu().numpy(), n_bins=int(cfg["ece_n_bins"]))
    ece_ts = ece_numpy(probs_ts_test.cpu().numpy(), labels_test.cpu().numpy(), n_bins=int(cfg["ece_n_bins"]))

    print("\n===== TEST METRICS =====")
    print(f"Uncalibrated: NLL={nll_uncal:.6f} | Brier={brier_uncal:.6f} | ECE={ece_uncal:.6f}")
    print(f"TS (global) : NLL={nll_ts:.6f} | Brier={brier_ts:.6f} | ECE={ece_ts:.6f}")
    print(f"GoG-Calibr. : NLL={nll_cal:.6f} | Brier={brier_cal:.6f} | ECE={ece_cal:.6f}")
    print("========================\n")


    # ---- RELIABILITY DIAGRAMS ----
    reliability_diagram(
        probs_uncal_test.cpu().numpy(),
        labels_test.cpu().numpy(),
        n_bins=int(cfg["ece_n_bins"]),
        save_path=os.path.join(plots_dir, "reliability_uncal.png"),
        title="Reliability Diagram (Uncalibrated)",
    )

    reliability_diagram(
        probs_ts_test.cpu().numpy(),
        labels_test.cpu().numpy(),
        n_bins=int(cfg["ece_n_bins"]),
        save_path=os.path.join(plots_dir, "reliability_ts.png"),
        title="Reliability Diagram (Temperature Scaling)",
    )

    reliability_diagram(
        probs_cal_test.cpu().numpy(),
        labels_test.cpu().numpy(),
        n_bins=int(cfg["ece_n_bins"]),
        save_path=os.path.join(plots_dir, "reliability_gog.png"),
        title="Reliability Diagram (GoG Calibration)",
    )

    # ---- MOVING-AVERAGE CALIBRATION ----
    moving_average_calibration(
        probs_uncal_test.cpu().numpy(),
        labels_test.cpu().numpy(),
        window_size=int(cfg["moving_avg_window_size"]),
        save_path=os.path.join(plots_dir, "moving_uncal.png"),
        title="Moving-average Calibration (Uncalibrated)",
    )

    moving_average_calibration(
        probs_ts_test.cpu().numpy(),
        labels_test.cpu().numpy(),
        window_size=int(cfg["moving_avg_window_size"]),
        save_path=os.path.join(plots_dir, "moving_ts.png"),
        title="Moving-average Calibration (Temperature Scaling)",
    )

    moving_average_calibration(
        probs_cal_test.cpu().numpy(),
        labels_test.cpu().numpy(),
        window_size=int(cfg["moving_avg_window_size"]),
        save_path=os.path.join(plots_dir, "moving_gog.png"),
        title="Moving-average Calibration (GoG Calibration)",
    )

    # ---- CSV LOGGING ----
    log_gog_results(
        root_dir=root_dir,
        experiment_id=experiment_id,
        dataset=dataset_name,
        gnn_type=gnn_type,
        method="uncalibrated",
        nll=nll_uncal,
        brier=brier_uncal,
        ece=ece_uncal,
        k=gog_k,
        seed=seed,
        split_aware=split_aware,
        lambda_T=lambda_T,
        neighbor_use_edge_weight=neighbor_use_edge_weight,
        calibrator_gnn_type=calibrator_gnn_type,
    )

    log_gog_results(
        root_dir=root_dir,
        experiment_id=experiment_id,
        dataset=dataset_name,
        gnn_type=gnn_type,
        method="TS",
        nll=nll_ts,
        brier=brier_ts,
        ece=ece_ts,
        k=gog_k,
        seed=seed,
        split_aware=split_aware,
        lambda_T=lambda_T,
        neighbor_use_edge_weight=neighbor_use_edge_weight,
        calibrator_gnn_type=calibrator_gnn_type,
    )

    log_gog_results(
        root_dir=root_dir,
        experiment_id=experiment_id,
        dataset=dataset_name,
        gnn_type=gnn_type,
        method="GoG",
        nll=nll_cal,
        brier=brier_cal,
        ece=ece_cal,
        k=gog_k,
        seed=seed,
        split_aware=split_aware,
        lambda_T=lambda_T,
        neighbor_use_edge_weight=neighbor_use_edge_weight,
        calibrator_gnn_type=calibrator_gnn_type,
    )

    print(f"[OK] Results logged to monitoring/{gnn_type.upper()}/{dataset_name.upper()}/gog_calibration_logs.csv")

    with torch.no_grad():
        T_test = T[data.test_mask]
    print("[INFO] T_test stats:", float(T_test.min()), float(T_test.max()), float(T_test.mean()))


if __name__ == "__main__":
    main()