"""
gog_calibration.py

End-to-end calibration pipeline for **graph-level** GNN classifiers.

Inputs:
  - Precomputed backbone outputs saved by `training.py` as a single `.npz` file containing
    `train` / `val` / `test` dicts with logits, probs, embeddings, labels, and graph metadata.

Core idea (Graph-of-Graphs / GoG):
  - Treat each *graph sample* as a node in a new graph (the GoG).
  - Connect nodes via kNN using a calibration-aware similarity (hybrid embedding + prob-shape + optional JS).
  - Train a calibrator GNN (GATS) on this GoG to predict a per-sample temperature T>0.

Safety / invariants enforced in this script:
  - **Split-aware topology**: the GoG used for calibrator training is built ONLY on Train+Val nodes.
    Test nodes only receive incoming edges (Train/Val -> Test) for inference, preventing leakage.
  - **Mutual kNN** for the Train/Val subgraph, then made undirected.
  - **Repo-faithful GATS protocol**: optimize CE on VAL nodes, early-stop on TRAIN nodes.

Outputs:
  - Test metrics (NLL, Brier, ECE) for: uncalibrated, temperature scaling (TS), and GoG+GATS.
  - Reliability / moving-average calibration plots.
  - CSV logging under `monitoring/<GNN>/<DATASET>/gog_calibration_logs.csv`.
"""

import os
import json
import sys
import numpy as np
import torch
import copy
import torch.nn.functional as F
import csv

from datetime import datetime

# ============================================================
# Reproducibility
# ------------------------------------------------------------
# Calibration evaluation is sensitive: small randomness can
# change ECE/NLL noticeably. We therefore use deterministic
# settings wherever possible.
# ============================================================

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


# ============================================================
# Path setup
# ------------------------------------------------------------
# Ensures `from src....` imports work even when running this
# file directly via `python scripts/gog_calibration.py`.
# ============================================================

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

CONFIG_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs", "gog_calibration.txt"))

# ============================================================
# Baselines + evaluation helpers
# ------------------------------------------------------------
# TS: classic global temperature scaling baseline (fit on VAL).
# Metrics: NLL / Brier / ECE for evaluation and reporting.
# ============================================================

from src.calibrators.temperature_scaling import fit_temperature_scaling
from src.evaluation.metrics import probs_from_logits_torch, nll_torch, brier_torch, ece_numpy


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
    neighbor_use_edge_weight: bool,
    gog_sim_threshold: float,
    gog_sim_alpha: float,
    agreement_mode: str,
    js_weight: float,
    gats_lr: float,
    gats_patience: int,
    gats_weight_decay: float,
):
    """
    Append a single row to a CSV log file so we can aggregate results later.

    Log path is grouped by model/dataset:
      monitoring/<GNN_TYPE>/<DATASET>/gog_calibration_logs.csv

    The file is created with a header on first write.
    """
    monitoring_dir = os.path.join(root_dir, "monitoring", gnn_type.upper(), dataset.upper())
    os.makedirs(monitoring_dir, exist_ok=True)

    csv_path = os.path.join(monitoring_dir, "gog_calibration_logs.csv")
    file_exists = os.path.isfile(csv_path)

    with open(csv_path, mode="a", newline="") as f:
        writer = csv.writer(f)

        # Header only once (when file does not exist yet)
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
                "neighbor_use_edge_weight",
                "gog_sim_threshold",
                "gog_sim_alpha",
                "agreement_mode",
                "js_weight",
                "gats_lr",
                "gats_patience",
                "gats_weight_decay",
                "timestamp",
            ])

        # One row per run/method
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
            int(bool(neighbor_use_edge_weight)),
            f"{float(gog_sim_threshold):.6f}",
            f"{float(gog_sim_alpha):.6f}",
            str(agreement_mode),
            f"{float(js_weight):.6f}",
            f"{float(gats_lr):.6f}",
            int(gats_patience),
            f"{float(gats_weight_decay):.6f}",
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        ])


def main():
    # ==============================
    # 1) Imports (deferred)
    # ==============================
    # We defer some imports to runtime so that if anything hangs,
    # we can identify whether it’s before/at torch_geometric import.
    from torch_geometric.data import Data

    # Calibrators (GATS-only pipeline)
    try:
        from src.calibrators.gats_attention_ts import GoGGATS  # noqa: F811
    except Exception:
        GoGGATS = None  # noqa: F811

    # GoG construction utilities
    from src.gog.knn import (  # noqa: F811
        knn_hybrid_cosine_graph,
        knn_cross_hybrid_edges,
        make_undirected,
        mutual_knn,
    )

    # Node feature builder (GATS version)
    from src.gog.features import (  # noqa: F811
        build_gog_node_features_gats,
    )

    # Experiment I/O (load backbone outputs + merge splits)
    from src.io.experiment_io import (
        get_experiment_dir,
        find_npz_in_experiment_dir,
        load_experiment_outputs,
        merge_splits,
    )

    # Plotting helpers
    from src.evaluation.plots import reliability_diagram, moving_average_calibration  # noqa: F811

    # ==============================
    # 2) Load config + basic setup
    # ==============================
    if not os.path.isfile(CONFIG_PATH):
        raise FileNotFoundError(f"[ERROR] Missing config file: {CONFIG_PATH}")

    with open(CONFIG_PATH, "r") as f:
        cfg = json.load(f)

    # Minimal required keys for this script to locate the correct outputs
    for k in ["experiment_id", "root_dir", "dataset_name", "model_name"]:
        if k not in cfg:
            raise KeyError(f"[ERROR] Missing required key in gog_calibration config: '{k}'")

    experiment_id = cfg["experiment_id"]
    root_dir = cfg["root_dir"]

    # Reproducibility
    seed = int(cfg.get("seed", 0))
    set_global_seed(seed, deterministic=True)

    # Device selection (respects config, falls back to CPU if CUDA unavailable)
    cfg_device = str(cfg.get("device", "cpu")).lower()
    if cfg_device.startswith("cuda"):
        device = torch.device(cfg_device) if torch.cuda.is_available() else torch.device("cpu")
    else:
        device = torch.device("cpu")

    # ==============================
    # 3) Locate and load backbone outputs (.npz)
    # ==============================
    dataset_name = str(cfg["dataset_name"])
    gnn_type = str(cfg["model_name"])

    # training_outputs/<MODEL>/<DATASET>/<EXPERIMENT_ID>/
    exp_dir = get_experiment_dir(
        root_dir,
        experiment_id,
        dataset_name=dataset_name,
        model_name=gnn_type,
    )
    npz_path = find_npz_in_experiment_dir(exp_dir)
    print(f"[OK] Found outputs: {npz_path}")

    # The npz stores dicts for train/val/test.
    train, val, test = load_experiment_outputs(npz_path)
    print("[OK] Loaded splits:", {
        "train": len(train["labels"]),
        "val": len(val["labels"]),
        "test": len(test["labels"])
    })

    # Sanity check: these keys must exist for GoG building + evaluation.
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

    # ==============================
    # 4) Merge splits and build masks
    # ==============================
    # We concatenate train/val/test arrays to create a single global index space.
    # Masks indicate which nodes belong to which split.
    merged, train_mask, val_mask, test_mask = merge_splits(train, val, test)
    print("[OK] Merged splits")
    print("  Total graphs:", merged["embeddings"].shape[0])
    print("  Train / Val / Test sizes:", train_mask.sum(), val_mask.sum(), test_mask.sum())

    # Basic mask sanity checks (no overlap)
    assert train_mask.sum() == len(train["labels"])
    assert val_mask.sum() == len(val["labels"])
    assert test_mask.sum() == len(test["labels"])
    assert not np.any(train_mask & val_mask)
    assert not np.any(train_mask & test_mask)
    assert not np.any(val_mask & test_mask)
    print("[OK] Masks sanity check passed")

    # ==============================
    # 5) Build GoG topology (split-aware)
    # ==============================
    # GoG nodes = original graph samples.
    # GoG edges = kNN connections based on similarity.
    # Split-aware rule:
    #   - Train/Val nodes connect among themselves (undirected after mutual kNN).
    #   - Test nodes ONLY receive edges from Train/Val (tv -> test), never the reverse.
    gog_k = int(cfg["gog_k"])
    gog_sim_alpha = float(cfg.get("gog_sim_alpha", 0.5))
    gog_sim_prob_topk = cfg.get("gog_sim_prob_topk", 10)
    gog_sim_threshold = float(cfg.get("gog_sim_threshold", 0.0))

    # Calibration-aware topology tweaks (implemented in src/gog/knn.py)
    gog_js_weight = float(cfg.get("js_weight", 0.5))
    gog_agreement_mode = str(cfg.get("agreement_mode", "off")).strip().lower()  # off|drop|downweight
    gog_agreement_downweight = float(cfg.get("agreement_downweight", 0.5))

    # Global index arrays for the two groups:
    # idx_trainval = indices of nodes that belong to Train or Val
    # idx_test     = indices of nodes that belong to Test
    idx_trainval = np.where(train_mask | val_mask)[0]
    idx_test = np.where(test_mask)[0]

    # (a) Train/Val-only subgraph (LOCAL indexing 0..N_tv-1)
    emb_tv = merged["embeddings"][idx_trainval]
    probs_tv = merged["probs"][idx_trainval]

    # Build kNN on Train/Val nodes only (local ids)
    edge_index_tv, edge_weight_tv = knn_hybrid_cosine_graph(
        emb_tv,
        probs_tv,
        k=gog_k,
        alpha=gog_sim_alpha,
        prob_topk=gog_sim_prob_topk,
        sim_threshold=gog_sim_threshold,
        js_weight=gog_js_weight,
        agreement_mode=gog_agreement_mode,
        agreement_downweight=gog_agreement_downweight,
    )

    # Keep only mutual edges (i->j and j->i) to stabilize topology
    edge_index_tv, edge_weight_tv = mutual_knn(edge_index_tv, edge_weight_tv)

    # Make train/val subgraph undirected (add reverse edges)
    edge_index_tv, edge_weight_tv = make_undirected(edge_index_tv, edge_weight_tv, normalize=False)

    # Convert local tv node ids -> global node ids (needed for full-graph inference)
    # edge_index_tv:        (2, E) with ids in [0, N_tv)
    # edge_index_tv_global: (2, E) with ids in original global node space [0, N_total)
    edge_index_tv_global = np.stack([
        idx_trainval[edge_index_tv[0]],
        idx_trainval[edge_index_tv[1]],
    ], axis=0).astype(np.int64)
    edge_weight_tv_global = edge_weight_tv.astype(np.float32)

    # (b) Directed edges Train/Val -> Test (no leakage: no Test -> Train/Val)
    emb_test = merged["embeddings"][idx_test]
    probs_test = merged["probs"][idx_test]

    edge_index_cross_local, edge_weight_cross = knn_cross_hybrid_edges(
        query_embeddings=emb_test,   # query = test nodes
        ref_embeddings=emb_tv,       # ref   = train/val nodes
        query_probs=probs_test,
        ref_probs=probs_tv,
        k=gog_k,
        alpha=gog_sim_alpha,
        prob_topk=gog_sim_prob_topk,
        sim_threshold=gog_sim_threshold,
        js_weight=gog_js_weight,
        agreement_mode=gog_agreement_mode,
        agreement_downweight=gog_agreement_downweight,
    )

    # Map ref/query local indices -> global indices
    # edge_index_cross_local: src in [0, N_tv), dst in [0, N_test)
    src_global = idx_trainval[edge_index_cross_local[0]]
    dst_global = idx_test[edge_index_cross_local[1]]
    edge_index_cross_global = np.stack([src_global, dst_global], axis=0).astype(np.int64)

    # Full inference graph edges:
    #  - train/val undirected edges (global)
    #  - train/val -> test directed edges (global)
    edge_index = np.concatenate([edge_index_tv_global, edge_index_cross_global], axis=1)
    edge_weight = np.concatenate([edge_weight_tv_global, edge_weight_cross.astype(np.float32)], axis=0)

    print("[INFO] Split-aware GoG enabled")
    print(f"[INFO]   train/val nodes: {len(idx_trainval)} | test nodes: {len(idx_test)}")
    print(f"[INFO]   train/val edges (undirected): {edge_index_tv_global.shape[1]} | cross edges (tv->test): {edge_index_cross_global.shape[1]}")
    print("[OK] GoG edges built")
    print("  edge_index shape:", edge_index.shape)
    print("  edge_weight shape:", edge_weight.shape)

    # Graph-level sanity checks
    num_nodes = merged["embeddings"].shape[0]
    num_edges = edge_index.shape[1]
    assert edge_index.shape[0] == 2
    assert num_edges > 0
    assert edge_index.max() < num_nodes
    assert edge_index.min() >= 0

    avg_degree = num_edges / num_nodes
    print(f"[INFO] GoG avg degree ≈ {avg_degree:.2f}")

    # ==============================
    # 6) Compute auxiliary similarity-to-trainval features
    # ==============================
    # GATS-style additional signals:
    # For each node, compute how strongly it connects to Train/Val nodes.
    # Here we aggregate edge weights into:
    #   - sim_max_tv  : max similarity coming from a TV neighbor
    #   - sim_mean_tv : mean similarity over TV neighbors
    sim_max_tv = np.zeros(num_nodes, dtype=np.float32)
    sim_sum_tv = np.zeros(num_nodes, dtype=np.float32)
    sim_cnt_tv = np.zeros(num_nodes, dtype=np.float32)

    def _accumulate(dst_idx: np.ndarray, w: np.ndarray):
        """Accumulate per-destination similarity statistics."""
        if dst_idx.size == 0:
            return
        np.maximum.at(sim_max_tv, dst_idx, w)
        np.add.at(sim_sum_tv, dst_idx, w)
        np.add.at(sim_cnt_tv, dst_idx, 1.0)

    # Train/Val subgraph edges contribute to Train/Val destinations
    _accumulate(edge_index_tv_global[1], edge_weight_tv_global.astype(np.float32))
    # Cross edges Train/Val -> Test contribute to Test destinations
    _accumulate(edge_index_cross_global[1], edge_weight_cross.astype(np.float32))

    sim_mean_tv = sim_sum_tv / np.maximum(sim_cnt_tv, 1.0)
    sim_to_trainval = np.stack([sim_max_tv, sim_mean_tv], axis=1)

    # ==============================
    # 7) Build GoG node features (GATS version) + normalize/clip
    # ==============================
    # These features are computed per GoG node and typically include:
    #  - summary statistics of probs/logits (top-k, entropy-like shape, etc.)
    #  - neighbor-based aggregations over the GoG topology
    #  - optional graph structural stats carried from the original dataset
    topk_probs = int(cfg["gog_topk_probs"])
    neighbor_use_edge_weight = bool(cfg["neighbor_use_edge_weight"])
    gog_topk_logits = int(cfg.get("gog_topk_logits", 2))

    X = build_gog_node_features_gats(
        probs=merged["probs"],
        logits=merged["logits"],
        edge_index=edge_index,
        topk_probs=topk_probs,
        topk_logits=gog_topk_logits,
        edge_weight=edge_weight,
        use_edge_weight=neighbor_use_edge_weight,
        sim_to_trainval=sim_to_trainval,
        graph_stats=(merged["graph_stats"]),
    )

    print(f"[INFO] use_edge_weight={neighbor_use_edge_weight}")
    print("[OK] GoG node features built")
    print("  X shape:", X.shape)
    print("  Feature stats:")
    print("    min:", X.min(axis=0))
    print("    max:", X.max(axis=0))

    assert X.shape[0] == merged["probs"].shape[0]
    assert not np.isnan(X).any()
    assert not np.isinf(X).any()
    print("[OK] Node feature sanity check passed")

    # Normalize features using Train+Val only (prevents using Test statistics)
    idx_norm = np.where(train_mask | val_mask)[0]
    feat_mean = X[idx_norm].mean(axis=0, keepdims=True)
    feat_std = X[idx_norm].std(axis=0, keepdims=True) + 1e-12
    X = (X - feat_mean) / feat_std

    # Optional clipping (post z-score) for stability
    clip_value = float(cfg.get("feature_clip_value", 5.0))
    clip_mode = str(cfg.get("feature_clip_mode", "all")).lower()  # "all" | "neighbor_only" | "none"
    if clip_mode not in {"all", "neighbor_only", "none"}:
        raise ValueError(f"[ERROR] feature_clip_mode must be one of {{'all','neighbor_only','none'}}, got: {clip_mode}")

    if clip_mode == "all":
        X = np.clip(X, -clip_value, clip_value)
    elif clip_mode == "neighbor_only":
        if X.shape[1] < 4:
            raise ValueError("[ERROR] Unexpected feature dimension for neighbor_only clipping")
        X[:, -4:] = np.clip(X[:, -4:], -clip_value, clip_value)
    else:
        pass  # none

    # ==============================
    # 8) Build PyG Data objects (full graph and train/val-only graph)
    # ==============================
    # Full graph is used for inference (includes test nodes).
    data = Data(
        x=torch.tensor(X, dtype=torch.float),
        edge_index=torch.tensor(edge_index, dtype=torch.long),
        edge_weight=torch.tensor(edge_weight, dtype=torch.float),
    )

    # Masks + labels/logits for all nodes
    data.train_mask = torch.tensor(train_mask, dtype=torch.bool)
    data.val_mask = torch.tensor(val_mask, dtype=torch.bool)
    data.test_mask = torch.tensor(test_mask, dtype=torch.bool)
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
    assert data.train_mask.sum().item() == train_mask.sum()
    assert data.val_mask.sum().item() == val_mask.sum()
    assert data.test_mask.sum().item() == test_mask.sum()
    print("[OK] GoG Data sanity check passed")

    # ==============================
    # 9) Baseline: Temperature Scaling (TS) on VAL
    # ==============================
    # Global TS learns ONE temperature scalar T on validation data.
    with torch.no_grad():
        logits_val = data.logits[data.val_mask]
        labels_val = data.y[data.val_mask]

    T_ts = fit_temperature_scaling(logits_val, labels_val, max_iter=int(cfg["ts_max_iter"]))
    print(f"[TS] Learned temperature T = {T_ts:.6f}")

    # ==============================
    # 10) Initialize and train GATS calibrator (repo-faithful)
    # ==============================
    # GoG+GATS learns a per-node temperature T_i using graph structure + features.
    data = data.to(device)

    # Split-aware training graph: only Train+Val nodes with local ids [0..N_tv)
    idx_tv_torch = torch.tensor(idx_trainval, dtype=torch.long, device=device)

    data_train = Data(
        x=data.x[idx_tv_torch],
        edge_index=torch.tensor(edge_index_tv, dtype=torch.long, device=device),  # local ids
        edge_weight=torch.tensor(edge_weight_tv, dtype=torch.float, device=device),
    )

    # Local masks for tv-only graph
    train_mask_tv = torch.tensor(train_mask[idx_trainval], dtype=torch.bool, device=device)
    val_mask_tv = torch.tensor(val_mask[idx_trainval], dtype=torch.bool, device=device)
    test_mask_tv = torch.zeros(idx_tv_torch.numel(), dtype=torch.bool, device=device)

    data_train.train_mask = train_mask_tv
    data_train.val_mask = val_mask_tv
    data_train.test_mask = test_mask_tv
    data_train.y = data.y[idx_tv_torch]
    data_train.logits = data.logits[idx_tv_torch]

    data_for_train = data_train

    if GoGGATS is None:
        raise ImportError(
            "[ERROR] This script is GATS-only, but src/calibrators/gats_attention_ts.py (GoGGATS) "
            "was not found or failed to import."
        )

    calibrator = GoGGATS(
        num_classes=int(data.logits.shape[1]),
        heads=int(cfg.get("gats_heads", 8)),
        bias=float(cfg.get("gats_bias", 1.0)),
        bfs_depth=int(cfg.get("gats_bfs_depth", 2)),
    ).to(device)

    # Calibrator must know the training graph structure (tv-only for training)
    calibrator.set_graph(
        edge_index=data_for_train.edge_index,
        train_mask=data_for_train.train_mask,
        dist_to_train=None,
    )

    # Forward sanity check: GATS consumes logits and outputs per-node T>0
    with torch.no_grad():
        T = calibrator(data_for_train.logits)

    print("[OK] Calibrator forward pass")
    print("  T shape:", T.shape)
    print("  T stats: min =", T.min().item(), ", max =", T.max().item())
    assert T.shape[0] == data_for_train.x.shape[0]
    assert torch.all(T > 0)
    print("[OK] Temperature sanity check passed")

    # Repo-faithful GATS protocol:
    #   - optimizer steps on VAL nodes (calibration training split)
    #   - early-stop monitored on TRAIN nodes
    lr = float(cfg.get("gats_lr", 0.01))
    weight_decay = float(cfg.get("gats_weight_decay", float(cfg.get("calibrator_weight_decay", 0.0))))
    max_epochs = int(cfg.get("gats_max_epochs", 2000))
    patience = int(cfg.get("gats_patience", 100))

    optimizer = torch.optim.Adam(calibrator.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0

    # Train on VAL, early-stop on TRAIN (exactly like GATS repo)
    calib_train_mask = data_for_train.val_mask.clone()   # optimizer updates
    calib_es_mask = data_for_train.train_mask.clone()    # early stopping monitor

    if calib_train_mask.sum().item() < 1:
        raise ValueError("[ERROR] GATS repo-faithful requires at least 1 VAL node for calibration training")
    if calib_es_mask.sum().item() < 1:
        raise ValueError("[ERROR] GATS repo-faithful requires at least 1 TRAIN node for early stopping")

    print(
        f"[INFO] GATS repo-faithful calibration masks: "
        f"train_on_val={calib_train_mask.sum().item()} | early_stop_on_train={calib_es_mask.sum().item()}"
    )

    for epoch in range(1, max_epochs + 1):
        calibrator.train()
        optimizer.zero_grad()

        # Predict per-node temperatures and scale logits
        T = calibrator(data_for_train.logits)  # (N,)
        scaled_logits = data_for_train.logits / T.unsqueeze(1)  # (N, C)

        # Optimize cross-entropy on VAL nodes only
        ce_loss = F.cross_entropy(
            scaled_logits[calib_train_mask],
            data_for_train.y[calib_train_mask]
        )
        loss = ce_loss
        loss.backward()
        optimizer.step()

        # Early stopping criterion: NLL on TRAIN nodes
        with torch.no_grad():
            val_logits = scaled_logits[calib_es_mask]
            val_labels = data_for_train.y[calib_es_mask]
            val_loss_val = float(F.cross_entropy(val_logits, val_labels).cpu())

        # Monitor ECE on the same early-stop split (not used for optimization)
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

    if best_state is not None:
        calibrator.load_state_dict(best_state)
        print("[OK] Loaded best calibrator state")

    # ==============================
    # 11) Evaluate on TEST + plots + CSV logging
    # ==============================
    # Store plots under: training_outputs/<MODEL>/<DATASET>/<EXPERIMENT_ID>/gog_calibration/
    plots_dir = os.path.join(
        root_dir,
        "training_outputs",
        gnn_type.upper(),
        dataset_name.upper(),
        experiment_id,
        "gog_calibration",
    )
    os.makedirs(plots_dir, exist_ok=True)

    calibrator.eval()
    with torch.no_grad():
        # IMPORTANT: For inference we switch the calibrator to the FULL graph
        # (it can then propagate information to test nodes through TV->test edges).
        calibrator.set_graph(
            edge_index=data.edge_index,
            train_mask=data.train_mask,
            dist_to_train=None,
        )

        # Per-node temperatures for all nodes
        T = calibrator(data.logits)  # (N,)

        # GoG-calibrated probabilities: logits scaled by per-node T_i
        scaled_logits = data.logits / T.unsqueeze(1)
        probs_cal = probs_from_logits_torch(scaled_logits)

        # Uncalibrated probabilities: raw backbone logits
        probs_uncal = probs_from_logits_torch(data.logits)

        # TS probabilities: raw logits scaled by global scalar T_ts
        probs_ts = probs_from_logits_torch(data.logits / T_ts)

    # Select only TEST subset for final reporting
    test_idx = data.test_mask
    labels_test = data.y[test_idx]
    probs_uncal_test = probs_uncal[test_idx]
    probs_cal_test = probs_cal[test_idx]
    probs_ts_test = probs_ts[test_idx]

    num_classes = data.logits.shape[1]

    # NLL/Brier (torch-based)
    nll_uncal = nll_torch(probs_uncal_test, labels_test)
    nll_cal = nll_torch(probs_cal_test, labels_test)
    nll_ts = nll_torch(probs_ts_test, labels_test)

    brier_uncal = brier_torch(probs_uncal_test, labels_test, num_classes)
    brier_cal = brier_torch(probs_cal_test, labels_test, num_classes)
    brier_ts = brier_torch(probs_ts_test, labels_test, num_classes)

    # ECE (numpy-based)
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
        neighbor_use_edge_weight=neighbor_use_edge_weight,
        gog_sim_threshold=gog_sim_threshold,
        gog_sim_alpha=gog_sim_alpha,
        agreement_mode=gog_agreement_mode,
        js_weight=gog_js_weight,
        gats_lr=lr,
        gats_patience=patience,
        gats_weight_decay=weight_decay,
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
        neighbor_use_edge_weight=neighbor_use_edge_weight,
        gog_sim_threshold=gog_sim_threshold,
        gog_sim_alpha=gog_sim_alpha,
        agreement_mode=gog_agreement_mode,
        js_weight=gog_js_weight,
        gats_lr=lr,
        gats_patience=patience,
        gats_weight_decay=weight_decay,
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
        neighbor_use_edge_weight=neighbor_use_edge_weight,
        gog_sim_threshold=gog_sim_threshold,
        gog_sim_alpha=gog_sim_alpha,
        agreement_mode=gog_agreement_mode,
        js_weight=gog_js_weight,
        gats_lr=lr,
        gats_patience=patience,
        gats_weight_decay=weight_decay,
    )

    print(f"[OK] Results logged to monitoring/{gnn_type.upper()}/{dataset_name.upper()}/gog_calibration_logs.csv")

    # Small diagnostic summary for the learned test-node temperatures
    with torch.no_grad():
        T_test = T[data.test_mask]
    print("[INFO] T_test stats:", float(T_test.min()), float(T_test.max()), float(T_test.mean()))


if __name__ == "__main__":
    main()