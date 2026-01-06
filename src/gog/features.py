import numpy as np


def entropy(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return -np.sum(probs * np.log(probs + eps), axis=1)


def margin(probs: np.ndarray) -> np.ndarray:
    # difference between top-1 and top-2 probs
    part = np.partition(probs, -2, axis=1)
    top2 = part[:, -2:]
    top2_sorted = np.sort(top2, axis=1)
    return top2_sorted[:, 1] - top2_sorted[:, 0]


def topk_sorted_probs(probs: np.ndarray, k: int) -> np.ndarray:
    k = min(k, probs.shape[1])
    idx = np.argpartition(-probs, k - 1, axis=1)[:, :k]
    topk = np.take_along_axis(probs, idx, axis=1)
    topk.sort(axis=1)
    return topk[:, ::-1]  # descending


def build_gog_node_features(
    probs: np.ndarray,
    topk: int = 2,
) -> np.ndarray:
    """
    probs: (N, C) predicted probabilities per graph
    returns X: (N, F)
    """
    conf = probs.max(axis=1, keepdims=True)
    ent = entropy(probs).reshape(-1, 1)
    mar = margin(probs).reshape(-1, 1)
    topk_p = topk_sorted_probs(probs, topk)

    X = np.concatenate([topk_p, conf, ent, mar], axis=1)
    return X

def build_gog_node_features_v2(
    probs: np.ndarray,
    edge_index: np.ndarray,
    topk: int = 2,
    edge_weight: np.ndarray | None = None,
    use_edge_weight: bool = False,
) -> np.ndarray:
    """
    V2 = V1 features + neighbor-relative features computed on the GoG.

    V1 (per node i):
      - topk sorted probs
      - confidence
      - entropy
      - margin

    V2 adds:
      - neighbor_mean_conf
      - neighbor_mean_entropy
      - neighbor_agreement (fraction of neighbors with same predicted class)
      - conf_gap = conf - neighbor_mean_conf

    edge_index: (2, E) numpy array
    """
    # ---- V1 base features ----
    X_v1 = build_gog_node_features(probs, topk=topk)  # uses your existing V1
    N = probs.shape[0]

    # per-node primitives
    conf = probs.max(axis=1)                      # (N,)
    preds = probs.argmax(axis=1).astype(np.int64) # (N,)
    ent = entropy(probs)                          # (N,)

    # ---- Neighbor aggregation (from edge_index src->dst) ----
    src = edge_index[0].astype(np.int64)
    dst = edge_index[1].astype(np.int64)

    if use_edge_weight:
        if edge_weight is None:
            raise ValueError("[ERROR] use_edge_weight=True but edge_weight is None")

        # Start from raw similarities
        w = edge_weight.astype(np.float32)

        # Cosine similarities can be negative; clamp to keep weights nonnegative
        w = np.maximum(w, 0.0)

        # Row-normalize outgoing weights so that for each node i, sum_{j in N(i)} w_ij = 1
        w_sum = np.zeros(N, dtype=np.float32)
        np.add.at(w_sum, src, w)
        w = w / (w_sum[src] + 1e-12)
    else:
        # Uniform neighbor weighting
        w = np.ones_like(src, dtype=np.float32)

    # sums over neighbors
    neigh_conf_sum = np.zeros(N, dtype=np.float32)
    neigh_ent_sum = np.zeros(N, dtype=np.float32)
    neigh_agree_sum = np.zeros(N, dtype=np.float32)
    neigh_w_sum = np.zeros(N, dtype=np.float32)

    agree_edge = (preds[src] == preds[dst]).astype(np.float32)

    np.add.at(neigh_conf_sum, src, w * conf[dst])
    np.add.at(neigh_ent_sum,  src, w * ent[dst])
    np.add.at(neigh_agree_sum, src, w * agree_edge)
    np.add.at(neigh_w_sum,    src, w)

    # avoid divide-by-zero (shouldn't happen with kNN, but safe)
    denom = np.maximum(neigh_w_sum, 1e-12)

    neigh_mean_conf = (neigh_conf_sum / denom).reshape(-1, 1)
    neigh_mean_ent  = (neigh_ent_sum / denom).reshape(-1, 1)
    neigh_agreement = (neigh_agree_sum / denom).reshape(-1, 1)

    conf_gap = (conf.reshape(-1, 1) - neigh_mean_conf)

    X_v2 = np.concatenate([X_v1, neigh_mean_conf, neigh_mean_ent, neigh_agreement, conf_gap], axis=1)
    return X_v2