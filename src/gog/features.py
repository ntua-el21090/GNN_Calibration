import numpy as np


def entropy(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return -np.sum(probs * np.log(probs + eps), axis=1)


def margin(probs: np.ndarray) -> np.ndarray:
    part = np.partition(probs, -2, axis=1)
    top2 = part[:, -2:]
    top2_sorted = np.sort(top2, axis=1)
    return top2_sorted[:, 1] - top2_sorted[:, 0]


def topk_sorted_probs(probs: np.ndarray, k: int) -> np.ndarray:
    k = min(k, probs.shape[1])
    idx = np.argpartition(-probs, k - 1, axis=1)[:, :k]
    topk = np.take_along_axis(probs, idx, axis=1)
    topk.sort(axis=1)
    return topk[:, ::-1]


def topk_sorted_logits(logits: np.ndarray, k: int) -> np.ndarray:
    k = min(k, logits.shape[1])
    idx = np.argpartition(-logits, k - 1, axis=1)[:, :k]
    topk = np.take_along_axis(logits, idx, axis=1)
    topk.sort(axis=1)
    return topk[:, ::-1]


def _normalize_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / (n + eps)


def _cosine_pairwise(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    a_n = _normalize_rows(a, eps=eps)
    b_n = _normalize_rows(b, eps=eps)
    return np.sum(a_n * b_n, axis=1)


def _js_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    m = 0.5 * (p + q)
    kl_pm = np.sum(p * (np.log(p) - np.log(m)), axis=1)
    kl_qm = np.sum(q * (np.log(q) - np.log(m)), axis=1)
    return 0.5 * (kl_pm + kl_qm)


def build_gog_node_features(
    probs: np.ndarray,
    topk: int = 2,
) -> np.ndarray:
    conf = probs.max(axis=1, keepdims=True)
    ent = entropy(probs).reshape(-1, 1)
    mar = margin(probs).reshape(-1, 1)
    topk_p = topk_sorted_probs(probs, topk)
    return np.concatenate([topk_p, conf, ent, mar], axis=1)


def build_gog_node_features_v2(
    probs: np.ndarray,
    edge_index: np.ndarray,
    topk: int = 2,
    edge_weight: np.ndarray | None = None,
    use_edge_weight: bool = False,
) -> np.ndarray:
    """
    V2 = V1 + neighbor-relative features (INCOMING aggregation: j -> i).
    """
    X_v1 = build_gog_node_features(probs, topk=topk)
    N = probs.shape[0]

    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1).astype(np.int64)
    ent = entropy(probs)

    src = edge_index[0].astype(np.int64)
    dst = edge_index[1].astype(np.int64)

    if use_edge_weight:
        if edge_weight is None:
            raise ValueError("[ERROR] use_edge_weight=True but edge_weight is None")
        w = np.maximum(edge_weight.astype(np.float32), 0.0)
        w_sum = np.zeros(N, dtype=np.float32)
        np.add.at(w_sum, dst, w)
        w = w / (w_sum[dst] + 1e-12)
    else:
        w = np.ones_like(src, dtype=np.float32)
        w_sum = np.zeros(N, dtype=np.float32)
        np.add.at(w_sum, dst, w)

    denom = np.maximum(w_sum, 1e-12)

    neigh_conf_sum = np.zeros(N, dtype=np.float32)
    neigh_ent_sum = np.zeros(N, dtype=np.float32)
    neigh_agree_sum = np.zeros(N, dtype=np.float32)

    agree_edge = (preds[src] == preds[dst]).astype(np.float32)

    np.add.at(neigh_conf_sum, dst, w * conf[src])
    np.add.at(neigh_ent_sum, dst, w * ent[src])
    np.add.at(neigh_agree_sum, dst, w * agree_edge)

    neigh_mean_conf = (neigh_conf_sum / denom).reshape(-1, 1)
    neigh_mean_ent = (neigh_ent_sum / denom).reshape(-1, 1)
    neigh_agreement = (neigh_agree_sum / denom).reshape(-1, 1)

    conf_gap = (conf.reshape(-1, 1) - neigh_mean_conf)

    return np.concatenate([X_v1, neigh_mean_conf, neigh_mean_ent, neigh_agreement, conf_gap], axis=1)


def build_gog_node_features_gats(
    probs: np.ndarray,
    logits: np.ndarray,
    edge_index: np.ndarray,
    topk_probs: int = 2,
    topk_logits: int = 2,
    edge_weight: np.ndarray | None = None,
    use_edge_weight: bool = False,
    sim_to_trainval: np.ndarray | None = None,
    graph_stats: np.ndarray | None = None,
) -> np.ndarray:
    """
    GATS-aligned GoG node features for graph-level calibration.

    Includes:
      - Output-shape cues: sorted probs, confidence, entropy, margin
      - Logit-shape cues: sorted logits + logit gap
      - Neighborhood cues (incoming): mean conf/ent, agreement, conf gap,
        mean JS divergence + mean cosine(sorted probs)
      - Distance-to-trainval: sim_to_trainval = [max_sim, mean_sim]
      - Optional graph_stats appended
    """
    N, _ = probs.shape

    topk_p = topk_sorted_probs(probs, topk_probs).astype(np.float32)
    conf = probs.max(axis=1).reshape(-1, 1).astype(np.float32)
    ent = entropy(probs).reshape(-1, 1).astype(np.float32)
    mar = margin(probs).reshape(-1, 1).astype(np.float32)

    topk_l = topk_sorted_logits(logits, topk_logits).astype(np.float32)
    part = np.partition(logits, -2, axis=1)
    top2 = part[:, -2:]
    top2_sorted = np.sort(top2, axis=1)
    logit_gap = (top2_sorted[:, 1] - top2_sorted[:, 0]).reshape(-1, 1).astype(np.float32)

    src = edge_index[0].astype(np.int64)
    dst = edge_index[1].astype(np.int64)
    preds = probs.argmax(axis=1).astype(np.int64)

    if use_edge_weight:
        if edge_weight is None:
            raise ValueError("[ERROR] use_edge_weight=True but edge_weight is None")
        w = np.maximum(edge_weight.astype(np.float32), 0.0)
        w_sum = np.zeros(N, dtype=np.float32)
        np.add.at(w_sum, dst, w)
        w = w / (w_sum[dst] + 1e-12)
    else:
        w = np.ones_like(src, dtype=np.float32)
        w_sum = np.zeros(N, dtype=np.float32)
        np.add.at(w_sum, dst, w)

    denom = np.maximum(w_sum, 1e-12)

    conf_1d = conf.reshape(-1)
    ent_1d = ent.reshape(-1)

    neigh_conf_sum = np.zeros(N, dtype=np.float32)
    neigh_ent_sum = np.zeros(N, dtype=np.float32)
    neigh_agree_sum = np.zeros(N, dtype=np.float32)
    neigh_js_sum = np.zeros(N, dtype=np.float32)
    neigh_cosprob_sum = np.zeros(N, dtype=np.float32)

    agree_edge = (preds[src] == preds[dst]).astype(np.float32)

    np.add.at(neigh_conf_sum, dst, w * conf_1d[src])
    np.add.at(neigh_ent_sum, dst, w * ent_1d[src])
    np.add.at(neigh_agree_sum, dst, w * agree_edge)

    p_dst = probs[dst]
    p_src = probs[src]
    js_e = _js_divergence(p_dst, p_src).astype(np.float32)

    sp_dst = np.sort(p_dst, axis=1)[:, ::-1]
    sp_src = np.sort(p_src, axis=1)[:, ::-1]
    cos_e = _cosine_pairwise(sp_dst, sp_src).astype(np.float32)

    np.add.at(neigh_js_sum, dst, w * js_e)
    np.add.at(neigh_cosprob_sum, dst, w * cos_e)

    neigh_mean_conf = (neigh_conf_sum / denom).reshape(-1, 1)
    neigh_mean_ent = (neigh_ent_sum / denom).reshape(-1, 1)
    neigh_agreement = (neigh_agree_sum / denom).reshape(-1, 1)
    neigh_mean_js = (neigh_js_sum / denom).reshape(-1, 1)
    neigh_mean_cosprob = (neigh_cosprob_sum / denom).reshape(-1, 1)

    conf_gap = conf - neigh_mean_conf

    if sim_to_trainval is None:
        sim_feats = np.zeros((N, 2), dtype=np.float32)
    else:
        sim_feats = sim_to_trainval.astype(np.float32)
        if sim_feats.ndim != 2 or sim_feats.shape[1] != 2:
            raise ValueError("sim_to_trainval must have shape (N,2)")

    if graph_stats is None:
        gs = np.zeros((N, 0), dtype=np.float32)
    else:
        gs_raw = np.asarray(graph_stats)

        # Coerce common shapes to (N, S)
        if gs_raw.ndim == 1:
            if gs_raw.shape[0] == N:
                gs_raw = gs_raw.reshape(N, 1)
            elif gs_raw.size % N == 0:
                gs_raw = gs_raw.reshape(N, gs_raw.size // N)
            else:
                raise ValueError(
                    f"graph_stats has shape {gs_raw.shape} and cannot be coerced to (N,S) with N={N}"
                )

        elif gs_raw.ndim == 2:
            if gs_raw.shape[0] == N:
                pass
            elif gs_raw.shape[1] == N:
                gs_raw = gs_raw.T
            elif gs_raw.size % N == 0:
                gs_raw = gs_raw.reshape(N, gs_raw.size // N)
            else:
                raise ValueError(
                    f"graph_stats has shape {gs_raw.shape} and cannot be coerced to (N,S) with N={N}"
                )

        else:
            flat = gs_raw.reshape(-1)
            if flat.size % N == 0:
                gs_raw = flat.reshape(N, flat.size // N)
            else:
                raise ValueError(
                    f"graph_stats has shape {gs_raw.shape} and cannot be coerced to (N,S) with N={N}"
                )

        gs = gs_raw.astype(np.float32)
        if gs.shape[0] != N:
            raise ValueError(f"graph_stats must have shape (N,S) after coercion, got {gs.shape}")

    X = np.concatenate(
        [
            topk_p,
            conf,
            ent,
            mar,
            topk_l,
            logit_gap,
            neigh_mean_conf,
            neigh_mean_ent,
            neigh_agreement,
            conf_gap,
            neigh_mean_js,
            neigh_mean_cosprob,
            sim_feats,
            gs,
        ],
        axis=1,
    )

    return X