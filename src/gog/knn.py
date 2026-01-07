import numpy as np


def normalize_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / (norm + eps)


def _sorted_topk_probs(probs: np.ndarray, topk: int | None) -> np.ndarray:
    """
    Class-identity-invariant probability shape features.
    If topk is None or <=0, returns full sorted probs (descending).
    Else returns topk sorted probs (descending).
    """
    if topk is None or topk <= 0 or topk >= probs.shape[1]:
        return np.sort(probs, axis=1)[:, ::-1]

    idx = np.argpartition(-probs, kth=topk - 1, axis=1)[:, :topk]
    top = np.take_along_axis(probs, idx, axis=1)
    top.sort(axis=1)
    return top[:, ::-1]


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_n = normalize_rows(a)
    b_n = normalize_rows(b)
    return a_n @ b_n.T


def knn_cosine_graph(embeddings: np.ndarray, k: int):
    """
    kNN graph using cosine similarity on embeddings.

    Returns:
        edge_index: (2, E)
        edge_weight: (E,)

    Must-fix:
      - use kth=k-1 in argpartition (NOT kth=k).
    """
    N = embeddings.shape[0]
    if N == 0:
        raise ValueError("[ERROR] embeddings is empty")
    if k <= 0:
        raise ValueError("k must be > 0")

    k_eff = min(k, max(N - 1, 1))

    sim = _cosine_sim(embeddings, embeddings)
    sim = np.maximum(sim, 0.0)
    np.fill_diagonal(sim, -np.inf)

    src, dst, w = [], [], []
    for i in range(N):
        nn_idx = np.argpartition(-sim[i], kth=k_eff - 1)[:k_eff]  # <-- FIX
        nn_s = sim[i, nn_idx]
        order = np.argsort(-nn_s)
        nn_idx = nn_idx[order]

        for j in nn_idx:
            s = float(sim[i, j])
            if not np.isfinite(s):
                continue
            src.append(i)
            dst.append(int(j))
            w.append(s)

    edge_index = np.stack([np.array(src, dtype=np.int64), np.array(dst, dtype=np.int64)], axis=0)
    edge_weight = np.array(w, dtype=np.float32)
    return edge_index, edge_weight


def knn_hybrid_cosine_graph(
    embeddings: np.ndarray,
    probs: np.ndarray,
    k: int,
    alpha: float = 0.5,
    prob_topk: int | None = 10,
    sim_threshold: float = 0.0,
):
    """
    Calibration-aware hybrid kNN:
        sim = alpha * cosine(embeddings) + (1-alpha) * cosine(sorted_probs)

    sorted_probs makes similarity less dependent on class identity (GATS-style).

    sim_threshold drops weak edges; if it drops all neighbors, keep the best.
    """
    N = embeddings.shape[0]
    if N == 0:
        raise ValueError("[ERROR] embeddings is empty")
    if k <= 0:
        raise ValueError("k must be > 0")

    alpha = float(alpha)
    alpha = max(0.0, min(1.0, alpha))

    k_eff = min(k, max(N - 1, 1))

    sim_e = np.maximum(_cosine_sim(embeddings, embeddings), 0.0)
    p_feat = _sorted_topk_probs(probs, prob_topk)
    sim_p = np.maximum(_cosine_sim(p_feat, p_feat), 0.0)

    sim = alpha * sim_e + (1.0 - alpha) * sim_p
    np.fill_diagonal(sim, -np.inf)

    src, dst, w = [], [], []
    for i in range(N):
        nn_idx = np.argpartition(-sim[i], kth=k_eff - 1)[:k_eff]
        nn_s = sim[i, nn_idx]
        order = np.argsort(-nn_s)
        nn_idx = nn_idx[order]
        nn_s = nn_s[order]

        keep = nn_s >= float(sim_threshold)
        if not np.any(keep):
            keep[0] = True

        for j, s in zip(nn_idx[keep], nn_s[keep]):
            s = float(s)
            if not np.isfinite(s):
                continue
            src.append(i)
            dst.append(int(j))
            w.append(s)

    edge_index = np.stack([np.array(src, dtype=np.int64), np.array(dst, dtype=np.int64)], axis=0)
    edge_weight = np.array(w, dtype=np.float32)
    return edge_index, edge_weight


def knn_cross_hybrid_edges(
    query_embeddings: np.ndarray,
    ref_embeddings: np.ndarray,
    query_probs: np.ndarray,
    ref_probs: np.ndarray,
    k: int,
    alpha: float = 0.5,
    prob_topk: int | None = 10,
    sim_threshold: float = 0.0,
):
    """
    Directed edges from ref -> query using hybrid similarity.

    query: (Nq, D)
    ref:   (Nr, D)

    Returns:
      edge_index_local: (2, E) with src in [0, Nr), dst in [0, Nq)
      edge_weight: (E,) clipped to [0,1]
    """
    if k <= 0:
        raise ValueError("k must be > 0")

    Nr = ref_embeddings.shape[0]
    Nq = query_embeddings.shape[0]
    if Nr == 0 or Nq == 0:
        raise ValueError("[ERROR] ref/query is empty")

    alpha = float(alpha)
    alpha = max(0.0, min(1.0, alpha))

    k_eff = min(k, Nr)

    sim_e = np.maximum(_cosine_sim(ref_embeddings, query_embeddings), 0.0)

    ref_p = _sorted_topk_probs(ref_probs, prob_topk)
    qry_p = _sorted_topk_probs(query_probs, prob_topk)
    sim_p = np.maximum(_cosine_sim(ref_p, qry_p), 0.0)

    sims = alpha * sim_e + (1.0 - alpha) * sim_p

    topk_idx = np.argpartition(-sims, kth=k_eff - 1, axis=0)[:k_eff, :]
    topk_sims = np.take_along_axis(sims, topk_idx, axis=0)

    order = np.argsort(-topk_sims, axis=0)
    topk_idx = np.take_along_axis(topk_idx, order, axis=0)
    topk_sims = np.take_along_axis(topk_sims, order, axis=0)

    src, dst, w = [], [], []
    for q in range(Nq):
        sims_q = topk_sims[:, q]
        idx_q = topk_idx[:, q]

        keep = sims_q >= float(sim_threshold)
        if not np.any(keep):
            keep[0] = True

        for i_ref, s in zip(idx_q[keep], sims_q[keep]):
            s = float(s)
            if not np.isfinite(s):
                continue
            src.append(int(i_ref))
            dst.append(int(q))
            w.append(np.clip(s, 0.0, 1.0))

    edge_index = np.stack([np.array(src, dtype=np.int64), np.array(dst, dtype=np.int64)], axis=0)
    edge_weight = np.array(w, dtype=np.float32)
    return edge_index, edge_weight


def make_undirected(edge_index, edge_weight, normalize: bool = True):
    """
    Make graph undirected by adding reverse edges.
    If normalize=True, row-normalize outgoing edge weights so sum_j w_ij = 1.
    """
    src, dst = edge_index
    src_ud = np.concatenate([src, dst])
    dst_ud = np.concatenate([dst, src])
    w_ud = np.concatenate([edge_weight, edge_weight]).astype(np.float32)

    edge_index_ud = np.stack([src_ud, dst_ud], axis=0)

    if not normalize:
        return edge_index_ud, w_ud

    N = int(edge_index_ud.max()) + 1
    w_sum = np.zeros(N, dtype=np.float32)
    np.add.at(w_sum, src_ud, w_ud)
    w_ud = w_ud / (w_sum[src_ud] + 1e-12)

    return edge_index_ud, w_ud


def mutual_knn(edge_index, edge_weight):
    """Keep only mutual edges (i->j and j->i) and set weight=min(w_ij, w_ji)."""
    src, dst = edge_index
    edge_map = {}

    for i in range(len(edge_weight)):
        edge_map[(int(src[i]), int(dst[i]))] = float(edge_weight[i])

    keep_src, keep_dst, keep_w = [], [], []

    for (i, j), w in edge_map.items():
        if (j, i) in edge_map:
            keep_src.append(i)
            keep_dst.append(j)
            keep_w.append(min(w, edge_map[(j, i)]))

    return (
        np.stack([np.array(keep_src, dtype=np.int64), np.array(keep_dst, dtype=np.int64)], axis=0),
        np.array(keep_w, dtype=np.float32),
    )