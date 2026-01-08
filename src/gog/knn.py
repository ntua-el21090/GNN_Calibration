# src/gog/knn.py
from __future__ import annotations

import numpy as np


def normalize_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Row-normalize to unit L2 norm (safe for zero rows)."""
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


def _cosine_sim(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Cosine similarity matrix (NaNs avoided)."""
    a_n = normalize_rows(a, eps=eps)
    b_n = normalize_rows(b, eps=eps)
    return a_n @ b_n.T


def _js_divergence_to_all(p: np.ndarray, Q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    JS divergence between one distribution p: (C,) and Q: (N, C).
    Returns: (N,)
    """
    p = np.clip(p, eps, 1.0)
    Q = np.clip(Q, eps, 1.0)
    M = 0.5 * (Q + p[None, :])

    kl_pM = np.sum(p[None, :] * (np.log(p[None, :]) - np.log(M)), axis=1)
    kl_QM = np.sum(Q * (np.log(Q) - np.log(M)), axis=1)
    return 0.5 * (kl_pM + kl_QM)


def _js_sim_matrix_symmetric(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Build JS-similarity matrix for probs: (N, C)
    sim_js[i,j] = 1 - JS(p_i, p_j)/ln2  in [0,1]
    """
    N = int(probs.shape[0])
    ln2 = float(np.log(2.0))
    sim_js = np.zeros((N, N), dtype=np.float32)
    for i in range(N):
        js = _js_divergence_to_all(probs[i], probs, eps=eps)  # (N,)
        sim_js[i] = np.clip(1.0 - (js / ln2), 0.0, 1.0).astype(np.float32)
    return sim_js


def _js_sim_matrix_cross(ref_probs: np.ndarray, query_probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Build JS-similarity matrix for ref_probs: (Nr, C) vs query_probs: (Nq, C)
    Returns (Nr, Nq): sim_js[i,q] = 1 - JS(ref_i, query_q)/ln2
    """
    Nr = int(ref_probs.shape[0])
    Nq = int(query_probs.shape[0])
    ln2 = float(np.log(2.0))
    sim_js = np.zeros((Nr, Nq), dtype=np.float32)
    for q in range(Nq):
        js = _js_divergence_to_all(query_probs[q], ref_probs, eps=eps)  # (Nr,)
        sim_js[:, q] = np.clip(1.0 - (js / ln2), 0.0, 1.0).astype(np.float32)
    return sim_js


def _apply_agreement_gating(
    sim: np.ndarray,
    preds_a: np.ndarray,
    preds_b: np.ndarray,
    agreement_mode: str,
    downweight: float,
) -> np.ndarray:
    """
    sim: (Na, Nb)
    preds_a: (Na,)
    preds_b: (Nb,)
    """
    mode = str(agreement_mode).lower().strip()
    if mode in ("off", "none", ""):
        return sim

    agree = (preds_a[:, None] == preds_b[None, :])

    if mode in ("drop", "hard"):
        out = sim.copy()
        out[~agree] = -np.inf
        return out

    if mode in ("downweight", "soft"):
        f = float(downweight)
        f = max(0.0, min(1.0, f))
        return np.where(agree, sim, sim * f)

    raise ValueError(f"[ERROR] Unknown agreement_mode={agreement_mode}. Use 'off'|'drop'|'downweight'.")


def knn_cosine_graph(embeddings: np.ndarray, k: int):
    """
    kNN graph using cosine similarity on embeddings.

    Returns:
        edge_index: (2, E)
        edge_weight: (E,)

    Must-fix:
      - use kth=k-1 in argpartition (NOT kth=k).
    """
    N = int(embeddings.shape[0])
    if N <= 1:
        raise ValueError("[ERROR] Need at least 2 nodes to build a kNN graph")
    if k <= 0:
        raise ValueError("k must be > 0")

    k_eff = min(int(k), N - 1)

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
            w.append(np.clip(s, 0.0, 1.0))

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
    *,
    use_js: bool = False,
    js_weight: float = 0.5,
    agreement_mode: str = "off",      # "off" | "drop" | "downweight"
    agreement_downweight: float = 0.5,
):
    """
    Calibration-aware hybrid kNN.

    Base:
        sim = alpha * cos(embeddings) + (1-alpha) * cos(sorted_probs)

    Optional JS term:
        sim = alpha * cos(emb) + (1-alpha) * [(1-js_weight)*cos(sorted_probs) + js_weight*JS_sim]
    where:
        JS_sim = 1 - JS(p_i,p_j)/ln2  in [0,1]

    Optional agreement gating:
      - 'drop': remove edges where argmax differs (but keep fallback to avoid isolates)
      - 'downweight': multiply similarity by agreement_downweight when argmax differs

    sim_threshold drops weak edges; if it drops all neighbors, keep the best finite.
    """
    N = int(embeddings.shape[0])
    if N <= 1:
        raise ValueError("[ERROR] Need at least 2 nodes to build a kNN graph")
    if k <= 0:
        raise ValueError("k must be > 0")

    alpha = float(alpha)
    alpha = max(0.0, min(1.0, alpha))

    k_eff = min(int(k), N - 1)

    # embedding similarity
    sim_e = np.maximum(_cosine_sim(embeddings, embeddings), 0.0)

    # prob-shape similarity (class-identity-invariant)
    p_feat = _sorted_topk_probs(probs, prob_topk)
    sim_p = np.maximum(_cosine_sim(p_feat, p_feat), 0.0)

    if use_js:
        js_w = float(js_weight)
        js_w = max(0.0, min(1.0, js_w))
        sim_js = _js_sim_matrix_symmetric(probs)
        sim_prob = (1.0 - js_w) * sim_p + js_w * sim_js
    else:
        sim_prob = sim_p

    sim_base = alpha * sim_e + (1.0 - alpha) * sim_prob
    sim_base = np.clip(sim_base, 0.0, 1.0)

    # agreement gating
    preds = probs.argmax(axis=1).astype(np.int64)
    sim = _apply_agreement_gating(
        sim=sim_base,
        preds_a=preds,
        preds_b=preds,
        agreement_mode=agreement_mode,
        downweight=agreement_downweight,
    )

    np.fill_diagonal(sim, -np.inf)

    src, dst, w = [], [], []
    thr = float(sim_threshold)

    for i in range(N):
        # If gating dropped everything, fallback to ungated base similarities for this row.
        row = sim[i]
        if not np.any(np.isfinite(row)):
            row = sim_base[i].copy()
            row[i] = -np.inf

        nn_idx = np.argpartition(-row, kth=k_eff - 1)[:k_eff]
        nn_s = row[nn_idx]
        order = np.argsort(-nn_s)
        nn_idx = nn_idx[order]
        nn_s = nn_s[order]

        keep = np.isfinite(nn_s) & (nn_s >= thr)
        if not np.any(keep):
            keep = np.isfinite(nn_s)
            if np.any(keep):
                keep[np.where(keep)[0][0]] = True
            else:
                continue

        for j, s in zip(nn_idx[keep], nn_s[keep]):
            s = float(s)
            if not np.isfinite(s):
                continue
            src.append(i)
            dst.append(int(j))
            w.append(np.clip(s, 0.0, 1.0))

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
    *,
    use_js: bool = False,
    js_weight: float = 0.5,
    agreement_mode: str = "off",      # "off" | "drop" | "downweight"
    agreement_downweight: float = 0.5,
):
    """
    Directed edges from ref -> query using hybrid similarity.

    Base:
      sim = alpha*cos(ref_emb, query_emb) + (1-alpha)*cos(sorted_ref_probs, sorted_query_probs)

    Optional JS term:
      sim_prob = (1-js_weight)*cos(sorted_probs) + js_weight*JS_sim
      where JS_sim = 1 - JS(ref_prob, query_prob)/ln2

    Agreement gating uses argmax(ref_probs) vs argmax(query_probs).

    Returns:
      edge_index_local: (2, E) with src in [0, Nr), dst in [0, Nq)
      edge_weight: (E,) clipped to [0,1]
    """
    if k <= 0:
        raise ValueError("k must be > 0")

    Nr = int(ref_embeddings.shape[0])
    Nq = int(query_embeddings.shape[0])
    if Nr <= 0 or Nq <= 0:
        raise ValueError("[ERROR] ref/query is empty")

    alpha = float(alpha)
    alpha = max(0.0, min(1.0, alpha))

    k_eff = min(int(k), Nr)

    sim_e = np.maximum(_cosine_sim(ref_embeddings, query_embeddings), 0.0)

    ref_p = _sorted_topk_probs(ref_probs, prob_topk)
    qry_p = _sorted_topk_probs(query_probs, prob_topk)
    sim_p = np.maximum(_cosine_sim(ref_p, qry_p), 0.0)

    if use_js:
        js_w = float(js_weight)
        js_w = max(0.0, min(1.0, js_w))
        sim_js = _js_sim_matrix_cross(ref_probs, query_probs)
        sim_prob = (1.0 - js_w) * sim_p + js_w * sim_js
    else:
        sim_prob = sim_p

    sims_base = alpha * sim_e + (1.0 - alpha) * sim_prob
    sims_base = np.clip(sims_base, 0.0, 1.0)

    ref_pred = ref_probs.argmax(axis=1).astype(np.int64)
    qry_pred = query_probs.argmax(axis=1).astype(np.int64)
    sims = _apply_agreement_gating(
        sim=sims_base,
        preds_a=ref_pred,
        preds_b=qry_pred,
        agreement_mode=agreement_mode,
        downweight=agreement_downweight,
    )

    # top-k per query (column-wise)
    topk_idx = np.argpartition(-sims, kth=k_eff - 1, axis=0)[:k_eff, :]
    topk_sims = np.take_along_axis(sims, topk_idx, axis=0)

    order = np.argsort(-topk_sims, axis=0)
    topk_idx = np.take_along_axis(topk_idx, order, axis=0)
    topk_sims = np.take_along_axis(topk_sims, order, axis=0)

    src, dst, w = [], [], []
    thr = float(sim_threshold)

    for q in range(Nq):
        sims_q = topk_sims[:, q]
        idx_q = topk_idx[:, q]

        # fallback if everything dropped for this query
        if not np.any(np.isfinite(sims_q)):
            # recompute from base sims
            sims_col = sims_base[:, q]
            idx_q = np.argpartition(-sims_col, kth=k_eff - 1)[:k_eff]
            sims_q = sims_col[idx_q]
            ord2 = np.argsort(-sims_q)
            idx_q = idx_q[ord2]
            sims_q = sims_q[ord2]

        keep = np.isfinite(sims_q) & (sims_q >= thr)
        if not np.any(keep):
            keep = np.isfinite(sims_q)
            if np.any(keep):
                keep[np.where(keep)[0][0]] = True
            else:
                continue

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
    edge_map: dict[tuple[int, int], float] = {}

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