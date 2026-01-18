from __future__ import annotations

import numpy as np

from src.gog.utils import (
    normalize_rows,
    cosine_sim,
    sorted_topk_probs,
    js_sim_matrix_symmetric,
    js_sim_matrix_cross,
    apply_agreement_gating,
)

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
        sim_prob = (1-js_weight)*cos(sorted_probs) + js_weight*JS_sim
        JS_sim = 1 - JS(p_i,p_j)/ln2  in [0,1]

    Agreement gating:
      - 'drop'      : remove disagreements (set to -inf for selection)
      - 'downweight': multiply disagreements by agreement_downweight

    sim_threshold drops weak edges; if it drops all neighbors, keep best finite.
    """
    N = int(embeddings.shape[0])
    if N <= 1:
        raise ValueError("[ERROR] Need at least 2 nodes to build a kNN graph")
    if k <= 0:
        raise ValueError("k must be > 0")

    alpha = float(alpha)
    alpha = max(0.0, min(1.0, alpha))
    k_eff = min(int(k), N - 1)

    sim_e = np.maximum(cosine_sim(embeddings, embeddings), 0.0)

    p_feat = sorted_topk_probs(probs, prob_topk)
    sim_p = np.maximum(cosine_sim(p_feat, p_feat), 0.0)

    if use_js:
        js_w = float(js_weight)
        js_w = max(0.0, min(1.0, js_w))
        sim_js = js_sim_matrix_symmetric(probs)
        sim_prob = (1.0 - js_w) * sim_p + js_w * sim_js
    else:
        sim_prob = sim_p

    sim_base = alpha * sim_e + (1.0 - alpha) * sim_prob
    sim_base = np.clip(sim_base, 0.0, 1.0)

    preds = probs.argmax(axis=1).astype(np.int64)
    sim = apply_agreement_gating(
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
        row = sim[i]
        # If gating dropped everything, fallback to ungated similarity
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
      JS_sim = 1 - JS(ref_prob, query_prob)/ln2

    Agreement gating uses argmax(ref_probs) vs argmax(query_probs).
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

    sim_e = np.maximum(cosine_sim(ref_embeddings, query_embeddings), 0.0)

    ref_p = sorted_topk_probs(ref_probs, prob_topk)
    qry_p = sorted_topk_probs(query_probs, prob_topk)
    sim_p = np.maximum(cosine_sim(ref_p, qry_p), 0.0)

    if use_js:
        js_w = float(js_weight)
        js_w = max(0.0, min(1.0, js_w))
        sim_js = js_sim_matrix_cross(ref_probs, query_probs)
        sim_prob = (1.0 - js_w) * sim_p + js_w * sim_js
    else:
        sim_prob = sim_p

    sims_base = alpha * sim_e + (1.0 - alpha) * sim_prob
    sims_base = np.clip(sims_base, 0.0, 1.0)

    ref_pred = ref_probs.argmax(axis=1).astype(np.int64)
    qry_pred = query_probs.argmax(axis=1).astype(np.int64)
    sims = apply_agreement_gating(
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