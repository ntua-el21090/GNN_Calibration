import numpy as np


def normalize_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / (norm + eps)


def knn_cosine_graph(embeddings: np.ndarray, k: int):
    """
    embeddings: (N, D)
    Returns:
        edge_index: (2, E)
        edge_weight: (E,)
    """
    N = embeddings.shape[0]

    x = normalize_rows(embeddings)
    sim = x @ x.T              # cosine similarity
    sim = np.maximum(sim, 0.0) # keep only nonnegative similarities
    np.fill_diagonal(sim, -np.inf)  # remove self-loops

    src, dst, w = [], [], []

    for i in range(N):
        nn_idx = np.argpartition(-sim[i], k)[:k]
        for j in nn_idx:
            src.append(i)
            dst.append(j)
            w.append(float(sim[i, j]))

    edge_index = np.stack([np.array(src), np.array(dst)], axis=0)
    edge_weight = np.array(w, dtype=np.float32)

    return edge_index, edge_weight


def make_undirected(edge_index, edge_weight, normalize: bool = True):
    """
    Make graph undirected by adding reverse edges.
    Optionally row-normalize outgoing edge weights so that
    sum_j w_ij = 1 for each source node i.
    """
    src, dst = edge_index
    src_ud = np.concatenate([src, dst])
    dst_ud = np.concatenate([dst, src])
    w_ud = np.concatenate([edge_weight, edge_weight]).astype(np.float32)

    edge_index_ud = np.stack([src_ud, dst_ud], axis=0)

    if not normalize:
        return edge_index_ud, w_ud

    # Row-normalize weights
    N = int(edge_index_ud.max()) + 1
    w_sum = np.zeros(N, dtype=np.float32)
    np.add.at(w_sum, src_ud, w_ud)
    w_ud = w_ud / (w_sum[src_ud] + 1e-12)

    return edge_index_ud, w_ud

def mutual_knn(edge_index, edge_weight):
    src, dst = edge_index
    edge_map = {}

    for i in range(len(edge_weight)):
        edge_map[(int(src[i]), int(dst[i]))] = edge_weight[i]

    keep_src, keep_dst, keep_w = [], [], []

    for (i, j), w in edge_map.items():
        if (j, i) in edge_map:
            keep_src.append(i)
            keep_dst.append(j)
            keep_w.append(min(w, edge_map[(j, i)]))

    return (
        np.stack([np.array(keep_src), np.array(keep_dst)], axis=0),
        np.array(keep_w, dtype=np.float32),
    )