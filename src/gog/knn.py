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
    np.fill_diagonal(sim, -np.inf)  # remove self-loops

    src, dst, w = [], [], []

    for i in range(N):
        nn_idx = np.argpartition(-sim[i], k)[:k]
        for j in nn_idx:
            src.append(i)
            dst.append(j)
            w.append(sim[i, j])

    edge_index = np.stack([np.array(src), np.array(dst)], axis=0)
    edge_weight = np.array(w)

    return edge_index, edge_weight


def make_undirected(edge_index, edge_weight):
    src, dst = edge_index
    src_ud = np.concatenate([src, dst])
    dst_ud = np.concatenate([dst, src])
    w_ud = np.concatenate([edge_weight, edge_weight])
    return np.stack([src_ud, dst_ud], axis=0), w_ud