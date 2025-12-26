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