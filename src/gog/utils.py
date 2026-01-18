from __future__ import annotations

import numpy as np


def normalize_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Row-normalize to unit L2 norm (safe for zero rows)."""
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / (norm + eps)


def cosine_sim(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Cosine similarity matrix (NaNs avoided). Returns (Na, Nb)."""
    a_n = normalize_rows(a, eps=eps)
    b_n = normalize_rows(b, eps=eps)
    return a_n @ b_n.T


def cosine_pairwise(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Cosine similarity for pairs: a and b are (E,D) -> returns (E,)."""
    a_n = normalize_rows(a, eps=eps)
    b_n = normalize_rows(b, eps=eps)
    return np.sum(a_n * b_n, axis=1)


def sorted_topk_probs(probs: np.ndarray, topk: int | None) -> np.ndarray:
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


def js_divergence_to_all(p: np.ndarray, Q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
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


def js_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Pairwise JS divergence between p and q.
    p, q: (E, C) -> returns (E,)
    """
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    m = 0.5 * (p + q)

    kl_pm = np.sum(p * (np.log(p) - np.log(m)), axis=1)
    kl_qm = np.sum(q * (np.log(q) - np.log(m)), axis=1)
    return 0.5 * (kl_pm + kl_qm)


def js_sim_matrix_symmetric(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Build JS-similarity matrix for probs: (N, C)
    sim_js[i,j] = 1 - JS(p_i, p_j)/ln2 in [0,1]
    """
    N = int(probs.shape[0])
    ln2 = float(np.log(2.0))
    sim_js = np.zeros((N, N), dtype=np.float32)

    for i in range(N):
        js = js_divergence_to_all(probs[i], probs, eps=eps)  # (N,)
        sim_js[i] = np.clip(1.0 - (js / ln2), 0.0, 1.0).astype(np.float32)

    return sim_js


def js_sim_matrix_cross(ref_probs: np.ndarray, query_probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Build JS-similarity matrix for ref_probs: (Nr, C) vs query_probs: (Nq, C)
    Returns (Nr, Nq): sim_js[i,q] = 1 - JS(ref_i, query_q)/ln2
    """
    Nr = int(ref_probs.shape[0])
    Nq = int(query_probs.shape[0])
    ln2 = float(np.log(2.0))
    sim_js = np.zeros((Nr, Nq), dtype=np.float32)

    for q in range(Nq):
        js = js_divergence_to_all(query_probs[q], ref_probs, eps=eps)  # (Nr,)
        sim_js[:, q] = np.clip(1.0 - (js / ln2), 0.0, 1.0).astype(np.float32)

    return sim_js


def apply_agreement_gating(
    sim: np.ndarray,
    preds_a: np.ndarray,
    preds_b: np.ndarray,
    agreement_mode: str,
    downweight: float,
) -> np.ndarray:
    """
    Apply optional agreement gating based on argmax-class agreement.

    sim: (Na, Nb)
    preds_a: (Na,)
    preds_b: (Nb,)
    agreement_mode:
      - "off": no gating
      - "drop": set disagreements to -inf (hard remove from kNN selection)
      - "downweight": multiply disagreements by factor in [0,1]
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