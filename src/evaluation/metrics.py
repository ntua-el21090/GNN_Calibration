from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def probs_from_logits_torch(logits: torch.Tensor) -> torch.Tensor:
    """Convert logits [N, C] to probabilities [N, C]."""
    return F.softmax(logits, dim=1)


def nll_torch(probs: torch.Tensor, labels: torch.Tensor) -> float:
    """Negative log-likelihood from probabilities and integer labels."""
    eps = 1e-12
    idx = torch.arange(labels.shape[0], device=labels.device)
    p = probs[idx, labels]
    return float((-torch.log(p + eps)).mean().detach().cpu())


def brier_torch(probs: torch.Tensor, labels: torch.Tensor, num_classes: int) -> float:
    """Multi-class Brier score from probabilities and integer labels."""
    y_onehot = F.one_hot(labels, num_classes=num_classes).float()
    return float(((probs - y_onehot) ** 2).sum(dim=1).mean().detach().cpu())


def ece_numpy(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """
    Expected Calibration Error (ECE) with equal-width confidence bins.

    probs:  [N, C] probabilities
    labels: [N] int labels
    """
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    acc = (preds == labels).astype(np.float32)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    N = len(labels)

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        in_bin = (conf > lo) & (conf <= hi)
        if in_bin.any():
            acc_bin = acc[in_bin].mean()
            conf_bin = conf[in_bin].mean()
            ece += (in_bin.sum() / N) * abs(acc_bin - conf_bin)

    return float(ece)