from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemperatureScaler(nn.Module):
    """
    Classic post-hoc Temperature Scaling (Guo et al.).
    We optimize log(T) to ensure T > 0.
    """
    def __init__(self, init_T: float = 1.0):
        super().__init__()
        self.log_T = nn.Parameter(torch.log(torch.tensor([init_T], dtype=torch.float)))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        T = torch.exp(self.log_T)  # positive scalar
        return logits / T


@torch.no_grad()
def _check_inputs(logits: torch.Tensor, labels: torch.Tensor) -> None:
    if logits.ndim != 2:
        raise ValueError(f"logits must have shape [N, C], got {tuple(logits.shape)}")
    if labels.ndim != 1:
        raise ValueError(f"labels must have shape [N], got {tuple(labels.shape)}")
    if logits.shape[0] != labels.shape[0]:
        raise ValueError(f"N mismatch: logits N={logits.shape[0]} vs labels N={labels.shape[0]}")
    if logits.numel() == 0:
        raise ValueError("Empty logits tensor.")
    if labels.numel() == 0:
        raise ValueError("Empty labels tensor.")


def fit_temperature_scaling(
    logits_val: torch.Tensor,
    labels_val: torch.Tensor,
    max_iter: int = 200,
    init_T: float = 1.0,
    lr: float = 0.1,
) -> float:
    """
    Fits a single scalar temperature T on validation logits by minimizing NLL (cross-entropy).
    Returns:
      T (float)
    """
    _check_inputs(logits_val, labels_val)

    device = logits_val.device
    scaler = TemperatureScaler(init_T=init_T).to(device)

    # LBFGS is the standard choice for TS (fast + stable in low-dim optimization)
    optimizer = torch.optim.LBFGS(
        [scaler.log_T],
        lr=lr,
        max_iter=max_iter,
        line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad()
        scaled = scaler(logits_val)
        loss = F.cross_entropy(scaled, labels_val)
        loss.backward()
        return loss

    optimizer.step(closure)

    T = float(torch.exp(scaler.log_T).detach().cpu().item())
    return T