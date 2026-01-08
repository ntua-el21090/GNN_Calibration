

"""GATS attention temperature scaling port for GoG.

This is a literal port of the GATS `attention_ts.py` calibrator layer, adapted to
work on the Graph-of-Graphs (GoG) setting.

Key adaptation:
- The original `CalibAttentionLayer` stores graph state (`edge_index`, `num_nodes`,
  `dist_to_train`) inside the module. In our pipeline we train on a split-aware
  graph (train+val only) and infer on a full graph (train+val+test).
- We therefore provide `set_graph(...)` to swap the graph state for inference
  without changing learned weights.

The calibrator consumes logits and returns node-specific temperatures T_i.
"""

from __future__ import annotations

from typing import Optional, Union

import torch
from torch import Tensor
import torch.nn.functional as F
from torch.nn import Parameter

from torch_geometric.nn.dense.linear import Linear
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.utils import remove_self_loops, add_self_loops, softmax, degree
from torch_geometric.typing import OptPairTensor, Adj, OptTensor

from src.data.data_utils import shortest_path_length


class CalibAttentionLayer(MessagePassing):
    """Literal GATS attention layer (ported).

    Input: logits x with shape (N, C)
    Output: temperatures with shape (N, 1)
    """

    _alpha: OptTensor

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        edge_index: Adj,
        num_nodes: int,
        train_mask: Tensor,
        dist_to_train: Optional[Tensor] = None,
        heads: int = 8,
        negative_slope: float = 0.2,
        bias: float = 1.0,
        self_loops: bool = True,
        fill_value: Union[float, Tensor, str] = "mean",
        bfs_depth: int = 2,
        **kwargs,
    ):
        kwargs.setdefault("aggr", "add")
        super().__init__(node_dim=0, **kwargs)

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.heads = int(heads)
        self.negative_slope = float(negative_slope)
        self.fill_value = fill_value
        self.self_loops = bool(self_loops)
        self.bfs_depth = int(bfs_depth)

        self.temp_lin = Linear(
            self.in_channels,
            self.heads,
            bias=False,
            weight_initializer="glorot",
        )

        # Learnable coefficients (ported)
        self.conf_coef = Parameter(torch.zeros([]))
        self.bias = Parameter(torch.ones(1) * float(bias))
        self.train_a = Parameter(torch.ones(1))
        self.dist1_a = Parameter(torch.ones(1))

        self.reset_parameters()

        # Initialize graph state
        self.edge_index = None
        self.num_nodes = None
        self.register_buffer("dist_to_train", torch.empty(0, dtype=torch.long), persistent=False)
        self.set_graph(edge_index=edge_index, num_nodes=num_nodes, train_mask=train_mask, dist_to_train=dist_to_train)

    def reset_parameters(self):
        self.temp_lin.reset_parameters()

    @torch.no_grad()
    def set_graph(
        self,
        edge_index: Tensor,
        num_nodes: int,
        train_mask: Tensor,
        dist_to_train: Optional[Tensor] = None,
    ):
        """Swap graph state without changing learned parameters."""
        if edge_index.dim() != 2 or edge_index.size(0) != 2:
            raise ValueError("edge_index must have shape (2, E)")

        self.edge_index = edge_index
        self.num_nodes = int(num_nodes)

        if train_mask.numel() != self.num_nodes:
            raise ValueError(
                f"train_mask must have length N={self.num_nodes}, got {train_mask.numel()}"
            )

        if dist_to_train is None:
            dist_to_train = shortest_path_length(self.edge_index, train_mask, self.bfs_depth)

        if dist_to_train.numel() != self.num_nodes:
            raise ValueError(
                f"dist_to_train must have length N={self.num_nodes}, got {dist_to_train.numel()}"
            )

        # Register as non-persistent buffer so state dict stays purely learned params
        self.register_buffer("dist_to_train", dist_to_train.to(device=edge_index.device), persistent=False)

        if self.self_loops:
            ei, _ = remove_self_loops(self.edge_index, None)
            ei, _ = add_self_loops(ei, None, fill_value=self.fill_value, num_nodes=self.num_nodes)
            self.edge_index = ei

        return self

    def forward(self, x: Union[Tensor, OptPairTensor]):
        # x is logits: (N, C)
        if isinstance(x, (tuple, list)):
            # We only support single-tensor input in this port.
            x = x[0]

        if x.dim() != 2:
            raise ValueError("Input logits x must have shape (N, C)")
        if self.num_nodes is None or self.edge_index is None:
            raise RuntimeError("Graph state not initialized. Call set_graph(...) first.")

        N, H = int(self.num_nodes), int(self.heads)
        if x.size(0) != N:
            raise ValueError(f"Input logits first dim must be N={N}, got {x.size(0)}")

        # Individual Temperature (ported) - normalize per node
        x_min = torch.min(x, 1, keepdim=True)[0]
        x_max = torch.max(x, 1, keepdim=True)[0]
        denom = torch.clamp(x_max - x_min, min=1e-12)
        normalized_x = (x - x_min) / denom

        # t_delta for individual nodes: sort normalized logits
        x_sorted = torch.sort(normalized_x, -1)[0]
        temp = self.temp_lin(x_sorted)  # (N, H)

        # Spatial coefficient (ported)
        a_cluster = torch.ones(N, dtype=torch.float32, device=x.device)
        a_cluster[self.dist_to_train == 0] = self.train_a
        a_cluster[self.dist_to_train == 1] = self.dist1_a

        # Confidence smoothing (ported)
        conf = F.softmax(x, dim=1).amax(-1)
        deg = degree(self.edge_index[0, :], self.num_nodes)
        deg_inverse = 1.0 / deg
        deg_inverse[deg_inverse == float("inf")] = 0.0

        out = self.propagate(
            self.edge_index,
            temp=temp.view(N, H) * a_cluster.unsqueeze(-1),
            alpha=x / a_cluster.unsqueeze(-1),
            conf=conf,
        )

        sim, dconf = out[:, :-1], out[:, -1:]
        out = F.softplus(sim + self.conf_coef * dconf * deg_inverse.unsqueeze(-1))
        out = out.mean(dim=1) + self.bias
        return out.unsqueeze(1)

    def message(
        self,
        temp_j: Tensor,
        alpha_j: Tensor,
        alpha_i: OptTensor,
        conf_i: Tensor,
        conf_j: Tensor,
        index: Tensor,
        ptr: OptTensor,
        size_i: Optional[int],
    ) -> Tensor:
        """Message function (ported).

        alpha_i, alpha_j: [E, C]
        temp_j: [E, H]
        """
        alpha = (alpha_j * alpha_i).sum(dim=-1)
        alpha = F.leaky_relu(alpha, self.negative_slope)
        alpha = softmax(alpha, index, ptr, size_i)

        # Agreement smoothing + Confidence smoothing
        return torch.cat(
            [
                (temp_j * alpha.unsqueeze(-1).expand_as(temp_j)),
                (conf_i - conf_j).unsqueeze(-1),
            ],
            dim=-1,
        )

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}{self.out_channels}, heads={self.heads}"


class GoGGATS(torch.nn.Module):
    """Wrapper for GoG: compute node-wise temperatures from logits using GATS attention."""

    def __init__(
        self,
        num_classes: int,
        heads: int = 8,
        bias: float = 1.0,
        bfs_depth: int = 2,
        self_loops: bool = True,
        negative_slope: float = 0.2,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.heads = int(heads)
        self.bias = float(bias)
        self.bfs_depth = int(bfs_depth)
        self.self_loops = bool(self_loops)
        self.negative_slope = float(negative_slope)

        self.cagat: Optional[CalibAttentionLayer] = None

    @torch.no_grad()
    def set_graph(
        self,
        edge_index: Tensor,
        train_mask: Tensor,
        dist_to_train: Optional[Tensor] = None,
    ) -> "GoGGATS":
        num_nodes = int(train_mask.numel())

        if self.cagat is None:
            self.cagat = CalibAttentionLayer(
                in_channels=self.num_classes,
                out_channels=1,
                edge_index=edge_index,
                num_nodes=num_nodes,
                train_mask=train_mask,
                dist_to_train=dist_to_train,
                heads=self.heads,
                bias=self.bias,
                bfs_depth=self.bfs_depth,
                self_loops=self.self_loops,
                negative_slope=self.negative_slope,
            )
        else:
            self.cagat.set_graph(
                edge_index=edge_index,
                num_nodes=num_nodes,
                train_mask=train_mask,
                dist_to_train=dist_to_train,
            )
        return self

    def forward(self, logits: Tensor) -> Tensor:
        if self.cagat is None:
            raise RuntimeError("GoGGATS: call set_graph(...) before forward()")
        T = self.cagat(logits).view(logits.size(0))
        return T

    def graph_temperature_scale(self, logits: Tensor) -> Tensor:
        """Return expanded temperature (N,C) for compatibility."""
        T = self.forward(logits).unsqueeze(1)
        return T.expand(logits.size(0), logits.size(1))

    def calibrate_logits(self, logits: Tensor) -> Tensor:
        """Convenience: return calibrated logits z/T."""
        T = self.forward(logits).unsqueeze(1)
        return logits / T