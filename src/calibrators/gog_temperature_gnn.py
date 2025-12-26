import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, SAGEConv


class GoGTemperatureGNN(nn.Module):
    """
    GNN-based temperature calibrator for Graph-of-Graphs.
    Outputs a positive scalar temperature per node (graph).
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 32,
        gnn_type: str = "gat",   # "gat" or "sage"
        dropout: float = 0.2,
        T0: float = 1.0,
    ):
        super().__init__()
        self.dropout = dropout
        self.T0 = T0

        if gnn_type == "gat":
            self.conv1 = GATConv(in_dim, hidden_dim, heads=2, concat=False)
            self.conv2 = GATConv(hidden_dim, hidden_dim, heads=2, concat=False)
        elif gnn_type == "sage":
            self.conv1 = SAGEConv(in_dim, hidden_dim)
            self.conv2 = SAGEConv(hidden_dim, hidden_dim)
        else:
            raise ValueError(f"Unknown gnn_type: {gnn_type}")

        # Final head: hidden -> scalar
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, data):
        """
        data.x: (N, F)
        data.edge_index: (2, E)
        returns:
            T: (N,) positive temperatures
        """
        x = data.x
        edge_index = data.edge_index

        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        s = self.head(x).squeeze(-1)          # (N,)
        T = F.softplus(s) + self.T0           # ensure T > T0

        return T