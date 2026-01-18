import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv, GATConv, global_mean_pool


class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, dropout=0.5):
        super().__init__()
        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(in_channels, hidden_channels))
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
        if num_layers > 1:
            self.convs.append(GCNConv(hidden_channels, hidden_channels))

        self.lin = nn.Linear(hidden_channels, out_channels)
        self.dropout = dropout

    def encode(self, x, edge_index, batch):
        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = global_mean_pool(x, batch)
        return x

    def forward(self, x, edge_index, batch, return_embedding: bool = False):
        h = self.encode(x, edge_index, batch)
        logits = self.lin(h)
        if return_embedding:
            return logits, h
        return logits


class GraphSAGE(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, dropout=0.5):
        super().__init__()
        self.convs = nn.ModuleList()
        self.convs.append(SAGEConv(in_channels, hidden_channels))
        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels))
        if num_layers > 1:
            self.convs.append(SAGEConv(hidden_channels, hidden_channels))

        self.lin = nn.Linear(hidden_channels, out_channels)
        self.dropout = dropout

    def encode(self, x, edge_index, batch):
        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = global_mean_pool(x, batch)
        return x

    def forward(self, x, edge_index, batch, return_embedding: bool = False):
        h = self.encode(x, edge_index, batch)
        logits = self.lin(h)
        if return_embedding:
            return logits, h
        return logits


class GAT(torch.nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels,
        num_layers=2,
        dropout=0.5,
        heads: int = 8,
    ):
        super().__init__()
        self.dropout = dropout
        self.heads = heads

        self.convs = nn.ModuleList()

        self.convs.append(
            GATConv(
                in_channels,
                hidden_channels,
                heads=heads,
                concat=True,
                dropout=dropout,
            )
        )

        for _ in range(num_layers - 1):
            self.convs.append(
                GATConv(
                    hidden_channels * heads,
                    hidden_channels,
                    heads=heads,
                    concat=True,
                    dropout=dropout,
                )
            )

        self.lin = nn.Linear(hidden_channels * heads, out_channels)

    def encode(self, x, edge_index, batch):
        for conv in self.convs:
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = conv(x, edge_index)
            x = F.elu(x)
        x = global_mean_pool(x, batch)
        return x

    def forward(self, x, edge_index, batch, return_embedding: bool = False):
        h = self.encode(x, edge_index, batch)
        logits = self.lin(h)
        if return_embedding:
            return logits, h
        return logits


def build_model(
    model_name,
    in_channels,
    hidden_channels,
    num_classes,
    num_layers,
    dropout,
    config: dict | None = None,
) -> nn.Module:
    config = config or {}
    model_name = str(model_name).lower()

    if model_name == "gcn":
        return GCN(in_channels, hidden_channels, num_classes, num_layers, dropout)
    elif model_name == "graphsage":
        return GraphSAGE(in_channels, hidden_channels, num_classes, num_layers, dropout)
    elif model_name == "gat":
        heads = int(config.get("gat_heads", 8)) if isinstance(config, dict) else 8
        return GAT(in_channels, hidden_channels, num_classes, num_layers, dropout, heads=heads)
    else:
        raise ValueError(f"Unknown model name: {model_name}")