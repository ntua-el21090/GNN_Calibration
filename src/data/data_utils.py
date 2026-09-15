from __future__ import annotations

from collections import deque

import torch
from torch import Tensor


def shortest_path_length(edge_index: Tensor, mask: Tensor, max_hop: int) -> Tensor:
    """Multi-source BFS hop-distance from any True node in `mask` to every node.

    Used by GATS's CalibAttentionLayer to distinguish train nodes (distance 0),
    their immediate neighbors (distance 1), and everything farther away.

    Args:
        edge_index: (2, E) graph connectivity (treated as undirected).
        mask: (N,) boolean tensor marking source nodes (e.g. train_mask).
        max_hop: distances beyond this are clamped to max_hop + 1.

    Returns:
        (N,) LongTensor of hop distances.
    """
    device = mask.device
    N = int(mask.numel())
    dist = torch.full((N,), max_hop + 1, dtype=torch.long, device=device)

    src_nodes = mask.nonzero(as_tuple=False).view(-1).tolist()
    if len(src_nodes) == 0:
        return dist

    adj: list[list[int]] = [[] for _ in range(N)]
    ei = edge_index.detach().cpu()
    src_list = ei[0].tolist()
    dst_list = ei[1].tolist()
    for s, d in zip(src_list, dst_list):
        adj[s].append(d)
        adj[d].append(s)

    visited = [False] * N
    q: deque[int] = deque()
    for n in src_nodes:
        if not visited[n]:
            visited[n] = True
            dist[n] = 0
            q.append(n)

    while q:
        u = q.popleft()
        du = int(dist[u])
        if du >= max_hop:
            continue
        for v in adj[u]:
            if not visited[v]:
                visited[v] = True
                dist[v] = du + 1
                q.append(v)

    return dist
