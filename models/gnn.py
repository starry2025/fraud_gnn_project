# models/gnn.py
"""
HeteroGNN (minimal): supports torch_geometric if available, otherwise fallback to per-node MLP / residual layers.

Interface:
class HeteroGNN(nn.Module):
  init(in_dim, hidden_dim, out_dim, num_layers, gnn_type='sage')
  forward(node_feats, edge_index=None, edge_type=None, node_type=None, batch=None)
    node_feats: [total_nodes, in_dim] or [B, N, in_dim] (we support both)
    returns: node_embeddings [same_nodes, out_dim] or [B, N, out_dim]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

_HAS_PYG = False
try:
    import torch_geometric
    from torch_geometric.nn import SAGEConv, GATConv
    _HAS_PYG = True
except Exception:
    _HAS_PYG = False

class HeteroGNN(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, num_layers: int = 2, gnn_type: str = "sage", dropout: float = 0.1):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.num_layers = num_layers
        self.gnn_type = gnn_type
        self.dropout = dropout

        if _HAS_PYG and gnn_type in ("sage", "gat"):
            self.convs = nn.ModuleList()
            for i in range(num_layers):
                in_c = in_dim if i == 0 else hidden_dim
                if gnn_type == "sage":
                    self.convs.append(SAGEConv(in_c, hidden_dim))
                else:
                    self.convs.append(GATConv(in_c, hidden_dim, heads=1, concat=False))
            self.final_lin = nn.Linear(hidden_dim, out_dim)
        else:
            # fallback: simple MLP stack (no message passing)
            layers = []
            for i in range(num_layers):
                in_c = in_dim if i == 0 else hidden_dim
                layers.append(nn.Linear(in_c, hidden_dim))
                layers.append(nn.ReLU(inplace=True))
                layers.append(nn.Dropout(dropout))
            layers.append(nn.Linear(hidden_dim, out_dim))
            self.mlp = nn.Sequential(*layers)

    def forward(self, node_feats: torch.Tensor, edge_index=None, edge_type=None, node_type=None, batch=None):
        """
        node_feats: [total_nodes, in_dim] or [B, N, in_dim]
        If using PyG convs, expect node_feats flattened [total_nodes, in_dim] and edge_index provided.
        """
        if _HAS_PYG and hasattr(self, "convs"):
            # Expect flattened nodes and edge_index tensor [2, E]
            if node_feats.ndim == 3:
                B, N, D = node_feats.shape
                x = node_feats.view(B * N, D)
            else:
                x = node_feats
            for conv in self.convs:
                x = conv(x, edge_index) if edge_index is not None else conv(x, edge_index)
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
            x = self.final_lin(x)
            if node_feats.ndim == 3:
                return x.view(B, N, -1)
            return x
        else:
            # fallback MLP (applies independently per node)
            if node_feats.ndim == 3:
                B, N, D = node_feats.shape
                x = node_feats.view(B * N, D)
                out = self.mlp(x)
                return out.view(B, N, -1)
            else:
                return self.mlp(node_feats)

