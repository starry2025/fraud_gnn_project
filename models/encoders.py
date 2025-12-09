# models/encoders.py
"""
序列编码器：提供 GRU-based SeqGRUEncoder（batch_first=True）。
- 可以处理输入维度：
    (N_nodes, seq_len, feat) 或 (B, N_nodes, seq_len, feat) 或 (B, seq_len, feat)
- 返回 last_hidden: (N_nodes, hidden_dim) 或 (B, N_nodes, hidden_dim) / (B, hidden_dim)
"""

import torch
import torch.nn as nn
from typing import Optional

class SeqGRUEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int = 1, dropout: float = 0.0, bidirectional: bool = False):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=num_layers, batch_first=True, bidirectional=bidirectional, dropout=dropout if num_layers>1 else 0.0)
        out_dim = hidden_dim * (2 if bidirectional else 1)
        self.out_dim = out_dim
        self.layernorm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Accepts:
            x shape can be:
              - [N, seq_len, feat]
              - [B, N, seq_len, feat]
              - [B, seq_len, feat]
        Returns:
            - If input was [N, seq_len, feat] -> [N, out_dim]
            - If input was [B, N, seq_len, feat] -> [B, N, out_dim]
            - If input was [B, seq_len, feat] -> [B, out_dim]
        """
        orig_shape = x.shape
        if x.ndim == 3:
            # Could be [N, seq_len, feat] or [B, seq_len, feat]
            # Distinguish by feat dim
            if orig_shape[-1] == self.input_dim and orig_shape[1] >= 1:
                # assume [N, seq_len, feat]
                N, seq_len, feat = orig_shape
                x_flat = x  # treat nodes as batch
                out, h = self.gru(x_flat)  # out [N, seq_len, out_dim]
                # take last timestep
                last = out[:, -1, :]  # [N, out_dim]
                return self.layernorm(last)
        elif x.ndim == 4:
            # [B, N, seq_len, feat] -> flatten B*N as batch
            B, N, seq_len, feat = orig_shape
            x_flat = x.view(B * N, seq_len, feat)
            out, h = self.gru(x_flat)
            last = out[:, -1, :].view(B, N, -1)  # [B, N, out_dim]
            return self.layernorm(last)
        else:
            raise ValueError(f"Unsupported input dim {x.ndim} for SeqGRUEncoder")

# python -c "from models.encoders import SeqGRUEncoder; import torch; e=SeqGRUEncoder(4,32); x=torch.randn(8,12,4); print(e(x).shape)"