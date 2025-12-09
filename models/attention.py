# models/attention.py
"""
AsynAttention module.

Inputs:
- hasyn: [N, w1, d] (or [B, N, w1, d])
- query: optional:
    - if None and query_type=='global' use learnable context vector
    - if provided and query_type=='item' use linear W_q(query)
Returns:
- h_asyn_hat: [N, d] (or [B, N, d])
- alpha: [N, w1] (or [B, N, w1])
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

class AsynAttention(nn.Module):
    def __init__(self, d_model: int, query_type: str = "item", temperature: float = 1.0):
        super().__init__()
        assert query_type in ("global", "item", "hybrid")
        self.d_model = d_model
        self.query_type = query_type
        self.temperature = temperature
        if query_type in ("item", "hybrid"):
            self.w_q = nn.Linear(d_model, d_model, bias=False)
        if query_type in ("global", "hybrid"):
            self.h_c = nn.Parameter(torch.randn(d_model))
        # scoring MLP (optional); we'll use dot-product between q and key (pooled per-window)
        self.key_proj = nn.Linear(d_model, d_model, bias=False)
        self._softmax = nn.Softmax(dim=-1)

    def forward(self, hasyn: torch.Tensor, query: Optional[torch.Tensor] = None):
        """
        hasyn: [N, w1, d] or [B, N, w1, d]
        query: if item: [N, d] or [B, N, d]; if global: None or ignored
        Outputs:
          h_asyn_hat: [N, d] or [B, N, d]
          alpha: [N, w1] or [B, N, w1]
        """
        batched = (hasyn.ndim == 4)
        if not batched:
            # make [1, N, w1, d] for unified handling
            h = hasyn.unsqueeze(0)
        else:
            h = hasyn  # [B, N, w1, d]

        B, N, w1, d = h.shape

        # compute window keys (we treat each window's representation as mean over its time-feature dim)
        # here hasyn already per-window representation; so key = key_proj(hasyn)
        # q: [B, N, d]
        if self.query_type == "global":
            q = self.h_c.view(1, 1, d).expand(B, N, d)  # [B,N,d]
        elif self.query_type == "item":
            if query is None:
                raise ValueError("query must be provided when query_type == 'item'")
            q = self.w_q(query)  # assume query shaped [B,N,d] or [N,d] -> adjust below
            if query.ndim == 3:
                # already [B,N,d]
                pass
            elif query.ndim == 2:
                # [N,d] -> expand batch dim
                q = q.unsqueeze(0).expand(B, -1, -1)
        else:  # hybrid
            # combine both
            q_item = self.w_q(query) if query is not None else 0.0
            q_global = self.h_c.view(1, 1, d).expand(B, N, d)
            if query.ndim == 2:
                q_item = q_item.unsqueeze(0).expand(B, -1, -1)
            q = q_item + q_global

        # compute scores: dot(q, key) over feature dim -> [B,N,w1]
        keys = self.key_proj(h)  # [B,N,w1,d]
        # q unsqueezed to [B,N,1,d]
        q_exp = q.unsqueeze(2)
        scores = (q_exp * keys).sum(dim=-1) / max(1.0, self.temperature)  # [B,N,w1]
        alpha = self._softmax(scores)  # [B,N,w1]

        # weighted sum over w1
        alpha_exp = alpha.unsqueeze(-1)  # [B,N,w1,1]
        h_asyn_hat = (alpha_exp * h).sum(dim=2)  # [B,N,d]

        if not batched:
            return h_asyn_hat.squeeze(0), alpha.squeeze(0)
        return h_asyn_hat, alpha

# python -c "import torch; from models.attention import AsynAttention; m=AsynAttention(16); h=torch.randn(5,3,16); q=torch.randn(5,16); print(m(h,q)[0].shape)"
