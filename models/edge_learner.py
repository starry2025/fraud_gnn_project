"""
EdgeLearner: learn adjacency scores A_hat from node embeddings h.

Supports:
- methods: "bilinear", "mlp", "cosine"
- sparse conversion: per-row top-k -> edge_index, edge_weight
- optional prior_mask (0/1 Tensor) to restrict candidate edges
- optional Gumbel-softmax (discrete approx)
- utility: chunked top-k (for large N) — not wired by default, but helper included
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


def topk_to_sparse(A: torch.Tensor, k: int) -> Tuple[torch.LongTensor, torch.Tensor]:
    """
    Convert dense score matrix A [N,N] to sparse edge_index and edge_weight by per-row top-k.
    Excludes self-loops.
    Returns (edge_index [2,E], edge_weight [E]).
    If k <= 0: return all edges as flattened (might be very large).
    """
    N = A.size(0)
    if k is None or k <= 0:
        idx = torch.nonzero(torch.ones_like(A, dtype=torch.uint8), as_tuple=False).t().contiguous()
        return idx, A.view(-1)
    A_ = A.clone()
    # exclude self-loops
    A_.fill_diagonal_(-9e9)
    vals, idx = torch.topk(A_, k=k, dim=1)  # [N, k]
    rows = torch.arange(N, device=A.device, dtype=idx.dtype).unsqueeze(1).expand(-1, k)
    edge_index = torch.stack([rows.reshape(-1), idx.reshape(-1)], dim=0)  # [2, N*k]
    edge_weight = vals.reshape(-1)
    return edge_index, edge_weight


def sample_gumbel(shape, eps=1e-20, device=None):
    U = torch.rand(shape, device=device)
    return -torch.log(-torch.log(U + eps) + eps)


def gumbel_sigmoid(logits: torch.Tensor, temperature: float = 1.0, hard: bool = False) -> torch.Tensor:
    """
    Gumbel-sigmoid (two-class Gumbel-softmax) to sample approximate Bernoulli.
    logits: any shape
    returns: sample in (0,1) with grad through logits
    if hard=True, returns discrete 0/1 in forward but uses soft for backward (straight-through)
    """
    g = sample_gumbel(logits.shape, device=logits.device)
    y = logits + g
    y = torch.sigmoid(y / temperature)
    if hard:
        y_hard = (y > 0.5).float()
        y = (y_hard - y).detach() + y
    return y


class EdgeLearner(nn.Module):
    """
    EdgeLearner module.

    Args:
      in_dim: dimension of node embeddings
      method: "bilinear" | "mlp" | "cosine"
      topk: int, number of neighbors per node to keep (sparse). If <=0 then all edges kept.
      symmetric: bool, make scores symmetric via (S + S^T)/2
      use_gumbel: if True, apply Gumbel-Sigmoid sampling to logits (for near-discrete edges)
      mlp_hidden: hidden dim for mlp scorer
    """

    def __init__(self, in_dim: int, method: str = "bilinear", topk: int = 8, symmetric: bool = True,
                 use_gumbel: bool = False, mlp_hidden: Optional[int] = None):
        super().__init__()
        self.in_dim = in_dim
        self.method = method
        self.topk = topk
        self.symmetric = symmetric
        self.use_gumbel = use_gumbel

        if method == "bilinear":
            self.W = nn.Parameter(torch.randn(in_dim, in_dim) * (1.0 / (in_dim ** 0.5)))
        elif method == "mlp":
            h = mlp_hidden or (in_dim * 2)
            self.mlp = nn.Sequential(
                nn.Linear(in_dim * 2, h),
                nn.ReLU(),
                nn.Linear(h, 1)
            )
        elif method == "cosine":
            # no params
            pass
        else:
            raise ValueError(f"Unknown method: {method}")

    def pairwise_scores(self, h: torch.Tensor) -> torch.Tensor:
        """
        Compute score logits S (unnormalized) of shape [N,N].
        """
        N = h.size(0)
        if self.method == "bilinear":
            # S = h @ W @ h^T
            S = (h @ self.W) @ h.t()
        elif self.method == "mlp":
            # naive pairwise concat; ok for moderate N (<= ~400)
            h_i = h.unsqueeze(1).expand(-1, N, -1)  # [N,N,d]
            h_j = h.unsqueeze(0).expand(N, -1, -1)
            pair = torch.cat([h_i, h_j], dim=-1)  # [N,N,2d]
            S = self.mlp(pair).squeeze(-1)
        elif self.method == "cosine":
            hn = F.normalize(h, p=2, dim=1)
            S = hn @ hn.t()
        else:
            raise RuntimeError("Unsupported method")
        return S

    def forward(self, h: torch.Tensor, prior_mask: Optional[torch.Tensor] = None,
                temp: float = 1.0, hard_gumbel: bool = False):
        """
        Args:
          h: [N, d]
          prior_mask: Optional [N, N] (binary) 1=allow, 0=forbid
          temp: temperature for optional gumbel
          hard_gumbel: if True and use_gumbel True -> straight-through discrete
        Returns:
          A_hat: dense Tensor [N, N] (float, in [0,1])
          edge_index: LongTensor [2, E] sparse indices from top-k (or None if topk<=0)
          edge_weight: Tensor [E] weights corresponding to edge_index (float)
        """
        device = h.device
        N = h.size(0)
        S = self.pairwise_scores(h)  # [N,N]

        # apply prior mask if provided
        if prior_mask is not None:
            mask = prior_mask.to(device).float()
            S = S * mask + (-9e9) * (1.0 - mask)

        if self.symmetric:
            S = 0.5 * (S + S.t())

        if self.use_gumbel:
            A_hat = gumbel_sigmoid(S, temperature=temp, hard=hard_gumbel)
        else:
            A_hat = torch.sigmoid(S)

        edge_index, edge_weight = topk_to_sparse(A_hat, self.topk)

        return A_hat, edge_index, edge_weight

    # Optional helper: chunked top-k (not used by default). Could be used for very large N.
    @staticmethod
    def compute_topk_chunked(h: torch.Tensor, scorer_fn, k: int, chunk_size: int = 128, prior_mask: Optional[torch.Tensor] = None):
        """
        Efficient per-row top-k by chunking scorer computation (scorer_fn(row_chunk) -> scores chunk [chunk_size, N]).
        scorer_fn: function that accepts h_chunk [c, d], full_h [N, d] -> returns scores [c, N]
        """
        N = h.size(0)
        all_idx = []
        all_vals = []
        for i in range(0, N, chunk_size):
            h_chunk = h[i:i + chunk_size]
            S_chunk = scorer_fn(h_chunk, h)  # [c, N]
            if prior_mask is not None:
                pm_chunk = prior_mask[i:i + S_chunk.size(0)].to(S_chunk.device).float()
                S_chunk = S_chunk * pm_chunk + (-9e9) * (1.0 - pm_chunk)
            # exclude self loops in chunk
            for r in range(S_chunk.size(0)):
                row_global_idx = i + r
                S_chunk[r, row_global_idx] = -9e9
            vals, idx = torch.topk(S_chunk, k=k, dim=1)
            rows = torch.arange(vals.size(0), device=h.device).unsqueeze(1)
            all_idx.append((idx + i).reshape(-1))
            all_vals.append(vals.reshape(-1))
        # assemble edge_index and weights
        idx_cat = torch.cat(all_idx, dim=0)
        vals_cat = torch.cat(all_vals, dim=0)
        # build row indices
        rows = []
        for i in range(0, N, chunk_size):
            c = min(chunk_size, N - i)
            rows.append(torch.arange(i, i + c, device=h.device).unsqueeze(1).expand(-1, k).reshape(-1))
        rows = torch.cat(rows, dim=0)
        edge_index = torch.stack([rows, idx_cat], dim=0)
        edge_weight = vals_cat
        return edge_index, edge_weight