# models/model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional

# try optional torch_geometric conv
try:
    from torch_geometric.nn import GCNConv
    HAS_PYG = True
except Exception:
    HAS_PYG = False

from models.edge_learner import EdgeLearner


class SimpleSeqEncoder(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        # lightweight GRU encoder
        self.gru = nn.GRU(input_size=in_dim, hidden_size=out_dim, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, w, feat]
        if x.ndim != 3:
            raise ValueError("SimpleSeqEncoder expects x: [N, w, feat]")
        out, hn = self.gru(x)
        h = hn.squeeze(0)
        return h


class SimpleGNN(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        if HAS_PYG:
            self.conv1 = GCNConv(in_dim, out_dim)
        self.lin = nn.Linear(in_dim, out_dim)

    def forward(self, h: torch.Tensor, edge_index: Optional[torch.LongTensor] = None,
                edge_weight: Optional[torch.Tensor] = None, dense_adj: Optional[torch.Tensor] = None):
        """
        If dense_adj is provided, use it for propagation:
            h_prop = (dense_adj @ h) / (dense_adj.sum(dim=1, keepdim=True) + eps)
        This path is fully differentiable and recommended during training for learned dense A_hat.
        Otherwise, fallback to sparse path (torch_geometric or simple dense reconstruction).
        """
        eps = 1e-6
        if dense_adj is not None:
            deg = dense_adj.sum(dim=1, keepdim=True) + eps
            h_prop = (dense_adj @ h) / deg
            return F.relu(self.lin(h_prop))

        # sparse fallback
        if HAS_PYG and edge_index is not None:
            return F.relu(self.conv1(h, edge_index, edge_weight))
        else:
            if edge_index is None:
                return F.relu(self.lin(h))
            N = h.size(0)
            # build dense adjacency from edge_index + edge_weight
            A = torch.zeros((N, N), device=h.device, dtype=h.dtype)
            src = edge_index[0]
            dst = edge_index[1]
            # Use index_put (assign) — grad flows back to edge_weight through the gather/assign logic
            # Note: this keeps the implementation simple; performance may not be optimal but works.
            A.index_put_((dst, src), edge_weight, accumulate=False)
            deg = A.sum(dim=1, keepdim=True) + eps
            h_prop = (A @ h) / deg
            return F.relu(self.lin(h_prop))


class FraudGNNModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        enc_dim = cfg['model'].get('encoder_hidden', 32)
        in_feat = cfg['model'].get('feat_in', 1)
        self.encoder = SimpleSeqEncoder(in_feat, enc_dim)

        # 新增：公司级特征维度（与 preprocess 中的 company_feats 一致，这里固定 3）
        self.company_feat_dim = cfg['model'].get('company_feat_dim', 3)

        self.edge_learner = EdgeLearner(
            in_dim=enc_dim,
            method=cfg['model'].get('edge_method', 'bilinear'),
            topk=cfg['model'].get('edge_topk', 8),
            symmetric=cfg['model'].get('edge_symmetric', True),
            use_gumbel=cfg['model'].get('use_gumbel', False)
        )

        gnn_out = cfg['model'].get('gnn_hidden', 32)
        self.gnn = SimpleGNN(in_dim=enc_dim, out_dim=gnn_out)

        readout_in_dim = gnn_out + self.company_feat_dim  # 拼接公司特征
        self.readout_mlp = nn.Sequential(
            nn.Linear(readout_in_dim, gnn_out),
            nn.ReLU(),
            nn.Linear(gnn_out, 1)
        )

        self.train_use_dense_adj = cfg['model'].get('train_use_dense_adj', True)

    def forward(self, batch: dict):
        sync_list: List[torch.Tensor] = batch['sync_inputs']
        prior_list: List[Optional[torch.Tensor]] = batch.get('prior_mask', [None] * len(sync_list))
        device = sync_list[0].device
        h_list = []
        node_counts = []
        A_hat_list = []
        eidx_list = []
        eweight_list = []
        node_offset = 0

        # encode each sample (company-period)
        for i, x in enumerate(sync_list):
            prior = prior_list[i] if i < len(prior_list) else None
            if prior is not None:
                prior = prior.to(device)
            h = self.encoder(x.to(device))
            h_list.append(h)
            node_counts.append(h.size(0))
            A_hat, eidx, eweight = self.edge_learner(h, prior_mask=prior)
            A_hat_list.append(A_hat)
            if eidx is not None and eidx.numel() > 0:
                eidx_batch = eidx + node_offset
                eidx_list.append(eidx_batch)
                eweight_list.append(eweight)
            node_offset += h.size(0)

        H = torch.cat(h_list, dim=0) if len(h_list) > 0 else torch.zeros((0, 0), device=device)
        if eidx_list:
            edge_index = torch.cat(eidx_list, dim=1)
            edge_weight = torch.cat(eweight_list, dim=0)
        else:
            edge_index = None
            edge_weight = None

        dense_adj = None
        if self.training and self.train_use_dense_adj and len(A_hat_list) > 0:
            # block-diagonal dense adjacency built from per-sample A_hat_list
            N_total = H.size(0)
            dense_adj = torch.zeros((N_total, N_total), device=H.device, dtype=H.dtype)
            ptr = 0
            for A in A_hat_list:
                n = A.size(0)
                dense_adj[ptr:ptr + n, ptr:ptr + n] = A.to(H.device)
                ptr += n

        node_emb = self.gnn(H, edge_index=edge_index, edge_weight=edge_weight, dense_adj=dense_adj)


        # readout: mean pooling per sample
        company_embs = []
        ptr = 0
        for n in node_counts:
            node_slice = node_emb[ptr:ptr + n]
            company_embs.append(node_slice.mean(dim=0))
            ptr += n
        if len(company_embs) == 0:
            company_embs = torch.zeros((0, node_emb.size(1)), device=H.device)
        else:
            company_embs = torch.stack(company_embs, dim=0)  # [B, gnn_out]

        # ---- 新增：拼接公司级财务特征 ----
        company_feats = batch.get('company_feats', None)
        if self.company_feat_dim > 0:
            if company_feats is None:
                # 若 batch 里没有这个键，则用 0 填充
                company_feats = torch.zeros(
                    company_embs.size(0), self.company_feat_dim,
                    device=company_embs.device, dtype=company_embs.dtype
                )
            else:
                company_feats = company_feats.to(company_embs.device)
                if company_feats.dim() == 1:
                    company_feats = company_feats.unsqueeze(0)
                # 对齐维度（多了就截断，少了就补零）
                if company_feats.size(1) > self.company_feat_dim:
                    company_feats = company_feats[:, :self.company_feat_dim]
                elif company_feats.size(1) < self.company_feat_dim:
                    pad_size = self.company_feat_dim - company_feats.size(1)
                    pad = torch.zeros(
                        company_feats.size(0), pad_size,
                        device=company_feats.device, dtype=company_feats.dtype
                    )
                    company_feats = torch.cat([company_feats, pad], dim=1)

            company_input = torch.cat([company_embs, company_feats], dim=1)  # [B, gnn_out+F]
        else:
            company_input = company_embs

        logits = self.readout_mlp(company_input).squeeze(-1)

        return {
            'logits': logits,
            'company_emb': company_embs,
            'A_hat_list': A_hat_list,
            'edge_index': edge_index,
            'edge_weight': edge_weight
        }