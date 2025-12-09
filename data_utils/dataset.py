# data_utils/dataset.py
import json
import torch
from torch.utils.data import Dataset
from pathlib import Path
import numpy as np
import torch.nn.functional as F


class CompanyPeriodDataset(Dataset):
    def __init__(self, index_file=None, graph_cache_dir="data/graph_cache", processed_dir="data/processed/windows",
                 sync_window=4, feat_dim=1, processed_load_in_memory=False,
                 auto_build_candidate: bool = False, candidate_topk: int = 12, candidate_exclude_self: bool = True):
        """
        auto_build_candidate: if True, when graph cache lacks candidate_mask, dataset will compute one using sync_inputs
                              and save it into graph_cache for future use.
        candidate_topk: k for kNN when building candidate mask
        """
        self.graph_cache_dir = Path(graph_cache_dir)
        self.processed_dir = Path(processed_dir)
        self.sync_window = sync_window
        self.feat_dim = feat_dim
        self.load_in_memory = processed_load_in_memory
        self.auto_build_candidate = auto_build_candidate
        self.candidate_topk = candidate_topk
        self.candidate_exclude_self = candidate_exclude_self

        # build index
        if index_file and Path(index_file).exists():
            self.index = json.load(open(index_file, "r", encoding="utf-8"))
        else:
            self.index = []
            for p in sorted(self.processed_dir.glob("*.pt")):
                try:
                    obj = torch.load(str(p), map_location="cpu")
                    cid = str(obj.get("company_id", p.stem.split("_")[0]))
                    per = str(obj.get("period", p.stem))
                except Exception:
                    cid = p.stem.split("_")[0]
                    per = p.stem
                label = obj.get("label") if isinstance(obj, dict) else None
                self.index.append({"company_id": cid, "period": per, "processed_path": str(p), "graph_path": None, "label": label})

        self._proc_cache = {} if self.load_in_memory else None

    def __len__(self):
        return len(self.index)

    def _load_processed(self, proc_path):
        if self.load_in_memory and proc_path in self._proc_cache:
            return self._proc_cache[proc_path]
        obj = torch.load(proc_path, map_location="cpu")
        if self.load_in_memory:
            self._proc_cache[proc_path] = obj
        return obj

    def _find_graph_file(self, cid, period):
        candidates = []
        if self.graph_cache_dir.exists():
            candidates = list(self.graph_cache_dir.glob(f"{cid}_*.pt")) + list(self.graph_cache_dir.glob(f"{cid}.pt"))
        return candidates[0] if candidates else None

    def compute_candidate_mask_cosine(self, sync_tensor: torch.Tensor, topk: int = None, exclude_self: bool = True):
        """
        Build candidate boolean mask [N,N] based on cosine similarity of simple embeddings (mean over time).
        """
        topk = topk if topk is not None else self.candidate_topk
        if not torch.is_tensor(sync_tensor):
            sync_tensor = torch.tensor(sync_tensor, dtype=torch.float)
        if sync_tensor.ndim == 2:
            sync_tensor = sync_tensor.unsqueeze(-1)
        emb = sync_tensor.mean(dim=1)  # [N, feat]
        if emb.size(-1) == 1:
            emb = emb.squeeze(-1).unsqueeze(-1)  # keep 2D
        emb_n = F.normalize(emb, p=2, dim=1)
        S = emb_n @ emb_n.t()
        if exclude_self:
            S = S.clone()
            S.fill_diagonal_(-9e9)
        N = S.size(0)
        k = min(topk, max(0, N - 1))
        if k <= 0:
            mask = torch.ones((N, N), dtype=torch.bool)
            mask.fill_diagonal_(False)
            return mask
        _, idx = torch.topk(S, k=k, dim=1)
        mask = torch.zeros((N, N), dtype=torch.bool)
        rows = torch.arange(N).unsqueeze(1).expand(-1, k)
        mask[rows.reshape(-1), idx.reshape(-1)] = True
        mask = mask | mask.t()
        mask.fill_diagonal_(False)
        return mask

    def __getitem__(self, idx):
        rec = self.index[idx]
        proc_path = rec.get("processed_path")
        if not proc_path:
            pglob = list(self.processed_dir.glob(f"{rec['company_id']}_{rec.get('period','')}*.pt")) + list(self.processed_dir.glob(f"{rec['company_id']}*.pt"))
            proc_path = str(pglob[0]) if pglob else None

        if proc_path is None:
            raise FileNotFoundError(f"processed file not found for index entry {rec}")

        proc_obj = self._load_processed(proc_path)
        company_id = proc_obj.get("company_id", rec.get("company_id"))
        period = proc_obj.get("period", rec.get("period"))
        accounts = proc_obj.get("accounts", None)
        sync_values = proc_obj.get("sync_values", None)
        sync_mask = proc_obj.get("sync_mask", None)

        graph_file = rec.get("graph_path")
        if graph_file and Path(graph_file).exists():
            graph_obj = torch.load(graph_file, map_location="cpu")
        else:
            gf = self._find_graph_file(company_id, period)
            graph_obj = torch.load(gf, map_location="cpu") if gf else {}

        # Ensure node_names alignment
        g_node_names = None
        if isinstance(graph_obj, dict) and "node_names" in graph_obj and graph_obj["node_names"]:
            g_node_names = list(graph_obj["node_names"])
        if not g_node_names:
            if accounts:
                g_node_names = list(accounts)
                if isinstance(graph_obj, dict):
                    graph_obj["node_names"] = g_node_names
            else:
                if sync_values is not None:
                    N = int(sync_values.shape[0])
                    g_node_names = [f"node_{i}" for i in range(N)]
                    if isinstance(graph_obj, dict):
                        graph_obj["node_names"] = g_node_names

        # Align processed.accounts -> graph.node_names order (same logic as original)
        if accounts and g_node_names and set(accounts) != set(g_node_names):
            g_index = {n: i for i, n in enumerate(g_node_names)}
            N_graph = len(g_node_names)
            sv = sync_values
            if torch.is_tensor(sv):
                sv_tensor = sv
            else:
                sv_tensor = torch.tensor(sv) if sv is not None else None
            if sv_tensor is None:
                raise ValueError("sync_values missing in processed object")
            if sv_tensor.ndim == 2:
                sv_tensor = sv_tensor.unsqueeze(-1)
            N_proc = sv_tensor.size(0)
            w = sv_tensor.size(1)
            feat = sv_tensor.size(2)
            aligned = torch.zeros((N_graph, w, feat), dtype=sv_tensor.dtype)
            aligned_mask = torch.zeros((N_graph, w), dtype=torch.bool)
            for i_acc, acc in enumerate(accounts):
                if acc in g_index:
                    tgt = g_index[acc]
                    aligned[tgt] = sv_tensor[i_acc]
                    if sync_mask is not None:
                        sm = sync_mask[i_acc]
                        aligned_mask[tgt] = torch.tensor(sm, dtype=torch.bool)
                    else:
                        aligned_mask[tgt] = torch.ones(w, dtype=torch.bool)
            sync_tensor = aligned
            mask_tensor = aligned_mask
        else:
            if sync_values is None:
                raise ValueError("sync_values is required in processed files")
            sv_t = sync_values
            if not torch.is_tensor(sv_t):
                sv_t = torch.tensor(sv_t)
            if sv_t.ndim == 2:
                sv_t = sv_t.unsqueeze(-1)
            sync_tensor = sv_t
            if sync_mask is None:
                mask_tensor = torch.ones(sync_tensor.shape[0], sync_tensor.shape[1], dtype=torch.bool)
            else:
                sm = sync_mask
                if not torch.is_tensor(sm):
                    sm = torch.tensor(sm)
                mask_tensor = sm.bool()

        # get candidate mask or build if allowed
        prior_mask = None
        if isinstance(graph_obj, dict) and "candidate_mask" in graph_obj:
            pm = graph_obj["candidate_mask"]
            prior_mask = pm if torch.is_tensor(pm) else torch.tensor(pm)
            prior_mask = prior_mask.bool()
        else:
            # optionally auto build candidate_mask and save to graph cache
            if self.auto_build_candidate:
                mask = self.compute_candidate_mask_cosine(sync_tensor, topk=self.candidate_topk, exclude_self=self.candidate_exclude_self)
                prior_mask = mask
                # try saving back to graph cache
                try:
                    self.graph_cache_dir.mkdir(parents=True, exist_ok=True)
                    fn = self.graph_cache_dir / f"{company_id}_{period}.pt"
                    g = {}
                    if fn.exists():
                        g = torch.load(str(fn), map_location="cpu")
                        if not isinstance(g, dict):
                            g = {'raw': g}
                    if 'node_names' not in g or not g['node_names']:
                        g['node_names'] = g_node_names
                    g['candidate_mask'] = mask
                    torch.save(g, str(fn))
                except Exception:
                    pass

        company_feats = proc_obj.get("company_feats", None)
        if company_feats is None:
            # 若旧数据没有这个字段，则用 0 填充一个长度为 3 的向量（对应 3 个比率）
            company_feats = torch.zeros(3, dtype=torch.float32)
        else:
            if not torch.is_tensor(company_feats):
                company_feats = torch.tensor(company_feats, dtype=torch.float32)
            company_feats = company_feats.view(-1).float()  # 保证是一维向量

        label = proc_obj.get("label", rec.get("label"))

        return {
            "company_id": company_id,
            "period": period,
            "graph": graph_obj,
            "node_names": g_node_names,
            "sync_inputs": sync_tensor.float(),
            "mask": mask_tensor,
            "prior_mask": prior_mask,
            "company_feats": company_feats,  # 新增
            "label": torch.tensor(label) if label is not None else None
        }

    @staticmethod
    def collate_fn(batch_list):
        sync_inputs = [b['sync_inputs'] for b in batch_list]
        prior_masks = [b.get('prior_mask', None) for b in batch_list]

        # 新增：公司级特征 batch 成 [B, F]
        if 'company_feats' in batch_list[0]:
            company_feats = torch.stack(
                [b['company_feats'] for b in batch_list],
                dim=0
            )  # [B, F]
        else:
            company_feats = None

        labels = torch.stack([b['label'] for b in batch_list]) if batch_list[0].get('label') is not None else None

        return {
            'sync_inputs': sync_inputs,
            'prior_mask': prior_masks,
            'company_feats': company_feats,  # 新增
            'labels': labels,
            'meta': [(b['company_id'], b['period']) for b in batch_list]
        }