"""
Test that CompanyPeriodDataset correctly aligns nodes with graph.node_names
Assumptions:
- you have converted windows into per-sample processed .pt files using convert_windows_to_processed.py
- graph cache exists under data/graph_cache with filenames {company}_{period}.pt and contains Data.node_names list
- index.json is either produced by conversion script (with graph_path possibly None) or you create it manually
"""
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader

# adjust these paths to your environment
PROCESSED_DIR = Path("data/processed_per_sample")
GRAPH_CACHE = Path("data/graph_cache")
INDEX_FILE = Path("data/index.json")  # ensure this points to index listing samples for dataset

# Create a minimal index.json if not present by scanning processed dir
if not INDEX_FILE.exists():
    idx = []
    for p in sorted(PROCESSED_DIR.glob("*.pt")):
        base = p.stem
        parts = base.split("_")
        if len(parts) >= 2:
            cid = parts[0]
            period = "_".join(parts[1:])
        else:
            cid = base
            period = ""
        # try find graph file in graph cache
        gpath = (GRAPH_CACHE / f"{cid}_{period}.pt")
        if not gpath.exists():
            # fallback to any file starting with cid
            cand = list(GRAPH_CACHE.glob(f"{cid}_*.pt"))
            gpath = cand[0] if cand else None
        rec = {"company_id": cid, "period": period, "graph_path": str(gpath) if gpath else None, "label": 0}
        idx.append(rec)
    with open(INDEX_FILE, "w", encoding="utf-8") as f:
        json.dump(idx, f, ensure_ascii=False, indent=2)
    print(f"Wrote {len(idx)} entries to {INDEX_FILE}")

# import your dataset (ensure project root in PYTHONPATH)
from data_utils.dataset import CompanyPeriodDataset, collate_fn

ds = CompanyPeriodDataset(index_file=str(INDEX_FILE),
                          graph_cache_dir=str(GRAPH_CACHE),
                          processed_path=str(PROCESSED_DIR),
                          processed_load_in_memory=True,
                          sync_window=6,  # set to same w used in generate_sync_asyn_windows
                          feat_dim=1,     # sync_values from preprocess are scalar per account
                          align_right=True)

print("Dataset len:", len(ds))
sample = ds[0]
print("company,period:", sample['company_id'], sample['period'])
print("node_names:", sample['node_names'])
print("sync_values shape:", sample['sync_values'].shape)
print("sync_mask shape:", sample['sync_mask'].shape)
print("mask sums per node:", sample['sync_mask'].sum(dim=1).tolist())
# print first node values
for i, name in enumerate(sample['node_names']):
    print(i, name, "mask_sum:", int(sample['sync_mask'][i].sum().item()))
    if sample['sync_mask'][i].sum().item() > 0:
        print("values:", sample['sync_values'][i].numpy())