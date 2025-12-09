from data_utils.dataset import CompanyPeriodDataset, collate_fn
from torch.utils.data import DataLoader

ds = CompanyPeriodDataset(graph_cache_dir="data/graph_cache", sync_window=12, asyn_window_len=2, keep_unlabeled=True)
loader = DataLoader(ds, batch_size=4, shuffle=False, collate_fn=collate_fn, num_workers=0)

batch = next(iter(loader))
print("sync_values.shape:", batch["sync_values"].shape)  # expect [B, N_max, w, feat]
print("sync_mask.shape:", batch["sync_mask"].shape)
print("labels.shape:", batch["labels"].shape)
print("node_counts:", batch["node_counts"])