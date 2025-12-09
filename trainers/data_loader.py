from data_utils.dataset import CompanyPeriodDataset, collate_fn
from torch.utils.data import DataLoader, WeightedRandomSampler

import pandas as pd
import numpy as np

# load splits
import json
splits = json.load(open("data/splits/company_split.json"))

def make_loader(split_name, batch_size=32, shuffle=True):
    comps = set(splits[split_name])
    ds = CompanyPeriodDataset("data/processed/windows", labels_csv="data/labels.csv", graph_cache_dir=None, keep_unlabeled=False)
    # filter dataset to only samples whose company is in comps
    # simple wrapper to filter indices
    indices = []
    for i in range(len(ds)):
        sample = ds[i]
        if sample["company_id"] in comps:
            indices.append(i)
    # create sampler
    labels = [float(ds[i]["label"].item()) for i in indices]
    # weights inverse to class frequency
    class_sample_count = np.bincount(np.array(labels, dtype=int))
    weight_per_class = {0: 1.0/class_sample_count[0], 1: 1.0/class_sample_count[1]} if len(class_sample_count)>1 else {0:1.0}
    sample_weights = [weight_per_class[int(l)] for l in labels]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True) if shuffle else None
    loader = DataLoader(ds, batch_size=batch_size, sampler=sampler, collate_fn=collate_fn, num_workers=4)
    return loader

train_loader = make_loader("train", batch_size=32, shuffle=True)
val_loader = make_loader("val", batch_size=64, shuffle=False)