# scripts/split_companies.py
import pandas as pd
import numpy as np
from pathlib import Path
import json

df = pd.read_csv("data/labels.csv", dtype=str)
df = df.dropna(subset=["label"])
df["label"] = df["label"].astype(int)
company_stats = df.groupby("company_id")["label"].agg(["sum","count"]).reset_index()
company_stats["has_pos"] = (company_stats["sum"]>0).astype(int)

# seedable shuffle
rng = np.random.RandomState(42)
companies = company_stats.sample(frac=1, random_state=rng).reset_index(drop=True)

# split ratios
train_frac, val_frac, test_frac = 0.7, 0.15, 0.15
n = len(companies)
i1 = int(n*train_frac)
i2 = int(n*(train_frac+val_frac))
train_comp = companies.iloc[:i1]["company_id"].tolist()
val_comp = companies.iloc[i1:i2]["company_id"].tolist()
test_comp = companies.iloc[i2:]["company_id"].tolist()

out = {"train": train_comp, "val": val_comp, "test": test_comp}
Path("data/splits").mkdir(parents=True, exist_ok=True)
with open("data/splits/company_split.json","w",encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print("Saved splits: train/val/test counts:", len(train_comp), len(val_comp), len(test_comp))