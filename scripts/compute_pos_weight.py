import pandas as pd
df = pd.read_csv("data/labels.csv")
df = df.dropna(subset=["label"])
df["label"] = df["label"].astype(int)
n_pos = df["label"].sum()
n_neg = (df["label"] == 0).sum()
pos_weight = float(n_neg) / (float(n_pos) + 1e-9)
print("pos", n_pos, "neg", n_neg, "pos_weight", pos_weight)