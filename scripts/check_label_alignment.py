# 快速 interactive check
import pathlib, torch, pandas as pd
lbl = pd.read_csv("data/labels.csv", dtype=str)
lbl["period"] = pd.to_datetime(lbl["period"], errors="coerce").dt.strftime("%Y-%m-%d")
label_keys = set((r["company_id"], r["period"]) for _, r in lbl.iterrows())

p = pathlib.Path("data/processed/windows")
files = sorted(p.glob("*.pt"))
missing_label = []
for f in files:
    d = torch.load(f)
    cid = str(d["company_id"])
    period = str(d["period"]).split("T")[0]
    if (cid, period) not in label_keys:
        missing_label.append((cid, period, f.name))
print("Total windows:", len(files))
print("Windows without label:", len(missing_label))
# print some examples
print(missing_label[:20])