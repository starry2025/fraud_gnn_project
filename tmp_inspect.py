import pandas as pd
from pathlib import Path

p = Path(r"C:\Users\Lenovo\Desktop\文档\fraud_gnn_project\data\raw\data.xlsx")
if not p.exists():
    print("ERROR: 找不到文件:", p)
else:
    df = pd.read_excel(p, nrows=5, engine="openpyxl")
    print("Columns:", list(df.columns))
    print("\nFirst rows:\n", df.head().to_string(index=False))