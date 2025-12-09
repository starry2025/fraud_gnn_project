# scripts/gen_labels.py
import argparse
from pathlib import Path
import pandas as pd

def to_binary_label(v):
    if pd.isna(v):
        return None
    s = str(v).strip()
    # 常见表示：1/0, 是/否, Y/N, True/False
    if s in ("1", "1.0", "是", "y", "Y", "Yes", "TRUE", "True", "true"):
        return 1
    if s in ("0", "0.0", "否", "n", "N", "No", "FALSE", "False", "false"):
        return 0
    # 尝试按数值判断
    try:
        f = float(s)
        return 1 if f != 0.0 else 0
    except Exception:
        # fallback: 若字符串包含“弱”或“疑”之类关键字，标为1
        if "弱" in s or "疑" in s or "造假" in s or "异常" in s:
            return 1
        return None

def main(in_path, out_path, company_col="公司代码", period_col="统计截止日期", weak_col="弱报表"):
    p = Path(in_path)
    df = pd.read_excel(p, dtype=str, engine="openpyxl")
    # 清洗列名小处理
    df.columns = [c.strip() for c in df.columns]
    if company_col not in df.columns:
        # try lowercase match
        cols_lower = {c.lower(): c for c in df.columns}
        if company_col.lower() in cols_lower:
            company_col = cols_lower[company_col.lower()]
        else:
            raise SystemExit(f"找不到公司列 {company_col}，当前列：{list(df.columns)[:20]}")

    if period_col not in df.columns:
        cols_lower = {c.lower(): c for c in df.columns}
        if period_col.lower() in cols_lower:
            period_col = cols_lower[period_col.lower()]
        else:
            raise SystemExit(f"找不到 period 列 {period_col}，当前列：{list(df.columns)[:20]}")

    # try to find weak_col variants
    if weak_col not in df.columns:
        # try fuzzy: any column name contains '弱' or '报' etc.
        found = None
        for c in df.columns:
            if "弱" in c or "造假" in c or "异常" in c or "fraud" in c.lower():
                found = c
                break
        if found:
            weak_col = found
        else:
            raise SystemExit(f"找不到 弱报表 列，候选列：{list(df.columns)[:20]}")

    out = pd.DataFrame()
    out["company_id"] = df[company_col].astype(str).str.strip()
    # parse period to date string
    out["period"] = pd.to_datetime(df[period_col], errors="coerce").dt.strftime("%Y-%m-%d")
    out["label_raw"] = df[weak_col]
    out["label"] = out["label_raw"].apply(to_binary_label)

    # 如果有无法解析的 label，保留为空（可后续手工标注）
    # 保存
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out[["company_id", "period", "label"]].to_csv(out_path, index=False, encoding="utf-8-sig")
    print("Saved labels to", out_path)
    # summary
    total = len(out)
    npos = int((out["label"] == 1).sum())
    nneg = int((out["label"] == 0).sum())
    nnull = int(out["label"].isna().sum())
    print(f"Total {total}, pos {npos}, neg {nneg}, unknown {nnull}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="in_path", required=True)
    parser.add_argument("--out", dest="out_path", default="data/labels.csv")
    args = parser.parse_args()
    main(args.in_path, args.out_path)