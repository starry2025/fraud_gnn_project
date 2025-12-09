#!/usr/bin/env python3
"""
Convert window-cache (.pt files produced by generate_sync_asyn_windows)
into per-sample processed .pt files suitable for CompanyPeriodDataset._build_processed_index,
i.e. a dict mapping node_name -> ndarray shape [T, feat].

Also optionally produces an index.json that Dataset can use.

Usage:
    python scripts/convert_windows_to_processed.py \
        --window_dir path/to/window_cache \
        --out_processed_dir path/to/processed_per_sample \
        --out_index path/to/data/index.json
"""
import argparse
from pathlib import Path
import torch
import numpy as np
import json

def convert_one(window_pt_path: Path):
    obj = torch.load(str(window_pt_path), map_location='cpu')
    # expected keys: "company_id", "period", "accounts" (list), "sync_values" (N, w) OR (N, w, feat)
    cid = obj.get("company_id")
    period = obj.get("period")
    accounts = obj.get("accounts")
    sync_values = obj.get("sync_values")
    asyn_values = obj.get("asyn_values", None)
    # normalize to numpy
    if isinstance(sync_values, torch.Tensor):
        sync_values = sync_values.cpu().numpy()
    # if sync_values shape == (N, w) => treat feat=1
    if sync_values.ndim == 2:
        N, w = sync_values.shape
        feat = 1
        sync_values = sync_values.reshape(N, w, 1)
    elif sync_values.ndim == 3:
        N, w, feat = sync_values.shape
    else:
        raise RuntimeError(f"Unsupported sync_values ndim: {sync_values.ndim} for {window_pt_path}")

    # Build per-sample dict: node_name -> array of shape [T, feat]
    # Here T = w (window length). For a sliding-window pipeline you might want longer histories,
    # but our Dataset will accept T <= sync_window (it pads/truncates accordingly).
    proc_dict = {}
    for i, name in enumerate(accounts):
        arr = sync_values[i]  # shape [w, feat]
        proc_dict[str(name)] = np.asarray(arr, dtype=float)

    return cid, period, proc_dict

def main(window_dir: str, out_processed_dir: str, out_index: str = None, overwrite: bool = False):
    window_dir = Path(window_dir)
    out_processed_dir = Path(out_processed_dir)
    out_processed_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(list(window_dir.glob("*.pt")) + list(window_dir.glob("*.pth")))
    if not paths:
        raise SystemExit(f"No .pt files found in {window_dir}")

    index_list = []
    for p in paths:
        try:
            cid, period, proc_dict = convert_one(p)
        except Exception as e:
            print(f"[WARN] skip {p.name} due to error: {e}")
            continue
        # sane filename: {cid}_{period_str}.pt ; normalize period to YYYYMMDD or iso-like (strip non-alnum)
        per_str = str(period).replace(":", "").replace(" ", "_").replace("-", "").replace("/", "")
        out_fname = f"{cid}_{per_str}.pt"
        out_path = out_processed_dir / out_fname
        if out_path.exists() and not overwrite:
            print(f"[INFO] skip existing {out_path}")
        else:
            torch.save(proc_dict, str(out_path))
        # build index entry: graph_path TBD (you may have prebuilt graphs in data/graph_cache)
        # For now set graph_path to None or leave it to be filled later
        rec = {"company_id": cid, "period": period, "processed_path": str(out_path), "graph_path": None, "label": None}
        index_list.append(rec)

    if out_index:
        with open(out_index, "w", encoding="utf-8") as f:
            json.dump(index_list, f, ensure_ascii=False, indent=2)
        print(f"Saved index.json with {len(index_list)} entries to {out_index}")

    print(f"Converted {len(index_list)} window files -> processed per-sample files in {out_processed_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--window_dir", type=str, required=True)
    parser.add_argument("--out_processed_dir", type=str, required=True)
    parser.add_argument("--out_index", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    main(args.window_dir, args.out_processed_dir, args.out_index, overwrite=args.overwrite)