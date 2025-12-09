# trainers/train_demo.py
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm.auto import tqdm

# 如果你之前遇到 import 问题，可在此处确保项目根加入 path（可注释掉如果不需要）
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from data_utils.dataset import CompanyPeriodDataset, collate_fn  # noqa: E402
from models.model import FraudGNNBaseline  # noqa: E402

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--debug", action="store_true", help="debug mode: fewer samples/epochs and more logging")
    p.add_argument("--max-samples", type=int, default=None, help="limit samples per split for fast debug")
    p.add_argument("--num-workers", type=int, default=0, help="DataLoader num_workers (0 for Windows default)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--val-batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-3)
    return p.parse_args()

def build_loader(splits, split, batch_size=32, shuffle=True, max_samples=None, num_workers=0):
    start = time.time()
    print(f"[build_loader] start building loader for split='{split}' (max_samples={max_samples})")
    comps = set(splits[split])
    ds = CompanyPeriodDataset("data/processed/windows", labels_csv="data/labels.csv", graph_cache_dir=None, keep_unlabeled=False)
    indices = []
    labels = []

    # Prefer using ds.index metadata if available (much faster than calling ds[i] for each sample)
    if hasattr(ds, "index") and isinstance(ds.index, (list, tuple)):
        print("[build_loader] Using dataset.index metadata for fast filtering.")
        # tqdm to show progress over metadata (fast)
        for i, rec in enumerate(tqdm(ds.index, desc=f"scan index for {split}", leave=False)):
            if rec.get("company_id") in comps:
                lbl = rec.get("label", None)
                if lbl is None:
                    # skip unlabeled
                    continue
                indices.append(i)
                labels.append(int(lbl))
            if max_samples and len(indices) >= max_samples:
                break
    else:
        # Fallback: call ds[i] — can be slow, show progress and allow early break via max_samples
        print("[build_loader] No index metadata available; falling back to __getitem__ scan (this can be slow).")
        total = len(ds)
        for i in tqdm(range(total), desc=f"scan dataset for {split}", leave=False):
            s = ds[i]
            if s["company_id"] in comps:
                if s["label"].item() < 0:
                    continue
                indices.append(i)
                labels.append(int(s["label"].item()))
            if max_samples and len(indices) >= max_samples:
                break

    if len(indices) == 0:
        raise RuntimeError(f"No samples found for split {split} (comps size={len(comps)})")

    # build balanced sampler
    class_counts = np.bincount(np.array(labels, dtype=int))
    if len(class_counts) == 1:
        weight_per_class = {0: 1.0}
    else:
        weight_per_class = {i: 1.0 / c for i, c in enumerate(class_counts)}
    sample_weights = [weight_per_class[int(l)] for l in labels]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True) if shuffle else None

    loader = DataLoader(
        ds,
        batch_size=batch_size,
        sampler=sampler,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    elapsed = time.time() - start
    print(f"[build_loader] built loader for '{split}': samples={len(indices)}, classes={class_counts.tolist()}, batches={len(loader)}, time={elapsed:.1f}s")
    return loader, len(indices)

def validate(model, val_loader, device):
    model.eval()
    ys, preds = [], []
    # Use tqdm for validation loop for visibility
    with torch.no_grad():
        pbar = tqdm(val_loader, desc="validate", leave=False)
        for batch in pbar:
            x = batch["sync_values"].to(device)
            y = batch["labels"].to(device)
            out = model(x, sync_mask=batch["sync_mask"].to(device))
            logits = out["logits"]
            prob = torch.sigmoid(logits).cpu().numpy()
            preds.extend(prob.tolist())
            ys.extend(y.cpu().numpy().tolist())
            # optionally update pbar with last batch info
            pbar.set_postfix({"last_batch_prob_mean": float(np.mean(prob))})
    if len(set(ys)) > 1:
        auc = roc_auc_score(ys, preds)
        ap = average_precision_score(ys, preds)
    else:
        auc, ap = None, None
    return auc, ap

def main():
    args = parse_args()
    # fewer epochs & samples in debug mode
    if args.debug:
        print("[main] DEBUG mode enabled")
        if args.max_samples is None:
            args.max_samples = 500
        args.epochs = min(args.epochs, 2)
        args.num_workers = 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[main] Device:", device)
    print("[main] Project root:", project_root)

    # load splits
    splits_path = Path("data/splits/company_split.json")
    if not splits_path.exists():
        raise FileNotFoundError(f"Splits file not found at {splits_path}")
    splits = json.load(open(splits_path, "r", encoding="utf-8"))
    print(f"[main] Loaded splits keys: {list(splits.keys())}")

    try:
        # step: prepare loaders (with timing)
        t0 = time.time()
        train_loader, train_count = build_loader(splits, "train", batch_size=args.batch_size, shuffle=True, max_samples=args.max_samples, num_workers=args.num_workers)
        val_loader, val_count = build_loader(splits, "val", batch_size=args.val_batch_size, shuffle=False, max_samples=args.max_samples, num_workers=args.num_workers)
        print(f"[main] Loader build time: {time.time()-t0:.1f}s. train_samples={train_count}, val_samples={val_count}")

        # compute pos_weight for BCE
        df = pd.read_csv("data/labels.csv").dropna(subset=["label"])
        df["label"] = df["label"].astype(int)
        pos_weight = float((df["label"] == 0).sum()) / (float((df["label"] == 1).sum()) + 1e-9)
        pos_weight = torch.tensor(pos_weight, device=device)
        print(f"[main] pos_weight={pos_weight.item():.4f} (n_pos={(df['label']==1).sum()}, n_neg={(df['label']==0).sum()})")

        # model / optimizer / criterion
        model = FraudGNNBaseline(node_hidden=64).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        # Debug: 打印一个 batch 的 keys / shapes / dtypes
        try:
            batch0 = next(iter(train_loader))
        except Exception as e:
            print("[debug] 无法从 train_loader 获取 batch:", e)
            batch0 = None

        if batch0 is not None:
            print("=== Batch keys ===")
            for k, v in batch0.items():
                try:
                    if isinstance(v, torch.Tensor):
                        print(f"  {k}: tensor shape={tuple(v.shape)}, dtype={v.dtype}")
                    elif isinstance(v, (list, tuple)):
                        print(f"  {k}: list/tuple len={len(v)}")
                    else:
                        print(f"  {k}: type={type(v)}")
                except Exception as ex:
                    print(f"  {k}: (print error) {ex}")
            # 如果找到了可能的 label 名称，打印前几个值以便检查
            for candidate in ("label", "labels", "y", "target", "targets"):
                if candidate in batch0:
                    print(f"Found candidate '{candidate}':", batch0[candidate][:5])



        print("[main] Start training loop")
        best_ap = -1.0
        for epoch in range(1, args.epochs + 1):
            epoch_start = time.time()
            model.train()
            running_loss = 0.0
            batch_count = 0

            # tqdm for training epoch
            pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} train", leave=True)
            for i, batch in enumerate(pbar):
                x = batch["sync_values"].to(device)
                y = batch["labels"].to(device)
                opt.zero_grad()
                out = model(x, sync_mask=batch["sync_mask"].to(device))
                logits = out["logits"]
                loss = criterion(logits, y)
                loss.backward()
                opt.step()

                running_loss += loss.item()
                batch_count += 1

                # update progress bar with loss and lr
                lr = opt.param_groups[0]["lr"]
                pbar.set_postfix({"loss": f"{loss.item():.4f}", "avg_loss": f"{running_loss/batch_count:.4f}", "lr": f"{lr:.2e}"})

            epoch_time = time.time() - epoch_start
            avg_loss = running_loss / max(1, batch_count)
            print(f"[main] Epoch {epoch} finished: avg_loss={avg_loss:.4f}, time={epoch_time:.1f}s")

            # validate
            val_start = time.time()
            auc, ap = validate(model, val_loader, device)
            print(f"[main] Val results — AUC: {auc}, AP: {ap}, val_time={time.time()-val_start:.1f}s")

            # save best
            if ap is not None and ap > best_ap:
                best_ap = ap
                os.makedirs("experiments", exist_ok=True)
                ckpt_path = Path("experiments") / "baseline_best.pt"
                torch.save(model.state_dict(), ckpt_path)
                print(f"[main] Saved best model to {ckpt_path} (AP improved to {best_ap:.4f})")

        print("[main] Training completed")
    except Exception as e:
        print("[main] Exception occurred during run:")
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()