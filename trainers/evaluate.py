# trainers/evaluate.py
"""
Evaluation utilities: computing metrics and returning preds DataFrame (lightweight).
"""
import torch
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
import pandas as pd
from tqdm import tqdm

from utils.metrics import auprc, roc_auc

@torch.no_grad()
def evaluate(model, dataloader, device="cpu", return_all_preds=False):
    model.eval()
    ys = []
    ys_pred = []
    meta = []
    for batch in tqdm(dataloader, desc="Eval", leave=False):
        # move necessary tensors to device
        # assume model.forward accepts batch dict on device
        for k, v in list(batch.items()):
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(device)
        out = model(batch)
        logits = out["logits"]
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        labels = batch.get("labels", torch.zeros_like(logits)).detach().cpu().numpy()
        ys.append(labels)
        ys_pred.append(probs)
        # collect meta (company_id, period) if present
        comp = batch.get("company_id", None)
        per = batch.get("period", None)
        if comp is not None:
            meta.extend(list(zip(comp, per)))
    y = np.concatenate(ys, axis=0)
    y_pred = np.concatenate(ys_pred, axis=0)
    # compute metrics
    try:
        auc = roc_auc_score(y, y_pred)
    except Exception:
        auc = float("nan")
    try:
        ap = average_precision_score(y, y_pred)
    except Exception:
        ap = float("nan")
    metrics = {"auc": float(auc), "ap": float(ap), "n": int(y.shape[0])}
    preds_df = None
    if return_all_preds:
        preds_df = pd.DataFrame({"company_id":[m[0] for m in meta] if meta else None,
                                 "period":[m[1] for m in meta] if meta else None,
                                 "prob": y_pred,
                                 "label": y})
    return metrics, preds_df