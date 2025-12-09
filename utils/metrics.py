# utils/metrics.py
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

def auprc(y_true, y_score):
    try:
        return float(average_precision_score(y_true, y_score))
    except Exception:
        return float("nan")

def roc_auc(y_true, y_score):
    try:
        return float(roc_auc_score(y_true, y_score))
    except Exception:
        return float("nan")