import argparse
import yaml
import torch
import numpy as np
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report
from data_utils.dataset import CompanyPeriodDataset
from models.model import FraudGNNModel
from torch.utils.data import DataLoader

def load_yaml_cfg(cfg_path: str):
    with open(cfg_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def load_checkpoint_maybe(path: str, device: torch.device):
    ck = torch.load(path, map_location=device)
    # ck may be dict containing 'model_state' or may already be state_dict
    if isinstance(ck, dict) and 'model_state' in ck:
        return ck
    # try heuristic: if dict and values are tensors -> consider it a state_dict
    if isinstance(ck, dict):
        sample_val = next(iter(ck.values()))
        if torch.is_tensor(sample_val) or isinstance(sample_val, (torch.Tensor,)):
            return {'model_state': ck}
    # otherwise return as-is (may raise later)
    return {'model_state': ck}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, required=True, help='checkpoint path (e.g. experiments/exp_cpu/best.pt or latest.pt)')
    parser.add_argument('--cfg', type=str, default='config.yaml', help='project config yaml path (用于构造模型/数据路径)')
    parser.add_argument('--batch-size', type=int, default=None, help='覆盖 config 中的 batch_size')
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--auto-build-candidate', action='store_true', help='若需要在 graph_cache 缺 candidate_mask 时自动构建并保存')
    args = parser.parse_args()

    # load cfg
    cfg = load_yaml_cfg(args.cfg) if Path(args.cfg).exists() else {}
    # Provide minimal defaults to avoid KeyError
    cfg = cfg if isinstance(cfg, dict) else {}
    data_cfg = cfg.get('data', {})
    training_cfg = cfg.get('training', {})
    model_cfg = cfg.get('model', {})

    device_name = training_cfg.get('device', 'cpu')
    device = torch.device('cuda' if (device_name == 'cuda' and torch.cuda.is_available()) else 'cpu')
    print("Using device:", device)

    # dataset params
    graph_cache_dir = data_cfg.get('graph_cache_dir', 'data/graph_cache')
    processed_windows_dir = data_cfg.get('windows_dir', data_cfg.get('processed_dir', 'data/processed/windows'))
    sync_window = data_cfg.get('sync_window', 4)
    feat_dim = model_cfg.get('feat_in', 1)

    ds = CompanyPeriodDataset(
        index_file=None,
        graph_cache_dir=graph_cache_dir,
        processed_dir=processed_windows_dir,
        sync_window=sync_window,
        feat_dim=feat_dim,
        processed_load_in_memory=False,
        auto_build_candidate=args.auto_build_candidate
    )

    batch_size = args.batch_size if args.batch_size is not None else training_cfg.get('batch_size', 1)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        collate_fn=CompanyPeriodDataset.collate_fn,
                        num_workers=args.num_workers)

    # instantiate model with full cfg dict (model.py expects cfg)
    full_cfg = {'model': model_cfg, 'training': training_cfg, 'loss': cfg.get('loss', {})}
    model = FraudGNNModel(full_cfg)
    model.to(device)

    # load checkpoint (support different formats)
    ck = load_checkpoint_maybe(args.ckpt, device)
    try:
        missing, unexpected = model.load_state_dict(ck['model_state'], strict=False)
    except Exception:
        # older torch versions return None; fallback to direct load
        model.load_state_dict(ck['model_state'])
        missing, unexpected = None, None
    print(f"Loaded checkpoint {args.ckpt}. missing_keys={missing} unexpected_keys={unexpected}")

    model.eval()

    all_labels = []
    all_probs = []
    all_preds = []
    sample_meta = []

    with torch.no_grad():
        for batch in loader:
            # batch: {'sync_inputs': list[tensor], 'prior_mask': list[mask_or_None], 'labels': tensor_or_None, 'meta': [...]}
            sync_inputs = batch['sync_inputs']  # list of tensors (N_i, w, feat)
            prior_masks = batch.get('prior_mask', None)
            # Call model with same dict signature as training
            out = model({'sync_inputs': sync_inputs, 'prior_mask': prior_masks})
            logits = out['logits']  # shape [batch_size]
            # training used BCEWithLogitsLoss -> apply sigmoid
            probs = torch.sigmoid(logits).cpu().numpy()
            preds = (probs >= 0.5).astype(int)

            labels = batch.get('labels', None)
            if labels is not None:
                labels_np = labels.cpu().numpy().astype(int)
                all_labels.extend(labels_np.tolist())
                all_probs.extend(probs.tolist())
                all_preds.extend(preds.tolist())
            else:
                # no labels available -> just accumulate probs for saving/inspection
                all_probs.extend(probs.tolist())
                all_preds.extend(preds.tolist())

            sample_meta.extend(batch.get('meta', [None] * len(probs)))

    # report
    if len(all_labels) == 0:
        print("No labels found in dataset -> cannot compute supervised metrics. Example probs count:", len(all_probs))
    else:
        # compute metrics; handle AUC edge cases
        acc = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds)
        try:
            auc = roc_auc_score(all_labels, all_probs)
        except Exception as e:
            auc = float('nan')
            print("Warning: ROC AUC failed:", e)
        print(f"Accuracy: {acc:.4f}  F1: {f1:.4f}  AUC: {auc}")
        print("Classification report:")
        print(classification_report(all_labels, all_preds))

    # Optionally save per-sample results
    out_csv = Path("eval_results.csv")
    import csv
    with out_csv.open('w', newline='', encoding='utf-8') as fh:
        writer = csv.writer(fh)
        writer.writerow(['company_id', 'period', 'label', 'prob', 'pred'])
        for meta, lab, prob, pred in zip(sample_meta, (all_labels if all_labels else [None]*len(all_probs)), all_probs, all_preds):
            cid, per = (meta if meta is not None else (None, None))
            writer.writerow([cid, per, lab, float(prob), int(pred)])
    print("Per-sample results saved to:", out_csv)

if __name__ == "__main__":
    main()