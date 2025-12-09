import os
import time
import argparse
import json
import csv
import pandas as pd
from typing import Optional, Dict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

# 项目内部模块（按需调整路径）
from data_utils.dataset import CompanyPeriodDataset
from models.model import FraudGNNModel

# 可选库

try:
    from sklearn.metrics import roc_auc_score, precision_recall_fscore_support, accuracy_score, confusion_matrix
    HAS_SKLEARN = True
except Exception:
    HAS_SKLEARN = False
try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except Exception:
    HAS_MATPLOTLIB = False

try:
    import psutil
    HAS_PSUTIL = True
except Exception:
    HAS_PSUTIL = False

def evaluate_on_dataset(model: nn.Module, dataloader: DataLoader, device: torch.device, args,
                        out_dir: str = None, prob_thresh: float = 0.5, max_batches: int = None):
    """
    在 dataloader 上运行模型以得到 logits/probs，并计算常见二分类指标（AUC/Precision/Recall/F1/Accuracy）。
    - model: 已训练模型（eval 模式）
    - dataloader: DataLoader（每个 batch 为 dataset 返回的 dict）
    - out_dir: 若提供，将保存 CSV/JSON 到该目录；默认使用 args.save_dir
    - prob_thresh: 将概率转为二分类标签的阈值（默认 0.5）
    - max_batches: 若提供用于调试，限制评估的 batch 数量（args.max_batches 可用）
    返回 dict(metrics) 并写文件到 out_dir
    """
    if out_dir is None:
        out_dir = getattr(args, 'save_dir', './')
    os.makedirs(out_dir, exist_ok=True)

    model.eval()
    all_logits = []
    all_probs = []
    all_labels = []
    meta_rows = []  # 存 company_id, period 等
    cnt = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            if max_batches and batch_idx >= max_batches:
                break
            # prepare inputs similar to train/validate
            sync_inputs = [b.to(device) for b in batch['sync_inputs']]
            prior_masks = [pm.to(device) if pm is not None else None for pm in batch.get('prior_mask', [])]
            labels = batch.get('labels')
            if labels is None:
                labels = torch.zeros(len(sync_inputs), dtype=torch.float, device=device)
            else:
                labels = labels.to(device)

            out = model({'sync_inputs': sync_inputs, 'prior_mask': prior_masks})
            logits = out['logits']  # shape [B] or [B,1]
            # 保证 logits 是 1D tensor len = batch_size
            if isinstance(logits, torch.Tensor):
                logits = logits.detach().cpu()
                if logits.dim() > 1 and logits.size(1) == 1:
                    logits = logits.view(-1)
            else:
                logits = torch.tensor(np.asarray(logits), dtype=torch.float32)

            probs = torch.sigmoid(logits).numpy().tolist()
            logits_list = logits.numpy().tolist()

            # 处理 labels 到 cpu list
            labels_cpu = labels.detach().cpu().numpy().astype(int).tolist()

            # metadata: 尝试读取 company_id / period 字段（如果 dataset 提供）
            batch_company = batch.get('company_id', [None] * len(labels_cpu))
            batch_period = batch.get('period', [None] * len(labels_cpu))

            # 保存每个样例
            for i in range(len(labels_cpu)):
                all_logits.append(logits_list[i])
                all_probs.append(probs[i])
                all_labels.append(int(labels_cpu[i]))
                meta_rows.append({'company_id': batch_company[i] if batch_company is not None else None,
                                  'period': batch_period[i] if batch_period is not None else None})
            cnt += len(labels_cpu)

            if args.debug and batch_idx >= 2:
                break

    # 转换为 numpy array
    logits_arr = np.array(all_logits)
    probs_arr = np.array(all_probs)
    labels_arr = np.array(all_labels, dtype=int)

    # 计算指标
    metrics = {}
    # Accuracy + precision/recall/f1
    try:
        preds = (probs_arr >= prob_thresh).astype(int)
        acc = float(accuracy_score(labels_arr, preds))
        precision, recall, f1, _ = precision_recall_fscore_support(labels_arr, preds, average='binary', zero_division=0)
        metrics.update({'accuracy': acc, 'precision': float(precision), 'recall': float(recall), 'f1': float(f1)})
    except Exception as e:
        metrics.update({'accuracy': None, 'precision': None, 'recall': None, 'f1': None})
    # AUC
    try:
        if HAS_SKLEARN and len(np.unique(labels_arr)) > 1:
            auc = float(roc_auc_score(labels_arr, probs_arr))
        else:
            auc = None
        metrics['auc'] = auc
    except Exception:
        metrics['auc'] = None

    # confusion matrix
    try:
        cm = confusion_matrix(labels_arr, preds).tolist()
        metrics['confusion_matrix'] = cm
    except Exception:
        metrics['confusion_matrix'] = None

    metrics['n_samples'] = int(cnt)

    # 保存逐样本预测到 CSV
    rows = []
    for i in range(len(all_logits)):
        r = {
            'company_id': meta_rows[i].get('company_id'),
            'period': meta_rows[i].get('period'),
            'label': int(all_labels[i]),
            'logit': float(all_logits[i]),
            'prob': float(all_probs[i])
        }
        rows.append(r)

    eval_csv = os.path.join(out_dir, "evaluation.csv")
    pd.DataFrame(rows).to_csv(eval_csv, index=False, encoding='utf-8')
    # 保存指标到 json
    eval_json = os.path.join(out_dir, "evaluation_metrics.json")
    with open(eval_json, 'w', encoding='utf-8') as fh:
        json.dump(metrics, fh, indent=2, ensure_ascii=False)

    print(f"Evaluation saved: {eval_csv}, metrics -> {eval_json}", flush=True)
    print("Metrics:", metrics, flush=True)
    return metrics

def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    try:
        import random
        random.seed(seed)
    except Exception:
        pass
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def human_bytes(nbytes: int) -> str:
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if nbytes < 1024.0:
            return f"{nbytes:3.1f}{unit}"
        nbytes /= 1024.0
    return f"{nbytes:.1f}PB"


def print_mem(device: torch.device):
    if device.type == 'cuda':
        allocated = torch.cuda.memory_allocated(device)
        reserved = torch.cuda.memory_reserved(device)
        print(f"[mem] cuda allocated={human_bytes(allocated)}, reserved={human_bytes(reserved)}", flush=True)
    else:
        if HAS_PSUTIL:
            vm = psutil.Process().memory_info().rss
            print(f"[mem] process RSS={human_bytes(vm)}", flush=True)
        else:
            print("[mem] psutil not installed; CPU memory not reported", flush=True)


def save_A_hat_heatmap(A: np.ndarray, fname: str, vmax: Optional[float] = None):
    if not HAS_MATPLOTLIB:
        print("matplotlib not available: saving A_hat as .npy only:", fname, flush=True)
        np.save(fname + ".npy", A)
        return
    plt.figure(figsize=(4, 4))
    plt.imshow(A, cmap='viridis', vmin=0.0, vmax=vmax)
    plt.colorbar()
    plt.title(os.path.basename(fname))
    plt.tight_layout()
    plt.savefig(fname + ".png", dpi=150)
    plt.close()
    np.save(fname + ".npy", A)


def compute_grad_norms_dict(model: nn.Module) -> Dict[str, Optional[float]]:
    grads = {}
    for name, p in model.named_parameters():
        if p.grad is None:
            grads[name] = None
        else:
            try:
                grads[name] = float(p.grad.norm().item())
            except Exception:
                grads[name] = float(torch.norm(p.grad).item())
    return grads


def save_debug_tensors(save_dir: str, step: int, tensors: Dict[str, torch.Tensor]):
    os.makedirs(save_dir, exist_ok=True)
    for k, v in tensors.items():
        path = os.path.join(save_dir, f"step{step}.{k}.pt")
        try:
            torch.save(v.cpu(), path)
        except Exception as e:
            print("Failed to save tensor", k, ":", e, flush=True)


def build_dataloader(args, ds):
    bs = args.batch_size
    nw = args.num_workers
    if args.debug:
        subset_idx = list(range(min(16, len(ds))))
        ds = Subset(ds, subset_idx)
    loader = DataLoader(ds, batch_size=bs, shuffle=not args.debug,
                        collate_fn=CompanyPeriodDataset.collate_fn,
                        num_workers=nw)
    return loader


def prepare_model_and_optim(cfg: dict, device: torch.device):
    model = FraudGNNModel(cfg)
    model.to(device)
    base_params = [p for n, p in model.named_parameters() if 'edge_learner' not in n]
    edge_params = [p for n, p in model.named_parameters() if 'edge_learner' in n]
    optimizer = torch.optim.Adam([
        {'params': base_params, 'lr': cfg['training']['lr']},
        {'params': edge_params, 'lr': cfg['training']['edge_lr']}
    ])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
    return model, optimizer, scheduler


def train_one_epoch(epoch: int, model: nn.Module, dataloader: DataLoader,
                    optimizer: torch.optim.Optimizer, loss_fn,
                    device: torch.device, cfg: dict, state: dict, args,
                    grad_csv_writer: Optional[csv.DictWriter], grad_csv_file_handle):
    model.train()
    epoch_loss = 0.0
    epoch_task = 0.0
    epoch_reg = 0.0
    epoch_rule = 0.0
    count = 0
    start_time = time.time()

    for batch_idx, batch in enumerate(dataloader):
        if args.max_batches and batch_idx >= args.max_batches:
            break

        batch_t0 = time.time()
        sync_inputs = [b.to(device) for b in batch['sync_inputs']]
        prior_masks = [pm.to(device) if pm is not None else None for pm in batch.get('prior_mask', [])]

        # 新增：公司级特征
        company_feats = batch.get('company_feats', None)
        if company_feats is not None:
            company_feats = company_feats.to(device)

        labels = batch.get('labels')
        if labels is None:
            labels = torch.zeros(len(sync_inputs), dtype=torch.float, device=device)
        else:
            labels = labels.to(device)

        out = model({'sync_inputs': sync_inputs,
                     'prior_mask': prior_masks,
                     'company_feats': company_feats})  # 新增 company_feats

        logits = out['logits']
        task_loss = loss_fn(logits, labels.float())
        A_hat_list = out.get('A_hat_list', [])

        # 稀疏正则（原来的）
        reg = 0.0
        if len(A_hat_list) > 0:
            reg = sum(A.abs().mean() for A in A_hat_list) / len(A_hat_list)

        # ---- 新增：规则软约束 —— 惩罚 prior_mask == False 的边 ----
        rule_penalty = 0.0
        n_rule = 0
        lambda_rule = cfg['loss'].get('lambda_rule', 0.0)
        if lambda_rule > 0 and len(A_hat_list) > 0:
            for i, A in enumerate(A_hat_list):
                if i >= len(prior_masks):
                    continue
                pm = prior_masks[i]
                if pm is None:
                    continue
                pm = pm.to(A.device).bool()
                if pm.shape != A.shape:
                    # 形状不一致就跳过这一条，防止报错
                    continue
                violate_mask = (~pm).float()
                rule_penalty = rule_penalty + (A.abs() * violate_mask).mean()
                n_rule += 1
            if n_rule > 0:
                rule_penalty = rule_penalty / n_rule
            else:
                rule_penalty = 0.0

        loss = task_loss + cfg['loss']['lambda_sparsity'] * reg + lambda_rule * rule_penalty

        optimizer.zero_grad()
        loss.backward()

        # gradient clipping
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

        optimizer.step()

        # compute grads dict and logging
        grads = compute_grad_norms_dict(model)
        edge_vals = [v for k, v in grads.items() if ('edge_learner' in k and v is not None)]
        mean_edge_grad = float(sum(edge_vals) / len(edge_vals)) if edge_vals else None

        non_none = [(k, v) for k, v in grads.items() if v is not None]
        top_grads = sorted(non_none, key=lambda x: -x[1])[:8]
        top0_name, top0_val = (top_grads[0][0], top_grads[0][1]) if top_grads else (None, None)

        # prepare mean A_hat value (纯 float 或 None)
        mean_Ahat = None
        if len(A_hat_list) > 0:
            try:
                mean_Ahat = float(sum(float(A.abs().mean().item()) for A in A_hat_list) / len(A_hat_list))
            except Exception:
                mean_Ahat = None

        batch_time = time.time() - batch_t0

        # --- 在打印/写日志前把可能为 tensor 的数值转为 Python float，避免 UserWarning ---
        # task_loss_val, reg_val, loss_val
        try:
            task_loss_val = float(task_loss.detach().cpu().item())
        except Exception:
            task_loss_val = float(task_loss.item()) if hasattr(task_loss, 'item') else float(task_loss)

        if isinstance(reg, torch.Tensor):
            try:
                reg_val = float(reg.detach().cpu().item())
            except Exception:
                reg_val = float(reg.item())
        else:
            reg_val = float(reg)

        try:
            loss_val = float(loss.detach().cpu().item())
        except Exception:
            loss_val = float(loss.item()) if hasattr(loss, 'item') else float(loss)

        # 估算 ETA（基于 epoch 平均每 batch 时间）
        elapsed_epoch = time.time() - start_time
        avg_per_batch = elapsed_epoch / max(1, count) if count > 0 else batch_time
        try:
            if args.max_batches and args.max_batches > 0:
                total_batches = args.max_batches
            else:
                total_batches = len(dataloader)
        except Exception:
            total_batches = None
        if total_batches:
            remaining = max(0, total_batches - (batch_idx + 1))
            eta = int(remaining * avg_per_batch)
            progress_str = f"{batch_idx+1}/{total_batches}"
        else:
            eta = None
            progress_str = f"{batch_idx+1}/?"

        # ALWAYS print every batch（即时输出）
        s = (f"[train] epoch={epoch} step={state['step']+1} batch={progress_str} "
             f"loss={loss_val:.4f} task={task_loss_val:.4f} reg={reg_val:.6f} "
             f"mean_edge_grad={(mean_edge_grad if mean_edge_grad is not None else 'NA'):.3e} "
             f"top_grad={top0_name}:{(top0_val if top0_val is not None else 0):.3e} "
             f"batch_time={batch_time:.3f}s")
        if eta is not None:
            s += f" ETA={eta}s"
        print(s, flush=True)

        # optionally print edge_learner parameter grads in detail
        if args.print_edge_grads:
            edge_items = [(k, v) for k, v in grads.items() if 'edge_learner' in k]
            for k, v in edge_items:
                if v is None:
                    print(f"    {k}: grad=None", flush=True)
                else:
                    print(f"    {k}: {v:.6e}", flush=True)

        # write train.log
        try:
            log_fh = getattr(args, '_train_log_fh', None)
            if log_fh is not None:
                log_line = (f"{time.strftime('%Y-%m-%d %H:%M:%S')} epoch={epoch} step={state['step']+1} "
                            f"batch={progress_str} loss={loss_val:.6f} task={task_loss_val:.6f} reg={reg_val:.6f} "
                            f"mean_edge_grad={(mean_edge_grad if mean_edge_grad is not None else 'NA')} "
                            f"top_grad={top0_name}:{(top0_val if top0_val is not None else 'NA')} "
                            f"mean_Ahat={(mean_Ahat if mean_Ahat is not None else 'NA')} "
                            f"batch_time={batch_time:.3f} ETA={(eta if eta is not None else 'NA')}\n")
                log_fh.write(log_line)
                log_fh.flush()
        except Exception as e:
            print("Warning: failed to write train.log:", e, flush=True)

        # write grad_log.csv row (使用已经转为纯数值的变量)
        if grad_csv_writer is not None and grad_csv_file_handle is not None:
            grad_csv_writer.writerow({
                'step': state['step'] + 1,
                'lr': optimizer.param_groups[0]['lr'],
                'mean_edge_grad': mean_edge_grad,
                'top_grad_name': top0_name,
                'top_grad_value': top0_val,
                'mean_Ahat': mean_Ahat,
                'task_loss': task_loss_val,
                'reg': reg_val,
                'batch_time': batch_time
            })
            try:
                grad_csv_file_handle.flush()
            except Exception:
                pass

        # save debug tensors occasionally
        if args.save_tensors and ((state['step'] + 1) % args.save_tensors_interval == 0 or args.debug):
            dbg_dir = os.path.join(args.save_dir, "debug_tensors")
            save_t = {}
            if len(A_hat_list) > 0:
                save_t['A_hat_0'] = A_hat_list[0].detach().clone()
            save_t['logits'] = logits.detach().clone()
            save_t['labels'] = labels.detach().clone()
            save_debug_tensors(dbg_dir, state['step'] + 1, save_t)
            print("Saved debug tensors to", dbg_dir, flush=True)

        # save A_hat heatmap
        if args.save_a_hat and ((state['step'] + 1) % args.save_a_hat_interval == 0 or args.debug):
            if len(A_hat_list) > 0:
                A0 = A_hat_list[0].detach().cpu().numpy()
                ahat_dir = os.path.join(args.save_dir, "a_hat")
                os.makedirs(ahat_dir, exist_ok=True)
                fname = os.path.join(ahat_dir, f"epoch{epoch}_step{state['step']+1}_Ahat0")
                save_A_hat_heatmap(A0, fname, vmax=None)
                print("Saved A_hat heatmap:", fname + ".png (and .npy)", flush=True)

        epoch_loss += loss_val
        epoch_task += task_loss_val
        epoch_reg += reg_val
        # 新增：记录规则约束的平均值
        if isinstance(rule_penalty, torch.Tensor):
            rule_val = float(rule_penalty.detach().cpu().item())
        else:
            rule_val = float(rule_penalty)
        epoch_rule += rule_val
        count += 1
        state['step'] += 1

        if args.debug and args.debug_break_after_batch:
            print("Debug requested break after first batch.", flush=True)
            break

    elapsed = time.time() - start_time
    avg_loss = epoch_loss / max(1, count)
    avg_task = epoch_task / max(1, count)
    avg_reg = epoch_reg / max(1, count)
    avg_rule = epoch_rule / max(1, count)
    print(
        f"Epoch[{epoch}] done. avg_loss={avg_loss:.6f} avg_task={avg_task:.6f} "
        f"avg_reg={avg_reg:.6f} avg_rule={avg_rule:.6f} time={elapsed:.1f}s steps={state['step']}",
        flush=True
    )
    return avg_loss, avg_task, avg_reg


@torch.no_grad()
def validate(model: nn.Module, dataloader: DataLoader, loss_fn, device: torch.device, args) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_task = 0.0
    total_reg = 0.0
    cnt = 0
    for batch_idx, batch in enumerate(dataloader):
        if args.max_batches and batch_idx >= args.max_batches:
            break
        sync_inputs = [b.to(device) for b in batch['sync_inputs']]
        prior_masks = [pm.to(device) if pm is not None else None for pm in batch.get('prior_mask', [])]
        company_feats = batch.get('company_feats', None)
        if company_feats is not None:
            company_feats = company_feats.to(device)
        labels = batch.get('labels')
        if labels is None:
            labels = torch.zeros(len(sync_inputs), dtype=torch.float, device=device)
        else:
            labels = labels.to(device)

        out = model({'sync_inputs': sync_inputs,
                     'prior_mask': prior_masks,
                     'company_feats': company_feats})
        logits = out['logits']
        task_loss = loss_fn(logits, labels.float())
        A_hat_list = out.get('A_hat_list', [])
        reg = 0.0
        if len(A_hat_list) > 0:
            reg = sum(A.abs().mean() for A in A_hat_list) / len(A_hat_list)
        loss = task_loss + args.cfg['loss']['lambda_sparsity'] * reg

        # 转换为 float 避免警告
        try:
            loss_val = float(loss.detach().cpu().item())
        except Exception:
            loss_val = float(loss.item()) if hasattr(loss, 'item') else float(loss)
        try:
            task_val = float(task_loss.detach().cpu().item())
        except Exception:
            task_val = float(task_loss.item()) if hasattr(task_loss, 'item') else float(task_loss)
        if isinstance(reg, torch.Tensor):
            try:
                reg_val = float(reg.detach().cpu().item())
            except Exception:
                reg_val = float(reg.item())
        else:
            reg_val = float(reg)

        total_loss += float(loss_val)
        total_task += float(task_val)
        total_reg += float(reg_val)
        cnt += 1

        if args.debug and batch_idx >= 2:
            break

        if cnt == 0:
            return {'loss': float('nan')}
    return {'loss': total_loss / cnt, 'task_loss': total_task / cnt, 'reg': total_reg / cnt}


def save_checkpoint(save_dir: str, model: nn.Module, optimizer: torch.optim.Optimizer, step: int, best_loss: float, name: str = "latest.pt"):
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, name)
    state = {
        'step': step,
        'model_state': model.state_dict(),
        'optim_state': optimizer.state_dict(),
        'best_loss': best_loss,
        'time': time.time()
    }
    torch.save(state, path)
    print("Checkpoint saved:", path, flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Training script with grad logging for edge_learner")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="device")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-batches", type=int, default=0, help="limit batches per epoch for debug (0=all)")
    parser.add_argument("--debug", action="store_true", help="debug mode (small subset, verbose)")
    parser.add_argument("--debug-break-after-batch", action="store_true", help="break after first batch in debug")
    parser.add_argument("--save-dir", type=str, default="./checkpoints")
    parser.add_argument("--save-a-hat", action="store_true", help="save A_hat heatmaps periodically")
    parser.add_argument("--save-a-hat-interval", type=int, default=100)
    parser.add_argument("--save-tensors", action="store_true", help="save debug tensors periodically")
    parser.add_argument("--save-tensors-interval", type=int, default=200)
    parser.add_argument("--save-every-steps", type=int, default=200)
    parser.add_argument("--log-interval", type=int, default=10, help="print every N steps (kept for compatibility)")
    parser.add_argument("--grad-report", action="store_true", help="print grad norms periodically")
    parser.add_argument("--grad-report-interval", type=int, default=50)
    parser.add_argument("--grad-clip", type=float, default=0.0)
    parser.add_argument("--profile", action="store_true", help="run autograd profiler for first batches")
    parser.add_argument("--resume", type=str, default=None, help="path to checkpoint to resume")
    parser.add_argument("--cfg-file", type=str, default=None, help="optional json cfg file (overrides defaults)")
    parser.add_argument("--no-grad-log", action="store_true", help="disable writing grad_log.csv")
    parser.add_argument("--print-edge-grads", action="store_true", help="print edge_learner grads each batch (default False)")
    args = parser.parse_args()
    return args


def main():
    args = parse_args()
    # default config
    cfg = {
        'model': {
            'encoder_hidden': 32,
            'feat_in': 1,
            'edge_method': 'bilinear',
            'edge_topk': 8,
            'edge_symmetric': True,
            'gnn_hidden': 32,
            'train_use_dense_adj': True,
            'company_feat_dim': 3,  # 新增：与 preprocess 中 company_feats 对齐
        },
        'training': {
            'lr': 1e-3,
            'edge_lr': 1e-4,
            'epochs': args.epochs,
            'batch_size': args.batch_size
        },
        'loss': {
            'lambda_sparsity': 1e-3,
            'lambda_rule': 1e-3  # 新增：规则软约束权重，可之后调参
        }
    }

    if args.cfg_file:
        with open(args.cfg_file, 'r') as f:
            cfg_from_file = json.load(f)
            cfg.update(cfg_from_file)
            print("Loaded cfg from", args.cfg_file, flush=True)

    args.cfg = cfg
    set_seed(args.seed)

    device = torch.device("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    print("Using device:", device, flush=True)
    print_mem(device)

    ds = CompanyPeriodDataset(auto_build_candidate=True)
    loader = build_dataloader(args, ds)

    cfg['training']['edge_lr'] = cfg['training'].get('edge_lr', 1e-4)
    model, optimizer, scheduler = prepare_model_and_optim(cfg, device)

    loss_fn = torch.nn.BCEWithLogitsLoss()

    best_loss = float('inf')
    start_step = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=device)
        model.load_state_dict(ck['model_state'])
        optimizer.load_state_dict(ck['optim_state'])
        start_step = ck.get('step', 0)
        best_loss = ck.get('best_loss', best_loss)
        print("Resumed from", args.resume, "step", start_step, "best_loss", best_loss, flush=True)

    state = {'step': start_step}
    os.makedirs(args.save_dir, exist_ok=True)

    # open grad log csv if enabled
    grad_csv_file = None
    grad_csv_writer = None
    if not args.no_grad_log:
        grad_csv_path = os.path.join(args.save_dir, "grad_log.csv")
        grad_csv_file = open(grad_csv_path, mode='w', newline='', encoding='utf-8')
        fieldnames = ['step', 'lr', 'mean_edge_grad', 'top_grad_name', 'top_grad_value', 'mean_Ahat', 'task_loss', 'reg', 'batch_time']
        grad_csv_writer = csv.DictWriter(grad_csv_file, fieldnames=fieldnames)
        grad_csv_writer.writeheader()
        grad_csv_file.flush()

    # open train.log for tailing
    train_log_fh = None
    try:
        train_log_path = os.path.join(args.save_dir, "train.log")
        train_log_fh = open(train_log_path, "a", encoding="utf-8")
        args._train_log_fh = train_log_fh
    except Exception as e:
        print("Warning: cannot open train.log for writing:", e, flush=True)
        args._train_log_fh = None

    # Training loop
    for epoch in range(1, cfg['training']['epochs'] + 1):
        print("=" * 80, flush=True)
        print(f"Starting epoch {epoch}/{cfg['training']['epochs']} (step {state['step']})", flush=True)
        avg_loss, avg_task, avg_reg = train_one_epoch(epoch, model, loader, optimizer, loss_fn, device, cfg, state, args, grad_csv_writer, grad_csv_file)

        scheduler.step(avg_loss)

        save_checkpoint(args.save_dir, model, optimizer, state['step'], best_loss, name="latest.pt")
        epoch_ck = os.path.join(args.save_dir, f"epoch_{epoch}.pt")
        torch.save({'step': state['step'], 'model_state': model.state_dict(), 'optim_state': optimizer.state_dict()}, epoch_ck)
        print("Saved epoch checkpoint:", epoch_ck, flush=True)

        val_stats = validate(model, loader, loss_fn, device, args)
        print(f"Validation stats: {val_stats}", flush=True)

        val_loss = val_stats.get('loss', float('inf'))
        if not np.isnan(val_loss) and val_loss < best_loss:
            best_loss = val_loss
            save_checkpoint(args.save_dir, model, optimizer, state['step'], best_loss, name="best.pt")
            print("New best saved; best_loss=", best_loss, flush=True)

        if args.debug:
            print("Debug mode: stopping after first epoch.", flush=True)
            break

    # close files
    if grad_csv_file is not None:
        try:
            grad_csv_file.close()
            print("Closed grad_log.csv", flush=True)
        except Exception:
            pass
    if train_log_fh is not None:
        try:
            train_log_fh.close()
            print("Closed train.log", flush=True)
        except Exception:
            pass

    print("Training finished. final step:", state['step'], flush=True)
    print("=" * 80, flush=True)
    print("Running post-train evaluation ...", flush=True)
    # 使用与训练时相同的 loader（若有 val/test loader，请替换）
    eval_loader = loader  # 若你有单独 val loader，请替换为 val_loader
    metrics = evaluate_on_dataset(model, eval_loader, device, args, out_dir=args.save_dir, prob_thresh=0.5,
                                  max_batches=(args.max_batches if args.max_batches and args.max_batches > 0 else None))
    print("Post-train evaluation done.", flush=True)


if __name__ == "__main__":
    main()