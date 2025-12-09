# trainers/train.py
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path

def train(cfg: dict, model: nn.Module, dataset, device=None, val_dataset=None):
    """
    Minimal training loop that includes A_hat regularizers and param groups for edge_learner.

    cfg expected keys:
      cfg['training']['lr'], cfg['training']['edge_lr'], cfg['training']['epochs'], cfg['training']['batch_size']
      cfg['loss']['lambda_sparsity'], cfg['loss']['lambda_sym'], cfg['loss']['lambda_ent']
    """
    device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    lr = cfg['training'].get('lr', 1e-3)
    edge_lr = cfg['training'].get('edge_lr', lr * 0.1)
    epochs = cfg['training'].get('epochs', 10)
    batch_size = cfg['training'].get('batch_size', 8)
    lambda_sparsity = cfg['loss'].get('lambda_sparsity', 1e-3)
    lambda_sym = cfg['loss'].get('lambda_sym', 1e-3)
    lambda_ent = cfg['loss'].get('lambda_ent', 1e-3)

    # param grouping: edge_learner parameters get edge_lr
    edge_params = []
    base_params = []
    for name, p in model.named_parameters():
        if "edge_learner" in name:
            edge_params.append(p)
        else:
            base_params.append(p)
    optimizer = torch.optim.Adam([
        {'params': base_params, 'lr': lr},
        {'params': edge_params, 'lr': edge_lr}
    ], weight_decay=cfg['training'].get('weight_decay', 0.0))

    criterion = nn.BCEWithLogitsLoss()

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=dataset.collate_fn)

    model.to(device)
    model.train()
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        t0 = time.time()
        for batch_idx, batch in enumerate(dataloader):
            sync_inputs = [b.to(device) for b in batch['sync_inputs']]
            prior_masks = [pm.to(device) if pm is not None else None for pm in batch.get('prior_mask', [])]
            labels = batch.get('labels')
            if labels is not None:
                labels = labels.to(device)
            model_batch = {'sync_inputs': sync_inputs, 'prior_mask': prior_masks}
            out = model(model_batch)
            logits = out['logits']
            if labels is None:
                raise ValueError("Labels required for training")
            task_loss = criterion(logits, labels.float())

            # regularizers on A_hat_list
            A_hat_list = out.get('A_hat_list', [])
            reg_sparsity = 0.0
            reg_sym = 0.0
            reg_ent = 0.0
            if len(A_hat_list) > 0:
                for A in A_hat_list:
                    reg_sparsity += A.abs().mean()
                    reg_sym += ((A - A.t()) ** 2).mean()
                    eps = 1e-8
                    row_sum = A.sum(dim=1, keepdim=True) + eps
                    P = A / row_sum
                    ent = - (P * (P + eps).log()).sum(dim=1).mean()
                    reg_ent += ent
                reg_sparsity /= len(A_hat_list)
                reg_sym /= len(A_hat_list)
                reg_ent /= len(A_hat_list)

            loss = task_loss + lambda_sparsity * reg_sparsity + lambda_sym * reg_sym + lambda_ent * reg_ent

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['training'].get('grad_clip', 5.0))
            optimizer.step()

            epoch_loss += loss.item()

        t1 = time.time()
        print(f"Epoch {epoch}/{epochs} avg_loss={epoch_loss/len(dataloader):.6f} epoch_time={t1-t0:.1f}s")

        # optional validation hook
        if val_dataset is not None:
            model.eval()
            # run simple val loop (first batch)
            val_loader = DataLoader(val_dataset, batch_size=cfg['training'].get('batch_size', 8), collate_fn=val_dataset.collate_fn)
            with torch.no_grad():
                for vb in val_loader:
                    sync_inputs = [b.to(device) for b in vb['sync_inputs']]
                    prior_masks = [pm.to(device) if pm is not None else None for pm in vb.get('prior_mask', [])]
                    labels = vb.get('labels')
                    if labels is not None:
                        labels = labels.to(device)
                    outv = model({'sync_inputs': sync_inputs, 'prior_mask': prior_masks})
                    # compute metrics as needed
                    break
            model.train()

    return model