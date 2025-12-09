# trainers/losses.py
"""
Classification + optional focal + simple contrastive/reconstruction stubs.

APIs:
- classification_loss(logits, labels, cfg) -> scalar
- contrastive_loss(anchor, positive, negatives, temperature=0.1) -> scalar
- total_loss(outputs, batch, cfg) -> loss, dict(loss_components)
"""
import torch
import torch.nn.functional as F
from torch import nn

def classification_loss(logits: torch.Tensor, labels: torch.Tensor, cfg: dict):
    """
    logits: [B], labels: [B] floats 0/1
    cfg.loss.pos_weight: numeric or None
    Supports optional focal loss if cfg.loss.use_focal True
    """
    device = logits.device
    labels = labels.to(device).float()
    pos_weight = cfg.get("loss", {}).get("pos_weight", None)
    use_focal = cfg.get("loss", {}).get("use_focal", False)
    gamma = cfg.get("loss", {}).get("focal_gamma", 2.0)

    if pos_weight is not None:
        # BCEWithLogitsLoss accepts pos_weight as tensor
        pos_weight_t = torch.tensor(pos_weight, dtype=torch.float32, device=device)
        bce_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight_t)
        base_loss = bce_fn(logits, labels)
        if not use_focal:
            return base_loss
        # focal workaround: compute probabilities and apply focal scaling
        probs = torch.sigmoid(logits)
        p_t = probs * labels + (1 - probs) * (1 - labels)
        focal_factor = (1 - p_t) ** gamma
        loss = (F.binary_cross_entropy_with_logits(logits, labels, reduction="none") * focal_factor).mean()
        return loss
    else:
        if not use_focal:
            return F.binary_cross_entropy_with_logits(logits, labels)
        probs = torch.sigmoid(logits)
        p_t = probs * labels + (1 - probs) * (1 - labels)
        focal_factor = (1 - p_t) ** gamma
        loss = (F.binary_cross_entropy_with_logits(logits, labels, reduction="none") * focal_factor).mean()
        return loss

def contrastive_loss(anchor: torch.Tensor, positive: torch.Tensor, negatives: torch.Tensor, temperature: float = 0.1):
    """
    InfoNCE style.
    anchor: [B, d]
    positive: [B, d]
    negatives: [B, K, d] or [M, d] (fallback)
    Returns scalar loss
    """
    device = anchor.device
    anchor = F.normalize(anchor, dim=-1)
    positive = F.normalize(positive, dim=-1)
    if negatives is not None:
        if negatives.ndim == 3:
            # [B, K, d]
            neg = F.normalize(negatives, dim=-1)
            pos_sim = (anchor * positive).sum(dim=-1, keepdim=True)  # [B,1]
            neg_sim = torch.einsum("bd,bkd->bk", anchor, neg)  # [B,K]
            logits = torch.cat([pos_sim, neg_sim], dim=1) / temperature  # [B, 1+K]
            labels = torch.zeros(anchor.size(0), dtype=torch.long, device=device)  # positive is index 0
            loss = F.cross_entropy(logits, labels)
            return loss
    # fallback: only positive (use margin)
    sim = (anchor * positive).sum(dim=-1)
    loss = 1.0 - sim.mean()
    return loss

def total_loss(outputs: dict, batch: dict, cfg: dict):
    """
    Compose total loss. Minimal: classification loss.
    outputs: model outputs with 'logits' key
    batch: collated batch with 'labels' key
    Returns (loss, dict_of_components)
    """
    logits = outputs["logits"]
    labels = batch.get("labels", batch.get("label", None))
    if labels is None:
        raise ValueError("batch must contain 'labels' for supervised training")
    cls = classification_loss(logits, labels, cfg)
    loss = cls
    components = {"classification": cls.item()}
    # placeholder: add recon/contrastive if desired (read cfg.loss.* weights)
    return loss, components