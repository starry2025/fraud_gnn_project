# utils/checkpoint.py
import os
import torch

def save_checkpoint(state: dict, path: str, max_keep: int = 5):
    """
    state typically contains: model_state, optimizer_state, epoch, metrics
    path: full path to save .pt
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)

def load_checkpoint(path: str, device="cpu"):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return torch.load(path, map_location=device)