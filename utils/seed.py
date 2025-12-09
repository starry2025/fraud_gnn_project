# utils/seed.py
import random
import numpy as np
import torch

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # reproducibility flags (may slow down)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False