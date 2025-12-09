# utils/logging.py
import os
import time
import json

def init_logger(cfg: dict, exp_dir: str = None):
    save_dir = cfg.get("logging", {}).get("save_dir", exp_dir or "experiments/default")
    os.makedirs(save_dir, exist_ok=True)
    log_path = os.path.join(save_dir, "train.log")
    def _log(msg: str):
        ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        line = f"[{ts}] {msg}"
        print(line)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    return _log