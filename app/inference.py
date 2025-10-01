# app/inference.py
import os
from typing import List, Dict, Tuple

import torch
from app.schemas import NodeFeatures

# ---- Runtime config (kept minimal to avoid exposing model details) ----------
MODEL_PATH = os.getenv("MODEL_PATH", "models/model.ts")  # TorchScript file
DEVICE = os.getenv("DEVICE", "cpu")
FEATURES = int(os.getenv("FEATURES", "4"))               # feature count per node
MAX_N = int(os.getenv("MAX_N", "19"))                    # model expects N_fixed = MAX_N + 1 rows

# ---- Input shaping ----------------------------------------------------------
def _pad_to_fixed_n(nodes: List[NodeFeatures]) -> Tuple[torch.Tensor, int]:
    """
    Pads/truncates to N_fixed = MAX_N + 1 so the model can assume a fixed first dimension.
    """
    n_real = len(nodes)
    feats = [[n.cpu, n.mem, n.bw, n.latency] for n in nodes]

    n_fixed = MAX_N + 1
    if n_real > n_fixed:
        feats = feats[:n_fixed]
        n_real = n_fixed
    elif n_real < n_fixed:
        feats += [[0.0, 0.0, 0.0, 0.0]] * (n_fixed - n_real)

    x = torch.tensor(feats, dtype=torch.float32, device=DEVICE)  # shape [n_fixed, FEATURES]
    return x, n_real

# ---- Public engine API ------------------------------------------------------
class DecisionEngine:
    def __init__(self):
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"MODEL_PATH not found: {MODEL_PATH}")
        # Load ONLY TorchScript to avoid pickle & source-code dependency
        self.model = torch.jit.load(MODEL_PATH, map_location=DEVICE)
        # self.model = torch.jit.load("models/model.ts", map_location="cpu")

        self.model.eval()

    def predict(self, nodes: List[NodeFeatures]) -> Dict:
        x, n_real = _pad_to_fixed_n(nodes)
        with torch.inference_mode():
            scores = self.model(x)  # expected shape: [N_fixed] or [1, N_fixed]
            if not isinstance(scores, torch.Tensor):
                raise RuntimeError("Model forward must return a torch.Tensor")
            if scores.ndim > 1:
                scores = scores.squeeze(0)

        scores = scores[:n_real]
        idx = int(scores.argmax().item())
        return {
            "chosen_index": idx,
            "chosen_node": nodes[idx].dict(),
            "scores": scores.detach().cpu().tolist(),
        }

_engine = None
def get_engine() -> DecisionEngine:
    global _engine
    if _engine is None:
        _engine = DecisionEngine()
    return _engine
