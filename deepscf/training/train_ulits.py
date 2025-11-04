from dataclasses import dataclass
from typing import Optional, Callable, Dict, Any

@dataclass
class TrainConfig:
    epochs: int = 200
    lr: float = 3e-4
    weight_decay: float = 1e-4
    beta_huber: float = 1.0          # smooth_l1 (Huber) transition; try 0.5 / 1.0 / 2.0
    grad_clip_norm: float = 1.0
    use_amp: bool = True
    plateau_factor: float = 0.5
    plateau_patience: int = 5
    plateau_threshold: float = 1e-4
    plateau_cooldown: int = 1
    min_lr: float = 1e-6
    early_patience: int = 15
    early_min_delta: float = 1e-4
    device: Optional[str] = None     # "cuda" / "cpu" / None -> auto

class EarlyStopper:
    def __init__(self, patience=10, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best = float('inf')
        self.count = 0
        self.should_stop = False

    def step(self, value: float):
        if value < self.best - self.min_delta:
            self.best = value
            self.count = 0
        else:
            self.count += 1
            if self.count >= self.patience:
                self.should_stop = True
