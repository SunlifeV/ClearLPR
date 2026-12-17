from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn


class ModelEMA:
    """Exponential Moving Average of model weights in FP32 with warmup decay."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.ema = copy.deepcopy(model).float().eval()
        for param in self.ema.parameters():
            param.requires_grad_(False)
        self.decay = float(decay)
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / 2000.0))
        model_state = model.state_dict()
        for key, value in self.ema.state_dict().items():
            if value.dtype.is_floating_point:
                src = model_state[key].detach().to(device=value.device, dtype=value.dtype)
                value.mul_(d).add_(src, alpha=1.0 - d)
            else:
                value.copy_(model_state[key].detach().to(device=value.device))

    def state_dict(self) -> dict:
        return {"ema": self.ema.state_dict(), "updates": self.updates, "decay": self.decay}

    def load_state_dict(self, state: dict) -> None:
        self.ema.load_state_dict(state["ema"])
        self.updates = int(state.get("updates", 0))
        self.decay = float(state.get("decay", self.decay))
