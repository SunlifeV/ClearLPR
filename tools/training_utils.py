from __future__ import annotations

import math
from typing import Iterator

import torch
from torch.optim import AdamW, SGD
from torch.optim.lr_scheduler import LambdaLR, OneCycleLR


def build_optimizer(config, named_parameters, use_cuda: bool = False):
    """Build optimizer with decay/no-decay grouping and fused AdamW on CUDA."""
    named_parameters = [(name, p) for name, p in named_parameters if p.requires_grad]
    decay, no_decay = [], []
    for name, parameter in named_parameters:
        if name.endswith(".bias") or parameter.ndim <= 1:
            no_decay.append(parameter)
        else:
            decay.append(parameter)

    weight_decay = float(config.weight_decay)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    groups = [group for group in groups if group["params"]]

    name = str(config.name).lower()
    if name == "adamw":
        kwargs = {
            "lr": float(config.learning_rate),
            "betas": tuple(float(v) for v in config.betas),
        }
        if use_cuda:
            try:
                return AdamW(groups, fused=True, **kwargs)
            except TypeError:
                pass
        return AdamW(groups, **kwargs)

    if name == "sgd":
        return SGD(
            groups,
            lr=float(config.learning_rate),
            momentum=float(getattr(config, "momentum", 0.9)),
            nesterov=True,
        )
    raise ValueError(f"Unknown optimizer: {config.name}")


def build_scheduler(optimizer, optimizer_config, scheduler_config, epochs: int, updates_per_epoch: int):
    """Build per-step LR scheduler (onecycle, warmup_cosine, or warmup_linear)."""
    total_steps = max(1, int(epochs) * int(updates_per_epoch))
    peak_lr = float(optimizer_config.learning_rate)
    name = str(scheduler_config.name).lower()

    if name == "onecycle":
        scheduler = OneCycleLR(
            optimizer,
            max_lr=peak_lr,
            total_steps=total_steps,
            pct_start=float(scheduler_config.pct_start),
            div_factor=float(scheduler_config.div_factor),
            final_div_factor=float(scheduler_config.final_div_factor),
        )
        return scheduler, round(total_steps * float(scheduler_config.pct_start))

    warmup_steps = round(float(scheduler_config.warmup_epochs) * updates_per_epoch)
    warmup_steps = min(max(0, warmup_steps), max(0, total_steps - 1))
    start_lr = float(scheduler_config.warmup_start_lr)
    end_lr = float(scheduler_config.end_lr)
    if peak_lr <= 0:
        raise ValueError("learning_rate must be greater than 0")

    def factor(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return (start_lr + (peak_lr - start_lr) * step / warmup_steps) / peak_lr
        decay_steps = max(1, total_steps - warmup_steps)
        progress = min(max(step - warmup_steps, 0) / decay_steps, 1.0)
        if name == "warmup_cosine":
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            lr = end_lr + (peak_lr - end_lr) * cosine
            return lr / peak_lr
        if name == "warmup_linear":
            return (peak_lr + (end_lr - peak_lr) * progress) / peak_lr
        raise ValueError(f"Unknown scheduler: {scheduler_config.name}")

    return LambdaLR(optimizer, factor), warmup_steps


class CudaPrefetcher:
    """Overlap H2D transfer & GPU float normalization with forward/backward pass."""

    def __init__(self, loader, device: torch.device, channels_last: bool = False):
        self.loader = loader
        self.device = device
        self.channels_last = channels_last and device.type == "cuda"
        self.stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None

    def __len__(self) -> int:
        return len(self.loader)

    def _prepare_batch(self, batch):
        images, targets, target_lengths, labels, metas = batch
        if self.stream is None:
            images = images.to(self.device).float().mul_(1.0 / 127.5).sub_(1.0)
            return images, targets, target_lengths, labels, metas

        with torch.cuda.stream(self.stream):
            images = images.to(self.device, non_blocking=True)
            if self.channels_last:
                images = images.to(memory_format=torch.channels_last)
            images = images.float().mul_(1.0 / 127.5).sub_(1.0)
            targets = targets.to(self.device, non_blocking=True)
        return images, targets, target_lengths, labels, metas

    def __iter__(self) -> Iterator:
        if self.stream is None:
            for batch in self.loader:
                yield self._prepare_batch(batch)
            return

        iterator = iter(self.loader)
        try:
            first = next(iterator)
        except StopIteration:
            return
        next_batch = self._prepare_batch(first)

        for raw_batch in iterator:
            torch.cuda.current_stream(self.device).wait_stream(self.stream)
            current = next_batch
            next_batch = self._prepare_batch(raw_batch)
            yield current

        torch.cuda.current_stream(self.device).wait_stream(self.stream)
        yield next_batch
