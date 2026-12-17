from __future__ import annotations

import os
from pathlib import Path

import torch


def _strip_prefix(name: str) -> str:
    for prefix in ("_orig_mod.", "module."):
        if name.startswith(prefix):
            name = name[len(prefix):]
    return name


def load_checkpoint(
    path: Path,
    model,
    optimizer=None,
    scheduler=None,
    scaler=None,
    map_location="cpu",
):
    """Load full training checkpoint or raw model state_dict."""
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        state = {_strip_prefix(k): v for k, v in checkpoint["model"].items()}
        model.load_state_dict(state)
        if optimizer is not None and checkpoint.get("optimizer") is not None:
            optimizer.load_state_dict(checkpoint["optimizer"])
        if scheduler is not None and checkpoint.get("scheduler") is not None:
            scheduler.load_state_dict(checkpoint["scheduler"])
        if scaler is not None and checkpoint.get("scaler") is not None:
            scaler.load_state_dict(checkpoint["scaler"])
        return checkpoint
    state = {_strip_prefix(k): v for k, v in checkpoint.items()}
    model.load_state_dict(state)
    return {"epoch": -1, "best_score": -1.0}


def load_pretrained(path: Path, model, map_location="cpu") -> tuple[int, int]:
    """Load shape-compatible weights from a checkpoint into model."""
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    if isinstance(checkpoint, dict):
        state = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    else:
        state = checkpoint
    if not isinstance(state, dict):
        raise TypeError(f"Unsupported pretrained checkpoint: {path}")

    current = model.state_dict()
    compatible = {}
    skipped = 0
    for name, value in state.items():
        clean_name = _strip_prefix(name)
        if not isinstance(value, torch.Tensor):
            skipped += 1
            continue
        if clean_name in current and current[clean_name].shape == value.shape:
            compatible[clean_name] = value
        else:
            skipped += 1
    if not compatible:
        raise ValueError(f"No compatible model parameters found in {path}")
    model.load_state_dict(compatible, strict=False)
    return len(compatible), skipped


def save_checkpoint_atomic(payload: dict, path: Path) -> None:
    """Atomically write checkpoint via a temp file so crashes never corrupt weights."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".pt.tmp")
    with tmp_path.open("wb") as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)
