from .losses import (
    LogitAdjustedFocalCELoss,
    LogitAdjustedFocalCTCLoss,
    PlateOCRLoss,
    kl_distill_loss,
)
from .recognizer import AuxCTCHead, CosineClassifier, ParallelSpatialAttentionHead, PlateRecognizer


def build_model(config, num_classes: int, img_h: int = 48, img_w: int = 160) -> PlateRecognizer:
    """Build unified reverse-fusion PlateRecognizer from config.model."""
    channels = config.get("channels", (32, 48, 80))
    return PlateRecognizer(
        num_classes=num_classes,
        img_h=int(img_h),
        img_w=int(img_w),
        channels=tuple(int(c) for c in channels),
        neck_dim=int(config.get("neck_dim", 128)),
        max_len=int(config.get("max_len", 8)),
        head_type=str(config.get("head_type", "cosine")),
        cosine_scale=float(config.get("cosine_scale", 16.0)),
        dropout=float(config.get("dropout", 0.1)),
        aux_ctc=bool(config.get("aux_ctc", True)),
    )


__all__ = [
    "AuxCTCHead",
    "CosineClassifier",
    "LogitAdjustedFocalCELoss",
    "LogitAdjustedFocalCTCLoss",
    "ParallelSpatialAttentionHead",
    "PlateOCRLoss",
    "PlateRecognizer",
    "build_model",
    "kl_distill_loss",
]
