from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.blocks import ContextResBlock, ConvNormAct, ResBlock, SlotContextBlock


class CosineClassifier(nn.Module):
    """L2-normalized cosine classifier to eliminate majority-class weight norm bias."""

    def __init__(self, in_dim: int, num_classes: int, init_scale: float = 16.0) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, in_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = nn.Parameter(torch.tensor(float(init_scale)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = F.normalize(x, p=2, dim=-1)
        w_norm = F.normalize(self.weight, p=2, dim=-1)
        return self.scale * F.linear(x_norm, w_norm)


class ParallelSpatialAttentionHead(nn.Module):
    """Parallel K-slot 2D spatial soft-cropping decoder with dilated CoordConv & slot context."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        max_len: int = 8,
        feat_h: int = 8,
        feat_w: int = 40,
        head_type: str = "cosine",
        cosine_scale: float = 16.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.max_len = int(max_len)
        self.feat_h = int(feat_h)
        self.feat_w = int(feat_w)

        ys = torch.linspace(-1.0, 1.0, self.feat_h)
        xs = torch.linspace(-1.0, 1.0, self.feat_w)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        coord_grid = torch.stack([grid_x, grid_y], dim=0).unsqueeze(0)  # (1, 2, H', W')
        self.register_buffer("coord_grid", coord_grid)

        self.attn_conv1 = ConvNormAct(in_channels + 2, 96, kernel_size=3, stride=1)
        self.attn_conv2 = ConvNormAct(96, 96, kernel_size=3, stride=1, dilation=2)
        self.attn_proj = nn.Conv2d(96, self.max_len, kernel_size=1, bias=True)
        self.slot_context = SlotContextBlock(in_channels)
        self.dropout = nn.Dropout(p=float(dropout)) if dropout > 0 else nn.Identity()

        self.head_type = str(head_type).lower()
        if self.head_type == "cosine":
            self.classifier = CosineClassifier(in_channels, num_classes, init_scale=cosine_scale)
        elif self.head_type == "linear":
            self.classifier = nn.Linear(in_channels, num_classes)
        else:
            raise ValueError(f"Unknown head_type: {head_type}")

    def extract_slot_features(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (slot_features (N, K, D), attn_weights (N, K, H'*W'))."""
        coords = self.coord_grid.expand(feat.size(0), -1, -1, -1)
        attn_feat = self.attn_conv2(self.attn_conv1(torch.cat([feat, coords], dim=1)))
        attn_logits = self.attn_proj(attn_feat)
        attn_weights = F.softmax(attn_logits.flatten(2), dim=-1)  # (N, K, HW)
        feat_flat = feat.flatten(2).transpose(1, 2)               # (N, HW, D)
        slot_feats = torch.bmm(attn_weights, feat_flat)           # (N, K, D)
        slot_feats = self.slot_context(slot_feats)                # (N, K, D)
        return slot_feats, attn_weights

    def forward(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        slot_feats, attn_weights = self.extract_slot_features(feat)
        logits = self.classifier(self.dropout(slot_feats))        # (N, K, C)
        return logits, attn_weights


class AuxCTCHead(nn.Module):
    """Training-only single-layer CTC branch for fast monotonic backbone alignment."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        feat_h: int = 8,
        head_type: str = "cosine",
        cosine_scale: float = 16.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.collapse = ConvNormAct(
            in_channels, in_channels, kernel_size=(int(feat_h), 1), stride=1, padding=0
        )
        self.dropout = nn.Dropout(p=float(dropout)) if dropout > 0 else nn.Identity()
        if str(head_type).lower() == "cosine":
            self.classifier = CosineClassifier(in_channels, num_classes, init_scale=cosine_scale)
        elif str(head_type).lower() == "linear":
            self.classifier = nn.Linear(in_channels, num_classes)
        else:
            raise ValueError(f"Unknown head_type: {head_type}")

    def forward(self, feat_2d: torch.Tensor) -> torch.Tensor:
        """Return CTC logits of shape (T, N, C)."""
        seq = self.collapse(feat_2d).squeeze(2).permute(2, 0, 1)  # (T, N, D)
        return self.classifier(self.dropout(seq))


class PlateRecognizer(nn.Module):
    """Unified reverse-fusion plate recognizer v2: multi-scale 2D context + slot interaction + AuxCTC."""

    def __init__(
        self,
        num_classes: int,
        img_h: int = 64,
        img_w: int = 160,
        channels: Sequence[int] = (36, 56, 96),
        neck_dim: int = 128,
        max_len: int = 8,
        head_type: str = "cosine",
        cosine_scale: float = 16.0,
        dropout: float = 0.1,
        aux_ctc: bool = True,
    ) -> None:
        super().__init__()
        if len(channels) not in (3, 4):
            raise ValueError(f"Expected 3 channel widths, got {channels}")
        if img_h % 8 != 0 or img_w % 4 != 0:
            raise ValueError(f"img_h ({img_h}) must be divisible by 8 and img_w ({img_w}) by 4")

        c1, c2, c3 = (int(c) for c in channels[:3])
        neck_dim = int(neck_dim)
        self.max_len = int(max_len)
        feat_h = img_h // 8
        feat_w = img_w // 4

        # 2D backbone preserving H/8 x W/4 (8 x 40) + multi-scale context for blur/tilt/darkness
        self.backbone = nn.Sequential(
            ConvNormAct(3, 32, kernel_size=3, stride=1),
            ConvNormAct(32, c1, kernel_size=3, stride=2),
            ResBlock(c1, c2, stride=(2, 2)),
            ResBlock(c2, c2, stride=1),
            ResBlock(c2, c3, stride=(2, 1)),
            ResBlock(c3, c3, stride=1),
            ResBlock(c3, neck_dim, stride=1),
            ContextResBlock(neck_dim),
        )
        self.spatial_head = ParallelSpatialAttentionHead(
            neck_dim,
            num_classes,
            max_len=self.max_len,
            feat_h=feat_h,
            feat_w=feat_w,
            head_type=head_type,
            cosine_scale=cosine_scale,
            dropout=dropout,
        )
        self.aux_ctc = (
            AuxCTCHead(
                neck_dim,
                num_classes,
                feat_h=feat_h,
                head_type=head_type,
                cosine_scale=cosine_scale,
                dropout=dropout,
            )
            if bool(aux_ctc)
            else None
        )

    def forward_2d_features(self, images: torch.Tensor) -> torch.Tensor:
        """Return 2D feature map of shape (N, neck_dim, H/8, W/4)."""
        return self.backbone(images)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Inference forward: returns (N, K, C) logits without running aux_ctc."""
        logits, _ = self.spatial_head(self.forward_2d_features(images))
        return logits

    def forward_train(
        self, images: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Training forward returning (logits, attn_weights, aux_ctc_logits)."""
        feat_2d = self.forward_2d_features(images)
        logits, attn_weights = self.spatial_head(feat_2d)
        aux_logits = self.aux_ctc(feat_2d) if self.aux_ctc is not None else None
        return logits, attn_weights, aux_logits
