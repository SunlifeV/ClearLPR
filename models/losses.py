from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from tools.vocab import is_double_layer_plate


def _compute_unit_log_priors(char_counts: Sequence[int] | torch.Tensor, ignore_id: int = 0) -> torch.Tensor:
    counts = torch.as_tensor(char_counts, dtype=torch.float32).clone().clamp(min=1.0)
    non_ignored = torch.ones_like(counts, dtype=torch.bool)
    non_ignored[ignore_id] = False

    pi = torch.zeros_like(counts)
    total = counts[non_ignored].sum().clamp(min=1.0)
    pi[non_ignored] = counts[non_ignored] / total

    unit_log_priors = torch.zeros_like(counts)
    unit_log_priors[non_ignored] = torch.log(pi[non_ignored])
    return unit_log_priors


class LogitAdjustedFocalCTCLoss(nn.Module):
    """CTC loss with blank-isolated Logit Adjustment and optional Focal modulation."""

    def __init__(
        self,
        char_counts: Sequence[int] | torch.Tensor,
        tau: float = 0.35,
        gamma: float = 0.5,
        blank: int = 0,
    ) -> None:
        super().__init__()
        self.blank = int(blank)
        self.tau = float(tau)
        self.gamma = float(gamma)
        self.register_buffer("unit_log_priors", _compute_unit_log_priors(char_counts, self.blank))
        self.ctc = nn.CTCLoss(blank=self.blank, reduction="none", zero_infinity=True)

    def set_tau(self, tau: float) -> None:
        self.tau = float(tau)

    def set_gamma(self, gamma: float) -> None:
        self.gamma = float(gamma)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        input_lengths: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        logits_fp32 = logits.float()
        if self.tau != 0.0:
            logits_fp32 = logits_fp32 + (self.tau * self.unit_log_priors)
        log_probs = F.log_softmax(logits_fp32, dim=-1)

        loss = self.ctc(log_probs, targets, input_lengths, target_lengths)
        if self.gamma > 0.0:
            norm_loss = loss / target_lengths.to(loss.device).clamp(min=1).float()
            p_t = torch.exp(-norm_loss).clamp(min=1e-6, max=1.0)
            loss = ((1.0 - p_t) ** self.gamma) * loss
        return loss.mean()


class LogitAdjustedFocalCELoss(nn.Module):
    """Fixed-slot CE loss with pad-isolated Logit Adjustment, Focal, and attn ortho regularization."""

    def __init__(
        self,
        char_counts: Sequence[int] | torch.Tensor,
        tau: float = 0.35,
        gamma: float = 0.5,
        pad_id: int = 0,
        ortho_weight: float = 0.05,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.pad_id = int(pad_id)
        self.tau = float(tau)
        self.gamma = float(gamma)
        self.ortho_weight = float(ortho_weight)
        self.label_smoothing = float(label_smoothing)
        self.register_buffer("unit_log_priors", _compute_unit_log_priors(char_counts, self.pad_id))

    def set_tau(self, tau: float) -> None:
        self.tau = float(tau)

    def set_gamma(self, gamma: float) -> None:
        self.gamma = float(gamma)

    def forward(
        self,
        logits: torch.Tensor,
        targets_padded: torch.Tensor,
        attn_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits_fp32 = logits.float()
        if self.tau != 0.0:
            logits_fp32 = logits_fp32 + (self.tau * self.unit_log_priors)

        n, k, c = logits_fp32.shape
        ce = F.cross_entropy(
            logits_fp32.reshape(n * k, c),
            targets_padded.reshape(n * k),
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        if self.gamma > 0.0:
            pt = torch.exp(-ce).clamp(min=1e-6, max=1.0)
            ce = ((1.0 - pt) ** self.gamma) * ce
        loss = ce.mean()

        if attn_weights is not None and self.ortho_weight > 0.0:
            gram = torch.bmm(attn_weights.float(), attn_weights.float().transpose(1, 2))
            eye = torch.eye(k, device=gram.device, dtype=gram.dtype).unsqueeze(0)
            off_diag = gram * (1.0 - eye)
            loss = loss + self.ortho_weight * off_diag.pow(2).mean()
        return loss


def kl_distill_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 2.0,
) -> torch.Tensor:
    """Slot-wise KL divergence distillation loss."""
    t = float(temperature)
    c = student_logits.size(-1)
    s_log_probs = F.log_softmax(student_logits.float().reshape(-1, c) / t, dim=-1)
    t_probs = F.softmax(teacher_logits.float().detach().reshape(-1, c) / t, dim=-1)
    return F.kl_div(s_log_probs, t_probs, reduction="batchmean") * (t * t)


def _pack_padded_targets(
    targets: torch.Tensor, target_lengths: torch.Tensor, max_len: int
) -> torch.Tensor:
    batch_size = int(target_lengths.numel())
    padded = torch.zeros((batch_size, max_len), dtype=torch.long, device=targets.device)
    offset = 0
    for i, length in enumerate(target_lengths.tolist()):
        take = min(int(length), max_len)
        if take > 0:
            padded[i, :take] = targets[offset:offset + take]
        offset += int(length)
    return padded


def _slice_single_layer_ctc(
    aux_logits: torch.Tensor,
    targets: torch.Tensor,
    target_lengths: torch.Tensor,
    metas: list[tuple[str, str, str]],
):
    single_indices = [
        i for i, (_, _, pt) in enumerate(metas) if not is_double_layer_plate(pt)
    ]
    if not single_indices:
        return None
    if len(single_indices) == len(metas):
        in_lens = torch.full((aux_logits.size(1),), aux_logits.size(0), dtype=torch.long)
        return aux_logits, targets, in_lens, target_lengths

    offsets = [0]
    for length in target_lengths.tolist():
        offsets.append(offsets[-1] + int(length))
    s_targets = torch.cat(
        [targets[offsets[i]:offsets[i + 1]] for i in single_indices], dim=0
    )
    s_lengths = target_lengths[single_indices]
    s_logits = aux_logits[:, single_indices, :]
    s_in_lens = torch.full((len(single_indices),), s_logits.size(0), dtype=torch.long)
    return s_logits, s_targets, s_in_lens, s_lengths


class PlateOCRLoss(nn.Module):
    """Unified OCR loss combining spatial-attention CE, single-layer AuxCTC, and KL distillation."""

    def __init__(
        self,
        char_counts: Sequence[int] | torch.Tensor,
        loss_cfg,
        max_len: int = 8,
        use_aux_ctc: bool = True,
        blank_id: int = 0,
        init_tau: float | None = None,
        init_gamma: float | None = None,
        distill_weight: float = 0.5,
        distill_temp: float = 2.0,
    ) -> None:
        super().__init__()
        self.max_len = int(max_len)
        tau = float(loss_cfg.get("tau", 0.35)) if init_tau is None else float(init_tau)
        gamma = float(loss_cfg.get("gamma", 0.5)) if init_gamma is None else float(init_gamma)
        self.aux_ctc_weight = float(loss_cfg.get("aux_ctc_weight", 0.30))
        self.distill_weight = float(distill_weight)
        self.distill_temp = float(distill_temp)

        self.ce_loss = LogitAdjustedFocalCELoss(
            char_counts=char_counts,
            tau=tau,
            gamma=gamma,
            pad_id=blank_id,
            ortho_weight=float(loss_cfg.get("ortho_weight", 0.05)),
            label_smoothing=float(loss_cfg.get("label_smoothing", 0.05)),
        )
        self.aux_ctc_loss = (
            LogitAdjustedFocalCTCLoss(
                char_counts=char_counts,
                tau=tau,
                gamma=gamma,
                blank=blank_id,
            )
            if use_aux_ctc
            else None
        )

    @property
    def unit_log_priors(self) -> torch.Tensor:
        return self.ce_loss.unit_log_priors

    def set_tau(self, tau: float) -> None:
        self.ce_loss.set_tau(tau)
        if self.aux_ctc_loss is not None:
            self.aux_ctc_loss.set_tau(tau)

    def set_gamma(self, gamma: float) -> None:
        self.ce_loss.set_gamma(gamma)
        if self.aux_ctc_loss is not None:
            self.aux_ctc_loss.set_gamma(gamma)

    def forward(
        self,
        logits: torch.Tensor,
        attn_weights: torch.Tensor,
        aux_ctc_logits: torch.Tensor | None,
        targets: torch.Tensor,
        target_lengths: torch.Tensor,
        metas: list[tuple[str, str, str]],
        teacher_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        padded = _pack_padded_targets(targets, target_lengths, self.max_len)
        loss = self.ce_loss(logits, padded, attn_weights)

        if self.aux_ctc_loss is not None and aux_ctc_logits is not None:
            sliced = _slice_single_layer_ctc(aux_ctc_logits, targets, target_lengths, metas)
            if sliced is not None:
                s_logits, s_targets, s_in_lens, s_tgt_lens = sliced
                loss = loss + self.aux_ctc_weight * self.aux_ctc_loss(
                    s_logits, s_targets, s_in_lens, s_tgt_lens
                )

        if teacher_logits is not None:
            loss = loss + self.distill_weight * kl_distill_loss(
                logits, teacher_logits, temperature=self.distill_temp
            )
        return loss
