from __future__ import annotations

from collections import defaultdict

import torch
from tqdm.auto import tqdm

from tools.training_utils import CudaPrefetcher
from tools.vocab import PlateVocab


def _edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _group_summary(counts: dict[str, tuple[int, int]]) -> tuple[float, float, float]:
    """Return (macro_acc, worst_acc, imbalance_ratio) over non-empty groups."""
    valid = [(corr / tot, tot) for corr, tot in counts.values() if tot > 0]
    if not valid:
        return 0.0, 0.0, 1.0
    accs = [a for a, _ in valid]
    tots = [t for _, t in valid]
    return sum(accs) / len(accs), min(accs), max(tots) / max(min(tots), 1)


class OCREvaluator:
    """Evaluate recognition with balanced macro/worst-group metrics and imbalance diagnostics."""

    def __init__(self, vocab: PlateVocab, unit_log_priors: torch.Tensor | None = None) -> None:
        self.vocab = vocab
        self.unit_log_priors = unit_log_priors

    @torch.inference_mode()
    def evaluate(
        self,
        model,
        loader,
        device: torch.device,
        amp: bool = True,
        channels_last: bool = False,
        posthoc_tau: float = 0.0,
        return_details: bool = False,
    ):
        model.eval()
        prefetcher = CudaPrefetcher(loader, device, channels_last=channels_last)
        priors = None
        if posthoc_tau != 0.0 and self.unit_log_priors is not None:
            priors = (float(posthoc_tau) * self.unit_log_priors).to(device)

        total_plates = 0
        correct_plates = 0
        total_chars = 0
        total_edit_dist = 0
        wan_total = 0
        wan_correct = 0
        non_wan_total = 0
        non_wan_correct = 0
        prov_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
        ccpd_scenes: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        cblprd_types: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        other_types: dict[str, list[int]] = defaultdict(lambda: [0, 0])

        progress = tqdm(prefetcher, total=len(prefetcher), desc="val", dynamic_ncols=True, leave=False)
        for images, _, _, labels, metas in progress:
            with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
                logits = model(images)  # (N, K, C)
            logits_fp32 = logits.float()
            if priors is not None:
                logits_fp32 = logits_fp32 - priors
            pred_ids = logits_fp32.argmax(dim=-1).cpu().tolist()

            for seq_ids, gt, (source, scene, ptype) in zip(pred_ids, labels, metas):
                pred = self.vocab.decode_fixed(seq_ids)
                is_match = pred == gt
                total_plates += 1
                if is_match:
                    correct_plates += 1

                dist = _edit_distance(pred, gt)
                total_edit_dist += dist
                total_chars += max(len(pred), len(gt), 1)

                if source == "ccpd":
                    bucket = ccpd_scenes[scene or "ccpd"]
                elif source == "cblprd":
                    bucket = cblprd_types[ptype or "unknown"]
                else:
                    bucket = other_types[ptype or source]
                bucket[1] += 1
                if is_match:
                    bucket[0] += 1

                if gt.startswith("皖"):
                    wan_total += 1
                    if is_match:
                        wan_correct += 1
                else:
                    non_wan_total += 1
                    if is_match:
                        non_wan_correct += 1

                if gt and self.vocab.is_province(gt[0]):
                    stats = prov_counts[gt[0]]
                    stats[2] += 1
                    if is_match:
                        stats[0] += 1
                    if pred and pred[0] == gt[0]:
                        stats[1] += 1

        plate_acc = correct_plates / max(total_plates, 1)
        char_acc = max(0.0, 1.0 - total_edit_dist / max(total_chars, 1))
        wan_acc = wan_correct / wan_total if wan_total > 0 else 0.0
        non_wan_acc = non_wan_correct / non_wan_total if non_wan_total > 0 else 0.0

        if prov_counts:
            prov_recalls = [v[1] / v[2] for v in prov_counts.values() if v[2] > 0]
            prov_plate_accs = [v[0] / v[2] for v in prov_counts.values() if v[2] > 0]
            province_macro_recall = sum(prov_recalls) / len(prov_recalls)
            province_plate_macro_acc = sum(prov_plate_accs) / len(prov_plate_accs)
        else:
            province_macro_recall = plate_acc
            province_plate_macro_acc = plate_acc

        ccpd_frozen = {k: (v[0], v[1]) for k, v in ccpd_scenes.items()}
        cblprd_frozen = {k: (v[0], v[1]) for k, v in cblprd_types.items()}
        other_frozen = {k: (v[0], v[1]) for k, v in other_types.items()}

        scene_macro_acc, scene_worst, _ = _group_summary(ccpd_frozen)
        type_macro_acc, type_worst, _ = _group_summary(cblprd_frozen)

        all_groups = [
            corr / tot
            for d in (ccpd_frozen, cblprd_frozen, other_frozen)
            for corr, tot in d.values()
            if tot > 0
        ]
        worst_group_acc = min(all_groups) if all_groups else plate_acc
        group_macro = sum(all_groups) / len(all_groups) if all_groups else plate_acc
        balanced_acc = 0.5 * (province_macro_recall + group_macro)

        metrics = {
            "plate_acc": float(plate_acc),
            "char_acc": float(char_acc),
            "wan_acc": float(wan_acc),
            "non_wan_acc": float(non_wan_acc),
            "province_macro_recall": float(province_macro_recall),
            "province_plate_macro_acc": float(province_plate_macro_acc),
            "scene_macro_acc": float(scene_macro_acc),
            "type_macro_acc": float(type_macro_acc),
            "worst_group_acc": float(worst_group_acc),
            "balanced_acc": float(balanced_acc),
        }
        if return_details:
            details = {
                "provinces": {k: (v[0], v[1], v[2]) for k, v in prov_counts.items()},
                "ccpd_scenes": ccpd_frozen,
                "cblprd_types": cblprd_frozen,
                "other_types": other_frozen,
            }
            return metrics, details
        return metrics

    @staticmethod
    def _format_group_line(label: str, counts: dict[str, tuple[int, int]]) -> str:
        macro, _, _ = _group_summary(counts)
        items = sorted(counts.items(), key=lambda kv: (kv[1][0] / max(kv[1][1], 1), -kv[1][1]))
        body = " | ".join(
            f"{name} {corr / tot:.1%} ({corr}/{tot})" for name, (corr, tot) in items
        )
        return f"  {label:<6} (macro {macro:.1%}): {body}"

    @staticmethod
    def format_report(
        metrics: dict[str, float],
        details: dict,
        title: str | None = None,
    ) -> str:
        """Format concise balanced metrics with worst-first scene, plate-type, and province breakdown."""
        lines: list[str] = []
        prefix = f"[{title}] " if title else ""
        head_keys = (
            "plate_acc",
            "balanced_acc",
            "worst_group_acc",
            "char_acc",
            "wan_acc",
            "non_wan_acc",
        )
        summary = " ".join(f"{k}={metrics[k]:.4f}" for k in head_keys if k in metrics)
        lines.append(f"{prefix}{summary}")

        ccpd_scenes = details.get("ccpd_scenes", {})
        if ccpd_scenes:
            lines.append(OCREvaluator._format_group_line("CCPD", ccpd_scenes))

        cblprd_types = details.get("cblprd_types", {})
        if cblprd_types:
            lines.append(OCREvaluator._format_group_line("CBLPRD", cblprd_types))

        other_types = details.get("other_types", {})
        if other_types:
            lines.append(OCREvaluator._format_group_line("Other", other_types))

        prov_stats = details.get("provinces", {})
        if prov_stats:
            sorted_provs = sorted(
                prov_stats.items(),
                key=lambda kv: (kv[1][1] / max(kv[1][2], 1), -kv[1][2]),
            )
            worst = ", ".join(
                f"{p} {c_prov / tot:.1%} ({c_prov}/{tot})"
                for p, (_, c_prov, tot) in sorted_provs[:5]
            )
            lines.append(
                f"  Provinces (macro {metrics['province_macro_recall']:.1%}, worst 5): {worst}"
            )

        return "\n".join(lines)
