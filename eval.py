from __future__ import annotations

import argparse
from pathlib import Path

import torch

from data import PlateOCRDataset, build_dataloader
from evaluator import OCREvaluator
from models import build_model
from tools import PlateVocab, load_checkpoint, load_config, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate License Plate OCR")
    parser.add_argument("--config", default="configs/ccpd_cblprd.yaml")
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument(
        "--posthoc-tau",
        type=float,
        nargs="+",
        default=[0.0],
        help="Optional post-hoc logit adjustment tau values to sweep at inference",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    seed_everything(int(config.runtime.seed), bool(config.runtime.deterministic))
    device = torch.device(config.runtime.device if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda" and bool(config.train.precision.get("amp", True))
    channels_last = device.type == "cuda" and bool(config.train.precision.get("channels_last", True))

    ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
    vocab_chars = ckpt.get("vocab_chars") if isinstance(ckpt, dict) else None
    vocab = PlateVocab(chars=vocab_chars) if vocab_chars else PlateVocab(
        extra_chars=config.data.get("extra_chars", ()) or ()
    )
    unit_log_priors = ckpt.get("unit_log_priors") if isinstance(ckpt, dict) else None

    val_dataset = PlateOCRDataset.from_config(
        config, "val", vocab, training=False, config_hint=str(args.config)
    )
    val_loader = build_dataloader(
        val_dataset,
        config.train.dataloader,
        device,
        shuffle=False,
        seed=int(config.runtime.seed) + 1,
        batch_size=args.batch_size,
    )

    model = build_model(
        config.model, vocab.size, img_h=int(config.data.img_h), img_w=int(config.data.img_w)
    ).to(device)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    load_checkpoint(args.weights, model, map_location=device)

    evaluator = OCREvaluator(vocab, unit_log_priors=unit_log_priors)
    for tau in args.posthoc_tau:
        metrics, details = evaluator.evaluate(
            model,
            val_loader,
            device,
            amp=amp_enabled,
            channels_last=channels_last,
            posthoc_tau=tau,
            return_details=True,
        )
        print(OCREvaluator.format_report(metrics, details, title=f"posthoc_tau={tau:.2f}"))


if __name__ == "__main__":
    main()
