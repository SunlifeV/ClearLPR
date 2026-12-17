from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

from data.cache import build_disk_cache, compute_cache_fingerprint
from data.dataset import encode_sample_roi
from data.parsers import load_sources
from tools import PlateVocab, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Build validated single-file ROI disk cache")
    parser.add_argument("config", nargs="?", default="configs/ccpd_cblprd.yaml")
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "val"),
        default=["train", "val"],
        help="Dataset splits to cache",
    )
    parser.add_argument("--force", action="store_true", help="Force rebuild even if up to date")
    args = parser.parse_args()

    config = load_config(args.config)
    vocab = PlateVocab(extra_chars=config.data.get("extra_chars", ()) or ())
    img_h = int(config.data.img_h)
    img_w = int(config.data.img_w)
    crop_mode = str(config.data.get("crop_mode", "hybrid"))
    bbox_expand = float(config.data.get("bbox_expand", 0.05))
    cache_dir = Path(config.data.get("cache_dir", "cache"))
    workers = int(config.data.get("cache_workers", 8))

    for split in args.splits:
        training = split == "train"
        sources = config.data.train_sources if training else config.data.val_sources
        samples = load_sources(sources, vocab)
        if not samples:
            print(f"[cache] Skipping {split}: 0 samples found")
            continue

        fingerprint = compute_cache_fingerprint(
            samples,
            img_h=img_h,
            img_w=img_w,
            crop_mode=crop_mode,
            bbox_expand=bbox_expand,
            training=training,
        )
        encode_fn = partial(
            encode_sample_roi,
            img_h=img_h,
            img_w=img_w,
            crop_mode=crop_mode,
            bbox_expand=bbox_expand,
            training=training,
        )
        build_disk_cache(
            cache_path=cache_dir / f"{split}.cache",
            samples=samples,
            fingerprint=fingerprint,
            encode_fn=encode_fn,
            workers=workers,
            split_name=split,
            force=args.force,
        )


if __name__ == "__main__":
    main()
