from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import random
from typing import Callable, Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from data.augment import PlateAugmenter
from data.cache import DiskPlateCache, compute_cache_fingerprint, open_disk_cache
from data.parsers import Sample, load_sources
from tools.seed import seed_worker
from tools.vocab import PlateVocab, is_double_layer_plate

cv2.setNumThreads(1)


def coords_fit_image(
    h: int,
    w: int,
    bbox: tuple[int, int, int, int] | None,
    vertices: tuple[tuple[int, int], ...] | None,
) -> bool:
    """Return False if CCPD bbox/vertices exceed image dimensions (already pre-cropped plate)."""
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        if x1 < 0 or y1 < 0 or x2 > w + 4 or y2 > h + 4:
            return False
    if vertices is not None:
        for vx, vy in vertices:
            if vx < -4 or vy < -4 or vx > w + 4 or vy > h + 4:
                return False
    return bbox is not None or vertices is not None


def warp_quad(
    image: np.ndarray,
    vertices: tuple[tuple[int, int], ...],
    img_h: int,
    img_w: int,
    jitter_ratio: float = 0.0,
) -> np.ndarray | None:
    h, w = image.shape[:2]
    rb, lb, lt, rt = vertices
    src = np.array([lt, rt, rb, lb], dtype=np.float32)
    if jitter_ratio > 0.0:
        bw = max(1.0, float(src[:, 0].max() - src[:, 0].min()))
        bh = max(1.0, float(src[:, 1].max() - src[:, 1].min()))
        dx = np.random.uniform(-jitter_ratio * bw, jitter_ratio * bw, size=4).astype(np.float32)
        dy = np.random.uniform(-jitter_ratio * bh, jitter_ratio * bh, size=4).astype(np.float32)
        src[:, 0] = np.clip(src[:, 0] + dx, 0.0, max(0.0, w - 1.0))
        src[:, 1] = np.clip(src[:, 1] + dy, 0.0, max(0.0, h - 1.0))

    if cv2.contourArea(src) < 32.0:
        return None
    dst_w = int(img_w)
    dst_h = int(img_h)
    dst = np.array(
        [[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, matrix, (dst_w, dst_h), flags=cv2.INTER_LINEAR)


def crop_bbox(
    image: np.ndarray,
    bbox: tuple[int, int, int, int],
    bbox_expand: float = 0.05,
    asymmetric_jitter: bool = False,
) -> np.ndarray:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    if asymmetric_jitter:
        # Asymmetric outward (+) / inward (-) margins simulate noisy YOLO/SSD detector boxes
        pad_l = int(round(bw * random.uniform(-0.02, 0.12)))
        pad_r = int(round(bw * random.uniform(-0.02, 0.12)))
        pad_t = int(round(bh * random.uniform(-0.02, 0.16)))
        pad_b = int(round(bh * random.uniform(-0.02, 0.16)))
    else:
        pad_l = pad_r = int(round(bw * bbox_expand))
        pad_t = pad_b = int(round(bh * bbox_expand))

    nx1 = max(0, x1 - pad_l)
    ny1 = max(0, y1 - pad_t)
    nx2 = min(w, x2 + pad_r)
    ny2 = min(h, y2 + pad_b)
    if nx2 - nx1 >= 8 and ny2 - ny1 >= 6:
        return image[ny1:ny2, nx1:nx2]
    return image


def crop_plate(
    image: np.ndarray,
    bbox: tuple[int, int, int, int] | None,
    vertices: tuple[tuple[int, int], ...] | None,
    img_h: int,
    img_w: int,
    crop_mode: str = "hybrid",
    bbox_expand: float = 0.05,
    warp_prob: float = 0.5,
    training: bool = False,
) -> np.ndarray:
    h, w = image.shape[:2]
    mode = str(crop_mode).lower()
    if mode == "none" or not coords_fit_image(h, w, bbox, vertices):
        return image

    if mode == "hybrid":
        if training:
            if vertices is not None and random.random() < warp_prob:
                warped = warp_quad(image, vertices, img_h, img_w, jitter_ratio=0.03)
                if warped is not None:
                    return warped
            if bbox is not None:
                return crop_bbox(image, bbox, bbox_expand=bbox_expand, asymmetric_jitter=True)
        else:
            if bbox is not None:
                return crop_bbox(image, bbox, bbox_expand=bbox_expand, asymmetric_jitter=False)
            if vertices is not None:
                warped = warp_quad(image, vertices, img_h, img_w, jitter_ratio=0.0)
                if warped is not None:
                    return warped
        return image

    if mode == "warp":
        if vertices is not None:
            warped = warp_quad(
                image, vertices, img_h, img_w, jitter_ratio=0.03 if training else 0.0
            )
            if warped is not None:
                return warped
        if bbox is not None:
            return crop_bbox(image, bbox, bbox_expand=bbox_expand, asymmetric_jitter=training)
        return image

    if mode == "bbox" and bbox is not None:
        return crop_bbox(image, bbox, bbox_expand=bbox_expand, asymmetric_jitter=training)
    return image


def encode_sample_roi(
    sample: Sample,
    img_h: int,
    img_w: int,
    crop_mode: str = "hybrid",
    bbox_expand: float = 0.05,
    training: bool = True,
) -> tuple[bytes, tuple[int, int, int, int] | None, tuple[tuple[int, int], ...] | None]:
    """Read source image and encode a padded plate ROI + relative coordinates as JPEG bytes."""
    image = cv2.imread(sample.path, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Unable to read image: {sample.path}")

    rel_bbox: tuple[int, int, int, int] | None = None
    rel_vertices: tuple[tuple[int, int], ...] | None = None
    h_img, w_img = image.shape[:2]
    has_box = coords_fit_image(h_img, w_img, sample.bbox, sample.vertices)

    if training and str(crop_mode).lower() != "none" and has_box:
        if sample.bbox is not None:
            x1, y1, x2, y2 = sample.bbox
        else:
            xs = [p[0] for p in sample.vertices]
            ys = [p[1] for p in sample.vertices]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)

        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        pad_x, pad_y = int(round(bw * 0.22)), int(round(bh * 0.22))
        rx1 = max(0, x1 - pad_x)
        ry1 = max(0, y1 - pad_y)
        rx2 = min(w_img, x2 + pad_x)
        ry2 = min(h_img, y2 + pad_y)
        roi = image[ry1:ry2, rx1:rx2]

        rh, rw = roi.shape[:2]
        max_w = max(int(img_w) * 2, 320)
        max_h = max(int(img_h) * 3, 144)
        scale = min(1.0, max_w / max(1, rw), max_h / max(1, rh))
        if scale < 1.0:
            nw, nh = max(8, int(round(rw * scale))), max(8, int(round(rh * scale)))
            roi = cv2.resize(roi, (nw, nh), interpolation=cv2.INTER_AREA)
            sx, sy = nw / rw, nh / rh
        else:
            sx = sy = 1.0

        if sample.bbox is not None:
            rel_bbox = (
                int(round((sample.bbox[0] - rx1) * sx)),
                int(round((sample.bbox[1] - ry1) * sy)),
                int(round((sample.bbox[2] - rx1) * sx)),
                int(round((sample.bbox[3] - ry1) * sy)),
            )
        if sample.vertices is not None:
            rel_vertices = tuple(
                (int(round((vx - rx1) * sx)), int(round((vy - ry1) * sy)))
                for vx, vy in sample.vertices
            )
        bgr = roi
    else:
        bgr = crop_plate(
            image,
            sample.bbox,
            sample.vertices,
            img_h=img_h,
            img_w=img_w,
            crop_mode=crop_mode,
            bbox_expand=bbox_expand,
            warp_prob=0.0,
            training=False,
        )
        h, w = bgr.shape[:2]
        max_w = max(int(img_w) * 2, 320)
        max_h = max(int(img_h) * 2, 96)
        if w > max_w or h > max_h:
            bgr = cv2.resize(bgr, (max_w, max_h), interpolation=cv2.INTER_AREA)

    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError(f"Failed to encode cached plate: {sample.path}")
    return buf.tobytes(), rel_bbox, rel_vertices


def ocr_collate(batch: list[tuple[torch.Tensor, torch.Tensor, str, tuple[str, str, str]]]):
    """Collate uint8 CHW images, concatenated 1D targets, labels, and (source, scene, plate_type) metas."""
    images, targets_list, labels, metas = zip(*batch)
    target_lengths = torch.tensor([len(t) for t in targets_list], dtype=torch.long)
    targets = (
        torch.cat(targets_list, dim=0)
        if target_lengths.sum() > 0
        else torch.empty(0, dtype=torch.long)
    )
    return torch.stack(images, dim=0), targets, target_lengths, list(labels), list(metas)


def build_sampler(
    dataset: "PlateOCRDataset",
    sampler_cfg,
    generator: torch.Generator | None = None,
) -> WeightedRandomSampler | None:
    """Build optional square-root character-balanced sampler with double-layer boost."""
    if sampler_cfg is None:
        return None
    mode = str(sampler_cfg.get("type", "none")).lower()
    if mode in ("none", "uniform", ""):
        return None
    if mode != "sqrt":
        raise ValueError(f"Unknown sampler type: {mode}")

    alpha = float(sampler_cfg.get("alpha", 0.4))
    group_alpha = float(sampler_cfg.get("group_alpha", 0.0))
    source_alpha = float(sampler_cfg.get("source_alpha", 0.0))
    double_boost = float(sampler_cfg.get("double_layer_boost", 1.0))
    weights = dataset.compute_sample_weights(
        alpha=alpha,
        group_alpha=group_alpha,
        source_alpha=source_alpha,
        double_layer_boost=double_boost,
    )
    return WeightedRandomSampler(
        weights=torch.from_numpy(weights),
        num_samples=len(dataset),
        replacement=True,
        generator=generator,
    )


def build_dataloader(
    dataset: "PlateOCRDataset",
    dataloader_cfg,
    device: torch.device,
    shuffle: bool,
    seed: int,
    sampler_cfg=None,
    batch_size: int | None = None,
) -> DataLoader:
    """Build DataLoader with Windows-friendly worker defaults and optional balanced sampler."""
    workers = int(dataloader_cfg.workers)
    bs = int(batch_size or dataloader_cfg.batch_size)
    generator = torch.Generator().manual_seed(int(seed))
    sampler = build_sampler(dataset, sampler_cfg, generator=generator) if shuffle else None
    kwargs = {
        "batch_size": bs,
        "shuffle": shuffle and sampler is None,
        "sampler": sampler,
        "num_workers": workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": workers > 0,
        "worker_init_fn": seed_worker if workers > 0 else None,
        "generator": generator,
        "collate_fn": ocr_collate,
        "drop_last": shuffle and len(dataset) >= bs,
    }
    if workers > 0:
        kwargs["prefetch_factor"] = int(dataloader_cfg.get("prefetch_factor", 4))
    return DataLoader(dataset, **kwargs)


class PlateOCRDataset(Dataset):
    """High-throughput multi-source plate dataset with optional validated disk cache."""

    def __init__(
        self,
        samples: Sequence[Sample],
        vocab: PlateVocab,
        img_h: int = 48,
        img_w: int = 160,
        training: bool = False,
        augment=None,
        crop_mode: str = "hybrid",
        bbox_expand: float = 0.05,
        warp_prob: float = 0.5,
        cache_dir: str | Path = "cache",
        split_name: str = "dataset",
        config_hint: str = "<config>",
        log_fn: Callable[[str], None] = print,
        pixel_aug: bool = True,
    ) -> None:
        self.samples = list(samples)
        if not self.samples:
            raise ValueError("PlateOCRDataset received 0 samples")
        self.vocab = vocab
        self.img_h = int(img_h)
        self.img_w = int(img_w)
        self.training = bool(training)
        self.augment = augment
        self.crop_mode = str(crop_mode).lower()
        self.bbox_expand = float(bbox_expand)
        self.warp_prob = float(warp_prob)

        # Shared memory flags so persistent DataLoader workers observe stage/cooldown transitions.
        self._cutmix_state = torch.zeros(1, dtype=torch.int64).share_memory_()
        self._heavy_aug_state = torch.ones(1, dtype=torch.int64).share_memory_()
        self.augmenter = (
            PlateAugmenter(augment, pixel_aug=pixel_aug)
            if (training and augment is not None)
            else None
        )
        cutmix_cfg = augment.get("province_cutmix", None) if (training and augment is not None) else None
        if cutmix_cfg is not None and bool(cutmix_cfg.get("enabled", False)):
            if not bool(cutmix_cfg.get("stage2_only", False)):
                self._cutmix_state[0] = 1

        self.encoded_labels: list[list[int]] = [self.vocab.encode(s.label) for s in self.samples]
        self.char_counts = self._compute_char_counts()
        self._cutmix_groups = self._build_cutmix_groups()

        self._cache: DiskPlateCache | None = self._attach_disk_cache(
            cache_dir=Path(cache_dir),
            split_name=str(split_name),
            config_hint=str(config_hint),
            log_fn=log_fn,
        )

    @classmethod
    def from_config(
        cls,
        config,
        split: str,
        vocab: PlateVocab,
        training: bool,
        config_hint: str = "<config>",
        log_fn: Callable[[str], None] = print,
        pixel_aug: bool = True,
    ) -> "PlateOCRDataset":
        sources = config.data.train_sources if split == "train" else config.data.val_sources
        samples = load_sources(sources, vocab)
        return cls(
            samples=samples,
            vocab=vocab,
            img_h=int(config.data.img_h),
            img_w=int(config.data.img_w),
            training=training,
            augment=config.augment if training else None,
            crop_mode=str(config.data.get("crop_mode", "hybrid")),
            bbox_expand=float(config.data.get("bbox_expand", 0.05)),
            warp_prob=float(config.data.get("warp_prob", 0.50)),
            cache_dir=config.data.get("cache_dir", "cache"),
            split_name=split,
            config_hint=config_hint,
            log_fn=log_fn,
            pixel_aug=pixel_aug,
        )

    def _attach_disk_cache(
        self,
        cache_dir: Path,
        split_name: str,
        config_hint: str,
        log_fn: Callable[[str], None],
    ) -> DiskPlateCache | None:
        cache_path = cache_dir / f"{split_name}.cache"
        fingerprint = compute_cache_fingerprint(
            self.samples,
            img_h=self.img_h,
            img_w=self.img_w,
            crop_mode=self.crop_mode,
            bbox_expand=self.bbox_expand,
            training=self.training,
        )
        reader, status = open_disk_cache(cache_path, fingerprint, len(self.samples))
        if reader is not None:
            log_fn(
                f"[data] Loaded {split_name} disk cache: {len(self.samples)} plates ({reader.size_mb:.1f} MiB) <- {cache_path}"
            )
            return reader
        if status == "stale":
            raise RuntimeError(
                f"Disk cache {cache_path} is stale (dataset or config changed). "
                f"Run 'python cache.py {config_hint}' to rebuild, "
                f"or delete {cache_path} to read source images directly."
            )
        else:
            log_fn(
                f"[data] No disk cache for {split_name}; "
                f"reading source images directly. Run 'python cache.py {config_hint}' to build cache."
            )
        return None

    def _compute_char_counts(self) -> np.ndarray:
        counts = np.zeros(self.vocab.size, dtype=np.int64)
        for ids in self.encoded_labels:
            for idx in ids:
                counts[idx] += 1
        return counts

    def compute_sample_weights(
        self,
        alpha: float = 0.4,
        group_alpha: float = 0.0,
        source_alpha: float = 0.0,
        double_layer_boost: float = 1.0,
    ) -> np.ndarray:
        """Weight each sample by rare-char, group, dataset source, and double-layer boost."""
        safe_counts = np.maximum(self.char_counts, 1).astype(np.float64)
        group_counts: dict[str, int] = defaultdict(int)
        source_counts: dict[str, int] = defaultdict(int)
        for sample in self.samples:
            source_counts[sample.source] += 1
            if group_alpha > 0.0:
                key = f"{sample.source}:{sample.scene if sample.source == 'ccpd' else sample.plate_type}"
                group_counts[key] += 1

        weights = np.empty(len(self.samples), dtype=np.float64)
        src_weight_sums: dict[str, float] = defaultdict(float)
        for i, ids in enumerate(self.encoded_labels):
            rarest = min(safe_counts[idx] for idx in ids) if ids else 1.0
            w = rarest ** (-alpha) if alpha > 0.0 else 1.0
            s = self.samples[i]
            if group_alpha > 0.0:
                key = f"{s.source}:{s.scene if s.source == 'ccpd' else s.plate_type}"
                w *= float(group_counts[key]) ** (-group_alpha)
            if double_layer_boost != 1.0 and is_double_layer_plate(s.plate_type):
                w *= float(double_layer_boost)
            weights[i] = w
            src_weight_sums[s.source] += w

        if source_alpha > 0.0 and len(source_counts) >= 2:
            target_shares = {
                src: float(cnt) ** (1.0 - float(source_alpha))
                for src, cnt in source_counts.items()
            }
            share_total = max(sum(target_shares.values()), 1e-12)
            src_scale = {
                src: (target_shares[src] / share_total) / max(src_weight_sums[src], 1e-12)
                for src in source_counts
            }
            for i, s in enumerate(self.samples):
                weights[i] *= src_scale[s.source]

        weights /= weights.mean()
        return weights

    def _build_cutmix_groups(self) -> dict[tuple[str, int], list[int]]:
        groups: dict[tuple[str, int], list[int]] = defaultdict(list)
        for i, sample in enumerate(self.samples):
            if is_double_layer_plate(sample.plate_type):
                continue
            if len(sample.label) >= 7:
                groups[(sample.plate_type, len(sample.label))].append(i)
        return dict(groups)

    def set_cutmix_enabled(self, enabled: bool) -> None:
        self._cutmix_state[0] = 1 if enabled else 0

    def set_heavy_aug_enabled(self, enabled: bool) -> None:
        self._heavy_aug_state[0] = 1 if enabled else 0

    def _cutmix_enabled(self) -> bool:
        if not self.training or self.augment is None:
            return False
        cutmix_cfg = self.augment.get("province_cutmix", None)
        if cutmix_cfg is None or not bool(cutmix_cfg.get("enabled", False)):
            return False
        return bool(self._cutmix_state[0].item())

    def _crop(
        self,
        image: np.ndarray,
        bbox: tuple[int, int, int, int] | None,
        vertices: tuple[tuple[int, int], ...] | None,
        force_warp: bool = False,
    ) -> np.ndarray:
        use_warp = force_warp and self.crop_mode != "none"
        return crop_plate(
            image,
            bbox,
            vertices,
            img_h=self.img_h,
            img_w=self.img_w,
            crop_mode="warp" if use_warp else self.crop_mode,
            bbox_expand=self.bbox_expand,
            warp_prob=self.warp_prob,
            training=False if use_warp else self.training,
        )

    def _load_rgb(self, index: int, force_warp: bool = False) -> np.ndarray:
        if self._cache is not None:
            bgr, rel_bbox, rel_vertices = self._cache.read(index)
            if rel_bbox is not None or rel_vertices is not None:
                bgr = self._crop(bgr, rel_bbox, rel_vertices, force_warp=force_warp)
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        sample = self.samples[index]
        image = cv2.imread(sample.path, cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Unable to read image: {sample.path}")
        return cv2.cvtColor(
            self._crop(image, sample.bbox, sample.vertices, force_warp=force_warp),
            cv2.COLOR_BGR2RGB,
        )

    def _apply_province_cutmix(self, index: int, img_a: np.ndarray) -> tuple[np.ndarray, str]:
        sample_a = self.samples[index]
        label_a = sample_a.label
        group = self._cutmix_groups.get((sample_a.plate_type, len(label_a)))
        if not group or len(group) < 2:
            return img_a, label_a

        partner_idx = random.choice(group)
        if partner_idx == index:
            partner_idx = group[(group.index(index) + 1) % len(group)]
        img_b = self._load_rgb(partner_idx, force_warp=True)
        label_b = self.samples[partner_idx].label

        a_resized = cv2.resize(img_a, (self.img_w, self.img_h), interpolation=cv2.INTER_LINEAR)
        b_resized = cv2.resize(img_b, (self.img_w, self.img_h), interpolation=cv2.INTER_LINEAR)

        split = max(14, min(self.img_w - 24, int(round(self.img_w / len(label_a) * 1.15))))
        mixed = b_resized.copy()
        mixed[:, :split] = a_resized[:, :split]

        if 1 <= split < self.img_w - 1:
            mixed[:, split - 1] = (
                0.65 * a_resized[:, split - 1] + 0.35 * b_resized[:, split - 1]
            ).astype(np.uint8)
            mixed[:, split] = (
                0.35 * a_resized[:, split] + 0.65 * b_resized[:, split]
            ).astype(np.uint8)

        return mixed, label_a[0] + label_b[1:]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        do_cutmix = False
        if self._cutmix_enabled():
            group = self._cutmix_groups.get((sample.plate_type, len(sample.label)))
            if group and len(group) >= 2:
                cutmix_p = float(self.augment.province_cutmix.get("probability", 0.35))
                do_cutmix = random.random() < cutmix_p

        image = self._load_rgb(index, force_warp=do_cutmix)
        label = sample.label
        if do_cutmix:
            image, label = self._apply_province_cutmix(index, image)

        if image.shape[0] != self.img_h or image.shape[1] != self.img_w:
            interp = cv2.INTER_AREA if image.shape[1] > self.img_w else cv2.INTER_LINEAR
            image = cv2.resize(image, (self.img_w, self.img_h), interpolation=interp)

        if self.training and self.augmenter is not None:
            heavy = bool(self._heavy_aug_state[0].item())
            is_precrop = sample.bbox is None and sample.vertices is None
            image = self.augmenter.apply(image, heavy_enabled=heavy, is_precrop=is_precrop)

        chw = np.ascontiguousarray(image.transpose(2, 0, 1))
        target_ids = torch.tensor(self.vocab.encode(label), dtype=torch.long)
        meta = (sample.source, sample.scene, sample.plate_type)
        return torch.from_numpy(chw), target_ids, label, meta
