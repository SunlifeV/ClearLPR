from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from tools.vocab import PlateVocab, decode_ccpd_indices

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class Sample:
    path: str
    label: str
    source: str
    plate_type: str = "blue"
    scene: str = ""
    bbox: tuple[int, int, int, int] | None = None
    vertices: tuple[tuple[int, int], ...] | None = None


def _detect_ccpd_scene(image_path: Path) -> str:
    for part in reversed(image_path.parts[:-1]):
        if part.lower().startswith("ccpd_"):
            return part.lower()
    return image_path.parent.name or "ccpd"


def _parse_ccpd_filename(image_path: Path) -> Sample | None:
    parts = image_path.stem.split("-")
    if len(parts) != 7:
        return None
    try:
        p1, p2 = parts[2].split("_")
        x1, y1 = map(int, p1.split("&"))
        x2, y2 = map(int, p2.split("&"))
        if x2 <= x1 or y2 <= y1:
            return None

        vertex_parts = parts[3].split("_")
        if len(vertex_parts) != 4:
            return None
        vertices = tuple(tuple(map(int, pt.split("&"))) for pt in vertex_parts)
        if any(len(v) != 2 for v in vertices):
            return None

        plate_indices = [int(idx) for idx in parts[4].split("_")]
        label = decode_ccpd_indices(plate_indices)
    except (ValueError, IndexError):
        return None

    plate_type = "green" if len(plate_indices) >= 8 else "blue"
    return Sample(
        path=str(image_path),
        label=label,
        source="ccpd",
        plate_type=plate_type,
        scene=_detect_ccpd_scene(image_path),
        bbox=(x1, y1, x2, y2),
        vertices=vertices,
    )


def parse_ccpd(
    root: str | Path,
    ann_file: str | Path | None = None,
    max_samples: int | None = None,
) -> list[Sample]:
    """Parse CCPD dataset from a split text file or directory tree."""
    root_path = Path(root)
    if ann_file:
        list_path = Path(ann_file)
        if not list_path.is_absolute():
            list_path = root_path / list_path
        with list_path.open("r", encoding="utf-8") as file:
            candidates = [
                root_path / line.strip().replace("\\", "/") for line in file if line.strip()
            ]
    else:
        candidates = sorted(
            path for path in root_path.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES
        )

    samples: list[Sample] = []
    for image_path in candidates:
        if not image_path.exists():
            continue
        sample = _parse_ccpd_filename(image_path)
        if sample is None:
            continue
        samples.append(sample)
        if max_samples is not None and len(samples) >= max_samples:
            break
    return samples


def _resolve_relative_image(root_path: Path, rel_path: str) -> Path | None:
    direct = root_path / rel_path
    if direct.exists():
        return direct
    parts = Path(rel_path).parts
    if len(parts) > 1:
        stripped = root_path / Path(*parts[1:])
        if stripped.exists():
            return stripped
    return None


def parse_cblprd(
    root: str | Path,
    ann_file: str | Path,
    max_samples: int | None = None,
    ignore_types: Iterable[str] = (),
) -> list[Sample]:
    """Parse CBLPRD-330k style annotations: `<rel_path> <plate_text> [plate_type]`."""
    root_path = Path(root)
    list_path = Path(ann_file)
    if not list_path.is_absolute():
        list_path = root_path / list_path
    ignored = set(ignore_types)

    samples: list[Sample] = []
    with list_path.open("r", encoding="utf-8") as file:
        for line in file:
            tokens = line.strip().split()
            if len(tokens) < 2:
                continue
            rel_path, label = tokens[0].replace("\\", "/"), tokens[1].strip()
            plate_type = tokens[2].strip() if len(tokens) >= 3 else "unknown"
            if plate_type in ignored or not label:
                continue
            image_path = _resolve_relative_image(root_path, rel_path)
            if image_path is None:
                continue
            samples.append(
                Sample(
                    path=str(image_path),
                    label=label,
                    source="cblprd",
                    plate_type=plate_type,
                    scene=image_path.parent.name,
                )
            )
            if max_samples is not None and len(samples) >= max_samples:
                break
    return samples


def parse_txt(
    root: str | Path,
    ann_file: str | Path,
    max_samples: int | None = None,
) -> list[Sample]:
    """Parse generic `<rel_path> <label> [plate_type]` annotation files."""
    root_path = Path(root)
    list_path = Path(ann_file)
    if not list_path.is_absolute():
        list_path = root_path / list_path

    samples: list[Sample] = []
    with list_path.open("r", encoding="utf-8") as file:
        for line in file:
            tokens = line.strip().split()
            if len(tokens) < 2:
                continue
            rel_path, label = tokens[0].replace("\\", "/"), tokens[1].strip()
            plate_type = tokens[2].strip() if len(tokens) >= 3 else "unknown"
            image_path = _resolve_relative_image(root_path, rel_path)
            if image_path is None or not label:
                continue
            samples.append(
                Sample(
                    path=str(image_path),
                    label=label,
                    source="txt",
                    plate_type=plate_type,
                    scene=image_path.parent.name,
                )
            )
            if max_samples is not None and len(samples) >= max_samples:
                break
    return samples


def load_sources(sources_cfg, vocab: PlateVocab) -> list[Sample]:
    """Load and filter samples across configured dataset sources."""
    all_samples: list[Sample] = []
    skipped_vocab = 0
    for src in sources_cfg:
        src_type = str(src.type).lower()
        root = src.root
        ann_file = src.get("ann_file", None)
        max_samples = src.get("max_samples", None)
        max_samples = int(max_samples) if max_samples is not None else None

        if src_type == "ccpd":
            parsed = parse_ccpd(root, ann_file=ann_file, max_samples=max_samples)
        elif src_type == "cblprd":
            if not ann_file:
                raise ValueError("cblprd source requires `ann_file`")
            ignore_types = src.get("ignore_types", ()) or ()
            parsed = parse_cblprd(
                root, ann_file=ann_file, max_samples=max_samples, ignore_types=ignore_types
            )
        elif src_type == "txt":
            if not ann_file:
                raise ValueError("txt source requires `ann_file`")
            parsed = parse_txt(root, ann_file=ann_file, max_samples=max_samples)
        else:
            raise ValueError(f"Unsupported dataset source type: {src.type}")

        for sample in parsed:
            if vocab.can_encode(sample.label):
                all_samples.append(sample)
            else:
                skipped_vocab += 1

    if skipped_vocab:
        print(f"[data] skipped {skipped_vocab} samples with characters outside vocabulary")
    return all_samples
