from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import struct
import time
from typing import Callable, Sequence

import cv2
import numpy as np
from tqdm.auto import tqdm

from data.parsers import Sample

_CACHE_MAGIC = b"POCR0002"
_CACHE_HEADER_STRUCT = struct.Struct("<8s16sQQ")
_CACHE_INDEX_DTYPE = np.dtype(
    [
        ("offset", "<u8"),
        ("length", "<u4"),
        ("flags", "u1"),
        ("pad", "u1", 3),
        ("bbox", "<i2", 4),
        ("vertices", "<i2", 8),
    ]
)

EncodeFn = Callable[
    [Sample], tuple[bytes, tuple[int, int, int, int] | None, tuple[tuple[int, int], ...] | None]
]


def compute_cache_fingerprint(
    samples: Sequence[Sample],
    img_h: int,
    img_w: int,
    crop_mode: str,
    bbox_expand: float,
    training: bool,
) -> bytes:
    """Compute a 16-byte fingerprint over sample paths/labels/boxes and crop settings."""
    hasher = hashlib.sha256()
    header = (
        f"POCR0002|{int(img_h)}|{int(img_w)}|{str(crop_mode).lower()}|"
        f"{float(bbox_expand):.4f}|{int(training)}|{len(samples)}\n"
    )
    hasher.update(header.encode("utf-8"))
    for sample in samples:
        line = f"{sample.path}|{sample.label}|{sample.bbox}|{sample.vertices}\n"
        hasher.update(line.encode("utf-8"))
    return hasher.digest()[:16]


class DiskPlateCache:
    """Process-safe random-access reader for a single-file binary plate cache."""

    def __init__(self, cache_path: str | Path, index: np.ndarray, file_size: int) -> None:
        self.cache_path = str(cache_path)
        self.index = index
        self.file_size = int(file_size)
        self._fh = None

    @property
    def size_mb(self) -> float:
        return self.file_size / (1024 * 1024)

    def __len__(self) -> int:
        return len(self.index)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_fh"] = None
        return state

    def __del__(self):
        fh = getattr(self, "_fh", None)
        if fh is not None:
            try:
                fh.close()
            except OSError:
                pass
            self._fh = None

    def read(
        self, index: int
    ) -> tuple[np.ndarray, tuple[int, int, int, int] | None, tuple[tuple[int, int], ...] | None]:
        if self._fh is None:
            self._fh = open(self.cache_path, "rb")
        rec = self.index[index]
        self._fh.seek(int(rec["offset"]))
        jpeg_bytes = self._fh.read(int(rec["length"]))
        buf = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to decode cached plate index {index} from {self.cache_path}")

        flags = int(rec["flags"])
        rel_bbox = tuple(int(v) for v in rec["bbox"]) if (flags & 1) else None
        rel_vertices = None
        if flags & 2:
            flat = rec["vertices"]
            rel_vertices = tuple((int(flat[2 * k]), int(flat[2 * k + 1])) for k in range(4))
        return bgr, rel_bbox, rel_vertices


def open_disk_cache(
    cache_path: str | Path,
    expected_fingerprint: bytes,
    expected_count: int,
) -> tuple[DiskPlateCache | None, str]:
    """Open and validate a disk cache file, returning `(reader, 'ok' | 'missing' | 'stale')`."""
    path = Path(cache_path)
    if not path.is_file():
        return None, "missing"

    try:
        file_size = path.stat().st_size
        if file_size < _CACHE_HEADER_STRUCT.size:
            return None, "stale"
        with path.open("rb") as fh:
            magic, fingerprint, count, index_offset = _CACHE_HEADER_STRUCT.unpack(
                fh.read(_CACHE_HEADER_STRUCT.size)
            )
            if (
                magic != _CACHE_MAGIC
                or fingerprint != expected_fingerprint
                or count != expected_count
            ):
                return None, "stale"
            expected_size = index_offset + count * _CACHE_INDEX_DTYPE.itemsize
            if file_size != expected_size:
                return None, "stale"
            fh.seek(index_offset)
            index = np.frombuffer(
                fh.read(count * _CACHE_INDEX_DTYPE.itemsize),
                dtype=_CACHE_INDEX_DTYPE,
            ).copy()
            if len(index) != expected_count:
                return None, "stale"
    except OSError:
        return None, "stale"

    return DiskPlateCache(path, index, file_size), "ok"


def build_disk_cache(
    cache_path: str | Path,
    samples: Sequence[Sample],
    fingerprint: bytes,
    encode_fn: EncodeFn,
    workers: int = 8,
    split_name: str = "dataset",
    force: bool = False,
    log_fn: Callable[[str], None] = print,
) -> Path:
    """Build or refresh a single-file binary plate cache if missing, stale, or forced."""
    path = Path(cache_path)
    total = len(samples)
    status = "stale"
    if not force:
        existing, status = open_disk_cache(path, fingerprint, total)
        if existing is not None:
            log_fn(
                f"[cache] {split_name} cache is up to date ({total} plates, {existing.size_mb:.1f} MiB): {path}"
            )
            return path

    if force:
        log_fn(f"[cache] Rebuilding {split_name} cache ({total} images) -> {path}")
    elif status == "stale":
        log_fn(f"[cache] Rebuilding stale {split_name} cache ({total} images) -> {path}")
    else:
        log_fn(f"[cache] Building {split_name} cache ({total} images) -> {path}")

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".cache.tmp")
    t0 = time.perf_counter()

    index = np.zeros(total, dtype=_CACHE_INDEX_DTYPE)
    offset = _CACHE_HEADER_STRUCT.size
    try:
        with tmp_path.open("wb") as fh:
            fh.write(b"\x00" * _CACHE_HEADER_STRUCT.size)
            with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
                iterator = tqdm(
                    pool.map(encode_fn, samples),
                    total=total,
                    desc=f"Cache {split_name}",
                    leave=False,
                    dynamic_ncols=True,
                )
                for i, (jpeg_bytes, rel_bbox, rel_vertices) in enumerate(iterator):
                    length = len(jpeg_bytes)
                    fh.write(jpeg_bytes)
                    index[i]["offset"] = offset
                    index[i]["length"] = length
                    flags = 0
                    if rel_bbox is not None:
                        flags |= 1
                        index[i]["bbox"] = rel_bbox
                    if rel_vertices is not None:
                        flags |= 2
                        index[i]["vertices"] = [coord for pt in rel_vertices for coord in pt]
                    index[i]["flags"] = flags
                    offset += length

            index_offset = offset
            fh.write(index.tobytes())
            fh.seek(0)
            fh.write(_CACHE_HEADER_STRUCT.pack(_CACHE_MAGIC, fingerprint, total, index_offset))
            fh.flush()

        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    elapsed = time.perf_counter() - t0
    mb = path.stat().st_size / (1024 * 1024)
    log_fn(f"[cache] Built {split_name} cache: {total} plates ({mb:.1f} MiB) in {elapsed:.1f}s -> {path}")
    return path
