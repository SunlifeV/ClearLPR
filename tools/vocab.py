from __future__ import annotations

from typing import Sequence

PROVINCES: tuple[str, ...] = (
    "京", "津", "冀", "晋", "蒙", "辽", "吉", "黑",
    "沪", "苏", "浙", "皖", "闽", "赣", "鲁", "豫",
    "鄂", "湘", "粤", "桂", "琼", "渝", "川", "贵",
    "云", "藏", "陕", "甘", "青", "宁", "新",
)

SPECIAL_CHARS: tuple[str, ...] = (
    "警", "学", "挂", "港", "澳", "使", "领", "民",
    "航", "应", "急", "临", "试", "超", "农", "W", "J", "I", "O",
)

ALPHABETS: tuple[str, ...] = tuple("ABCDEFGHJKLMNPQRSTUVWXYZ")
DIGITS: tuple[str, ...] = tuple("0123456789")

# Official CCPD lookup tables (trailing "O" means no character / placeholder)
CCPD_PROVINCES: tuple[str, ...] = (
    "皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑",
    "苏", "浙", "京", "闽", "赣", "鲁", "豫", "鄂", "湘", "粤",
    "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁",
    "新", "警", "学", "O",
)

CCPD_ALPHABETS: tuple[str, ...] = (
    "A", "B", "C", "D", "E", "F", "G", "H", "J", "K",
    "L", "M", "N", "P", "Q", "R", "S", "T", "U", "V",
    "W", "X", "Y", "Z", "O",
)

CCPD_ADS: tuple[str, ...] = (
    "A", "B", "C", "D", "E", "F", "G", "H", "J", "K",
    "L", "M", "N", "P", "Q", "R", "S", "T", "U", "V",
    "W", "X", "Y", "Z",
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "O",
)


def is_double_layer_plate(plate_type: str) -> bool:
    """Return True if plate_type denotes a two-row license plate (double-layer yellow or tractor)."""
    lowered = plate_type.lower()
    return (
        ("双层" in plate_type)
        or ("拖拉机" in plate_type)
        or ("double" in lowered)
        or ("tractor" in lowered)
    )


def decode_ccpd_indices(indices: Sequence[int]) -> str:
    """Decode CCPD field #5 integer indices into a plate string."""
    if len(indices) < 7:
        raise ValueError(f"Expected at least 7 CCPD plate indices, got {len(indices)}")
    chars = [CCPD_PROVINCES[indices[0]], CCPD_ALPHABETS[indices[1]]]
    chars.extend(CCPD_ADS[i] for i in indices[2:])
    return "".join(ch for ch in chars if ch != "O")


def _build_default_chars(extra_chars: Sequence[str] = ()) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = ["<blank>"]
    for ch in (*PROVINCES, *SPECIAL_CHARS, *ALPHABETS, *DIGITS, *extra_chars):
        if ch and ch != "<blank>" and ch not in seen:
            seen.add(ch)
            ordered.append(ch)
    return ordered


class PlateVocab:
    """Character vocabulary for Chinese license plate OCR."""

    def __init__(self, chars: Sequence[str] | None = None, extra_chars: Sequence[str] = ()):
        if chars is not None:
            self.chars = list(chars)
            if not self.chars or self.chars[0] != "<blank>":
                self.chars = ["<blank>"] + [c for c in self.chars if c != "<blank>"]
        else:
            self.chars = _build_default_chars(extra_chars)

        self.blank_id = 0
        self.char_to_id = {ch: idx for idx, ch in enumerate(self.chars)}
        self.province_set = set(PROVINCES)
        self.province_ids = [self.char_to_id[p] for p in PROVINCES if p in self.char_to_id]

    @property
    def size(self) -> int:
        return len(self.chars)

    def __len__(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        """Encode plate text to token IDs; raises KeyError if an unknown char is encountered."""
        ids = []
        for ch in text.strip():
            if ch not in self.char_to_id:
                raise KeyError(f"Character {ch!r} in plate {text!r} is not in vocabulary")
            ids.append(self.char_to_id[ch])
        return ids

    def encode_padded(self, text: str, max_len: int = 8) -> list[int]:
        """Encode plate text into fixed-length IDs padded with blank/pad=0."""
        ids = self.encode(text)[:max_len]
        return ids + [self.blank_id] * (max_len - len(ids))

    def can_encode(self, text: str) -> bool:
        return bool(text) and all(ch in self.char_to_id for ch in text.strip())

    def decode_ctc(self, indices: Sequence[int]) -> str:
        """Greedy CTC collapse: merge consecutive duplicates and strip blank (0)."""
        out: list[str] = []
        prev = self.blank_id
        for idx in indices:
            idx_int = int(idx)
            if idx_int != self.blank_id and idx_int != prev:
                if 0 < idx_int < len(self.chars):
                    out.append(self.chars[idx_int])
            prev = idx_int
        return "".join(out)

    def decode_fixed(self, indices: Sequence[int]) -> str:
        """Decode fixed-slot predictions by stripping pad/blank=0 without collapsing repeats."""
        out: list[str] = []
        for idx in indices:
            idx_int = int(idx)
            if 0 < idx_int < len(self.chars):
                out.append(self.chars[idx_int])
        return "".join(out)

    def is_province(self, ch: str) -> bool:
        return ch in self.province_set
