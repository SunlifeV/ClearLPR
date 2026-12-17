from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _load_vocab():
    vocab_path = Path(__file__).resolve().parent / "tools" / "vocab.py"
    spec = importlib.util.spec_from_file_location("_plate_vocab", vocab_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load vocabulary module: {vocab_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PlateVocab()


def _collect_images(path: Path) -> list[Path]:
    if path.is_dir():
        files = sorted(f for f in path.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS)
    elif path.is_file():
        files = [path]
    else:
        raise FileNotFoundError(f"Image path not found: {path}")
    if not files:
        raise ValueError(f"No valid image files found under: {path}")
    return files


def _preprocess(path: Path, img_h: int, img_w: int) -> np.ndarray:
    buf = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Unable to read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    interp = cv2.INTER_AREA if rgb.shape[1] > img_w else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (img_w, img_h), interpolation=interp)
    tensor = resized.transpose(2, 0, 1).astype(np.float32) / 255.0
    tensor = tensor * 2.0 - 1.0
    return np.ascontiguousarray(tensor[None, ...])


def _slot_probs(row: np.ndarray) -> np.ndarray:
    row_sum = row.sum(axis=-1)
    if np.all(row >= -1e-4) and np.allclose(row_sum, 1.0, atol=1e-3):
        return row
    shifted = row - row.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal ONNXRuntime inference for Plate OCR")
    parser.add_argument("--onnx", required=True, type=Path, help="Path to exported ONNX model")
    parser.add_argument("--image", required=True, type=Path, help="Plate image file or directory")
    parser.add_argument("--img-h", type=int, default=None, help="Override input height (default: from ONNX)")
    parser.add_argument("--img-w", type=int, default=None, help="Override input width (default: from ONNX)")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if args.device == "cuda" else ["CPUExecutionProvider"]
    session = ort.InferenceSession(str(args.onnx), providers=providers)
    inp = session.get_inputs()[0]
    shape = inp.shape
    img_h = args.img_h or (int(shape[2]) if len(shape) == 4 and isinstance(shape[2], int) else 64)
    img_w = args.img_w or (int(shape[3]) if len(shape) == 4 and isinstance(shape[3], int) else 160)

    vocab = _load_vocab()
    for img_path in _collect_images(args.image):
        x = _preprocess(img_path, img_h, img_w)
        out = session.run(None, {inp.name: x})[0][0]  # (K, C)
        pred_ids = out.argmax(axis=-1).tolist()
        probs = _slot_probs(out)
        active = [probs[k, cid] for k, cid in enumerate(pred_ids) if int(cid) != vocab.blank_id]
        conf = float(np.mean(active)) if active else 0.0
        print(f"{img_path.name}\t{vocab.decode_fixed(pred_ids)}\t{conf:.4f}")


if __name__ == "__main__":
    main()
