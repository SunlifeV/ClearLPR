from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from models import build_model
from tools import PlateVocab, load_checkpoint, load_config

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _collect_images(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for p in paths:
        if p.is_dir():
            files.extend(
                sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS)
            )
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(f"Image path not found: {p}")
    if not files:
        raise ValueError("No valid image files provided.")
    return files


def _load_cjk_font(size: int = 16) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
    )
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def _read_bgr(path: Path) -> np.ndarray:
    buf = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Unable to read image: {path}")
    return image


def _overlay_unified_heatmap(
    rgb: np.ndarray,
    attn_maps: np.ndarray,
    pred_ids: list[int],
    blank_id: int,
    out_w: int,
    out_h: int,
    feat_energy: np.ndarray | None = None,
) -> np.ndarray:
    energy = None
    if feat_energy is not None:
        elo, ehi = float(feat_energy.min()), float(feat_energy.max())
        energy = (feat_energy - elo) / (ehi - elo + 1e-8)

    active_maps: list[np.ndarray] = []
    for k, cls_id in enumerate(pred_ids):
        if int(cls_id) == blank_id:
            continue
        amap = attn_maps[k]
        if energy is not None:
            amap = amap * (0.15 + 0.85 * energy)
        hi, lo = float(amap.max()), float(amap.min())
        active_maps.append((amap - lo) / (hi - lo + 1e-8))

    if active_maps:
        combined = np.max(np.stack(active_maps, axis=0), axis=0)
    else:
        combined = np.zeros_like(attn_maps[0])

    base = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    up = cv2.resize(combined.astype(np.float32), (out_w, out_h), interpolation=cv2.INTER_CUBIC)
    up = np.clip(up, 0.0, 1.0)
    heat_bgr = cv2.applyColorMap((up * 255.0).astype(np.uint8), cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    blended = 0.55 * base.astype(np.float32) + 0.45 * heat_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize unified 2D spatial attention heatmap")
    parser.add_argument("--config", default="configs/ccpd_cblprd.yaml")
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--image", required=True, nargs="+", type=Path)
    parser.add_argument("--output", default="spatial_slots.png", type=Path)
    args = parser.parse_args()

    config = load_config(args.config)
    device = torch.device(config.runtime.device if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
    vocab_chars = ckpt.get("vocab_chars") if isinstance(ckpt, dict) else None
    vocab = (
        PlateVocab(chars=vocab_chars)
        if vocab_chars
        else PlateVocab(extra_chars=config.data.get("extra_chars", ()) or ())
    )

    img_h = int(config.data.img_h)
    img_w = int(config.data.img_w)
    feat_h = img_h // 8
    feat_w = img_w // 4

    model = build_model(config.model, vocab.size, img_h=img_h, img_w=img_w).to(device).eval()
    load_checkpoint(args.weights, model, map_location=device)

    image_paths = _collect_images(args.image)
    cell_img_w, cell_img_h = 280, 112
    cell_w, cell_h = cell_img_w + 16, cell_img_h + 38
    max_len = int(model.max_len)
    cols = 2
    rows = len(image_paths)

    canvas = Image.new("RGB", (cols * cell_w + 16, rows * cell_h + 16), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = _load_cjk_font(16)

    for r_idx, img_path in enumerate(image_paths):
        bgr = _read_bgr(img_path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        interp = cv2.INTER_AREA if rgb.shape[1] > img_w else cv2.INTER_LINEAR
        resized = cv2.resize(rgb, (img_w, img_h), interpolation=interp)

        tensor = torch.from_numpy(np.ascontiguousarray(resized.transpose(2, 0, 1))).float()
        tensor = tensor.div(255.0).mul(2.0).sub(1.0).unsqueeze(0).to(device)

        with torch.inference_mode():
            feat_2d = model.forward_2d_features(tensor)
            feat_energy = feat_2d[0].norm(p=2, dim=0).cpu().numpy()
            slot_feats, attn_weights = model.spatial_head.extract_slot_features(feat_2d)
            logits = model.spatial_head.classifier(slot_feats)
            pred_ids = logits[0].argmax(dim=-1).cpu().tolist()
            attn_maps = attn_weights[0].view(max_len, feat_h, feat_w).cpu().numpy()

        pred_text = vocab.decode_fixed(pred_ids)
        y0 = 8 + r_idx * cell_h

        x0 = 8
        orig_tile = cv2.resize(rgb, (cell_img_w, cell_img_h), interpolation=cv2.INTER_LINEAR)
        canvas.paste(Image.fromarray(orig_tile), (x0 + 8, y0 + 28))
        draw.text((x0 + 8, y0 + 4), f"Pred: {pred_text}", fill=(15, 15, 15), font=font)

        x1 = 8 + cell_w
        heat_tile = _overlay_unified_heatmap(
            rgb,
            attn_maps,
            pred_ids,
            vocab.blank_id,
            cell_img_w,
            cell_img_h,
            feat_energy=feat_energy,
        )
        canvas.paste(Image.fromarray(heat_tile), (x1 + 8, y0 + 28))
        draw.text((x1 + 8, y0 + 4), "Attention", fill=(15, 15, 15), font=font)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output)
    print(f"Saved unified attention heatmap ({rows} plates) -> {args.output.resolve()}")


if __name__ == "__main__":
    main()
