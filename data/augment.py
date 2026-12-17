from __future__ import annotations

import math
import random

import cv2
import numpy as np
import torch
import torch.nn.functional as F


class PlateAugmenter:
    """License-plate-specific OpenCV/NumPy augmentations with heavy-degradation cooldown."""

    def __init__(self, cfg, pixel_aug: bool = True) -> None:
        self.cfg = cfg
        self.pixel_aug = bool(pixel_aug)

    def _get(self, key: str, default):
        return self.cfg.get(key, default) if self.cfg is not None else default

    def _crop_jitter(self, image: np.ndarray) -> np.ndarray:
        """Asymmetric trim/pad jitter simulating tight-clipping and loose-bbox detectors."""
        h, w = image.shape[:2]
        trim_x = float(self._get("crop_trim_x", 0.035))
        pad_x = float(self._get("crop_pad_x", 0.10))
        trim_y = float(self._get("crop_trim_y", 0.04))
        pad_y = float(self._get("crop_pad_y", 0.14))

        # Positive means expand outward (pad), negative means trim inward (tighter crop)
        m_l = int(round(w * random.uniform(-trim_x, pad_x)))
        m_r = int(round(w * random.uniform(-trim_x, pad_x)))
        m_t = int(round(h * random.uniform(-trim_y, pad_y)))
        m_b = int(round(h * random.uniform(-trim_y, pad_y)))

        crop_l, crop_r = max(0, -m_l), max(0, -m_r)
        crop_t, crop_b = max(0, -m_t), max(0, -m_b)
        if w - crop_l - crop_r >= 16 and h - crop_t - crop_b >= 8:
            image = image[crop_t:h - crop_b, crop_l:w - crop_r]

        pad_l, pad_r = max(0, m_l), max(0, m_r)
        pad_t, pad_b = max(0, m_t), max(0, m_b)
        if pad_l or pad_r or pad_t or pad_b:
            mode_roll = random.random()
            if mode_roll < 0.45:
                image = cv2.copyMakeBorder(
                    image, pad_t, pad_b, pad_l, pad_r, borderType=cv2.BORDER_REPLICATE
                )
            elif mode_roll < 0.75:
                image = cv2.copyMakeBorder(
                    image, pad_t, pad_b, pad_l, pad_r, borderType=cv2.BORDER_REFLECT_101
                )
            else:
                bg = random.randint(20, 95)
                image = cv2.copyMakeBorder(
                    image,
                    pad_t,
                    pad_b,
                    pad_l,
                    pad_r,
                    borderType=cv2.BORDER_CONSTANT,
                    value=(bg, bg, bg),
                )

        if image.shape[0] != h or image.shape[1] != w:
            return cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
        return image

    def _affine(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        deg_lim = float(self._get("degrees", 4.0))
        scale_lim = float(self._get("scale", 0.06))
        trans_lim = float(self._get("translate", 0.04))
        deg = random.uniform(-deg_lim, deg_lim)
        scale = random.uniform(1.0 - scale_lim, 1.0 + scale_lim)
        tx = random.uniform(-trans_lim, trans_lim) * w
        ty = random.uniform(-trans_lim, trans_lim) * h
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), deg, scale)
        mat[0, 2] += tx
        mat[1, 2] += ty
        return cv2.warpAffine(image, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)

    def _perspective(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        jitter = float(self._get("perspective_jitter", 0.05))
        src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        dx = np.random.uniform(-jitter * w, jitter * w, size=4).astype(np.float32)
        dy = np.random.uniform(-jitter * h, jitter * h, size=4).astype(np.float32)
        dst = np.stack([src[:, 0] + dx, src[:, 1] + dy], axis=1).astype(np.float32)
        mat = cv2.getPerspectiveTransform(src, dst)
        return cv2.warpPerspective(image, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)

    @staticmethod
    def _hsv(image: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.int16)
        hsv[:, :, 0] = (hsv[:, :, 0] + random.randint(-8, 8)) % 180
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] + random.randint(-30, 30), 0, 255)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] + random.randint(-35, 35), 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    @staticmethod
    def _contrast(image: np.ndarray) -> np.ndarray:
        alpha = random.uniform(0.75, 1.25)
        beta = random.uniform(-22, 22)
        return np.clip(image.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    def _directional_motion_blur(self, image: np.ndarray) -> np.ndarray:
        lengths = self._get("motion_blur_lengths", (3, 5, 7, 9))
        k = int(random.choice(list(lengths)))
        k = max(3, k | 1)
        kernel = np.zeros((k, k), dtype=np.float32)
        kernel[k // 2, :] = 1.0
        angle = random.uniform(0.0, 180.0)
        rot = cv2.getRotationMatrix2D((k * 0.5 - 0.5, k * 0.5 - 0.5), angle, 1.0)
        kernel = cv2.warpAffine(kernel, rot, (k, k))
        s = kernel.sum()
        if s > 1e-6:
            kernel /= s
        return cv2.filter2D(image, -1, kernel)

    @staticmethod
    def _gaussian_blur(image: np.ndarray) -> np.ndarray:
        k = random.choice((3, 5))
        return cv2.GaussianBlur(image, (k, k), 0)

    def _low_res(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        min_s, max_s = self._get("low_res_scale", (0.35, 0.75))
        scale = random.uniform(float(min_s), float(max_s))
        nw = max(24, int(round(w * scale)))
        nh = max(12, int(round(h * scale)))
        down_interp = random.choice((cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_NEAREST))
        up_interp = random.choice((cv2.INTER_LINEAR, cv2.INTER_CUBIC))
        small = cv2.resize(image, (nw, nh), interpolation=down_interp)
        return cv2.resize(small, (w, h), interpolation=up_interp)

    @staticmethod
    def _illumination_glare(image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        out = image.astype(np.float32)
        mean_v = float(out.mean())
        # Avoid blowing out already-overexposed plates (e.g. ccpd_db) into solid white.
        if mean_v > 155.0 or random.random() < 0.55:
            angle = random.uniform(0.0, 2.0 * np.pi)
            xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
            ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
            proj = np.cos(angle) * xs + np.sin(angle) * ys
            strength = random.uniform(0.20, 0.45)
            max_gain = 1.05 if mean_v > 155.0 else 1.45
            gain = np.clip(1.0 + strength * proj, 0.45, max_gain)[:, :, None]
            out = out * gain
        else:
            cx = random.uniform(0.1 * w, 0.9 * w)
            cy = random.uniform(0.15 * h, 0.85 * h)
            sx = random.uniform(0.10 * w, 0.25 * w)
            sy = random.uniform(0.18 * h, 0.42 * h)
            xs = np.arange(w, dtype=np.float32)[None, :]
            ys = np.arange(h, dtype=np.float32)[:, None]
            spot = np.exp(-0.5 * (((xs - cx) / sx) ** 2 + ((ys - cy) / sy) ** 2))[:, :, None]
            max_add = max(25.0, min(115.0, (235.0 - mean_v) * 0.9))
            intensity = random.uniform(max_add * 0.45, max_add)
            out = out + intensity * spot
        return np.clip(out, 0, 255).astype(np.uint8)

    def _gaussian_noise(self, image: np.ndarray) -> np.ndarray:
        min_sig, max_sig = self._get("noise_sigma", (3.0, 14.0))
        sigma = random.uniform(float(min_sig), float(max_sig))
        noise = np.random.normal(0.0, sigma, size=image.shape).astype(np.float32)
        return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    @staticmethod
    def _jpeg_artifacts(image: np.ndarray) -> np.ndarray:
        quality = random.randint(35, 85)
        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if decoded is not None:
                return decoded
        return image

    @staticmethod
    def _cutout(image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        cw = random.randint(4, max(5, min(10, w // 16)))
        ch = random.randint(4, max(5, min(9, h // 5)))
        cx = random.randint(0, max(0, w - cw))
        cy = random.randint(0, max(0, h - ch))
        image[cy:cy + ch, cx:cx + cw] = random.randint(35, 170)
        return image

    @staticmethod
    def _border_pad(image: np.ndarray) -> np.ndarray:
        """Pad pre-cropped plates with random car-body border to simulate detector bboxes."""
        h, w = image.shape[:2]
        pt = random.randint(max(2, int(round(h * 0.06))), max(3, int(round(h * 0.20))))
        pb = random.randint(max(2, int(round(h * 0.06))), max(3, int(round(h * 0.20))))
        pl = random.randint(max(2, int(round(w * 0.04))), max(3, int(round(w * 0.16))))
        pr = random.randint(max(2, int(round(w * 0.04))), max(3, int(round(w * 0.16))))
        nh, nw = h + pt + pb, w + pl + pr
        base_color = np.array([random.randint(15, 95) for _ in range(3)], dtype=np.int16)
        noise = np.random.randint(-10, 11, size=(nh, nw, 3), dtype=np.int16)
        canvas = np.clip(base_color + noise, 0, 255).astype(np.uint8)
        canvas[pt : pt + h, pl : pl + w] = image
        return canvas

    def apply(
        self, image: np.ndarray, heavy_enabled: bool = True, is_precrop: bool = False
    ) -> np.ndarray:
        """Apply mild geometric/photometric augs and (optionally) heavy LPR degradations."""
        orig_h, orig_w = image.shape[:2]
        if (
            heavy_enabled
            and is_precrop
            and random.random() < float(self._get("border_pad_prob", 0.45))
        ):
            image = self._border_pad(image)
        if random.random() < float(self._get("crop_jitter_prob", 0.35)):
            image = self._crop_jitter(image)
        if random.random() < float(self._get("affine_prob", 0.50)):
            image = self._affine(image)
        if random.random() < float(self._get("perspective_prob", 0.30)):
            image = self._perspective(image)
        if image.shape[0] != orig_h or image.shape[1] != orig_w:
            image = cv2.resize(image, (orig_w, orig_h), interpolation=cv2.INTER_AREA)
        if not self.pixel_aug:
            return image
        if random.random() < float(self._get("hsv_prob", 0.60)):
            image = self._hsv(image)
        if random.random() < float(self._get("contrast_prob", 0.35)):
            image = self._contrast(image)

        if not heavy_enabled:
            return image

        if random.random() < float(self._get("motion_blur_prob", 0.25)):
            image = self._directional_motion_blur(image)
        elif random.random() < float(self._get("gaussian_blur_prob", 0.15)):
            image = self._gaussian_blur(image)

        if random.random() < float(self._get("low_res_prob", 0.20)):
            image = self._low_res(image)
        if random.random() < float(self._get("illumination_prob", 0.30)):
            image = self._illumination_glare(image)
        if random.random() < float(self._get("noise_prob", 0.20)):
            image = self._gaussian_noise(image)
        if random.random() < float(self._get("jpeg_prob", 0.15)):
            image = self._jpeg_artifacts(image)
        if random.random() < float(self._get("cutout_prob", 0.20)):
            image = self._cutout(image)

        return image


class GPUPlateAugmenter:
    """Batched GPU photometric and degradation augmentations operating on [-1, 1] BCHW tensors."""

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self._gauss_kernels: dict[tuple[int, torch.device, torch.dtype], torch.Tensor] = {}

    def _get(self, key: str, default):
        return self.cfg.get(key, default) if self.cfg is not None else default

    def _get_gauss_kernel(self, k: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (k, device, dtype)
        if key not in self._gauss_kernels:
            half = k // 2
            ax = torch.arange(-half, half + 1, device=device, dtype=dtype)
            sigma = max(0.8, 0.3 * ((k - 1) * 0.5 - 1) + 0.8)
            k1d = torch.exp(-0.5 * (ax / sigma) ** 2)
            k2d = torch.outer(k1d, k1d)
            k2d = k2d / k2d.sum()
            self._gauss_kernels[key] = k2d.view(1, 1, k, k).expand(3, 1, k, k).contiguous()
        return self._gauss_kernels[key]

    def _motion_blur(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        idx = mask.nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            return x
        lengths = list(self._get("motion_blur_lengths", (3, 5, 7, 9)))
        n_groups = min(4, idx.numel())
        perm = idx[torch.randperm(idx.numel(), device=x.device)]
        chunks = torch.tensor_split(perm, n_groups)
        out = x.clone()
        for sub_idx in chunks:
            k = max(3, int(random.choice(lengths)) | 1)
            angle = random.uniform(0.0, math.pi)
            half = (k - 1) * 0.5
            t = torch.linspace(-half, half, k, device=x.device, dtype=x.dtype)
            # Render anti-aliased oriented line kernel purely in PyTorch
            gx = torch.arange(k, device=x.device, dtype=x.dtype).view(1, k, 1) - half
            gy = torch.arange(k, device=x.device, dtype=x.dtype).view(k, 1, 1) - half
            lx = t * math.cos(angle)
            ly = t * math.sin(angle)
            d2 = (gx - lx.view(1, 1, k)) ** 2 + (gy - ly.view(1, 1, k)) ** 2
            kernel = torch.exp(-d2.min(dim=2).values * 2.0)
            kernel = kernel / kernel.sum().clamp_min(1e-6)
            weight = kernel.view(1, 1, k, k).expand(3, 1, k, k).contiguous()

            pad = k // 2
            out[sub_idx] = F.conv2d(
                F.pad(x[sub_idx], (pad, pad, pad, pad), mode="replicate"), weight, groups=3
            )
        return out

    def _gaussian_blur(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        idx = mask.nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            return x
        n_groups = min(3, idx.numel())
        perm = idx[torch.randperm(idx.numel(), device=x.device)]
        chunks = torch.tensor_split(perm, n_groups)
        out = x.clone()
        for sub_idx in chunks:
            k = random.choice((3, 5, 7))
            pad = k // 2
            weight = self._get_gauss_kernel(k, x.device, x.dtype)
            out[sub_idx] = F.conv2d(
                F.pad(x[sub_idx], (pad, pad, pad, pad), mode="replicate"), weight, groups=3
            )
        return out

    def _low_res(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        idx = mask.nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            return x
        _, _, h, w = x.shape
        min_s, max_s = self._get("low_res_scale", (0.22, 0.70))
        n_groups = min(4, idx.numel())
        perm = idx[torch.randperm(idx.numel(), device=x.device)]
        chunks = torch.tensor_split(perm, n_groups)
        out = x.clone()
        for sub_idx in chunks:
            scale = random.uniform(float(min_s), float(max_s))
            nh = max(10, int(round(h * scale)))
            nw = max(24, int(round(w * scale)))
            down_mode = random.choice(("area", "bilinear", "nearest"))
            up_mode = random.choice(("bilinear", "bicubic", "nearest"))
            sub = x[sub_idx]
            small = (
                F.interpolate(sub, size=(nh, nw), mode=down_mode, align_corners=False)
                if down_mode == "bilinear"
                else F.interpolate(sub, size=(nh, nw), mode=down_mode)
            )
            out[sub_idx] = (
                F.interpolate(small, size=(h, w), mode=up_mode, align_corners=False)
                if up_mode in ("bilinear", "bicubic")
                else F.interpolate(small, size=(h, w), mode=up_mode)
            )
        return out

    @staticmethod
    def _illumination_glare(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        idx = mask.nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            return x
        b = idx.numel()
        _, _, h, w = x.shape
        device, dtype = x.device, x.dtype
        sub = x[idx]
        mean_v = sub.mean(dim=(1, 2, 3), keepdim=True)  # (b, 1, 1, 1)

        # 3-way vectorized illumination degradation: night darkening / shadow ramp / adaptive glare
        r = torch.rand((b, 1, 1, 1), device=device, dtype=dtype)
        use_dark = (r < 0.35) | ((r >= 0.70) & (mean_v > 0.61))
        use_shadow = (r >= 0.35) & (r < 0.70)

        gamma = 1.1 + torch.rand((b, 1, 1, 1), device=device, dtype=dtype) * 0.6
        dark_gain = 0.38 + torch.rand((b, 1, 1, 1), device=device, dtype=dtype) * 0.34
        darkened = torch.pow(sub.clamp_min(1e-4), gamma) * dark_gain

        angles = torch.rand((b, 1, 1, 1), device=device, dtype=dtype) * (2.0 * math.pi)
        xs = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype).view(1, 1, 1, w)
        ys = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype).view(1, 1, h, 1)
        proj = torch.cos(angles) * xs + torch.sin(angles) * ys
        strength = 0.25 + torch.rand((b, 1, 1, 1), device=device, dtype=dtype) * 0.40
        max_gain = torch.where(mean_v > 0.61, 1.05, 1.45)
        gain = torch.clamp(1.0 + strength * proj, min=torch.tensor(0.30, device=device, dtype=dtype), max=max_gain)
        shadowed = sub * gain

        cx = (0.1 + torch.rand((b, 1, 1, 1), device=device, dtype=dtype) * 0.8) * w
        cy = (0.15 + torch.rand((b, 1, 1, 1), device=device, dtype=dtype) * 0.7) * h
        sx = (0.10 + torch.rand((b, 1, 1, 1), device=device, dtype=dtype) * 0.15) * w
        sy = (0.18 + torch.rand((b, 1, 1, 1), device=device, dtype=dtype) * 0.24) * h
        px = torch.arange(w, device=device, dtype=dtype).view(1, 1, 1, w)
        py = torch.arange(h, device=device, dtype=dtype).view(1, 1, h, 1)
        spot = torch.exp(-0.5 * (((px - cx) / sx) ** 2 + ((py - cy) / sy) ** 2))
        max_add = torch.clamp((0.92 - mean_v) * 0.9, min=0.10, max=0.45)
        intensity = max_add * (0.45 + torch.rand((b, 1, 1, 1), device=device, dtype=dtype) * 0.55)
        glared = sub + intensity * spot

        modified = torch.where(use_dark, darkened, torch.where(use_shadow, shadowed, glared))

        out = x.clone()
        out[idx] = modified
        return out

    @staticmethod
    def _cutout(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        idx = mask.nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            return x
        _, _, h, w = x.shape
        max_cw = max(5, min(10, w // 16))
        max_ch = max(5, min(9, h // 5))
        out = x.clone()
        for sample_i in idx.tolist():
            n_patches = random.randint(1, 2)
            for _ in range(n_patches):
                cw = random.randint(4, max_cw)
                ch = random.randint(4, max_ch)
                cx = random.randint(0, max(0, w - cw))
                cy = random.randint(0, max(0, h - ch))
                r = random.random()
                if r < 0.35:
                    fill = random.uniform(0.05, 0.35)  # dirt / rivet / dark smudge
                elif r < 0.70:
                    fill = random.uniform(0.35, 0.65)  # mid-tone occlusion
                else:
                    fill = random.uniform(0.85, 1.00)  # local specular glare washout
                out[sample_i, :, cy : cy + ch, cx : cx + cw] = fill
        return out

    @staticmethod
    def _jpeg_artifacts(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        idx = mask.nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            return x
        _, _, h, w = x.shape
        block = random.choice((4, 8))
        levels = random.choice((16.0, 24.0, 32.0))
        blend = random.uniform(0.35, 0.70)
        sub = x[idx]
        pooled = F.avg_pool2d(sub, kernel_size=block, stride=block)
        blocked = F.interpolate(pooled, size=(h, w), mode="nearest")
        quantized = torch.round(blocked * levels) / levels
        out = x.clone()
        out[idx] = sub * (1.0 - blend) + quantized * blend
        return out

    @torch.no_grad()
    def __call__(self, images: torch.Tensor, heavy_enabled: bool = True) -> torch.Tensor:
        if self.cfg is None or images.numel() == 0:
            return images

        is_cl = images.is_contiguous(memory_format=torch.channels_last)
        x = images.float().add(1.0).mul_(0.5)
        b, _, h, w = x.shape
        device, dtype = x.device, x.dtype

        # Mild photometric jitter (saturation + slight channel tint + contrast/brightness)
        hsv_p = float(self._get("hsv_prob", 0.60))
        if hsv_p > 0.0:
            m = torch.rand((b, 1, 1, 1), device=device) < hsv_p
            if m.any():
                luma = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
                sat = 0.72 + torch.rand((b, 1, 1, 1), device=device, dtype=dtype) * 0.56
                tint = 0.93 + torch.rand((b, 3, 1, 1), device=device, dtype=dtype) * 0.14
                jittered = (luma + sat * (x - luma)) * tint
                x = torch.where(m, jittered, x)

        con_p = float(self._get("contrast_prob", 0.35))
        if con_p > 0.0:
            m = torch.rand((b, 1, 1, 1), device=device) < con_p
            if m.any():
                alpha = 0.75 + torch.rand((b, 1, 1, 1), device=device, dtype=dtype) * 0.50
                beta = (torch.rand((b, 1, 1, 1), device=device, dtype=dtype) * 2.0 - 1.0) * (22.0 / 255.0)
                x = torch.where(m, x * alpha + beta, x)

        if heavy_enabled:
            mb_p = float(self._get("motion_blur_prob", 0.25))
            gb_p = float(self._get("gaussian_blur_prob", 0.15))
            mb_mask = torch.rand(b, device=device) < mb_p
            gb_mask = (~mb_mask) & (torch.rand(b, device=device) < gb_p)
            x = self._motion_blur(x, mb_mask)
            x = self._gaussian_blur(x, gb_mask)

            lr_p = float(self._get("low_res_prob", 0.20))
            if lr_p > 0.0:
                x = self._low_res(x, torch.rand(b, device=device) < lr_p)

            ill_p = float(self._get("illumination_prob", 0.30))
            if ill_p > 0.0:
                x = self._illumination_glare(x, torch.rand(b, device=device) < ill_p)

            noise_p = float(self._get("noise_prob", 0.20))
            if noise_p > 0.0:
                m = torch.rand((b, 1, 1, 1), device=device) < noise_p
                if m.any():
                    min_sig, max_sig = self._get("noise_sigma", (3.0, 14.0))
                    sig = (float(min_sig) + torch.rand((b, 1, 1, 1), device=device, dtype=dtype) * (float(max_sig) - float(min_sig))) / 255.0
                    x = x + torch.where(m, torch.randn_like(x) * sig, 0.0)

            jpeg_p = float(self._get("jpeg_prob", 0.15))
            if jpeg_p > 0.0:
                x = self._jpeg_artifacts(x, torch.rand(b, device=device) < jpeg_p)

            cut_p = float(self._get("cutout_prob", 0.20))
            if cut_p > 0.0:
                x = self._cutout(x, torch.rand(b, device=device) < cut_p)

        out = x.clamp_(0.0, 1.0).mul_(2.0).sub_(1.0)
        return out.contiguous(memory_format=torch.channels_last) if is_cl else out
