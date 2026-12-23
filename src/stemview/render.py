"""Images without a browser: 2D arrays -> PNG (numpy + zlib only), for scripts and AI agents that look at results.

The colormaps are the client's (`config.CMAPS`), interpolated from a few anchor colours: good for looking, not for
reading values off the picture (use the .npy output for numbers). NaN / inf pixels are drawn in magenta.
"""
from __future__ import annotations

import json
import math
import struct
import zlib
from pathlib import Path

import numpy as np

SCALES = ("linear", "sqrt", "log")
NAN_RGB = (255, 0, 255)
_ANCHORS = {
    "gray": [(0, 0, 0), (255, 255, 255)],
    "viridis": [(68, 1, 84), (72, 40, 120), (62, 74, 137), (49, 104, 142), (38, 130, 142), (31, 158, 137),
                (53, 183, 121), (109, 205, 89), (180, 222, 44), (253, 231, 37)],
    "inferno": [(0, 0, 4), (27, 12, 65), (74, 12, 107), (120, 28, 109), (165, 44, 96), (207, 68, 70),
                (237, 105, 37), (251, 155, 6), (247, 209, 61), (252, 255, 164)],
    "magma": [(0, 0, 4), (24, 15, 61), (68, 15, 118), (114, 31, 129), (158, 47, 127), (205, 64, 113),
              (241, 96, 93), (253, 150, 104), (254, 202, 141), (252, 253, 191)],
    "RdBu_r": [(5, 48, 97), (33, 102, 172), (67, 147, 195), (146, 197, 222), (209, 229, 240), (247, 247, 247),
               (253, 219, 199), (244, 165, 130), (214, 96, 77), (178, 24, 43), (103, 0, 31)],
    "PiYG": [(142, 1, 82), (197, 27, 125), (222, 119, 174), (241, 182, 218), (253, 224, 239), (247, 247, 247),
             (230, 245, 208), (184, 225, 134), (127, 188, 65), (77, 146, 33), (39, 100, 25)],
    "hue": [(31, 185, 200), (78, 176, 228), (128, 163, 239), (170, 149, 231), (202, 138, 205), (222, 132, 168),
            (229, 134, 127), (221, 144, 89), (198, 158, 67), (162, 173, 81), (115, 184, 118), (61, 188, 160),
            (31, 185, 200)],     # cyclic, equal lightness: for angles
}
CMAPS = tuple(_ANCHORS)


def lut(cmap: str) -> np.ndarray:
    """(256, 3) uint8 lookup table of a colormap."""
    if cmap not in _ANCHORS:
        raise ValueError(f"unknown colormap {cmap!r} (available: {', '.join(CMAPS)})")
    a = np.array(_ANCHORS[cmap], float)
    t = np.linspace(0, len(a) - 1, 256)
    return np.stack([np.interp(t, np.arange(len(a)), a[:, c]) for c in range(3)], 1).round().astype(np.uint8)


def spectrum(a) -> np.ndarray:
    """|FFT| of a 2D map: float32 (n, n), n = 2^k >= both sides, so that a pixel is 1 / n per map pixel in both directions;
    zero frequency at [n / 2, n / 2]. Mean subtracted, Hann window; NaN counts as the mean."""
    a = np.asarray(a, np.float64)
    ok = np.isfinite(a)
    a = np.where(ok, a - (a[ok].mean() if ok.any() else 0), 0)
    wy, wx = (np.sin(np.pi * (np.arange(n) + 0.5) / n) ** 2 for n in a.shape)
    n = 2 ** math.ceil(math.log2(max(*a.shape, 2)))
    return np.abs(np.fft.fftshift(np.fft.fft2(a * wy[:, None] * wx, (n, n)))).astype(np.float32)


def auto_zoom(shape, target=256, most=64) -> int:
    """Integer factor that brings the shorter side of a small image to about `target` px (1 for large images)."""
    return int(np.clip(-(-target // max(min(shape), 1)), 1, most))


def to_rgb(a, cmap="gray", scale="linear", percentile=(0.5, 99.5), symmetric=False, zoom=None, limits=None):
    """2D array -> ((h, w, 3) uint8, what was done). `scale` is applied first (sqrt / log clip negatives to 0;
    log is log1p), then the contrast limits are the `percentile`s of the finite values (`symmetric`: about zero),
    or `limits` (lo, hi), which come with a linear scale.
    `zoom`: integer nearest-neighbour upscaling, None = auto_zoom."""
    a = np.asarray(a, np.float64)
    if a.ndim != 2:
        raise ValueError(f"an image must be 2D, got shape {a.shape}")
    if scale not in SCALES:
        raise ValueError(f"unknown scale {scale!r} (available: {', '.join(SCALES)})")
    if limits is not None:
        scale = "linear"                                                # fixed limits: an angle has no other scale
    if scale != "linear":
        a = np.sqrt(np.clip(a, 0, None)) if scale == "sqrt" else np.log1p(np.clip(a, 0, None))
    ok = np.isfinite(a)
    lo, hi = (float(v) for v in np.percentile(a[ok], percentile)) if ok.any() else (0.0, 1.0)
    if limits is not None:
        lo, hi = (float(v) for v in limits)
    elif symmetric:
        hi = max(abs(lo), abs(hi)); lo = -hi
    if hi <= lo:
        hi = lo + 1.0
    idx = np.clip((np.where(ok, a, lo) - lo) / (hi - lo) * 255, 0, 255).round().astype(np.uint8)
    rgb = lut(cmap)[idx]
    rgb[~ok] = NAN_RGB
    zoom = auto_zoom(a.shape) if zoom is None else max(int(zoom), 1)
    if zoom > 1:
        rgb = rgb.repeat(zoom, 0).repeat(zoom, 1)
    return rgb, dict(cmap=cmap, scale=scale, lo=lo, hi=hi, zoom=zoom, size=[rgb.shape[1], rgb.shape[0]])


def write_png(path, rgb: np.ndarray, meta: dict | None = None) -> None:
    """(h, w, 3) uint8 -> PNG. `meta` is stored as JSON in a tEXt chunk "stemview" (as the client's exports do:
    `json.loads(PIL.Image.open(f).text["stemview"])`)."""
    rgb = np.ascontiguousarray(rgb, np.uint8)
    h, w, _ = rgb.shape
    rows = np.concatenate([np.zeros((h, 1), np.uint8), rgb.reshape(h, w * 3)], 1)       # filter byte 0 per row

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    out = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    if meta is not None:
        out += chunk(b"tEXt", b"stemview\0" + json.dumps(meta, allow_nan=False).encode("ascii"))
    out += chunk(b"IDAT", zlib.compress(rows.tobytes(), 6)) + chunk(b"IEND", b"")
    Path(path).write_bytes(out)
