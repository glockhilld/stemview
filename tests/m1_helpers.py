"""Helpers for the M1 tests (synthetic raw_csr files of any detector size). Imported by test modules directly
(pytest puts tests/ on sys.path), so they do not depend on conftest.py."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def random_volume(rng, nav, sig, per_frame=40, vmax=6, empty=()):
    """(ny, nx, sy, sx) float32 volume of small integer counts; frames listed in `empty` stay empty."""
    ny, nx = nav
    n_sig = sig[0] * sig[1]
    vol = np.zeros((ny, nx, n_sig), np.float32)
    for y in range(ny):
        for x in range(nx):
            if (y, x) in empty:
                continue
            k = min(per_frame, n_sig)
            vol[y, x, rng.choice(n_sig, k, replace=False)] = rng.integers(1, vmax, k)
    return vol.reshape(ny, nx, *sig)


def write_raw_csr(root: Path, name: str, vol, *, short=False, indptr="<i8", indices="<u4", data="<u2",
                  relative=True, sig=None) -> Path:
    """Write `vol` (ny, nx, sy, sx) as raw_csr binaries + descriptor TOML; returns the TOML path."""
    root.mkdir(parents=True, exist_ok=True)
    ny, nx = vol.shape[:2]
    sig = tuple(sig or vol.shape[2:])
    flat = vol.reshape(ny * nx, -1)
    nz = [np.flatnonzero(f) for f in flat]
    ends = np.cumsum([len(i) for i in nz])
    ptr = ends if short else np.concatenate([[0], ends])
    idx = np.concatenate(nz) if nz else np.zeros(0)
    val = np.concatenate([f[i] for f, i in zip(flat, nz)]) if nz else np.zeros(0)
    files = {}
    for kind, arr, dt in (("indptr", ptr, indptr), ("indices", idx, indices), ("data", val, data)):
        p = root / f"{name}_{kind}.bin"
        p.write_bytes(np.asarray(arr).astype(dt).tobytes())
        files[kind] = (p.name if relative else str(p), dt)
    toml = root / f"{name}.toml"
    toml.write_text("\n".join(
        ["[params]", 'filetype = "raw_csr"', f"nav_shape = [{ny}, {nx}]", f"sig_shape = [{sig[0]}, {sig[1]}]", "",
         "[raw_csr]"] + [f"{k}_file = {json.dumps(f)}\n{k}_dtype = {json.dumps(dt)}" for k, (f, dt) in files.items()]
    ) + "\n")
    return toml


def shift_image(img, off):
    """Dense image (sy, sx) moved so that pixel p goes to p - off; pixels falling off are dropped (reference)."""
    oy, ox = int(off[0]), int(off[1])
    out = np.zeros_like(img)
    sy, sx = img.shape
    for y in range(sy):
        for x in range(sx):
            if 0 <= y - oy < sy and 0 <= x - ox < sx:
                out[y - oy, x - ox] = img[y, x]
    return out
