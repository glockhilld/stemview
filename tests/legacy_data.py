# FROZEN COPY of src/stemview/data.py before the M1 refactor (main @ cda919a), test-only: the M1 equivalence
# tests (test_m1_equivalence.py) compare the refactored implementation against it. Do not edit.
"""Dataset access for stemview: sparse (raw_csr) 4D-STEM data, single pose or DP-aligned multi-pose sum.

A dataset is a *grid* of scan positions (gy, gx). For each pose k the grid maps to pose-k scan coordinates
    (gy - dy_k, gx + gx0 - dx_k)          (dy_k, dx_k) = roll_to_ref scan shift, gx0 = grid column offset
and pose-k detector pixel (py, px) maps to the pose-0 detector frame at (py - oy_k, px - ox_k)
(oy_k, ox_k) = integer DP-centre offset. A single pose is the special case of one pose with zero shifts.

Dead/masked pixels are Laplacian-inpainted with a linear operator W (inpainted[mask] = W @ dp). Because the
inpainting is linear, a virtual detector weight m becomes  m_eff = m * valid + W.T @ m[mask]  and the
virtual image of inpainted data is computed on the raw CSR in one pass.
"""
from __future__ import annotations

import threading
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numba
import numpy as np
import scipy.sparse as sp

SIG = 512
NPIX = SIG * SIG


def open_csr(toml_path):
    cfg = tomllib.loads(Path(toml_path).read_text())
    nav = tuple(cfg["params"]["nav_shape"]); sig = tuple(cfg["params"]["sig_shape"])
    r = dict(cfg["raw_csr"])
    for key in ("indptr_file", "indices_file", "data_file"):
        if not Path(r[key]).is_absolute():
            r[key] = str(Path(toml_path).parent / r[key])
    ptr = np.asarray(np.memmap(r["indptr_file"], dtype=r["indptr_dtype"], mode="r")).astype(np.int64)
    idx = np.memmap(r["indices_file"], dtype=r["indices_dtype"], mode="r")
    val = np.memmap(r["data_file"], dtype=r["data_dtype"], mode="r")
    n = nav[0] * nav[1]
    if len(ptr) == n:                      # short row pointer holds per-row END offsets
        ptr = np.concatenate([[0], ptr])
    assert len(ptr) == n + 1 and ptr[-1] == len(val), toml_path
    assert tuple(sig) == (SIG, SIG)
    return nav, ptr, idx, val


@dataclass
class Layer:
    name: str
    group: str
    getter: object                 # callable -> 2D float32 array on the grid
    cmap: str = "gray"
    symmetric: bool = False
    unit: str = ""
    _cache: np.ndarray | None = field(default=None, repr=False)

    def array(self):
        if self._cache is None:
            self._cache = np.ascontiguousarray(self.getter(), dtype=np.float32)
        return self._cache


class Dataset:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.id = cfg["id"]; self.name = cfg.get("name", self.id)
        self.poses = []
        for t in cfg["poses"]:
            nav, ptr, idx, val = open_csr(t)
            self.poses.append(dict(nav=nav, ptr=ptr, idx=idx, val=val))
        n = len(self.poses)
        self.scan_shift = np.array(cfg.get("scan_shifts", [[0, 0]] * n), int)
        self.dp_off = np.array(cfg.get("dp_offsets", [[0, 0]] * n), int)
        nav0 = self.poses[0]["nav"]
        self.y0, self.y1, self.x0, self.x1 = cfg.get("grid", [0, nav0[0], 0, nav0[1]])
        self.shape = (self.y1 - self.y0, self.x1 - self.x0)
        self.mrad_per_px = float(cfg.get("mrad_per_px", 0))
        pr = np.load(cfg["prep"])
        self.mask = pr["mask"].astype(bool); self.stop = pr["stop"].astype(bool)
        self.mask_idx = pr["mask_idx"] if "mask_idx" in pr.files else np.flatnonzero(self.mask.ravel())
        self.centre = np.load(cfg.get("centre_from", cfg["prep"]))["centre"].astype(float)
        self.W = sp.load_npz(cfg["laplace"]).tocsr().astype(np.float32) if cfg.get("laplace") else None
        if self.W is not None:
            assert self.W.shape == (len(self.mask_idx), NPIX), (self.W.shape, len(self.mask_idx))
        self.pacbed = None                                  # inpainted, frame-0 PACBED
        if cfg.get("pose_pacbeds"):                         # per-pose sums: inpaint each, then align (no cross residue)
            self.pacbed = sum(self._to_frame0(self._inpaint(np.load(f)["pacbed_sum"].astype(np.float64).ravel()), k)
                              for k, f in enumerate(cfg["pose_pacbeds"])).astype(np.float32)
        elif cfg.get("pacbed"):
            self.pacbed = self._inpaint(np.load(cfg["pacbed"])["pacbed_sum"].astype(np.float64).ravel()) \
                .reshape(SIG, SIG).astype(np.float32)
        self.spot_r = float(cfg.get("spot_r", 7)); self.annulus = list(cfg.get("annulus", [9, 12]))
        # spot fit + strain results (optional)
        self.spotfit = np.load(cfg["spotfit"], mmap_mode="r") if cfg.get("spotfit") else None
        self.strain = dict(np.load(cfg["strain"])) if cfg.get("strain") else None
        self.layers: dict[str, Layer] = {}
        self._build_layers()
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ layers
    def _build_layers(self):
        st = self.strain
        if st is not None:
            for k, lab in (("exx", "εxx"), ("eyy", "εyy"), ("exy", "εxy"), ("rot", "rotation")):
                self.layers[k] = Layer(lab, "strain", (lambda k=k: st[k] * 100), "RdBu_r", True, "%")
            for k in ("sig_exx", "sig_eyy"):
                if k in st:
                    self.layers[k] = Layer(f"σ {k[4:]}", "strain", (lambda k=k: st[k] * 100), "viridis", False, "%")
            if "resid" in st:
                self.layers["resid"] = Layer("mean spot residual", "strain",
                                             lambda: np.nanmean(st["resid"], -1), "magma", False, "px")
        if self.spotfit is not None:
            K = self.spotfit.shape[1]
            for j in range(K):
                self.layers[f"spotN{j}"] = Layer(f"spot {j} net counts", "spots",
                                                 (lambda j=j: np.asarray(self.spotfit[:, j, 2]).reshape(self.shape)),
                                                 "inferno")
        for extra in self.cfg.get("layer", []):
            d = np.load(extra["file"])
            arr = d[extra["key"]]
            if "index" in extra:
                arr = arr[extra["index"]]
            self.layers[extra["id"]] = Layer(extra["name"], extra.get("group", "images"), (lambda a=arr: a),
                                             extra.get("cmap", "gray"), extra.get("symmetric", False),
                                             extra.get("unit", ""))

    def add_layer(self, key, layer):
        self.layers[key] = layer

    # ------------------------------------------------------------------ metadata
    def meta(self):
        st = self.strain
        spots = None
        if self.spotfit is not None:
            ref = np.load(self.cfg["spot_ref"]) if self.cfg.get("spot_ref") else None
            spots = dict(K=int(self.spotfit.shape[1]),
                         ref=None if ref is None else ref.tolist(),
                         use=None if st is None or "use" not in st else st["use"].tolist(),
                         p_ref=None if st is None else st["p_ref"].tolist())
        return dict(id=self.id, name=self.name, shape=self.shape, grid=[self.y0, self.y1, self.x0, self.x1],
                    sig=[SIG, SIG], n_poses=len(self.poses),
                    centre=self.centre.tolist(), mrad_per_px=self.mrad_per_px, spot_r=self.spot_r,
                    annulus=self.annulus, inpaint=self.W is not None, spots=spots,
                    layers=[dict(id=k, name=l.name, group=l.group, cmap=l.cmap, symmetric=l.symmetric, unit=l.unit)
                            for k, l in self.layers.items()])

    # ------------------------------------------------------------------ frames
    def _pose_rows(self, k, gy):
        """pose-k flat frame index of grid row gy, column 0 (may be out of range)."""
        dy, dx = self.scan_shift[k]
        nav = self.poses[k]["nav"]
        py = gy + self.y0 - dy
        return py, self.x0 - dx, nav

    def _frame(self, k, gy, gx):
        py, px0, nav = self._pose_rows(k, gy)
        px = gx + px0
        if not (0 <= py < nav[0] and 0 <= px < nav[1]):
            return None
        p = self.poses[k]; f = py * nav[1] + px
        lo, hi = p["ptr"][f], p["ptr"][f + 1]
        return np.asarray(p["idx"][lo:hi], np.int64), np.asarray(p["val"][lo:hi], np.float32)

    def _accumulate(self, k, gy0, gy1, gx0, gx1):
        """Sum of pose-k frames over a grid rectangle as a dense detector image (pose-k frame)."""
        acc = np.zeros(NPIX, np.float64); n = 0
        _, px0, nav = self._pose_rows(k, gy0)
        p = self.poses[k]
        for gy in range(gy0, gy1):
            py = gy + self.y0 - self.scan_shift[k][0]
            if not 0 <= py < nav[0]:
                continue
            a = max(gx0 + px0, 0); b = min(gx1 + px0, nav[1])
            if b <= a:
                continue
            lo, hi = p["ptr"][py * nav[1] + a], p["ptr"][py * nav[1] + b]
            acc += np.bincount(np.asarray(p["idx"][lo:hi]), weights=np.asarray(p["val"][lo:hi], np.float64),
                               minlength=NPIX)
            n += b - a
        return acc, n

    def _to_frame0(self, dense, k):
        img = dense.reshape(SIG, SIG)
        oy, ox = self.dp_off[k]
        if oy == 0 and ox == 0:
            return img
        out = np.zeros_like(img)
        ys = slice(max(oy, 0), SIG + min(oy, 0)); yd = slice(max(-oy, 0), SIG + min(-oy, 0))
        xs = slice(max(ox, 0), SIG + min(ox, 0)); xd = slice(max(-ox, 0), SIG + min(-ox, 0))
        out[yd, xd] = img[ys, xs]                 # pose-k pixel p -> frame-0 pixel p - off
        return out

    def _inpaint(self, dense):
        if self.W is not None:
            dense[self.mask_idx] = self.W @ dense
        return dense

    def dp(self, gy0, gy1, gx0, gx1, poses=None, inpaint=True):
        """Sum (over grid rect and poses) of inpainted, DP-aligned frames. Returns (512x512 float32, n_frames)."""
        poses = range(len(self.poses)) if poses is None else poses
        out = np.zeros((SIG, SIG), np.float64); n = 0
        for k in poses:
            acc, nk = self._accumulate(k, gy0, gy1, gx0, gx1)
            if nk == 0:
                continue
            if inpaint:
                acc = self._inpaint(acc)
            out += self._to_frame0(acc, k); n += nk
        return out.astype(np.float32), n

    # ------------------------------------------------------------------ spots / strain at one position
    def point_info(self, gy, gx):
        info = dict(y=gy, x=gx)
        st = self.strain
        if st is not None:
            vals = {k: float(st[k][gy, gx]) for k in ("exx", "eyy", "exy", "rot", "sig_exx", "sig_eyy") if k in st}
            info["strain"] = {k: (None if not np.isfinite(v) else v) for k, v in vals.items()}
            t = np.array([st["ty"][gy, gx], st["tx"][gy, gx]], float) if "ty" in st else np.zeros(2)
            info["descan"] = t.tolist()
            e = info["strain"]
            if e.get("exx") is not None:
                ry = np.array([-e["eyy"], -e["exy"] + e["rot"]]); rx = np.array([-e["exy"] - e["rot"], -e["exx"]])
                pred = st["p_ref"] + t + np.stack([st["g_ref"] @ ry, st["g_ref"] @ rx], -1)
                info["pred"] = pred.tolist()
            info["expected"] = (st["p_ref"] + t).tolist()
            if "resid" in st:
                r = st["resid"][gy, gx]
                info["resid"] = [None if not np.isfinite(v) else float(v) for v in r]
        if self.spotfit is not None:
            f = np.asarray(self.spotfit[gy * self.shape[1] + gx], float)
            info["fit"] = [[None if not np.isfinite(v) else float(v) for v in row] for row in f]
        return info

    # ------------------------------------------------------------------ virtual detector
    def effective_weight(self, weight, inpaint=True):
        w = weight.astype(np.float64).ravel().copy()
        if inpaint and self.W is not None:
            wm = w[self.mask_idx].copy(); w[self.mask_idx] = 0
            w += self.W.T @ wm
        else:
            w[self.mask_idx] = 0
        return w

    def virtual(self, weight, inpaint=True, block=16, cancel=None, progress=None):
        """weight: 512x512 detector weight in the frame-0 detector. Calls progress(img, done_rows) per block."""
        w0 = self.effective_weight(weight, inpaint).reshape(SIG, SIG)
        wk = []
        for k in range(len(self.poses)):                    # frame-0 weight seen from pose k: w_k[p] = w0[p - off]
            oy, ox = self.dp_off[k]
            w = np.zeros_like(w0)
            ys = slice(max(oy, 0), SIG + min(oy, 0)); yd = slice(max(-oy, 0), SIG + min(-oy, 0))
            xs = slice(max(ox, 0), SIG + min(ox, 0)); xd = slice(max(-ox, 0), SIG + min(-ox, 0))
            w[ys, xs] = w0[yd, xd]
            wk.append(np.ascontiguousarray(w.ravel(), np.float32))
        ny, nx = self.shape
        img = np.zeros(self.shape, np.float32)
        for g0 in range(0, ny, block):
            g1 = min(g0 + block, ny)
            for k, p in enumerate(self.poses):
                nav = p["nav"]; dy, dx = self.scan_shift[k]
                py = np.arange(g0, g1) + self.y0 - dy
                rows = np.where((py >= 0) & (py < nav[0]), py * nav[1], -1).astype(np.int64)
                part = np.zeros((g1 - g0, nx), np.float32)
                xs0 = self.x0 - dx
                _virtual_rows_bounded(p["ptr"], p["idx"], p["val"], rows, xs0, nx, nav[1], wk[k], part)
                img[g0:g1] += part
            if cancel is not None and cancel():
                return None
            if progress is not None:
                progress(img, g1)
        return img


@numba.njit(parallel=True, nogil=True, cache=True)
def _virtual_rows_bounded(ptr, idx, val, rows, x0, nx, ncols, weight, out):
    for i in numba.prange(len(rows)):
        r = rows[i]
        if r < 0:
            continue
        for j in range(nx):
            c = x0 + j
            if c < 0 or c >= ncols:
                continue
            f = r + c
            acc = 0.0
            for q in range(ptr[f], ptr[f + 1]):
                acc += weight[idx[q]] * val[q]
            out[i, j] = acc


def load_config(path):
    cfg = tomllib.loads(Path(path).read_text())
    return cfg.get("dataset", [])
