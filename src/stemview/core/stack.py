"""Stack: N readers (poses) of the same specimen area, aligned onto one grid and summed on the fly.

Grid position (gy, gx) is pose-k scan position (gy + y0 - dy_k, gx + x0 - dx_k): (y0, x0) is the grid origin in
pose-0 scan coordinates, (dy_k, dx_k) = scan_shifts[k] the integer real-space registration (np.roll shift that
aligns pose k with pose 0). Pose-k detector pixel p corresponds to pose-0 ("frame 0") detector pixel p - off_k,
off_k = dp_offsets[k] (integer DP-centre offset). A single acquisition is simply N = 1 with zero shifts.

dp() inpaints every pose in its own detector frame and then moves it to frame 0; virtual() moves the frame-0
weight into pose k's frame first and then makes it effective (see correction.py). Hence, with inpaint=True and
an inpainting operator W, virtual(m)[g] == sum(dp(g) * m) for every grid position g (up to float32 rounding).
Otherwise the two differ on the masked pixels: virtual() gives them weight 0, while dp() without W, or with
inpaint=False, shows their raw values.
"""
from __future__ import annotations

import time

import numpy as np

from ..readers.base import combine_frames
from .correction import Correction


def shift(img, oy, ox):
    """Move the last two axes so that pixel p lands on p - (oy, ox); pixels falling off are dropped.
    Returns `img` itself for a zero shift."""
    if oy == 0 and ox == 0:
        return img
    sy, sx = img.shape[-2:]
    out = np.zeros_like(img)
    if abs(oy) >= sy or abs(ox) >= sx:
        return out
    ys = slice(max(oy, 0), sy + min(oy, 0)); yd = slice(max(-oy, 0), sy + min(-oy, 0))
    xs = slice(max(ox, 0), sx + min(ox, 0)); xd = slice(max(-ox, 0), sx + min(-ox, 0))
    out[..., yd, xd] = img[..., ys, xs]
    return out


def _integers(a, what):
    """`a` as int, if every entry is an integer (shifts are whole pixels: 1.0 is fine, 1.5 an error)."""
    if a.dtype.kind in "iu":
        return a.astype(int)
    if a.dtype.kind != "f" or not np.isfinite(a).all() or not np.array_equal(a, np.round(a)):
        raise ValueError(f"{what} must be whole numbers (integer pixel shifts), got {a.tolist()}")
    return a.astype(int)


class Stack:
    def __init__(self, readers, scan_shifts=None, dp_offsets=None, grid=None, correction=None):
        if not readers:
            raise ValueError("a stack needs at least one reader")
        self.readers = list(readers)
        n = len(self.readers)
        self.sig_shape = tuple(int(v) for v in self.readers[0].sig_shape)
        for k, r in enumerate(self.readers[1:], 1):
            if tuple(r.sig_shape) != self.sig_shape:
                raise ValueError(f"pose {k} has detector shape {tuple(r.sig_shape)}, pose 0 has {self.sig_shape}; "
                                 "all poses must share one detector size")
        self.n_sig = self.sig_shape[0] * self.sig_shape[1]
        self.scan_shifts = self._pairs(scan_shifts, n, "scan_shifts")
        self.dp_offsets = self._pairs(dp_offsets, n, "dp_offsets")
        nav0 = self.readers[0].nav_shape
        self.grid = tuple(int(v) for v in _integers(np.asarray(grid if grid is not None
                                                               else (0, nav0[0], 0, nav0[1])), "grid").ravel())
        if len(self.grid) != 4 or self.grid[1] <= self.grid[0] or self.grid[3] <= self.grid[2]:
            raise ValueError(f"grid must be [y0, y1, x0, x1] with y1 > y0 and x1 > x0, got {list(self.grid)}")
        y0, y1, x0, x1 = self.grid
        self.shape = (y1 - y0, x1 - x0)
        self.correction = correction if correction is not None else Correction.identity(self.sig_shape)
        if self.correction.sig_shape != self.sig_shape:
            raise ValueError(f"correction is for a {self.correction.sig_shape} detector, data is {self.sig_shape}")

    @staticmethod
    def _pairs(v, n, what):
        a = np.zeros((n, 2), int) if v is None else np.asarray(v)
        if a.shape != (n, 2):
            raise ValueError(f"{what} needs one [dy, dx] pair per pose ({n}), got shape {a.shape}")
        return _integers(a, what)

    @property
    def n_poses(self):
        return len(self.readers)

    def pose_rect(self, k, gy0, gy1, gx0, gx1):
        """Grid rectangle -> pose-k scan rectangle (may extend outside pose k's scan)."""
        dy, dx = (int(v) for v in self.scan_shifts[k])
        y0, x0 = self.grid[0], self.grid[2]
        return gy0 + y0 - dy, gy1 + y0 - dy, gx0 + x0 - dx, gx1 + x0 - dx

    def to_frame0(self, img, k):
        """Pose-k detector image(s) (..., sy, sx) -> frame 0."""
        return shift(img, int(self.dp_offsets[k][0]), int(self.dp_offsets[k][1]))

    def to_pose(self, img, k):
        """Frame-0 detector image(s) (..., sy, sx) -> pose-k frame: out[p] = img[p - off_k]."""
        return shift(img, -int(self.dp_offsets[k][0]), -int(self.dp_offsets[k][1]))

    def aligned_sum(self, images, inpaint=True):
        """Sum of per-pose detector images (each in its own frame), corrected and moved to frame 0 (float64)."""
        def corrected(im):
            flat = np.array(im, np.float64).ravel()                      # a copy: inpainting works in place
            return (self.correction.inpaint(flat) if inpaint else flat).reshape(self.sig_shape)
        return sum(self.to_frame0(corrected(im), k) for k, im in enumerate(images))

    def dp(self, gy0, gy1, gx0, gx1, poses=None, inpaint=True):
        """Sum over the grid rectangle and the poses of corrected, frame-0 aligned frames: (float32 (sy, sx), n)."""
        return self._combine(lambda k: self.readers[k].sum_frames(*self.pose_rect(k, gy0, gy1, gx0, gx1)), poses, inpaint)

    def dp_where(self, pick, gy0=0, gx0=0, poses=None, inpaint=True, op="sum"):
        """dp() over the grid positions marked in `pick`, a bool array with its corner at (gy0, gx0). op="max": pixel by
        pixel the largest value in any single frame, raw (no inpainting), poses aligned."""
        def frames(k):
            y0, _, x0, _ = self.pose_rect(k, gy0, gy0, gx0, gx0)
            return combine_frames(self.readers[k], pick, y0, x0, op)
        if op == "sum":
            return self._combine(frames, poses, inpaint)
        top, seen, n = np.full(self.sig_shape, np.nan), np.zeros(self.sig_shape, bool), 0
        for k in range(self.n_poses) if poses is None else poses:
            acc, nk = frames(k)
            if nk:
                on = self.to_frame0(np.ones(self.sig_shape, bool), k)            # where this pose has pixels at all
                top = np.fmax(top, np.where(on, self.to_frame0(acc.reshape(self.sig_shape), k), np.nan))
                seen |= on; n += nk
        return np.where(seen, top, 0).astype(np.float32), n

    def _combine(self, frames, poses, inpaint):
        out = np.zeros(self.sig_shape, np.float64); n = 0
        for k in range(self.n_poses) if poses is None else poses:
            acc, nk = frames(k)
            if nk == 0:
                continue
            if inpaint:
                acc = self.correction.inpaint(acc)
            out += self.to_frame0(acc.reshape(self.sig_shape), k); n += nk
        return out.astype(np.float32), n

    def pose_sums(self):
        """Per pose the sum of its frames on the grid, raw and in its own detector frame: ((P, n_sig) float64, n).
        aligned_sum() of it is dp() of the whole grid."""
        got = [r.sum_frames(*self.pose_rect(k, 0, self.shape[0], 0, self.shape[1])) for k, r in enumerate(self.readers)]
        return np.stack([a for a, _ in got]), sum(m for _, m in got)

    def sampled_sum(self, most=1024, seconds=2.0):
        """pose_sums() over up to `most` evenly spaced grid positions instead of all. Stops after
        `seconds` (compressed data can be slow); the positions are taken in a fixed random order."""
        ny, nx = self.shape
        rows = int(np.clip(round(np.sqrt(most * ny / nx)), 1, ny))
        cols = min(nx, max(1, most // rows))
        rows = min(ny, max(1, most // cols))                    # a narrow scan: use what the short axis left over
        pos = [(int((i + 0.5) * ny / rows), int((j + 0.5) * nx / cols)) for i in range(rows) for j in range(cols)]
        acc, n, t0 = np.zeros((self.n_poses, self.n_sig)), 0, time.perf_counter()
        for i in np.random.default_rng(0).permutation(len(pos)):
            y, x = pos[i]
            for k, r in enumerate(self.readers):
                a, m = r.sum_frames(*self.pose_rect(k, y, y + 1, x, x + 1))
                acc[k] += a; n += m
            if time.perf_counter() - t0 > seconds:
                break
        return acc, n

    def pose_weights(self, weights, inpaint=True, drop=None):
        """Frame-0 detector weights (K, n_sig) -> per pose the float32 effective weights in that pose's frame. `drop`: bool
        (sy, sx), detector pixels that must not count at all, not even in inpainted neighbours."""
        w = np.asarray(weights).reshape(-1, *self.sig_shape)
        done, out = {}, []
        for k in range(self.n_poses):
            off = tuple(int(v) for v in self.dp_offsets[k])
            if off not in done:                                  # poses with equal offsets share their weights
                eff = self.correction.effective_weights(self.to_pose(w, k), inpaint)
                if drop is not None:
                    eff[:, np.ravel(drop)] = 0
                done[off] = np.ascontiguousarray(eff, np.float32)
            out.append(done[off])
        return out

    @property
    def can_step(self):
        """Can preview() be computed (every reader takes a `step`)?"""
        return all(getattr(r, "can_step", False) for r in self.readers)

    def preview(self, weights, inpaint=True, step=1, poses=None, drop=None):
        """virtual() at every `step`-th grid row and column only: (K, ceil(ny / step), ceil(nx / step)) float32."""
        if not self.can_step:
            raise ValueError("this dataset has no live previews (chunked or compressed data)")
        wk = self.pose_weights(weights, inpaint, drop)
        ny, nx = self.shape
        img = np.zeros((len(wk[0]), -(-ny // step), -(-nx // step)), np.float32)
        for k in range(self.n_poses) if poses is None else poses:
            self.readers[k].virtual_rows(wk[k], *self.pose_rect(k, 0, ny, 0, nx), img, step=step)
        return img

    def virtual(self, weights, inpaint=True, block=16, cancel=None, progress=None, poses=None, drop=None):
        """K virtual images (K, ny, nx) float32 of frame-0 weights (K, n_sig), computed in blocks of grid rows.
        After every block: cancel() -> True aborts (returns None), then progress(img, done_rows)."""
        wk = self.pose_weights(weights, inpaint, drop)
        K = len(wk[0]); ny, nx = self.shape
        img = np.zeros((K, ny, nx), np.float32)
        for g0 in range(0, ny, block):
            g1 = min(g0 + block, ny)
            for k in range(self.n_poses) if poses is None else poses:
                part = np.zeros((K, g1 - g0, nx), np.float32)
                self.readers[k].virtual_rows(wk[k], *self.pose_rect(k, g0, g1, 0, nx), part)
                img[:, g0:g1] += part
            if cancel is not None and cancel():
                return None
            if progress is not None:
                progress(img, g1)
        return img
