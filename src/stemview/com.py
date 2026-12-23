"""Centre of mass (CoM) of the diffraction pattern: vector maps, their integral (iCoM) and divergence (dCoM), and the
rotation between detector and scan.

Reading the data is three virtual images in one pass (weights 1, y, x inside a region, normally a little more than the
bright-field disk); a `Com` keeps them, and every map is derived from there without touching the data again:

    c = ds.com()                                    # Dataset.com: the sums, from memory, the disk cache or the data
    imgs, info = c.maps(ComRequest(maps=("x", "y", "icom")))

Conventions. A shift (cx, cy) is in detector px from calib.centre, x along columns, y along rows (down). In scan axes it
is R(rotation) . F . (cx, cy): F negates cy if `flip`, R turns by `rotation_deg` from x towards y (clockwise on the
screen). For a thin object the shift in 1/nm is the gradient of the phase / 2 pi, so iCoM is that phase in rad when
detector, voltage and scan step are calibrated. Empty frames are NaN in every map.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np
from scipy import fft, ndimage

from .detectors import describe, detector_weight, normalize_detector

REGION = 1.3                            # radius of the default region / radius of the bright-field disk
MAPS = {                                # name, colormap, symmetric about 0
    "x": ("CoM x", "RdBu_r", True), "y": ("CoM y", "RdBu_r", True), "magnitude": ("|CoM|", "viridis", False),
    "direction": ("CoM direction", "hue", False), "icom": ("iCoM", "gray", False), "dcom": ("dCoM", "RdBu_r", True),
}
NM = {"pm": 1e-3, "A": 0.1, "Å": 0.1, "nm": 1.0, "um": 1e3, "µm": 1e3, "μm": 1e3}


@dataclass(frozen=True)
class ComRequest:
    maps: tuple = ("x", "y")
    region: dict | None = None          # detector description; None: REGION x the bright-field disk
    pose: int = 0                       # poses differ in centre and descan, so they are never summed
    rotation_deg: float | str | None = None     # None: calib.rotation_deg; "auto": from the data (rotation and flip)
    flip: bool | None = None            # None: calib.flip
    descan: bool = True                 # subtract the best plane (beam drift over the scan); iCoM always does
    highpass: float = 0.0               # iCoM: damp structures larger than this many scan px (0: off)


def com_request(req, ds) -> ComRequest:
    """The checked request of a JSON object with the fields of ComRequest (docs/protocol-v1.md)."""
    if not isinstance(req, dict) or req.keys() - ComRequest.__dataclass_fields__.keys():
        raise ValueError(f"com must be an object with some of {', '.join(ComRequest.__dataclass_fields__)}, got {req!r}")
    r = ComRequest(**{k: v for k, v in req.items() if v is not None})
    names = [r.maps] if isinstance(r.maps, str) else list(r.maps) if isinstance(r.maps, (list, tuple)) else []
    if not names or len(names) > len(MAPS) or any(not isinstance(m, str) or m not in MAPS for m in names):
        raise ValueError(f"com maps must be one or more of {', '.join(MAPS)}, got {r.maps!r}")

    def number(v):
        return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)
    if not (r.rotation_deg in (None, "auto") or number(r.rotation_deg)):
        raise ValueError(f"com rotation_deg must be a number or \"auto\", got {r.rotation_deg!r}")
    if not number(r.highpass) or r.highpass < 0:
        raise ValueError(f"com highpass must be a length in scan px, got {r.highpass!r}")
    if not isinstance(r.descan, bool) or not isinstance(r.flip, (bool, type(None))):
        raise ValueError("com descan and flip must be true or false")
    if isinstance(r.pose, bool) or not isinstance(r.pose, int) or not 0 <= r.pose < ds.n_poses:
        raise ValueError(f"no pose {r.pose!r} (the dataset has {ds.n_poses}: 0..{ds.n_poses - 1})")
    return replace(r, maps=tuple(names), region=None if r.region is None else normalize_detector(r.region, ds))


# --------------------------------------------------------------------------- vector fields: (2, ny, nx) = (x, y)
def subtract_plane(v):
    """v minus the least-squares plane of each component over the finite pixels."""
    ny, nx = v.shape[1:]
    y, x = np.arange(ny)[:, None] - (ny - 1) / 2, np.arange(nx) - (nx - 1) / 2
    basis = np.stack([np.ones((ny, nx)), np.broadcast_to(y, (ny, nx)), np.broadcast_to(x, (ny, nx))])
    ok = np.isfinite(v).all(0)
    A = basis[:, ok]
    if not A.size:
        return v
    coef = np.linalg.pinv(A @ A.T) @ (A @ v[:, ok].T)                   # pinv: a scan of one row has no slope in y
    return v - np.tensordot(coef.T, basis, 1)


def to_scan(v, rotation_deg, flip):
    """Detector axes -> scan axes (see the module text)."""
    cx, cy = v[0], -v[1] if flip else v[1]
    c, s = math.cos(math.radians(rotation_deg)), math.sin(math.radians(rotation_deg))
    return np.stack([c * cx - s * cy, s * cx + c * cy])


def _gradient(a, axis):
    return np.gradient(a, axis=axis) if a.shape[axis] > 1 else np.zeros_like(a)


def divergence(v):
    return _gradient(v[0], 1) + _gradient(v[1], 0)


def fit_rotation(v) -> dict:
    """The rotation (and flip) that makes the field (its mean curl and divergence aside: drift) curl-free, as the gradient of a potential is: closed form, for both
    flips. `quality`: 1 = no curl is left, 0 = no angle is better than another (noise). The sign of the potential is
    not known from this: rotation_deg + 180 is as good."""
    out = []
    for flip in (False, True):
        cx, cy = v[0], -v[1] if flip else v[1]
        curl = _gradient(cy, 1) - _gradient(cx, 0)
        div = _gradient(cx, 1) + _gradient(cy, 0)
        ok = np.isfinite(curl) & np.isfinite(div)
        n = int(ok.sum())
        c, d = (a[ok] - a[ok].mean() if n else a[ok] for a in (curl, div))
        cc, dd, cd = float(c @ c), float(d @ d), float(c @ d)
        quality = math.hypot(dd - cc, 2 * cd) / (cc + dd) if cc + dd > 0 else 0.0
        angle = math.degrees(math.atan2(-2 * cd, dd - cc)) / 2              # minimum of |cos t curl + sin t div|^2
        out.append(dict(flip=flip, rotation_deg=round(angle, 2), quality=round(quality, 3)))
    best, other = sorted(out, key=lambda f: -f["quality"])
    if best["quality"] < max(0.2, 8 / math.sqrt(n) if n else 1):
        return dict(ok=False, reason="no angle makes the field curl-free (too noisy or too little structure)", candidates=out)
    same = other["quality"] > 0.8 * best["quality"]                         # e.g. lamellae: one direction only
    pick = out[0] if same else best
    return dict(ok=True, rotation_deg=pick["rotation_deg"], flip=None if same else pick["flip"],
                quality=pick["quality"], candidates=out)


def integrate(v, highpass=0.0):
    """The potential whose gradient (per px) is closest to v, mean 0; NaN counts as no gradient and stays NaN. Solved in
    a cosine series: no wrap-around between opposite edges. `highpass`: period in px that is damped to a half."""
    ny, nx = v.shape[1:]
    ok = np.isfinite(v).all(0)
    vx, vy = np.where(ok, v, 0.0)
    ky, kx = (np.pi * np.arange(n) / n for n in (ny, nx))

    def sine(a, axis):                                      # DST-II starts at frequency 1: shift it to the cosine's index
        s = np.roll(fft.dst(a, 2, axis=axis, workers=-1), 1, axis)
        s[(slice(None),) * axis + (0,)] = 0
        return s
    k2 = ky[:, None] ** 2 + kx ** 2
    k2[0, 0] = 1
    a = -(kx * sine(fft.dct(vx, 2, axis=0, workers=-1), 1) + ky[:, None] * sine(fft.dct(vy, 2, axis=1, workers=-1), 0)) / k2
    a[0, 0] = 0
    if highpass > 0:
        a *= 1 - np.exp2(-k2 * (highpass / (2 * np.pi)) ** 2)
    return np.where(ok, fft.idctn(a, 2, workers=-1), np.nan)


def noise(a) -> float:
    """Standard deviation of the pixel-to-pixel noise in an image (robust; blind to smooth structure)."""
    if min(a.shape) < 3:
        return 0.0
    k = np.array([1.0, -2.0, 1.0])
    r = ndimage.correlate1d(ndimage.correlate1d(a, k, 0), k, 1)[1:-1, 1:-1] / 6
    r = r[np.isfinite(r)]
    return 1.4826 * float(np.median(np.abs(r))) if r.size else 0.0


# --------------------------------------------------------------------------- the maps of a dataset
def default_region(ds) -> tuple[dict, str]:
    """REGION x the bright-field disk; without a disk the whole detector. Second value: how to call it."""
    fit = ds.overview().fit
    if fit["ok"]:
        (cy, cx), r = fit["centre"], round(REGION * fit["radius"], 1)
        return dict(kind="disk", cy=cy, cx=cx, r1=r), f"r < {r:g} px ({REGION} x bright-field disk)"
    return dict(kind="rect", y0=0, y1=ds.sig_shape[0], x0=0, x1=ds.sig_shape[1]), "whole detector"


def com_weights(ds, region) -> tuple[np.ndarray, dict]:
    """Weights 1, y, x (from the middle of the detector) inside the region, 0 on the bad pixels of the mean pattern;
    how many of those there are."""
    hot, dead = ds.overview().bad
    w = detector_weight(region, ds)
    n = dict(hot=int((w[hot] != 0).sum()), dead=int((w[dead] != 0).sum()))
    w[hot | dead] = 0
    sy, sx = ds.sig_shape
    return np.stack([w, w * (np.arange(sy, dtype=np.float32)[:, None] - (sy - 1) / 2),
                     w * (np.arange(sx, dtype=np.float32) - (sx - 1) / 2)]).astype(np.float32), n


@dataclass
class Com:
    """The sums (1, y, x) of one region and pose, and what is derived from them. `step`: of a preview's coarse grid."""
    ds: object
    sums: np.ndarray                    # (3, ny, nx)
    region: str                         # its name
    bad: dict                           # bad pixels left out: {"hot", "dead"}
    pose: int = 0
    step: int = 1

    @cached_property
    def shifts(self):
        """(x, y) from the middle of the detector, px; NaN for frames without intensity."""
        s = self.sums.astype(np.float64)
        n = np.where(s[0] > 0, s[0], np.nan)
        return np.stack([s[2] / n, s[1] / n])

    @cached_property
    def level(self):
        return subtract_plane(self.shifts)

    @cached_property
    def fit(self) -> dict:
        return fit_rotation(self.level)

    def maps(self, r: ComRequest) -> tuple[np.ndarray, dict]:
        """(K, ny, nx) float32 and {"names", "display" (per map: cmap, symmetric, unit, range or null), "com": what was
        done}."""
        cal, step = self.ds.calib, self.step
        auto = r.rotation_deg == "auto"
        rot, flip = (self.fit.get("rotation_deg"), self.fit.get("flip")) if auto else (r.rotation_deg, r.flip)
        if rot is None and not auto:
            rot = cal.rotation_deg
        if flip is None:
            flip = r.flip if r.flip is not None else cal.flip
        if auto and self.fit["ok"]:
            rot = next(c["rotation_deg"] for c in self.fit["candidates"] if c["flip"] == bool(flip))
        sy, sx = self.ds.sig_shape
        origin = np.array([cal.centre[1] - (sx - 1) / 2, cal.centre[0] - (sy - 1) / 2])
        flat = to_scan(self.level, rot or 0, flip)
        v = flat if r.descan else to_scan(self.shifts - origin[:, None, None], rot or 0, flip)

        k, unit = (cal.mrad_per_px, "mrad") if cal.mrad_per_px else (1.0, "px")
        nm = cal.scan_step * NM.get(cal.scan_unit, 0)
        per, length = (cal.scan_step, cal.scan_unit) if cal.scan_step else (1.0, "scan px")
        tag = "rotation not calibrated" if rot is None else f"rotation {rot:g}°" + (" flipped" if flip else "")
        note = [self.region] + ([f"pose {self.pose}"] if self.ds.n_poses > 1 else [])

        def one(name):
            """(image, unit, range, what its name says)"""
            if name == "x" or name == "y":
                return v["xy".index(name)] * k, unit, None, [tag]
            if name == "magnitude":
                return np.hypot(*v) * k, unit, None, []
            if name == "direction":
                a = np.degrees(np.arctan2(v[1], v[0]))
                return np.where(np.hypot(*v) > math.hypot(noise(v[0]), noise(v[1])), a, np.nan), "°", [-180, 180], [tag]
            if name == "dcom":
                return divergence(v) * k / (per * step), f"{unit}/{length}", None, [tag]
            phase = 2 * np.pi * cal.inv_nm_per_px * nm
            f, u = (phase, "rad") if phase else (k * per, f"{unit}·{length}")
            return integrate(flat, r.highpass / step) * f * step, u, None, \
                [tag] + ([f"high-pass {r.highpass:g} px"] if r.highpass else [])
        done = [one(m) for m in r.maps]
        return np.stack([d[0] for d in done]).astype(np.float32), dict(
            names=[", ".join([MAPS[m][0], *note, *d[3]]) for m, d in zip(r.maps, done)],
            display=[dict(cmap=MAPS[m][1], symmetric=MAPS[m][2], unit=d[1], range=d[2]) for m, d in zip(r.maps, done)],
            com=dict(maps=list(r.maps), region=self.region, pose=self.pose, rotation_deg=rot, flip=flip,
                     descan=r.descan, highpass=r.highpass, bad=self.bad, fit=self.fit if step == 1 else None))


def region_of(ds, r: ComRequest) -> tuple[dict, str]:
    return default_region(ds) if r.region is None else (r.region, describe(r.region, ds))
