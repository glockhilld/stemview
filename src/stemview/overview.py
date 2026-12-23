"""The first look at a dataset: its mean diffraction pattern, the bright-field disk in it and detectors made from it.

    ov = ds.overview()                      # computed once per dataset, on first use
    ov.pattern, ov.frames                   # summed pattern; (frames used, frames in the scan), None if configured
    ov.fit                                  # {"ok": True, "centre": [cy, cx], "radius": R, ...} or {"ok": False, "reason"}
    ov.detectors                            # presets [{"name", "det"}]: BF, ABF, ADF, HAADF from the disk, total
    ov.bad                                  # (hot, dead): bool (sy, sx), single detector pixels that stand out

The fit is a suggestion: it never changes the calibration, and it says why when it has nothing to offer.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

WHOLE_BYTES = 1 << 30           # data up to this size is summed completely; of more, evenly spaced frames
RINGS = (("ABF", 0.5, 1.0), ("ADF", 1.1, 2.0), ("HAADF", 2.0, 4.0))     # radii / disk radius; 1.1: clear of its edge


@dataclass(frozen=True)
class Overview:
    pattern: np.ndarray                     # float32 (sy, sx), inpainted, frame 0
    frames: tuple[int, int] | None
    fit: dict
    detectors: list
    bad: tuple[np.ndarray, np.ndarray]


def make_overview(ds) -> Overview:
    masked = ds.mask | ds.stop
    if ds.pacbed is not None:
        pattern, frames = ds.pacbed, None
        raw = None if ds.stack.dp_offsets.any() else pattern            # else no pixel of it is one pixel of the detector
    else:
        total = ds.shape[0] * ds.shape[1] * ds.n_poses
        whole = sum(getattr(r, "nbytes", WHOLE_BYTES + 1) for r in ds.poses) <= WHOLE_BYTES
        sums, n = ds.stack.pose_sums() if whole else ds.stack.sampled_sum()
        pattern, frames = ds.stack.aligned_sum(sums).astype(np.float32), (int(n), int(total))
        raw = sums.sum(0).reshape(ds.sig_shape)                         # defects sit on the detector, whatever the pose
    fit = fit_disk(pattern, ds.given_centre, masked)
    none = np.zeros(ds.sig_shape, bool)
    return Overview(pattern, frames, fit, disk_detectors(fit, ds.sig_shape), (none, none) if raw is None else bad_pixels(raw, masked))


def bad_pixels(pattern, masked=None) -> tuple[np.ndarray, np.ndarray]:
    """(hot, dead) pixels of a mean pattern in detector coordinates: 5 x more / less than the second-highest / second-lowest
    neighbour (so that a pair of them is found too) and far outside the counting noise. A diffraction spot, however sharp,
    lights its direct neighbours as well and is not hot. Lines and larger clusters are left to `correction.mask`."""
    raw = np.nan_to_num(np.asarray(pattern, np.float64), posinf=0, neginf=0)
    good = np.ones(raw.shape, bool) if masked is None else ~masked
    img = np.clip(raw, 0, None)                                         # (a subtracted background leaves values < 0)

    def around(kind, rank):
        return ndimage.rank_filter(img, rank, footprint=kind, mode="mirror")
    ring, cross, far = np.ones((3, 3), bool), np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], bool), np.ones((5, 5), bool)
    ring[1, 1], far[1:4, 1:4] = False, False
    high, low, beside, beyond = around(ring, -2), around(ring, 1), around(cross, 0), around(far, 8)
    mean = ndimage.uniform_filter(img, 3)
    some = good & (mean > 0)
    if not (good & (img > 0)).any():
        return np.zeros(raw.shape, bool), np.zeros(raw.shape, bool)
    diff = (raw - ndimage.median_filter(raw, 3))[some]                  # variance = gain x mean: the size of one count
    gain = max(float(np.median(diff ** 2 / mean[some])) / 0.455, float(img[good & (img > 0)].min()))
    spot = beside > 3 * beyond + 6 * np.sqrt(gain * (beyond + gain))
    hot = (img > 5 * high + 10 * np.sqrt(gain * (high + gain))) & ~spot & good
    dead = (img < 0.2 * low) & (low - img > 6 * np.sqrt(gain * low)) & good
    return hot, dead


def disk_detectors(fit: dict, sig) -> list[dict]:
    """Detector presets: from the bright-field disk if there is one, and always the total intensity."""
    out = []
    if fit["ok"]:
        (cy, cx), r = fit["centre"], fit["radius"]
        edge = min(cy, cx, sig[0] - 1 - cy, sig[1] - 1 - cx) + 0.5          # largest full circle on the detector
        out.append(dict(name="BF", det=dict(kind="disk", cy=cy, cx=cx, r1=r)))
        for name, a, b in RINGS:
            r0, r1 = round(a * r, 1), round(min(b * r, edge), 1)
            if r1 - r0 >= 1:
                out.append(dict(name=name, det=dict(kind="ring", cy=cy, cx=cx, r0=r0, r1=r1)))
    return out + [dict(name="total", det=dict(kind="rect", y0=0, y1=int(sig[0]), x0=0, x1=int(sig[1])))]


def fit_disk(pattern, centre=None, masked=None) -> dict:
    """The bright-field disk of a mean pattern: centre (kept if given) and radius at half height.

    The disk is the connected region above the middle between its own level and the background around it. Its radius
    is measured twice, from the area and from the radial profile; the fit fails if they disagree (two overlapping
    disks, a wrong centre), if the edge is not sharp (a peak), or if masked pixels cover the disk."""
    def no(reason, **kw):
        return dict(ok=False, reason=reason, **kw)
    img = np.nan_to_num(np.asarray(pattern, np.float64), posinf=0, neginf=0)
    clean = ndimage.median_filter(img, 3)                                   # single hot pixels
    img = ndimage.gaussian_filter(clean, 1)                                 # counting noise
    sy, sx = img.shape
    seed = np.unravel_index(np.argmax(img), img.shape) if centre is None else \
        tuple(int(np.clip(round(c), 0, n - 1)) for c, n in zip(centre, img.shape))
    if not img[seed] > 0:
        return no("no intensity at calib.centre" if centre is not None else "the pattern is empty")
    level = img[seed] / 2
    for _ in range(4):
        lab, _n = ndimage.label(img > level)
        if not lab[seed]:
            return no("no disk around calib.centre" if centre is not None else "no disk found")
        disk = lab == lab[seed]
        ys, xs = np.nonzero(disk)
        cy, cx = (float(ys.mean()), float(xs.mean())) if centre is None else (float(centre[0]), float(centre[1]))
        r = np.hypot(np.arange(sy)[:, None] - cy, np.arange(sx) - cx)
        area = float(np.sqrt(len(ys) / np.pi))
        around = img[(r > 1.5 * area + 1) & (r < 2.5 * area + 2)]
        top, bottom = float(np.median(img[disk])), float(np.median(around)) if around.size else 0.0
        level = (top + bottom) / 2
    if ys.min() == 0 or xs.min() == 0 or ys.max() == sy - 1 or xs.max() == sx - 1:
        return no("the bright region reaches the edge of the detector")
    if area < 1.5:
        return no("a sharp spot, not a disk", radius_area=round(area, 2))

    ring = np.round(r).astype(int).ravel()
    n = np.bincount(ring)
    rad, prof = (np.bincount(ring, a.ravel())[n > 0] / n[n > 0] for a in (r, clean))    # (ring 0 may hold no pixel)
    top = max(top, float(np.median(clean[r <= max(0.7 * area, 1)])))        # smoothing lowers a small disk
    prof = (prof - bottom) / max(top - bottom, 1e-300)

    def crossing(h):
        """Radius where the profile falls below h for good, looking no further than the disk's surroundings (linear
        interpolation). From the outside inwards, since the middle of the disk may be dark."""
        i = np.flatnonzero((prof[:-1] >= h) & (rad[:-1] <= 1.5 * area + 1))
        i = int(i[-1]) if len(i) else 0
        a, b = prof[i], prof[i + 1]
        return float(rad[i] + (rad[i + 1] - rad[i]) * min(max((a - h) / (a - b), 0), 1)) if a > b else float(rad[i])
    radius, edge = crossing(0.5), crossing(0.2) - crossing(0.8)
    out = dict(centre=[round(cy, 2), round(cx, 2)], radius=round(radius, 2), radius_area=round(area, 2),
               edge=round(edge, 2))
    if masked is not None and masked.any():
        part = float(masked[r <= max(radius, area)].mean())
        if part > 0.05:
            return no(f"mask or beam stop covers {part:.0%} of the disk", **out)
    if abs(radius - area) > 0.2 * max(radius, area):
        return no("not a round disk around its centre (area and profile disagree)", **out)
    if edge > max(0.4 * radius, 3):
        return no("no sharp edge: a peak or overlapping disks", **out)
    return dict(ok=True, **out)
