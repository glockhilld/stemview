"""Virtual detectors: JSON description <-> weights on the detector (docs/protocol-v1.md, "Detectors"). The only
implementation of detector geometry: the server and the headless API both use it."""
from __future__ import annotations

import numpy as np

MAX_DETECTORS = 8                       # virtual images per request
KINDS = {                               # all lengths in detector px
    "ring": {"required": ["r1"], "optional": {"r0": 0, "cy": "calib.centre", "cx": "calib.centre", "a0": 0, "a1": 360}},
    "disk": {"required": ["r1"], "optional": {"cy": "calib.centre", "cx": "calib.centre"}},
    "rect": {"required": ["y0", "y1", "x0", "x1"], "optional": {}},
    "spots": {"required": ["points", "r"], "optional": {}},
    "combine": {"required": ["parts"], "optional": {}},     # [{"det": {...}, "weight": 1}, ...]: weighted sum of others
}
MAX_PARTS = 16


def _num(det, key, default=None):
    v = det.get(key, default)
    if v is None:
        raise ValueError(f"{det['kind']} detector needs {key!r}")
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not abs(v) < 1e30:
        raise ValueError(f"detector {key!r} must be a number, got {v!r}")
    return v


def normalize_detector(det, ds) -> dict:
    """Check a detector description up front and fill in the defaults (ring: r0 = 0; ring / disk: centre =
    DP centre), so that errors are reported before computing and describe() sees every key."""
    if not isinstance(det, dict):
        raise ValueError(f"detector must be an object, got {det!r}")
    kind = det.get("kind")
    known = {"kind", *(k for some in KINDS.get(kind, {}).values() for k in some), *(["r0"] if kind == "disk" else [])}
    if kind in KINDS and (unknown := det.keys() - known):               # a disk ignores r0
        raise ValueError(f"{kind} detector has no {', '.join(map(repr, sorted(unknown, key=str)))}")
    if kind in ("ring", "disk"):
        out = dict(kind=kind, cy=_num(det, "cy", float(ds.centre[0])), cx=_num(det, "cx", float(ds.centre[1])),
                   r1=_num(det, "r1"))
        if kind == "ring":
            out["r0"] = _num(det, "r0", 0)
            if "a0" in det or "a1" in det:                              # a segment: degrees from x towards y
                out.update(a0=_num(det, "a0", 0), a1=_num(det, "a1", 360))
                if out["a1"] - out["a0"] < 360 and (out["a1"] - out["a0"]) % 360 == 0:
                    raise ValueError(f"ring segment from {out['a0']} to {out['a1']} degrees is empty")
        return out
    if kind == "rect":
        return dict(kind=kind, **{k: _num(det, k) for k in ("y0", "y1", "x0", "x1")})
    if kind == "spots":
        pts = det.get("points")
        if not isinstance(pts, list) or not all(isinstance(p, (list, tuple)) and len(p) == 2 for p in pts):
            raise ValueError("spots detector needs 'points': a list of [y, x]")
        return dict(kind=kind, points=[[_num({"kind": kind, "p": v}, "p") for v in p] for p in pts], r=_num(det, "r"))
    if kind == "combine":
        parts = det.get("parts")
        if not isinstance(parts, list) or not 1 <= len(parts) <= MAX_PARTS or not all(isinstance(p, dict) for p in parts):
            raise ValueError(f"combine detector needs 'parts': 1 to {MAX_PARTS} of {{\"det\": {{...}}, \"weight\": 1}}")
        if any(p.keys() - {"det", "weight"} for p in parts):
            raise ValueError("a part of a combine detector has only 'det' and 'weight'")
        parts = [dict(det=normalize_detector(p.get("det"), ds), weight=_num(dict(p, kind=kind), "weight", 1)) for p in parts]
        if any(p["det"]["kind"] == "combine" for p in parts):
            raise ValueError("combine detectors cannot be nested")
        return dict(kind=kind, parts=parts)
    raise ValueError(f"unknown detector {kind}")


def detector_weight(det, ds):
    """Detector shape -> float32 weight (sy, sx) in the frame-0 detector."""
    det = normalize_detector(det, ds)
    sy, sx = ds.sig_shape
    yy, xx = np.mgrid[:sy, :sx]
    kind = det["kind"]
    if kind in ("ring", "disk"):
        r = np.hypot(yy - det["cy"], xx - det["cx"])
        r0 = det["r0"] if kind == "ring" else 0
        w = (r >= r0) & (r < det["r1"])
        if det.get("a1", 360) - det.get("a0", 0) < 360 and kind == "ring":
            a = np.degrees(np.arctan2(yy - det["cy"], xx - det["cx"])) % 360
            lo, hi = det["a0"] % 360, det["a1"] % 360                   # neighbours share a border exactly
            w &= (a >= lo) & (a < hi) if lo <= hi else (a >= lo) | (a < hi)
        return w.astype(np.float32)
    if kind == "combine":
        return sum(np.float32(p["weight"]) * detector_weight(p["det"], ds) for p in det["parts"])
    if kind == "rect":
        w = np.zeros((sy, sx), np.float32)
        w[max(int(det["y0"]), 0):int(det["y1"]), max(int(det["x0"]), 0):int(det["x1"])] = 1
        return w
    w = np.zeros((sy, sx), bool)            # spots: disks of radius r around a list of points
    for cy, cx in det["points"]:
        w |= np.hypot(yy - cy, xx - cx) < det["r"]
    return w.astype(np.float32)


def request_detectors(req, ds) -> list[dict]:
    """The normalized detectors of a virtual request: `det` (one) or `dets` (1 to MAX_DETECTORS)."""
    if "dets" not in req:
        return [normalize_detector(req["det"], ds)]
    if "det" in req:
        raise ValueError("give 'det' or 'dets', not both")
    dets = req["dets"]
    if not isinstance(dets, list) or not 1 <= len(dets) <= MAX_DETECTORS:
        raise ValueError(f"'dets' must be a list of 1 to {MAX_DETECTORS} detectors")
    return [normalize_detector(d, ds) for d in dets]


def describe(det, ds):
    det = normalize_detector(det, ds)
    k = det["kind"]
    if k == "ring":
        s = f"ring {det['r0']:.0f}-{det['r1']:.0f} px"
        if ds.mrad_per_px:
            s += f" ({det['r0'] * ds.mrad_per_px:.0f}-{det['r1'] * ds.mrad_per_px:.0f} mrad)"
        return s + (f", {det['a0']:g} to {det['a1']:g}°" if "a0" in det else "")
    if k == "combine":
        def sign(w):
            return {1: "+", -1: "−"}.get(w, f"{w:+g} × ")
        return " ".join(f"{sign(p['weight'])}[{describe(p['det'], ds)}]" for p in det["parts"])
    if k == "disk":
        return f"disk r {det['r1']:.0f} px @({det['cy']:.0f},{det['cx']:.0f})"
    if k == "rect":
        return f"rect y{det['y0']:.0f}-{det['y1']:.0f} x{det['x0']:.0f}-{det['x1']:.0f}"
    return f"{len(det['points'])} disks r {det['r']:.0f}"
