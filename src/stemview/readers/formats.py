"""The ``frames`` reader: dense scans in flat files, opened without conversion (readers/frames.py maps them).

    open_frames("scan.npy")                                    # 4D, or a 3D stack
    open_frames("scan_x256_y256.raw")                          # EMPAD: 128 x 128 float32 + 2 footer rows per frame
    open_frames("scan.mib")                                    # Merlin, counting modes (U08, U16, U32)
    open_frames("scan.bin", dtype="<u2", sig=[256, 256])       # anything else: describe it (offset, gap in bytes)

Scan shape: ``scan = [ny, nx]``, or what the file (or its .hdr / .xml neighbour) or its name says, or a square. The
number of frames has to agree, otherwise the error lists shapes that would fit: a wrong scan shape shears the image
without looking like an error. (With an explicit `scan`, a few frames after the last row may be left over.) ``skip_frames`` drops frames at the start, ``flyback`` at the end of every scan row.
The detector is shown as stored (no flips). File layouts: LiberTEM (MIT) and the vendors' documentation.
"""
from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from .frames import FrameReader, map_frames

log = logging.getLogger("stemview")
EMPAD_FRAME = 130 * 128 * 4                                          # 128 x 128 float32 + 2 rows of metadata


def open_frames(location: str, *, scan=None, skip_frames: int = 0, flyback: int = 0, dtype: str | None = None,
                sig=None, offset: int = 0, gap: int = 0) -> FrameReader:
    """Entry point ``stemview.readers: frames``. `dtype`, `sig`, `offset`, `gap` describe a raw binary file."""
    path = Path(location)
    if not path.is_file():
        raise FileNotFoundError(f"no such file: {location}")
    with open(path, "rb") as f:
        head = f.read(1024)
    if dtype is not None or sig is not None:
        fmt = _raw(path, dtype, sig, offset, gap)
    elif head.startswith(b"\x93NUMPY"):
        fmt = _npy(path)
    elif head.startswith(b"MQ1,"):
        fmt = _mib(path, head)
    elif path.suffix.lower() == ".raw" and path.stat().st_size and path.stat().st_size % EMPAD_FRAME == 0:
        fmt = _empad(path)
    else:
        raise ValueError(f"{location}: unknown layout. For a raw binary file give dtype and sig, e.g. dtype = \"<u2\", "
                         "sig = [256, 256] (and offset / gap: bytes before the first frame / between frames)")
    data = map_frames(path, fmt["dtype"], fmt["sig"], fmt.get("offset", 0), fmt.get("gap", 0))
    frame = math.prod(fmt["sig"]) * np.dtype(fmt["dtype"]).itemsize
    rest = path.stat().st_size - fmt.get("offset", 0) - data["count"] * (frame + fmt.get("gap", 0)) + fmt.get("gap", 0)
    if rest not in (0, fmt.get("gap", 0)):
        if fmt["format"] == "raw":
            raise ValueError(f"{rest} bytes are left over after {data['count']} frames of {frame} bytes: is offset, gap, "
                             "sig or dtype wrong?")
        log.warning("%s: the last frame is incomplete (%d bytes), it is not used", path, rest)
    if fmt["format"] == "npy" and fmt["scan"] and (scan is not None or skip_frames or flyback):
        raise ValueError(f"scan, skip_frames and flyback are for 3D stacks; {location} has shape "
                         f"{(*fmt['scan'][0], *fmt['sig'])}")
    nav, rule = scan_shape(data["count"], scan, fmt.get("scan"), path.name, skip_frames, flyback)
    r = FrameReader(nav, fmt["sig"], **data, skip=skip_frames, flyback=flyback, files=[path])
    r.metadata = dict(format=fmt["format"], file=str(path), dtype=str(np.dtype(fmt["dtype"])), frames=r.count,
                      scan_from=rule, calib=fmt.get("calib") or {})
    return r


# --------------------------------------------------------------------------- scan shape
def scan_shape(frames: int, scan=None, hint=None, name="", skip=0, flyback=0) -> tuple[tuple[int, int], str]:
    """((ny, nx), where it comes from) for a stack of `frames`; `hint` = ((ny, nx), "what says so") from the file
    (None: the array itself has scan axes)."""
    if min(skip, flyback) < 0:
        raise ValueError("skip_frames and flyback must not be negative")
    left = frames - skip

    def need(ny, nx):                                                # the last row may come without its flyback
        return ny * (nx + flyback) - flyback

    def fits(ny, nx):
        return ny > 0 and nx > 0 and need(ny, nx) <= left <= ny * (nx + flyback)
    if scan is not None:
        try:
            ny, nx = (int(v) for v in scan)
        except (TypeError, ValueError):
            raise ValueError(f"scan must be [ny, nx], got {scan!r}") from None
        if ny < 1 or nx < 1 or need(ny, nx) > left:
            raise ValueError(f"scan = [{ny}, {nx}] needs {need(ny, nx)} frames, there are {left}. {_suggest(left)}")
        rest = max(0, left - ny * (nx + flyback))
        if rest >= min(ny, nx + flyback):                            # one frame too many per row, or whole rows
            raise ValueError(f"scan = [{ny}, {nx}] uses only {left - rest} of {left} frames. {_suggest(left, (ny, nx))}")
        return (ny, nx), "option" + (f", {rest} frames at the end unused" if rest else "")
    m = re.search(r"x(\d+)_y(\d+)", name)
    for said in (hint, ((int(m[2]), int(m[1])), "file name") if m else None):
        if said is not None:
            shape, rule = said
            if not fits(*shape):
                raise ValueError(f"the {rule} says {shape[0]} x {shape[1]} = {need(*shape)} frames, there are {left}. "
                                 f"{_suggest(left, shape)}")
            return (int(shape[0]), int(shape[1])), rule
    root = math.isqrt(max(left, 0))
    n = next((n for n in range(max(1, root - flyback), root + 1) if fits(n, n)), None)
    if n:
        return (n, n), "assumed square"
    raise ValueError(f"{left} frames, and nothing says how they form a scan. {_suggest(left)}")


def _suggest(n: int, said=None) -> str:
    """Shapes that `n` frames could have: the one the file claims (`said`) with a few flyback frames, factor pairs
    (most square first), squares with flyback."""
    root = math.isqrt(max(n, 0))
    pairs = [(a, n // a) for a in range(root, 7, -1) if n % a == 0][:3]
    out = [f"scan = [{said[0]}, {said[1]}] with flyback = {fb}" for fb in range(1, 9)
           if said and said[0] * (said[1] + fb) - fb <= n <= said[0] * (said[1] + fb)]
    out += [f"scan = [{a}, {b}]" + (f" or [{b}, {a}]" if a != b else "") for a, b in pairs]
    for fb in range(1, 9):
        s = next((s for s in range(max(8, root - fb), root + 1) if s * (s + fb) - fb <= n <= s * (s + fb)), None)
        if s and (said is None or tuple(said) != (s, s)):
            out.append(f"scan = [{s}, {s}] with flyback = {fb}")
    return ("It could be " + "; ".join(out[:5]) + "." if out else "No common shape fits: is skip_frames missing?") + \
        " Set scan = [ny, nx]."


# --------------------------------------------------------------------------- file layouts
def _raw(path, dtype, sig, offset, gap) -> dict:
    if dtype is None or sig is None:
        raise ValueError("a raw binary file needs both dtype and sig = [sy, sx]")
    if not (isinstance(sig, (list, tuple)) and len(sig) == 2 and all(isinstance(v, int) and v > 0 for v in sig)):
        raise ValueError(f"sig must be [sy, sx], got {sig!r}")
    if offset < 0 or gap < 0:
        raise ValueError("offset and gap must not be negative")
    try:
        dt = np.dtype(dtype)
    except TypeError as e:
        raise ValueError(f"dtype {dtype!r}: {e}") from None
    return dict(format="raw", dtype=dt, sig=tuple(sig), offset=offset, gap=gap)


def _npy(path) -> dict:
    a = np.load(path, mmap_mode="r", allow_pickle=False)
    if a.ndim not in (3, 4):
        raise ValueError(f"{path}: shape {a.shape}; a 4D (ny, nx, sy, sx) or 3D (frames, sy, sx) array is needed")
    if not a.flags.c_contiguous:
        raise ValueError(f"{path}: Fortran-ordered; save it with np.save(path, np.ascontiguousarray(a))")
    return dict(format="npy", dtype=a.dtype, sig=a.shape[-2:], offset=a.offset,
                scan=(a.shape[:2], None) if a.ndim == 4 else None)


def _mib(path, head: bytes) -> dict:
    """Merlin: before every frame an ASCII header "MQ1,number,header bytes,chips,width,height,dtype,layout,...";
    big-endian counts. The scan is in the .hdr file next to it."""
    p = head.split(b",")
    try:
        size, width, height, kind = int(p[2]), int(p[4]), int(p[5]), p[6].decode("ascii").strip().upper()
    except (IndexError, ValueError):
        raise ValueError(f"{path}: broken MIB header") from None
    if kind not in ("U08", "U8", "U16", "U32"):
        raise ValueError(f"{path}: MIB data of type {kind}; only the counting modes U08, U16, U32 can be read (raw mode "
                         "has to be converted)")
    scan, hdr = None, path.with_suffix(".hdr")
    if hdr.is_file():
        v = dict(line.split("\t", 1) for line in hdr.read_text("utf-8", "ignore").splitlines() if "\t" in line)
        v = {k.rstrip(":"): s.strip() for k, s in v.items()}
        try:
            if "ScanX" in v and "ScanY" in v:
                scan = (int(v["ScanY"]), int(v["ScanX"])), f"header {hdr.name}"
            else:                                                    # one trigger per row, unless one started them all
                n, nx = (int(v.get(f"Frames {k} (Number)", 1)) for k in ("in Acquisition", "per Trigger"))
                scan = ((n // nx, nx), f"header {hdr.name}") if 1 < nx < n else None
        except (KeyError, ValueError):
            log.warning("%s: no scan shape in it", hdr)
    return dict(format="mib", dtype=f">u{int(kind[1:]) // 8}", sig=(height, width), offset=size, gap=size, scan=scan)


def _empad(path) -> dict:
    """EMPAD: the .xml of the acquisition has the scan, under one of two scan modes, the voltage and the field of view."""
    n, scan, calib = path.stat().st_size // EMPAD_FRAME, None, {}
    xml, root = _empad_xml(path)
    if root is not None:
        try:
            for mode in ("search", "acquire"):                       # acquire wins if both fit
                for e in root.iterfind(f"scan_parameters[@mode='{mode}']"):
                    shape = int(e.findtext("scan_resolution_y")), int(e.findtext("scan_resolution_x"))
                    if scan is None or math.prod(shape) == n:
                        scan = shape, f"header {xml.name}"
        except (TypeError, ValueError):
            log.warning("%s: no scan shape in it", xml)

        def number(name):
            try:
                v = float(root.findtext(f"iom_measurements/{name}", ""))
            except ValueError:
                return 0.0
            return v if math.isfinite(v) and v > 0 else 0.0
        if number("high_voltage"):
            calib["ht_kv"] = number("high_voltage") / 1e3
        if scan and math.prod(scan[0]) == n:                         # the field of view, m, is that of this scan
            dy, dx = (number(f"full_scan_field_of_view/{a}") / k * 1e9 for a, k in zip("yx", scan[0]))
            if dx and abs(dy - dx) < 0.01 * dx:
                calib.update(scan_step=float(f"{dx:.6g}"), scan_unit="nm")
    return dict(format="empad", dtype="<f4", sig=(128, 128), gap=2 * 128 * 4, scan=scan, calib=calib)


def _empad_xml(path):
    """(path, root) of the .xml that belongs to a .raw: of the same name, or one beside it (named after the acquisition)
    that names this file as its raw_file; (None, None) if there is none."""
    try:
        beside = sorted(p for p in path.parent.iterdir() if p.suffix.lower() == ".xml")[:64]
    except OSError:
        beside = []
    own = path.with_suffix(".xml")
    for xml in [own] * own.is_file() + [p for p in beside if p != own]:
        try:
            root = ElementTree.parse(xml).getroot()
        except (ElementTree.ParseError, OSError, ValueError):
            if xml == own:
                log.warning("%s: not readable", xml)
            continue
        raw = root.find("raw_file")
        if xml == own or (raw is not None and (raw.get("filename") or "").replace("\\", "/").rsplit("/", 1)[-1] == path.name):
            return xml, root
    return None, None
