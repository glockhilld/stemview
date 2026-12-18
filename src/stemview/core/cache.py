"""Disk cache for final virtual images, so a server restart does not recompute them.

Entries are .npy files named by a sha256 key (dataset id, data fingerprint, alignment, effective weights, inpaint);
the least recently used ones are deleted when the total size exceeds the cap. Default location:
$XDG_CACHE_HOME/stemview/virtual (~/.cache/stemview/virtual).
"""
from __future__ import annotations

import logging
import os
import tempfile
import time
from pathlib import Path

import numpy as np

log = logging.getLogger("stemview")
DEFAULT_MAX_BYTES = 2 << 30


def default_cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "stemview"


def file_fingerprint(paths):
    """[(path, size, mtime_ns)] of existing files; detects rewritten data without reading it."""
    out = []
    for p in paths:
        try:
            st = os.stat(p)
            out.append((str(p), st.st_size, st.st_mtime_ns))
        except OSError:
            out.append((str(p), None, None))
    return out


def file_part(location: str) -> str:
    """The file of a reader location that may carry a ':key' suffix (e.g. 'scan.h5:/entry/data'): the shortest
    prefix that is an existing file, else the location itself."""
    for i, ch in enumerate(location):
        if ch == ":" and os.path.isfile(location[:i]):
            return location[:i]
    return location


def data_fingerprint(reader: str, locations, options: dict, readers) -> dict:
    """What identifies the data a stack reads: reader name and options, the full pose locations (including any
    internal path) and size + mtime of the files behind them (a reader's `files` list if it has one, else the
    file part of the location)."""
    return dict(reader=reader, options=options,
                poses=[dict(location=str(loc), files=file_fingerprint(getattr(r, "files", None) or [file_part(loc)]))
                       for r, loc in zip(readers, locations)])


class VirtualCache:
    """Never raises: a cache problem is logged and the caller computes the image (get -> None, put -> no-op)."""
    STALE_TMP_S = 3600                                         # half-written entries of crashed writers

    def __init__(self, root=None, max_bytes=DEFAULT_MAX_BYTES):
        self.root = Path(root) if root is not None else default_cache_dir() / "virtual"
        self.max_bytes = int(max_bytes)

    def _path(self, key):
        return self.root / f"{key}.npy"

    @staticmethod
    def _unlink(p):
        try:
            p.unlink(missing_ok=True)
        except OSError as e:
            log.warning("virtual cache: cannot delete %s (%s)", p, e)

    def get(self, key):
        p = self._path(key)
        try:
            a = np.load(p, allow_pickle=False)
        except FileNotFoundError:
            return None
        except Exception as e:                                 # noqa: BLE001  empty / truncated / unreadable entry
            log.warning("virtual cache: dropping unreadable %s (%s: %s)", p.name, type(e).__name__, e)
            self._unlink(p)
            return None
        try:
            os.utime(p)                                        # mtime = last use (LRU order)
        except OSError:
            pass
        return a

    def put(self, key, arr):
        tmp = None
        try:
            arr = np.asarray(arr)
            if arr.nbytes > self.max_bytes:
                return
            self.root.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self.root, suffix=".tmp")
            with os.fdopen(fd, "wb") as f:
                np.save(f, arr, allow_pickle=False)
                f.flush()
                os.fsync(f.fileno())                           # data on disk before the rename makes it visible
            os.replace(tmp, self._path(key))                   # atomic: readers never see half a file
            tmp = None
            self.evict()
        except Exception as e:                                 # noqa: BLE001  never fail the request
            log.warning("virtual cache: cannot store in %s (%s: %s)", self.root, type(e).__name__, e)
        finally:
            if tmp is not None:
                self._unlink(Path(tmp))

    def evict(self):
        """Delete stale temporary files and the least recently used entries until the size is within the cap."""
        files, now = [], time.time()
        for p in self.root.glob("*.tmp"):
            try:
                if now - p.stat().st_mtime > self.STALE_TMP_S:
                    self._unlink(p)
            except OSError:
                pass
        for p in self.root.glob("*.npy"):
            try:
                st = p.stat()
                files.append((st.st_mtime_ns, st.st_size, p))
            except OSError:
                pass
        total = sum(s for _, s, _ in files)
        for _, size, p in sorted(files):
            if total <= self.max_bytes:
                break
            self._unlink(p)
            total -= size
