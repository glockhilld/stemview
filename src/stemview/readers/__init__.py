"""Data readers: one :class:`Reader` per acquisition (pose), found by name through entry points.

Readers are registered under the ``stemview.readers`` entry-point group; the entry point names a factory
``factory(location: str, **options) -> Reader``. ``location`` is the pose path from the dataset config,
already resolved against the config file's directory (it may carry a ``:key`` suffix the reader parses itself);
``options`` are the remaining keys of the config's ``[source]`` table.
"""
from __future__ import annotations

from importlib.metadata import entry_points
from pathlib import Path

from ..core.cache import file_part
from .base import Reader

GROUP = "stemview.readers"

__all__ = ["GROUP", "Reader", "available_readers", "open_reader", "reader_for"]


def _factories():
    return {ep.name: ep for ep in entry_points(group=GROUP)}


def available_readers() -> list[str]:
    return sorted(_factories())


def reader_for(location: str) -> str:
    """The built-in reader for a data file named without a config, by its first bytes and its suffix."""
    path = Path(file_part(str(location)))
    with open(path, "rb") as f:
        head = f.read(8)
    suffix = path.suffix.lower()
    if suffix == ".toml":
        return "raw_csr"
    if head == b"\x89HDF\r\n\x1a\n" or suffix in (".h5", ".hdf5", ".emd", ".hspy", ".nxs"):
        return "hdf5"
    if head.startswith((b"\x93NUMPY", b"MQ1,")) or suffix in (".npy", ".mib", ".raw", ".bin"):
        return "frames"
    raise ValueError("neither a stemview config nor a data file stemview can open (HDF5 / EMD, .npy, EMPAD .raw, "
                     "Merlin .mib, raw .bin, raw_csr descriptor)")


def open_reader(kind: str, location: str, **options) -> Reader:
    eps = _factories()
    if kind not in eps:
        raise ValueError(f"unknown reader {kind!r} (installed: {', '.join(sorted(eps)) or 'none'})")
    reader = eps[kind].load()(location, **options)
    if not isinstance(reader, Reader):
        raise TypeError(f"reader {kind!r} returned {type(reader).__name__}, which does not implement Reader")
    return reader
