"""Data readers: one :class:`Reader` per acquisition (pose), found by name through entry points.

Readers are registered under the ``stemview.readers`` entry-point group; the entry point names a factory
``factory(location: str, **options) -> Reader``. ``location`` is the pose path from the dataset config,
already resolved against the config file's directory (it may carry a ``:key`` suffix the reader parses itself);
``options`` are the remaining keys of the config's ``[source]`` table.
"""
from __future__ import annotations

from importlib.metadata import entry_points

from .base import Reader

GROUP = "stemview.readers"

__all__ = ["GROUP", "Reader", "available_readers", "open_reader"]


def _factories():
    return {ep.name: ep for ep in entry_points(group=GROUP)}


def available_readers() -> list[str]:
    return sorted(_factories())


def open_reader(kind: str, location: str, **options) -> Reader:
    eps = _factories()
    if kind not in eps:
        raise ValueError(f"unknown reader {kind!r} (installed: {', '.join(sorted(eps)) or 'none'})")
    reader = eps[kind].load()(location, **options)
    if not isinstance(reader, Reader):
        raise TypeError(f"reader {kind!r} returned {type(reader).__name__}, which does not implement Reader")
    return reader
