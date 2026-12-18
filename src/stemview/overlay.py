"""Overlay primitives and info tables: the generic objects plugins hand to the client (docs/protocol-v1.md).

Every builder returns a plain JSON-ready dict. Non-finite numbers become None (JSON has no NaN), numpy scalars
become Python numbers. Coordinates are frame-0 detector pixels, integer values at pixel centres.
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Literal

STYLES = ("fg", "primary", "secondary", "muted", "accent", "warn")
MARKERS = ("plus", "cross", "dot")
Style = Literal["fg", "primary", "secondary", "muted", "accent", "warn"]
Key = int | str | None


def num(v) -> float | int | None:
    """Number -> JSON number, None for None / NaN / inf. Integers stay integers."""
    if v is None:
        return None
    if isinstance(v, (bool, int)) or getattr(getattr(v, "dtype", None), "kind", None) in ("b", "i", "u"):
        return int(v)                       # bool, numpy bool / integer scalars and 0-d arrays
    f = float(v)
    return f if math.isfinite(f) else None


def cell(v):
    """Table cell: str as is, everything else through num()."""
    return v if isinstance(v, str) else num(v)


def _prim(kind, group, style, key, **fields) -> dict:
    if style not in STYLES:
        raise ValueError(f"style must be one of {', '.join(STYLES)}, got {style!r}")
    p = dict(kind=kind, group=str(group), style=style, **fields)
    if key is not None:
        p["key"] = key if isinstance(key, str) else int(key)
    return p


def circle(cy, cx, r, *, group: str, style: Style = "primary", key: Key = None, dash: bool = False) -> dict:
    return _prim("circle", group, style, key, cy=num(cy), cx=num(cx), r=num(r), dash=bool(dash))


def marker(cy, cx, shape: str = "plus", *, group: str, style: Style = "fg", key: Key = None) -> dict:
    if shape not in MARKERS:
        raise ValueError(f"marker shape must be one of {', '.join(MARKERS)}, got {shape!r}")
    return _prim("marker", group, style, key, cy=num(cy), cx=num(cx), shape=shape)


def vector(cy, cx, dy, dx, *, group: str, style: Style = "secondary", key: Key = None) -> dict:
    """Arrow from (cy, cx) along (dy, dx), magnified by the client's vector scale."""
    return _prim("vector", group, style, key, cy=num(cy), cx=num(cx), dy=num(dy), dx=num(dx))


def label(cy, cx, text, *, group: str, style: Style = "fg", key: Key = None) -> dict:
    return _prim("label", group, style, key, cy=num(cy), cx=num(cx), text=str(text))


def drawable(p: dict) -> bool:
    """True if every coordinate of the primitive is a finite number (None marks a NaN input)."""
    return all(p.get(k, 0) is not None for k in ("cy", "cx", "r", "dy", "dx"))


def kv_row(lab, value, unit: str = "", *, sigma=None, digits: int = 2, signed: bool = False,
           warn: bool = False) -> dict:
    row = dict(label=str(lab), value=cell(value), unit=unit, digits=int(digits), signed=bool(signed),
               warn=bool(warn))
    if sigma is not None:
        row["sigma"] = num(sigma)
    return row


def kv(title: str, rows: Iterable[dict], note: str | None = None) -> dict:
    return dict(kind="kv", title=title, rows=list(rows), note=note)


def column(name: str, unit: str = "", digits: int = 2) -> dict:
    return dict(name=name, unit=unit, digits=int(digits))


def row(cells: Iterable[Any], *, key: Key = None, style: Literal["muted"] | None = None,
        warn: Iterable[int] = ()) -> dict:
    if style not in (None, "muted"):
        raise ValueError(f"row style must be None or 'muted', got {style!r}")
    return dict(key=key if key is None or isinstance(key, str) else int(key), cells=[cell(c) for c in cells],
                style=style, warn=[int(i) for i in warn])


def table(title: str, columns: Iterable[dict], rows: Iterable[dict], *, key_label: str | None = None,
          note: str | None = None) -> dict:
    cols = list(columns)
    rows = list(rows)
    for r in rows:
        if len(r["cells"]) != len(cols):
            raise ValueError(f"table {title!r}: a row has {len(r['cells'])} cells for {len(cols)} columns")
        if any(not 0 <= i < len(cols) for i in r["warn"]):
            raise ValueError(f"table {title!r}: warn {r['warn']} names a column that does not exist")
    return dict(kind="table", title=title, key_label=key_label, columns=cols, rows=rows, note=note)


def result(prims: Iterable[dict] = (), tables: Iterable[dict] = ()) -> dict:
    return dict(prims=list(prims), tables=list(tables))


def merge(results: Iterable[dict | None]) -> dict | None:
    """Concatenate plugin results; None if every result is None."""
    out = None
    for r in results:
        if r is None:
            continue
        out = out or result()
        out["prims"] += r.get("prims", [])
        out["tables"] += r.get("tables", [])
    return out
