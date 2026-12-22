"""What server and clients share: the wire-protocol version (docs/protocol-v1.md; bump on incompatible changes) and
the JSON rule for results."""
from __future__ import annotations

import math

import numpy as np

PROTOCOL = 1


def jsonable(o):
    """Plain JSON values: numpy scalars / arrays -> Python numbers / lists, non-finite floats -> None (JSON has no
    NaN; plugin results go through here so a stray NaN cannot make pack() fail)."""
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return f if math.isfinite(f) else None
    return o
