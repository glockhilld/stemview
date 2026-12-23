"""Reference reader and a conformance check for Reader implementations.

    from stemview.readers.testing import ArrayReader, check_reader
    check_reader(my_reader, dense)      # dense: (ny, nx, sy, sx) array holding the same data

Every reader's test suite should call ``check_reader`` on a small synthetic file.
"""
from __future__ import annotations

import numpy as np

from .base import Reader, combine_frames


class ArrayReader:
    """In-memory dense reader over a (ny, nx, sy, sx) array; the reference semantics of :class:`Reader`."""

    sparse = False
    can_step = True

    def __init__(self, data: np.ndarray):
        assert data.ndim == 4, data.shape
        self.data = data
        self.nav_shape = (int(data.shape[0]), int(data.shape[1]))
        self.sig_shape = (int(data.shape[2]), int(data.shape[3]))

    def _clip(self, y0, y1, x0, x1):
        ny, nx = self.nav_shape
        return max(y0, 0), min(y1, ny), max(x0, 0), min(x1, nx)

    def sum_frames(self, y0, y1, x0, x1):
        a, b, c, d = self._clip(y0, y1, x0, x1)
        n_sig = self.sig_shape[0] * self.sig_shape[1]
        if a >= b or c >= d:
            return np.zeros(n_sig, np.float64), 0
        block = self.data[a:b, c:d].reshape(-1, n_sig)
        return block.sum(0, dtype=np.float64), int(block.shape[0])

    def virtual_rows(self, weights, y0, y1, x0, x1, out, step=1):
        ny, nx = self.nav_shape
        for i, y in enumerate(range(y0, y1, step)):
            for j, x in enumerate(range(x0, x1, step)):
                if 0 <= y < ny and 0 <= x < nx:
                    out[:, i, j] += weights.astype(np.float64) @ self.data[y, x].ravel().astype(np.float64)


def check_reader(reader: Reader, dense: np.ndarray, *, seed: int = 0, rtol: float = 1e-5) -> None:
    """Assert that ``reader`` matches the reference semantics on the data ``dense`` (ny, nx, sy, sx)."""
    assert isinstance(reader, Reader), type(reader)
    ref = ArrayReader(dense)
    assert tuple(reader.nav_shape) == ref.nav_shape, (reader.nav_shape, ref.nav_shape)
    assert tuple(reader.sig_shape) == ref.sig_shape, (reader.sig_shape, ref.sig_shape)
    assert isinstance(reader.sparse, bool)
    ny, nx = ref.nav_shape
    n_sig = ref.sig_shape[0] * ref.sig_shape[1]
    rects = [
        (0, 1, 0, 1), (ny - 1, ny, nx - 1, nx), (0, ny, 0, nx),          # single frames, everything
        (1, min(3, ny), 1, min(4, nx)),                                  # interior block
        (-2, 2, -3, 2), (ny - 2, ny + 3, nx - 1, nx + 4),                # partly outside
        (ny, ny + 2, 0, nx), (-5, -1, -5, -1), (2, 2, 0, nx),            # outside / empty
    ]
    for r in rects:
        acc, n = reader.sum_frames(*r)
        racc, rn = ref.sum_frames(*r)
        assert n == rn, (r, n, rn)
        assert acc.shape == (n_sig,) and acc.dtype == np.float64, (r, acc.shape, acc.dtype)
        np.testing.assert_allclose(acc, racc, rtol=rtol, atol=1e-6, err_msg=f"sum_frames{r}")
    rng = np.random.default_rng(seed)
    frames = np.asarray(dense).reshape(ny, nx, n_sig).astype(np.float64)
    for y0, x0, pick in ((0, 0, np.ones((ny, nx), bool)), (0, 0, rng.random((ny, nx)) < 0.4),
                         (-1, nx - 2, rng.random((3, 5)) < 0.7), (0, 0, np.zeros((ny, nx), bool))):
        at = [(y0 + i, x0 + j) for i, j in np.argwhere(pick) if 0 <= y0 + i < ny and 0 <= x0 + j < nx]
        for op, ufunc in (("sum", np.add), ("max", np.fmax)):
            acc, n = combine_frames(reader, pick, y0, x0, op)
            want = ufunc.reduce([frames[p] for p in at]) if at else np.zeros(n_sig)
            assert n == len(at) and acc.shape == (n_sig,) and acc.dtype == np.float64, (op, n, len(at))
            np.testing.assert_allclose(acc, want, rtol=rtol, atol=1e-6, err_msg=f"combine_frames({op}) at {y0}, {x0}")
    w = np.ascontiguousarray(rng.standard_normal((3, n_sig)), np.float32)
    for r, step in [(r, 1) for r in rects] + [(r, s) for r in rects for s in (2, 3) if getattr(reader, "can_step", False)]:
        y0, y1, x0, x1 = r
        if y1 <= y0 or x1 <= x0:
            continue
        shape = (3, len(range(y0, y1, step)), len(range(x0, x1, step)))
        start = rng.standard_normal(shape).astype(np.float32)          # accumulate, don't overwrite
        out, rout = start.copy(), start.copy()
        kw = {} if step == 1 else {"step": step}
        reader.virtual_rows(w, y0, y1, x0, x1, out, **kw)
        ref.virtual_rows(w, y0, y1, x0, x1, rout, **kw)
        scale = max(1.0, float(np.abs(rout).max()))
        np.testing.assert_allclose(out, rout, rtol=rtol, atol=1e-4 * scale, err_msg=f"virtual_rows{r}, step {step}")
