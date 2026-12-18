"""Linear detector correction: masked (dead / hot) pixels are Laplacian-inpainted, inpainted[mask_idx] = W @ dp.

The mask lives in detector coordinates, which are the same for every pose (defects sit on the detector while the
pattern moves), so the correction is applied in each pose's own detector frame. Because it is linear, a detector
weight m applied to corrected data equals the effective weight
    m_eff = m * valid + W.T @ m[mask_idx]
applied to the raw data, so a virtual image of corrected data takes a single pass over the raw data. Any other
linear correction (gain map, ...) fits the same two methods: inpaint(dense) and effective_weights(weights).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


class Correction:
    def __init__(self, sig_shape, mask=None, stop=None, mask_idx=None, W=None):
        self.sig_shape = (int(sig_shape[0]), int(sig_shape[1]))
        self.n_sig = self.sig_shape[0] * self.sig_shape[1]
        self.stop = self._bool(stop, "beam stop")               # beam stop: display only
        if mask_idx is None:                                    # row order of W: default = mask in C order
            self.mask = self._bool(mask, "mask")                # pixels to inpaint
            self.mask_idx = np.flatnonzero(self.mask.ravel())
        else:
            idx = np.asarray(mask_idx).ravel()
            if idx.size and (idx.dtype.kind not in "iu" or idx.min() < 0 or idx.max() >= self.n_sig):
                raise ValueError(f"mask_idx must be flat pixel indices of the {self.sig_shape} detector")
            self.mask_idx = idx.astype(np.int64)
            if len(np.unique(self.mask_idx)) != len(self.mask_idx):
                raise ValueError("mask_idx lists a pixel more than once")
            if mask is None:
                self.mask = np.zeros(self.sig_shape, bool)
                self.mask.flat[self.mask_idx] = True
            else:
                self.mask = self._bool(mask, "mask")
                if not np.array_equal(np.sort(self.mask_idx), np.flatnonzero(self.mask.ravel())):
                    raise ValueError(f"mask_idx ({len(self.mask_idx)} pixels) and mask "
                                     f"({int(self.mask.sum())} pixels) do not list the same pixels")
        self.W = None if W is None else sp.csr_matrix(W).astype(np.float32)
        if self.W is not None and self.W.shape != (len(self.mask_idx), self.n_sig):
            raise ValueError(f"inpainting operator W has shape {self.W.shape}, expected "
                             f"({len(self.mask_idx)}, {self.n_sig}) = (masked pixels, detector pixels)")

    def _bool(self, a, what):
        if a is None:
            return np.zeros(self.sig_shape, bool)
        a = np.asarray(a).astype(bool)
        if a.shape != self.sig_shape:
            raise ValueError(f"{what} has shape {a.shape}, the detector is {self.sig_shape}")
        return a

    @classmethod
    def identity(cls, sig_shape):
        return cls(sig_shape)

    @property
    def has_inpaint(self):
        return self.W is not None

    def inpaint(self, dense):
        """Inpaint a flat float64 detector image in place (no-op without W); returns it."""
        if self.W is not None:
            dense[self.mask_idx] = self.W @ dense
        return dense

    def effective_weights(self, weights, inpaint=True):
        """(K, n_sig) float64 weights for raw data equivalent to `weights` on corrected data. Without inpainting
        (or without W) masked pixels get weight 0. Each detector is processed on its own (bit-identical to K=1)."""
        w = np.array(weights, np.float64).reshape(-1, self.n_sig)        # always a copy
        for k in range(len(w)):
            if inpaint and self.W is not None:
                wm = w[k, self.mask_idx].copy()
                w[k, self.mask_idx] = 0
                w[k] += self.W.T @ wm
            else:
                w[k, self.mask_idx] = 0
        return w

    def codes(self):
        """uint8 detector map for display: 1 = inpainted pixel, 2 = beam stop (wins)."""
        m = np.zeros(self.sig_shape, np.uint8)
        m[self.mask] = 1
        m[self.stop] = 2
        return m
