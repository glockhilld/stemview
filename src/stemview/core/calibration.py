"""Calibration: DP centre, reciprocal-space pixel size (mrad or 1/nm), accelerating voltage, scan step, rotation between
detector and scan.

k is measured from the DP centre (kx along detector columns, ky along rows). Scattering angle and spatial frequency
are related by  theta = lambda * k  (small angles, k = 1/d without 2 pi), so with lambda in pm
    k [1/nm] = theta [mrad] / lambda [pm]
and converting between the two units needs the accelerating voltage.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

H = 6.62607015e-34          # Planck constant, J s (exact)
M0 = 9.1093837015e-31       # electron rest mass, kg (CODATA 2018)
QE = 1.602176634e-19        # elementary charge, C (exact)
C = 299792458.0             # speed of light, m/s (exact)
K_UNITS = ("mrad", "1/nm")


def electron_wavelength_pm(ht_kv: float) -> float:
    """Relativistic electron wavelength in pm for an accelerating voltage in kV (200 kV -> 2.5079 pm)."""
    if not ht_kv > 0:
        raise ValueError(f"accelerating voltage must be > 0 kV, got {ht_kv}")
    v = ht_kv * 1e3
    return H / math.sqrt(2 * M0 * QE * v * (1 + QE * v / (2 * M0 * C * C))) * 1e12


def mrad_to_inv_nm(theta_mrad, ht_kv):
    """Scattering angle (mrad) -> spatial frequency k = 1/d (1/nm)."""
    return theta_mrad / electron_wavelength_pm(ht_kv)


def inv_nm_to_mrad(k_inv_nm, ht_kv):
    """Spatial frequency k = 1/d (1/nm) -> scattering angle (mrad)."""
    return k_inv_nm * electron_wavelength_pm(ht_kv)


@dataclass(frozen=True)
class Calibration:
    centre: tuple[float, float]         # DP centre (cy, cx) in detector px, pose-0 frame
    k_per_px: float = 0.0               # detector pixel size in k_unit; 0 = uncalibrated
    k_unit: str = "mrad"                # "mrad" or "1/nm"
    ht_kv: float | None = None          # accelerating voltage; needed only to convert between mrad and 1/nm
    scan_step: float = 0.0              # real-space scan step in scan_unit; 0 = unknown
    scan_unit: str = "nm"
    rotation_deg: float | None = None   # detector axes -> scan axes, from x towards y (com.py); None = unknown
    flip: bool | None = None            # the detector's y axis is mirrored (applied before the rotation)

    def __post_init__(self):
        if self.k_unit not in K_UNITS:
            raise ValueError(f"k_unit must be one of {', '.join(K_UNITS)}, got {self.k_unit!r}")
        object.__setattr__(self, "centre", (float(self.centre[0]), float(self.centre[1])))

    def k_per_px_in(self, unit: str) -> float:
        """Pixel size in `unit`; 0 if uncalibrated or if the conversion would need the (missing) voltage."""
        if unit not in K_UNITS:
            raise ValueError(f"unknown k unit {unit!r}")
        if not self.k_per_px or unit == self.k_unit:
            return float(self.k_per_px)
        if not self.ht_kv:
            return 0.0
        return float(inv_nm_to_mrad(self.k_per_px, self.ht_kv) if unit == "mrad"
                     else mrad_to_inv_nm(self.k_per_px, self.ht_kv))

    @property
    def mrad_per_px(self) -> float:
        return self.k_per_px_in("mrad")

    @property
    def inv_nm_per_px(self) -> float:
        return self.k_per_px_in("1/nm")
