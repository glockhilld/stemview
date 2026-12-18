"""Spot fits and strain maps from an external analysis pipeline: layers, DP overlay, info tables (protocol v1).

Inputs, all on the dataset grid (ny, nx):
  spotfit   (ny*nx, K, >=4) row-major over the grid: per position and spot [y, x, N, bg, ...] = fitted centre
            (px, frame-0 detector), net counts, background per pixel; NaN where there is no fit
  spot_ref  (K, 2) reference spot positions (static overlay; virtual-detector preset without strain)
  strain    .npz: exx, eyy, exy, rot (fractions / rad), p_ref, g_ref (K, 2) required; sig_exx, sig_eyy,
            use, resid (ny, nx, K_used), ty, tx (descan, px) optional. `use` lists the spots of the strain fit:
            integer spot indices (K_used,), resid's last axis aligned with it; a bool mask (K,) is accepted too.

At a grid pixel the expected position of spot j is e_j = p_ref_j + t (t = descan, 0 without ty / tx) and the
model prediction is p_j = e_j - D g_ref_j with D = [[eyy, exy - rot], [exy + rot, exx]] in (y, x).
"""
from __future__ import annotations

import logging

import numpy as np

from .. import overlay as ov
from ..config import ConfigError, PathStr, Points, Ref, load_array
from ..layers import Layer
from .base import PluginBase, PluginContext, PluginOptions

log = logging.getLogger("stemview")

COMPONENTS = (("exx", "εxx", "sig_exx"), ("eyy", "εyy", "sig_eyy"), ("exy", "εxy", None), ("rot", "rotation", None))
GROUPS = (("fitted disks", True), ("bg annulus", False), ("reference + model", True), ("displacement", True),
          ("labels", False), ("reference spots", False))
RES_WARN = 2.0                      # px: residuals above this are flagged in the spot table


def _finite(*v) -> bool:
    return bool(np.isfinite(np.asarray(v, float)).all())


class SpotStrain(PluginBase):
    type = "spot_strain"

    class Options(PluginOptions):
        spotfit: Ref = None                         # .npy (ny*nx, K, >=4): y, x, N, bg per spot
        spot_ref: Points = None                     # (K, 2) reference spot positions
        strain: PathStr | None = None               # .npz with exx, eyy, exy, rot, p_ref, g_ref, ...
        spot_r: float = 7.0                         # disk radius, px
        annulus: tuple[int | float, int | float] = (9, 12)     # background annulus radii, px

    def __init__(self, options: Options, ctx: PluginContext):
        super().__init__(options, ctx)
        where, o = ctx.where, options
        self.shape = tuple(ctx.shape)
        self.centre = np.asarray(ctx.calib.centre, float)
        self.spot_r, self.annulus = float(o.spot_r), [o.annulus[0], o.annulus[1]]
        self.spotfit = None if o.spotfit is None else load_array(o.spotfit, where("spotfit"), mmap=True)
        self.spot_ref = None if o.spot_ref is None else np.asarray(load_array(o.spot_ref, where("spot_ref")), float)
        self.strain = None
        if o.strain is not None:
            try:
                with np.load(o.strain, allow_pickle=False) as z:
                    self.strain = dict(z)
            except (OSError, ValueError) as e:
                raise ConfigError(f"{where('strain')}: cannot read {o.strain}: {e}") from None
            missing = [k for k in ("exx", "eyy", "exy", "rot", "p_ref", "g_ref") if k not in self.strain]
            if missing:
                raise ConfigError(f"{where('strain')}: {o.strain} lacks {', '.join(missing)}")
            for k in ("p_ref", "g_ref"):
                if np.ndim(self.strain[k]) != 2 or np.shape(self.strain[k])[1] != 2:
                    raise ConfigError(f"{where('strain')}: {k} must be (K, 2), got {np.shape(self.strain[k])}")
        if self.spot_ref is not None and (self.spot_ref.ndim != 2 or self.spot_ref.shape[1] != 2):
            raise ConfigError(f"{where('spot_ref')}: expected (K, 2) [y, x] pairs, got shape {self.spot_ref.shape}")
        ny, nx = self.shape
        sf, st = self.spotfit, self.strain
        if sf is not None and (sf.ndim != 3 or sf.shape[0] != ny * nx or sf.shape[2] < 4):
            log.warning("%s: shape %s, expected (%d, K, >=4) for the %dx%d grid", where("spotfit"), sf.shape,
                        ny * nx, ny, nx)
        if st is not None and st["exx"].shape != self.shape:
            log.warning("%s: maps are %s, the grid is %s", where("strain"), st["exx"].shape, self.shape)
        # number of spots: the fits, else the strain reference, else spot_ref
        self.K = (sf.shape[1] if sf is not None and sf.ndim == 3 else len(st["p_ref"]) if st is not None
                  else 0 if self.spot_ref is None else len(self.spot_ref))
        if st is not None and sf is not None and sf.ndim == 3 and len(st["p_ref"]) != self.K:
            log.warning("%s: p_ref has %d spots, spotfit %d; spots without a reference get no model or preset",
                        where("strain"), len(st["p_ref"]), self.K)
        self.use_idx = self._use_indices(where)     # `use` as in the file (resid columns), [] without
        self.use = {}                               # used spot j -> its position in use_idx
        for i, j in enumerate(self.use_idx):
            if 0 <= j < self.K:
                self.use.setdefault(j, i)
        self.res_col = {}                           # used spot j -> its resid column
        if st is not None and "resid" in st:
            n = st["resid"].shape[-1]
            if n == len(self.use_idx):              # aligned with `use` (real data)
                self.res_col = dict(self.use)
            elif n == self.K:                       # one column per spot (e.g. a bool `use`)
                self.res_col = {j: j for j in self.use}

    def _use_indices(self, where) -> list[int]:
        st = self.strain
        if st is None or "use" not in st:
            return []                               # no `use`: no spot counts as used
        u = np.asarray(st["use"])
        if u.dtype == bool:
            if u.shape != (self.K,):
                log.warning("%s: use is a mask of %d spots, there are %d", where("strain"), u.size, self.K)
            return [int(j) for j in np.flatnonzero(u)]
        idx = [int(j) for j in u.astype(np.int64).ravel()]
        bad = [j for j in idx if not 0 <= j < self.K]
        if bad:
            log.warning("%s: use lists spots %s, there are %d; ignored", where("strain"), bad, self.K)
        return idx

    # ------------------------------------------------------------------ static parts
    def layers(self) -> dict[str, Layer]:
        out, st = {}, self.strain
        if st is not None:
            for k, lab, _ in COMPONENTS:
                out[k] = Layer(lab, "strain", (lambda k=k: st[k] * 100), "RdBu_r", True, "%")
            for k in ("sig_exx", "sig_eyy"):
                if k in st:
                    out[k] = Layer(f"σ {k[4:]}", "strain", (lambda k=k: st[k] * 100), "viridis", False, "%")
            if "resid" in st:
                out["resid"] = Layer("mean spot residual", "strain", lambda: np.nanmean(st["resid"], -1), "magma",
                                     False, "px")
        if self.spotfit is not None:
            for j in range(self.spotfit.shape[1]):
                out[f"spotN{j}"] = Layer(f"spot {j} net counts", "spots",
                                         (lambda j=j: np.asarray(self.spotfit[:, j, 2]).reshape(self.shape)), "inferno")
        return out

    def _refs(self):
        """Reference spot positions for the static overlay: spot_ref, else p_ref, else None."""
        if self.spot_ref is not None:
            return self.spot_ref
        return None if self.strain is None else np.asarray(self.strain["p_ref"], float)

    def overlay_groups(self) -> list[dict]:
        have = set()
        if self.spotfit is not None:
            have |= {"fitted disks", "bg annulus", "labels"}
            if self.strain is not None:
                have |= {"reference + model", "displacement"}
        if self._refs() is not None:
            have.add("reference spots")
        return [dict(id=g, visible=v) for g, v in GROUPS if g in have]

    def static_overlay(self) -> list[dict]:
        refs = self._refs()
        if refs is None:
            return []
        return [ov.marker(y, x, "plus", group="reference spots", style="muted", key=j)
                for j, (y, x) in enumerate(refs) if _finite(y, x)]

    def detectors(self) -> list[dict]:
        st = self.strain
        if st is not None and self.use:
            p_ref = np.asarray(st["p_ref"], float)
            pts = [[float(p_ref[j, 0]), float(p_ref[j, 1])] for j in self.use_idx
                   if 0 <= j < min(self.K, len(p_ref)) and _finite(*p_ref[j])]
            if pts:
                return [dict(name="strain spots", det=dict(kind="spots", points=pts, r=self.spot_r))]
        if self.spot_ref is not None:
            pts = [[float(y), float(x)] for y, x in self.spot_ref if _finite(y, x)]
            if pts:
                return [dict(name="spots", det=dict(kind="spots", points=pts, r=self.spot_r))]
        return []

    # ------------------------------------------------------------------ one grid pixel
    def _model(self, gy, gx):
        """(strain values {k: float}, descan t (2,), expected (K, 2), predicted (K, 2) or None) at (gy, gx)."""
        st = self.strain
        e = {k: float(st[k][gy, gx]) for k in ("exx", "eyy", "exy", "rot", "sig_exx", "sig_eyy") if k in st}
        t = np.array([st["ty"][gy, gx], st["tx"][gy, gx]], float) if "ty" in st else np.zeros(2)
        p_ref = np.asarray(st["p_ref"], float)
        expected = p_ref + t
        pred = None
        if _finite(e["exx"], e["eyy"], e["exy"], e["rot"]):
            ry = np.array([-e["eyy"], -e["exy"] + e["rot"]])
            rx = np.array([-e["exy"] - e["rot"], -e["exx"]])
            g = np.asarray(st["g_ref"], float)
            pred = expected + np.stack([g @ ry, g @ rx], -1)
        return e, t, expected, pred

    def point(self, gy: int, gx: int) -> dict | None:
        st, sf = self.strain, self.spotfit
        if st is None and sf is None:
            return None
        e = t = expected = pred = None
        if st is not None:
            e, t, expected, pred = self._model(gy, gx)
        fit = None if sf is None else np.asarray(sf[gy * self.shape[1] + gx], float)
        prims, tables = [], []
        if fit is not None:
            r = self.spot_r
            for j, f in enumerate(fit):
                y, x, n = f[0], f[1], f[2]
                if not (_finite(y, x, n) and n > 0):
                    continue
                used = j in self.use
                style = "primary" if used else "muted"
                prims.append(ov.circle(y, x, r, group="fitted disks", style=style, key=j, dash=not used))
                prims += [ov.circle(y, x, a, group="bg annulus", style="muted", key=j, dash=True)
                          for a in self.annulus]
                if expected is not None and j < len(expected) and _finite(*expected[j]):
                    ey, ex = expected[j]
                    prims.append(ov.marker(ey, ex, "plus", group="reference + model", style="fg", key=j))
                    if pred is not None and _finite(*pred[j]):
                        prims.append(ov.marker(pred[j][0], pred[j][1], "cross", group="reference + model",
                                               style="accent", key=j))
                    prims.append(ov.vector(ey, ex, y - ey, x - ex, group="displacement", style="secondary", key=j))
                prims.append(ov.label(y - r + 1, x + r + 1, str(j), group="labels", style=style, key=j))
        if st is not None:
            rows = []
            for k, lab, sk in COMPONENTS:
                s = e.get(sk) if sk else None             # sigma only next to a value, and only when finite
                ok = s is not None and _finite(e[k], s)
                rows.append(ov.kv_row(lab, e[k] * 100, "%", sigma=s * 100 if ok else None, digits=2, signed=True))
            if _finite(*t):
                rows.append(ov.kv_row("descan", f"({t[0]:.2f}, {t[1]:.2f})", "px", digits=2))
            note = None if np.isfinite(e["exx"]) else "no fit here (vacuum / too few spots)"
            tables.append(ov.kv("strain at pixel", rows, note))
        if fit is not None:
            tables.append(self._spot_table(gy, gx, fit, expected))
        return ov.result(prims, tables)

    def _spot_table(self, gy, gx, fit, expected) -> dict:
        st = self.strain
        p_ref = None if st is None else np.asarray(st["p_ref"], float)
        resid = None if st is None or "resid" not in st else st["resid"][gy, gx]
        cols = [ov.column("#", digits=0), ov.column("|g|", "k", 0), ov.column("N", digits=0),
                ov.column("bg/px", digits=2), ov.column("Δy", digits=2), ov.column("Δx", digits=2),
                ov.column("res", digits=2)]
        rows = []
        for j, f in enumerate(fit):
            y, x, n, bg = f[:4]
            g = dy = dx = None
            if p_ref is not None and j < len(p_ref):
                g = float(np.hypot(*(p_ref[j] - self.centre)))
                if _finite(*expected[j]):                   # a NaN descan leaves both cells empty
                    dy, dx = y - expected[j][0], x - expected[j][1]
            res = None
            if resid is not None and j in self.res_col:
                res = float(resid[self.res_col[j]])
            warn = [6] if res is not None and res > RES_WARN else []
            rows.append(ov.row([j, g, n, bg, dy, dx, res], key=j, style=None if j in self.use else "muted",
                               warn=warn))
        return ov.table("spots", cols, rows, key_label="spot")

    # ------------------------------------------------------------------ a grid rectangle
    def region(self, gy0: int, gy1: int, gx0: int, gx1: int) -> dict | None:
        st = self.strain
        if st is None:
            return None
        exx = np.asarray(st["exx"][gy0:gy1, gx0:gx1], float)
        n, total = int(np.isfinite(exx).sum()), exx.size
        rows = []
        for k, lab, _ in COMPONENTS:
            a = exx if k == "exx" else np.asarray(st[k][gy0:gy1, gx0:gx1], float)
            v = a[np.isfinite(a)]
            mean, std = (v.mean() * 100, v.std() * 100) if v.size else (None, None)
            rows.append(ov.kv_row(lab, mean, "%", sigma=std, digits=2, signed=True))
        rows.append(ov.kv_row("fitted pixels", f"{n} / {total}", digits=0))
        return ov.result(tables=[ov.kv("strain in ROI", rows, None if n else "no fit in this ROI")])
