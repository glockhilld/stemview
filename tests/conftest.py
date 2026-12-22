"""Synthetic raw_csr datasets and independent numpy references for the stemview regression suite.

Everything here is built from a dense in-memory volume per pose; the references never call stemview's private
helpers. Counts are small integers and every inpainting weight is dyadic (1, 1/2 or 1/4), so the exact code paths
(dp, pacbed, 0/1 virtual detectors) can be compared bit-for-bit with ``np.array_equal``.

Layout of the synthetic data (see ``_build``):

* pose 0: nav 6x9, full row pointer (int64), indices int32, values uint32, TOML with *relative* paths;
  frame (0, 0) is empty, frame (3, 4) is "dense" (140000 nonzeros > NPIX // 2, for the dense WS encoding).
* pose 1: nav 7x9, short row pointer (uint32, per-row END offsets), indices uint32, values uint16, TOML with
  *absolute* paths; frame (2, 4) is empty.
  Each pose also gets the other pointer flavour (``pose{k}_full.toml`` / ``pose{k}_short.toml``).
* mask: a 4x4 block + ~20 scattered pixels in the hot region + 3 detector-edge pixels + 1 pixel under the beam stop.
  Masked pixels carry "hot" garbage counts (40) in many frames. W: each masked pixel = mean of the nearest unmasked
  pixel left/right/up/down (4 -> 1/4 each; 3 -> first two, 1/2 each; 1 -> 1).
* configs: ``single`` (pose 0, pacbed.npz, extra layers), ``multi`` (both poses, scan_shifts [[0,0],[2,3]],
  dp_offsets [[0,0],[1,-2]], grid [1,7,1,10] so rows/cols fall off both poses, shuffled mask_idx, centre_from,
  pose_pacbeds, strain, spotfit, spot_ref), ``bare`` (pose 0 via the short pointer, no laplace, no pacbed).
"""
from __future__ import annotations

import asyncio
import copy
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

SIG = 512
NPIX = SIG * SIG

NAV = [(6, 9), (7, 9)]
EMPTY = [(0, 0), (2, 4)]                 # per pose: frame with no events
DENSE = (3, 4)                           # pose-0 frame with > NPIX // 2 nonzeros
DENSE_NNZ = 140_000
HOT_ROWS, HOT_COLS = (220, 252), (230, 262)
CENTRE = np.array([250.0, 228.4])
CENTRE_FROM = np.array([250.5, 230.25])
GARBAGE = 40                             # raw value of "hot" masked pixels
K_SPOTS = 3


# --------------------------------------------------------------------------- spec + reference implementation
@dataclass
class Spec:
    """A dataset config plus the parameters the reference implementation needs."""
    name: str
    cfg: dict
    pose_ids: list                         # synthetic volume per dataset pose
    scan_shifts: np.ndarray                # (n, 2) int
    dp_offsets: np.ndarray                 # (n, 2) int
    grid: tuple                            # (y0, y1, x0, x1)
    has_W: bool

    @property
    def shape(self):
        y0, y1, x0, x1 = self.grid
        return (y1 - y0, x1 - x0)

    @property
    def n_poses(self):
        return len(self.pose_ids)

    def pose_coords(self, k, gy, gx):
        """pose-k scan coordinates of grid position (gy, gx) (may be out of range)."""
        return gy + self.grid[0] - int(self.scan_shifts[k][0]), gx + self.grid[2] - int(self.scan_shifts[k][1])

    def variant(self, name=None, **tables):
        """A copy with keys of some config tables changed (None removes a key); `plugin` means the first [[plugin]]."""
        cfg = copy.deepcopy(self.cfg)
        for table, keys in tables.items():
            t = cfg["plugin"][0] if table == "plugin" else cfg.setdefault(table, {})
            t.update(keys)
            for k in [k for k, v in t.items() if v is None]:
                del t[k]
        if name:
            cfg["id"] = name
        s = Spec(name or self.name, cfg, list(self.pose_ids), self.scan_shifts.copy(), self.dp_offsets.copy(),
                 self.grid, "inpaint" in cfg.get("correction", {}))
        align = tables.get("align", {})
        if "dp_offsets" in align:
            s.dp_offsets = np.array(align["dp_offsets"], int)
        if "scan_shifts" in align:
            s.scan_shifts = np.array(align["scan_shifts"], int)
        if "grid" in align:
            s.grid = tuple(align["grid"])
        return s


@dataclass
class Synth:
    root: Path
    vols: list                       # per synthetic pose: (ny, nx, SIG, SIG) float32 counts
    tomls: dict                      # (pose, "full"|"short") -> Path
    mask: np.ndarray                 # (SIG, SIG) bool, from prep
    stop: np.ndarray                 # (SIG, SIG) bool
    mpix: np.ndarray                 # sorted flat masked pixel indices
    nbr: np.ndarray                  # (n_mask, 4) neighbour flat indices (padded with 0)
    nbw: np.ndarray                  # (n_mask, 4) neighbour weights (padded with 0)
    specs: dict = field(default_factory=dict)
    files: dict = field(default_factory=dict)
    strain: dict | None = None
    spotfit: np.ndarray | None = None
    spot_ref: np.ndarray | None = None
    layer_arrays: dict = field(default_factory=dict)

    # ---- elementary operations, written independently of stemview.data
    def raw(self, pid, py, px):
        """Raw pose frame (flat float64) or None when (py, px) is outside the pose's scan."""
        ny, nx = self.vols[pid].shape[:2]
        if not (0 <= py < ny and 0 <= px < nx):
            return None
        return self.vols[pid][py, px].astype(np.float64).ravel()

    def inpaint(self, flat):
        """masked pixel := weighted mean of its unmasked neighbours (gather form, not a sparse matmul)."""
        out = flat.copy()
        out[self.mpix] = (flat[self.nbr] * self.nbw).sum(1)
        return out

    def zero_mask(self, flat):
        out = flat.copy()
        out[self.mpix] = 0
        return out

    @staticmethod
    def align(flat, off):
        """pose-k detector pixel p -> frame-0 pixel p - off (pixels falling off the detector are dropped)."""
        oy, ox = int(off[0]), int(off[1])
        out = np.zeros(NPIX, np.float64)
        nz = np.flatnonzero(flat)
        py, px = np.divmod(nz, SIG)
        qy, qx = py - oy, px - ox
        ok = (qy >= 0) & (qy < SIG) & (qx >= 0) & (qx < SIG)
        out[qy[ok] * SIG + qx[ok]] = flat[nz[ok]]
        return out

    # ---- references for the public Dataset API
    def ref_dp(self, spec: Spec, gy0, gy1, gx0, gx1, poses=None, inpaint=True):
        """Sum over grid rect and poses of (inpaint in the pose frame, then align to frame 0)."""
        poses = range(spec.n_poses) if poses is None else poses
        out = np.zeros(NPIX, np.float64)
        n = 0
        for k in poses:
            for gy in range(gy0, gy1):
                for gx in range(gx0, gx1):
                    f = self.raw(spec.pose_ids[k], *spec.pose_coords(k, gy, gx))
                    if f is None:
                        continue
                    if inpaint and spec.has_W:
                        f = self.inpaint(f)
                    out += self.align(f, spec.dp_offsets[k])
                    n += 1
        return out.reshape(SIG, SIG), n

    def ref_effective_weight(self, m, inpaint, has_W):
        """m_eff = m * valid + W^T m[mask]  (scatter form)."""
        m = np.asarray(m, np.float64).ravel()
        eff = m.copy()
        eff[self.mpix] = 0
        if inpaint and has_W:
            for i, p in enumerate(self.mpix):
                for q, wt in zip(self.nbr[i], self.nbw[i]):
                    if wt:
                        eff[q] += wt * m[p]
        return eff

    def ref_virtual(self, spec: Spec, weight, inpaint, semantics):
        """Virtual image on the grid.

        semantics="dp":   sum(dp-style frame * weight): inpaint in the pose frame, then align (what dp() shows).
        semantics="code": what Dataset.virtual computes: inpaint (inpaint=True and W) or zero
                          (otherwise) the mask in each pose's own detector frame, then align. With inpaint=True
                          and W this is "dp"; it differs from "dp" only in zeroing the mask when inpainting is off.
        """
        w = np.asarray(weight, np.float64).ravel()
        img = np.zeros(spec.shape, np.float64)
        for gy in range(spec.shape[0]):
            for gx in range(spec.shape[1]):
                acc = 0.0
                for k in range(spec.n_poses):
                    f = self.raw(spec.pose_ids[k], *spec.pose_coords(k, gy, gx))
                    if f is None:
                        continue
                    if semantics == "dp":
                        if inpaint and spec.has_W:
                            f = self.inpaint(f)
                        a = self.align(f, spec.dp_offsets[k])
                    elif semantics == "code":
                        f = self.inpaint(f) if (inpaint and spec.has_W) else self.zero_mask(f)
                        a = self.align(f, spec.dp_offsets[k])
                    else:
                        raise ValueError(semantics)
                    acc += float(a @ w)
                img[gy, gx] = acc
        return img


# constants handed to the tests through the fixture (tests do not import conftest)
Synth.EMPTY = EMPTY
Synth.DENSE = DENSE
Synth.GARBAGE = GARBAGE
Synth.CENTRE = CENTRE
Synth.CENTRE_FROM = CENTRE_FROM
Synth.K_SPOTS = K_SPOTS


# --------------------------------------------------------------------------- synthetic data builders
def _make_mask(rng):
    mask = np.zeros((SIG, SIG), bool)
    mask[236:240, 244:248] = True                                  # 4x4 block
    ys = rng.integers(HOT_ROWS[0] + 1, HOT_ROWS[1] - 1, 20)
    xs = rng.integers(HOT_COLS[0] + 1, HOT_COLS[1] - 1, 20)
    mask[ys, xs] = True
    mask[0, 300] = mask[300, 511] = mask[511, 5] = True            # detector-edge pixels
    mask[250, 229] = True                                          # under the beam stop
    return mask


def _make_W(mask, order):
    """W rows in `order` (flat masked pixel indices); returns csr float32 + per-pixel neighbour table."""
    rows, cols, vals = [], [], []
    table = {}
    for i, f in enumerate(order):
        y, x = divmod(int(f), SIG)
        nb = []
        for dy, dx in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            yy, xx = y + dy, x + dx
            while 0 <= yy < SIG and 0 <= xx < SIG and mask[yy, xx]:
                yy += dy; xx += dx
            if 0 <= yy < SIG and 0 <= xx < SIG:
                nb.append(yy * SIG + xx)
        if len(nb) == 3:
            nb = nb[:2]
        assert nb, f
        wt = 1.0 / len(nb)
        table[int(f)] = (nb, wt)
        for q in nb:
            rows.append(i); cols.append(q); vals.append(wt)
    W = sp.csr_matrix((np.array(vals, np.float32), (rows, cols)), shape=(len(order), NPIX), dtype=np.float32)
    return W, table


def _make_volume(rng, nav, mpix, empty, dense=None):
    ny, nx = nav
    vol = np.zeros((ny, nx, SIG, SIG), np.float32)
    hot = (np.arange(*HOT_ROWS)[:, None] * SIG + np.arange(*HOT_COLS)[None, :]).ravel()
    e = np.zeros((SIG, SIG), bool)
    e[[0, 1, 510, 511], :] = True
    e[:, [0, 1, 510, 511]] = True
    edge = np.flatnonzero(e)
    for y in range(ny):
        for x in range(nx):
            if (y, x) == empty:
                continue
            fr = vol[y, x].reshape(-1)
            idx = np.concatenate([rng.choice(hot, 150, replace=False), rng.choice(edge, 30, replace=False),
                                  rng.choice(NPIX, 60, replace=False)])
            fr[idx] = rng.integers(1, 6, len(idx))
            fr[rng.choice(mpix, len(mpix) // 2, replace=False)] = GARBAGE
            if (y, x) == dense:
                fr[rng.choice(NPIX, DENSE_NNZ, replace=False)] = rng.integers(1, 4, DENSE_NNZ)
    return vol


def _write_pose(root, k, vol, dtypes):
    """Write CSR binaries + a full-pointer TOML and a short-pointer TOML for one pose."""
    ny, nx = vol.shape[:2]
    flat = vol.reshape(ny * nx, NPIX)
    idx, val, counts = [], [], []
    for f in flat:
        nz = np.flatnonzero(f)
        idx.append(nz); val.append(f[nz]); counts.append(len(nz))
    ends = np.cumsum(counts)
    full = np.concatenate([[0], ends])
    idx = np.concatenate(idx).astype(dtypes["indices"])
    val = np.concatenate(val).astype(dtypes["data"])
    assert np.array_equal(val.astype(np.float32), np.concatenate([f[f != 0] for f in flat]))
    (root / f"pose{k}_coords.bin").write_bytes(idx.tobytes())
    (root / f"pose{k}_values.bin").write_bytes(val.tobytes())
    (root / f"pose{k}_rowptr_full.bin").write_bytes(full.astype(dtypes["indptr"]).tobytes())
    (root / f"pose{k}_rowptr_short.bin").write_bytes(ends.astype(dtypes["indptr"]).tobytes())
    out = {}
    for kind in ("full", "short"):
        rel = dtypes["relative"]
        name = lambda s: s if rel else str(root / s)        # noqa: E731
        text = "\n".join([
            "[params]", 'filetype = "raw_csr"', f"nav_shape = [{ny}, {nx}]", "sig_shape = [512, 512]", "",
            "[raw_csr]",
            f"indptr_file = {json.dumps(name(f'pose{k}_rowptr_{kind}.bin'))}",
            f'indptr_dtype = "{dtypes["indptr"]}"',
            f"indices_file = {json.dumps(name(f'pose{k}_coords.bin'))}",
            f'indices_dtype = "{dtypes["indices"]}"',
            f"data_file = {json.dumps(name(f'pose{k}_values.bin'))}",
            f'data_dtype = "{dtypes["data"]}"', ""])
        p = root / f"pose{k}_{kind}.toml"
        p.write_text(text)
        out[(k, kind)] = p
    return out


def _build(root: Path) -> Synth:
    rng = np.random.default_rng(20261125)
    mask = _make_mask(rng)
    mpix = np.flatnonzero(mask.ravel())
    yy, xx = np.mgrid[:SIG, :SIG]
    stop = np.hypot(yy - 250, xx - 228) < 6
    W_sorted, table = _make_W(mask, mpix)
    shuffled = rng.permutation(mpix)
    W_shuffled, table2 = _make_W(mask, shuffled)
    assert table == table2
    nbr = np.zeros((len(mpix), 4), np.int64)
    nbw = np.zeros((len(mpix), 4), np.float64)
    for i, p in enumerate(mpix):
        nb, wt = table[int(p)]
        nbr[i, :len(nb)] = nb
        nbw[i, :len(nb)] = wt

    vols = [_make_volume(rng, NAV[0], mpix, EMPTY[0], dense=DENSE),
            _make_volume(rng, NAV[1], mpix, EMPTY[1])]
    tomls = {}
    tomls.update(_write_pose(root, 0, vols[0], dict(indptr="int64", indices="int32", data="uint32", relative=True)))
    tomls.update(_write_pose(root, 1, vols[1], dict(indptr="uint32", indices="uint32", data="uint16",
                                                     relative=False)))
    s = Synth(root, vols, tomls, mask, stop, mpix, nbr, nbw)

    f = s.files
    f["prep"] = root / "prep.npz"
    np.savez(f["prep"], mask=mask, stop=stop, centre=CENTRE)
    f["prep_multi"] = root / "prep_multi.npz"
    np.savez(f["prep_multi"], mask=mask, stop=stop, centre=CENTRE, mask_idx=shuffled)
    f["centre"] = root / "centre.npz"
    np.savez(f["centre"], centre=CENTRE_FROM)
    f["W"] = root / "laplace_W.npz"
    sp.save_npz(f["W"], W_sorted)
    f["W_shuffled"] = root / "laplace_W_shuffled.npz"
    sp.save_npz(f["W_shuffled"], W_shuffled)

    # PACBEDs: raw per-pose sums over the whole pose scan
    f["pacbed"] = root / "pacbed.npz"
    total0 = vols[0].sum((2, 3), dtype=np.float64)
    np.savez(f["pacbed"], pacbed_sum=vols[0].sum((0, 1), dtype=np.float64), total=total0)
    f["pose_pacbeds"] = []
    for k, v in enumerate(vols):
        p = root / f"pose{k}_pacbed.npz"
        np.savez(p, pacbed_sum=v.sum((0, 1), dtype=np.float64).astype(np.uint32))
        f["pose_pacbeds"].append(p)
    stack = rng.normal(size=(3, *NAV[0]))
    f["stack"] = root / "stack.npz"
    np.savez(f["stack"], stack=stack)
    s.layer_arrays = dict(total=total0, stack1=stack[1])

    # strain + spot fit for the multi grid (6 x 9)
    gshape = (6, 9)
    st = {k: rng.normal(0, 0.01, gshape) for k in ("exx", "eyy", "exy", "rot")}
    for k in st:
        st[k][4, 2] = np.nan                                      # failed fit: all components NaN
    st["sig_exx"] = np.abs(rng.normal(0, 0.002, gshape))
    st["sig_eyy"] = np.abs(rng.normal(0, 0.002, gshape))
    st["ty"] = rng.normal(0, 0.5, gshape)
    st["tx"] = rng.normal(0, 0.5, gshape)
    st["p_ref"] = np.array([[200.0, 230.0], [290.0, 220.0], [246.0, 300.0]])
    st["g_ref"] = st["p_ref"] - CENTRE_FROM
    st["resid"] = np.abs(rng.normal(0, 1, (*gshape, K_SPOTS)))
    st["resid"][1, 1, 0] = np.nan
    st["use"] = np.array([True, False, True])
    f["strain"] = root / "strain.npz"
    np.savez(f["strain"], **st)
    s.strain = st
    spotfit = rng.normal(100, 10, (gshape[0] * gshape[1], K_SPOTS, 4))
    spotfit[10, 1, 0] = np.nan
    f["spotfit"] = root / "spotfit.npy"
    np.save(f["spotfit"], spotfit)
    s.spotfit = spotfit
    s.spot_ref = st["p_ref"] + 0.25
    f["spot_ref"] = root / "spot_ref.npy"
    np.save(f["spot_ref"], s.spot_ref)

    # ---- dataset configs
    prep, prep_multi = str(f["prep"]), str(f["prep_multi"])
    single = dict(
        schema=1, id="single", name="single pose", source=dict(poses=[str(tomls[(0, "full")])]),
        calib=dict(centre=f"{prep}:centre", k_per_px=0.44),
        correction=dict(mask=f"{prep}:mask", beam_stop=f"{prep}:stop", inpaint=str(f["W"]), pacbed=f"{f['pacbed']}:pacbed_sum"),
        layer=[dict(id="total", name="total counts", array=f"{f['pacbed']}:total"),
               dict(id="stack1", name="stack slice 1", array=f"{f['stack']}:stack[1]", group="extra", cmap="viridis",
                    symmetric=True, unit="nm")])
    s.specs["single"] = Spec("single", single, [0], np.zeros((1, 2), int), np.zeros((1, 2), int),
                             (0, NAV[0][0], 0, NAV[0][1]), True)
    align = dict(scan_shifts=[[0, 0], [2, 3]], dp_offsets=[[0, 0], [1, -2]], grid=[1, 7, 1, 10])
    multi = dict(
        schema=1, id="multi", name="two poses merged",
        source=dict(poses=[str(tomls[(0, "full")]), str(tomls[(1, "short")])]), align=align,
        calib=dict(centre=f"{f['centre']}:centre", k_per_px=0.5),
        correction=dict(mask=f"{prep_multi}:mask", beam_stop=f"{prep_multi}:stop", mask_idx=f"{prep_multi}:mask_idx",
                        inpaint=str(f["W_shuffled"]), pacbed=[f"{p}:pacbed_sum" for p in f["pose_pacbeds"]]),
        plugin=[dict(type="spot_strain", spotfit=str(f["spotfit"]), spot_ref=str(f["spot_ref"]),
                     strain=str(f["strain"]), spot_r=6, annulus=[8, 11])])
    s.specs["multi"] = Spec("multi", multi, [0, 1], np.array(align["scan_shifts"]), np.array(align["dp_offsets"]),
                            tuple(align["grid"]), True)
    bare = dict(schema=1, id="bare", source=dict(poses=[str(tomls[(0, "short")])]),
                calib=dict(centre=f"{prep}:centre"), correction=dict(mask=f"{prep}:mask", beam_stop=f"{prep}:stop"))
    s.specs["bare"] = Spec("bare", bare, [0], np.zeros((1, 2), int), np.zeros((1, 2), int),
                           (0, NAV[0][0], 0, NAV[0][1]), False)
    return s


# --------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="session")
def synth(tmp_path_factory) -> Synth:
    return _build(tmp_path_factory.mktemp("synth"))


@pytest.fixture
def make_ds(synth):
    """make_ds(name_or_spec) -> fresh stemview Dataset (fresh because the server mutates ds.layers)."""
    from stemview.data import Dataset

    def make(spec):
        spec = synth.specs[spec] if isinstance(spec, str) else spec
        return Dataset(copy.deepcopy(spec.cfg))
    return make


@pytest.fixture
def run_server():
    """run_server(datasets, async fn(base_url, http_client)) runs fn against make_app(datasets) on a free port."""
    import tornado.httpclient
    import tornado.httpserver
    import tornado.testing
    from stemview.server import make_app

    def run(datasets, fn, timeout=30):
        async def main():
            sock, port = tornado.testing.bind_unused_port()
            server = tornado.httpserver.HTTPServer(make_app(datasets))
            server.add_sockets([sock])
            client = tornado.httpclient.AsyncHTTPClient(force_instance=True)
            try:
                return await asyncio.wait_for(fn(f"http://127.0.0.1:{port}", client), timeout)
            finally:
                client.close()
                server.stop()
                await server.close_all_connections()
        return asyncio.run(main())
    return run
