"""M1 refactor gate: the new Dataset (readers + Stack + Correction) against the frozen pre-M1 implementation
(tests/legacy_data.py) on 512x512 synthetic data: two poses with different CSR flavours and dtypes (one with
non-integer float32 values), shuffled mask_idx, a W with non-dyadic weights (1/3), partial grid, dp_offsets.

Exact equality is required everywhere the arithmetic order is unchanged, which is everywhere except virtual()
with nonzero dp_offsets: there the new code deliberately differs (pre-M1 bug: the mask was applied in frame-0
coordinates after alignment). That case is compared against the sum of per-pose legacy datasets fed with the
weight moved into the pose frame, which performs the corrected computation with the legacy code - exactly.
"""
import copy
import json

import legacy_data as old
import numpy as np
import pytest
import scipy.sparse as sp

from m1_helpers import random_volume, shift_image, write_raw_csr
from stemview import data as new

SIG = 512
SHIFTS, OFFSETS, GRID = [[0, 0], [1, -1]], [[0, 0], [2, -3]], [1, 5, 0, 6]


@pytest.fixture(scope="module")
def eq(tmp_path_factory):
    root = tmp_path_factory.mktemp("eq")
    rng = np.random.default_rng(11)
    mask = np.zeros((SIG, SIG), bool)
    mask[rng.integers(200, 300, 30), rng.integers(200, 300, 30)] = True
    mask[0, 7] = mask[511, 300] = True
    mpix = np.flatnonzero(mask.ravel())
    order = rng.permutation(mpix)
    rows, cols, vals = [], [], []
    for i, f in enumerate(order):
        y, x = divmod(int(f), SIG)
        nb = [(y + dy) * SIG + x + dx for dy, dx in ((0, -1), (0, 1), (-1, 0), (1, 0))
              if 0 <= y + dy < SIG and 0 <= x + dx < SIG and not mask[y + dy, x + dx]]
        rows += [i] * len(nb); cols += nb; vals += [1 / len(nb)] * len(nb)       # 1/3 at detector edges
    W = sp.csr_matrix((vals, (rows, cols)), shape=(len(order), SIG * SIG), dtype=np.float32)
    yy, xx = np.mgrid[:SIG, :SIG]
    stop = np.hypot(yy - 250, xx - 240) < 5
    vols = [random_volume(rng, (5, 7), (SIG, SIG), per_frame=150, empty=[(2, 2)]),
            random_volume(rng, (6, 6), (SIG, SIG), per_frame=150) * np.float32(0.37)]
    for v in vols:                                                       # hot garbage on masked pixels
        v.reshape(*v.shape[:2], -1)[..., mpix[::2]] = 40
    t0 = write_raw_csr(root, "p0", vols[0], indptr="<i8", indices="<u4", data="<u2")
    t1 = write_raw_csr(root, "p1", vols[1], short=True, indptr="<u4", indices="<i4", data="<f4", relative=False)
    np.savez(root / "prep.npz", mask=mask, stop=stop, centre=np.array([250.2, 240.7]), mask_idx=order)
    sp.save_npz(root / "W.npz", W)
    for k, v in enumerate(vols):
        np.savez(root / f"pac{k}.npz", pacbed_sum=v.sum((0, 1), dtype=np.float64))
    base = dict(prep=str(root / "prep.npz"), laplace=str(root / "W.npz"), mrad_per_px=0.44)
    cfgs = dict(
        single=dict(id="single", poses=[str(t0)], pacbed=str(root / "pac0.npz"), **base),
        bare=dict(id="bare", poses=[str(t1)], prep=str(root / "prep.npz")),
        multi=dict(id="multi", poses=[str(t0), str(t1)], scan_shifts=SHIFTS, dp_offsets=OFFSETS, grid=GRID,
                   pose_pacbeds=[str(root / "pac0.npz"), str(root / "pac1.npz")], **base),
        multi0=dict(id="multi0", poses=[str(t0), str(t1)], scan_shifts=SHIFTS, grid=GRID, **base))
    return cfgs


def pair(eq, name):
    return old.Dataset(copy.deepcopy(eq[name])), new.Dataset(copy.deepcopy(eq[name]))


def weights(seed, k=None):
    rng = np.random.default_rng(seed)
    return rng.uniform(-1, 1, (SIG, SIG) if k is None else (k, SIG, SIG)).astype(np.float32)


@pytest.mark.parametrize("name", ["single", "bare", "multi", "multi0"])
def test_dp_identical(eq, name):
    a, b = pair(eq, name)
    ny, nx = a.shape
    assert b.shape == a.shape
    rects = [(gy, gy + 1, gx, gx + 1) for gy in range(ny) for gx in range(nx)] + \
            [(0, ny, 0, nx), (1, 3, 2, 5), (ny - 1, ny, 0, nx)]
    for rect in rects:
        for poses in ([None, [0], [1], [1, 0], []] if a.dp_off.shape[0] > 1 else [None, [0]]):
            for inpaint in (True, False):
                da, na = a.dp(*rect, poses=poses, inpaint=inpaint)
                db, nb = b.dp(*rect, poses=poses, inpaint=inpaint)
                assert na == nb and db.dtype == np.float32 and np.array_equal(da, db), (rect, poses, inpaint)


@pytest.mark.parametrize("name", ["single", "bare", "multi"])
def test_pacbed_and_effective_weight_identical(eq, name):
    a, b = pair(eq, name)
    assert (a.pacbed is None) == (b.pacbed is None)
    if a.pacbed is not None:
        assert b.pacbed.dtype == np.float32 and np.array_equal(a.pacbed, b.pacbed)
    m = weights(1)
    for inpaint in (True, False):
        assert np.array_equal(a.effective_weight(m, inpaint), b.effective_weight(m, inpaint))
    assert np.array_equal(a.mask, b.mask) and np.array_equal(a.stop, b.stop) and np.array_equal(a.mask_idx, b.mask_idx)


@pytest.mark.parametrize("name", ["single", "bare", "multi0"])
@pytest.mark.parametrize("inpaint", [True, False])
def test_virtual_identical_without_dp_offsets(eq, name, inpaint):
    a, b = pair(eq, name)
    m = weights(2)
    ref = a.virtual(m, inpaint)
    for block in (1, 3, 16):
        img = b.virtual(m, inpaint, block=block)
        assert img.dtype == np.float32 and np.array_equal(img, ref), block


def _legacy_fixed_virtual(eq, m, inpaint):
    """Corrected multi-pose semantics computed with legacy code: per pose, the weight moved into that pose's
    frame (w_k[p] = m[p - off_k]) on a one-pose legacy dataset, summed in pose order in float32."""
    img = None
    for k in range(2):
        cfg = dict(eq["multi"], id=f"pose{k}", poses=[eq["multi"]["poses"][k]], scan_shifts=[SHIFTS[k]],
                   dp_offsets=[[0, 0]])
        cfg.pop("pose_pacbeds")
        part = old.Dataset(cfg).virtual(shift_image(m, [-OFFSETS[k][0], -OFFSETS[k][1]]), inpaint)
        img = part if img is None else img + part
    return img


@pytest.mark.parametrize("inpaint", [True, False])
def test_virtual_with_dp_offsets_is_corrected_legacy(eq, inpaint):
    a, b = pair(eq, "multi")
    m = weights(3)
    img = b.virtual(m, inpaint)
    assert np.array_equal(img, _legacy_fixed_virtual(eq, m, inpaint))
    assert not np.array_equal(img, a.virtual(m, inpaint))               # the pre-M1 result was different
    # ... and it is the virtual image of what dp() shows (float32 rounding of the per-pose sums: allclose)
    ny, nx = b.shape
    via_dp = np.array([[(b.dp(gy, gy + 1, gx, gx + 1, inpaint=inpaint)[0].astype(np.float64) * m).sum()
                        for gx in range(nx)] for gy in range(ny)])
    if inpaint:
        np.testing.assert_allclose(img, via_dp, rtol=1e-5, atol=1e-3)


@pytest.mark.parametrize("name", ["single", "multi0", "multi"])
def test_k_detectors_equal_separate_legacy_calls(eq, name):
    a, b = pair(eq, name)
    m = weights(4, k=3)
    img = b.virtual(m, True, block=4)
    assert img.shape == (3, *a.shape) and img.dtype == np.float32
    for k in range(3):
        ref = a.virtual(m[k], True) if name != "multi" else _legacy_fixed_virtual(eq, m[k], True)
        assert np.array_equal(img[k], ref), k
    flat = b.virtual(m.reshape(3, -1), True)                             # (K, n_sig) is accepted as well
    assert np.array_equal(flat, img)


def test_meta_identical(eq):
    """meta() has the protocol-v1 shape since M2 (calibration nested, plugin fields); every value the legacy meta
    carried is still there, byte-identical once serialised."""
    for name in eq:
        a, b = pair(eq, name)
        old_m, new_m = a.meta(), b.meta()
        for k in ("id", "name", "shape", "grid", "sig", "n_poses", "inpaint", "layers"):
            assert json.dumps(new_m[k]) == json.dumps(old_m[k]), (name, k)
        assert json.dumps(new_m["calib"]["centre"]) == json.dumps(old_m["centre"])
        assert json.dumps(new_m["calib"]["mrad_per_px"]) == json.dumps(old_m["mrad_per_px"])
        assert old_m["spots"] is None and new_m["plugins"] == new_m["detectors"] == new_m["overlay_groups"] == []
