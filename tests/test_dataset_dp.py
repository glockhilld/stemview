"""Dataset.dp and PACBED: summed, inpainted, DP-aligned frames vs an independent dense-volume reference.

All comparisons are exact: counts are integers and the inpainting weights are dyadic.
"""
import numpy as np
import pytest

SIG = 512                                   # synthetic detector size (conftest); stemview.data has no SIG since M1
NPIX = SIG * SIG



def _check(ds, synth, spec, rect, poses=None, inpaint=True):
    img, n = ds.dp(*rect, poses=poses, inpaint=inpaint)
    ref, nref = synth.ref_dp(spec, *rect, poses=poses, inpaint=inpaint)
    assert img.dtype == np.float32 and img.shape == (SIG, SIG)
    assert n == nref, (rect, poses, inpaint)
    assert np.array_equal(img, ref.astype(np.float32)), (rect, poses, inpaint)
    return img, n


@pytest.mark.parametrize("name", ["single", "multi", "bare"])
@pytest.mark.parametrize("inpaint", [True, False])
def test_dp_every_single_pixel(synth, make_ds, name, inpaint):
    spec = synth.specs[name]
    ds = make_ds(spec)
    ny, nx = spec.shape
    for gy in range(ny):
        for gx in range(nx):
            _check(ds, synth, spec, (gy, gy + 1, gx, gx + 1), inpaint=inpaint)


RECTS = [(0, 6, 0, 9),          # whole grid
         (1, 4, 2, 7),          # interior
         (0, 1, 0, 9),          # top row: multi pose 1 is off-scan (py = -1)
         (5, 6, 0, 9),          # bottom row: multi pose 0 is off-scan (py = 6)
         (0, 6, 0, 2),          # left columns: multi pose 1 is off-scan (px < 0)
         (0, 6, 8, 9),          # right column: multi pose 0 is off-scan (px = 9)
         (2, 5, 3, 6)]          # contains the dense frame


@pytest.mark.parametrize("rect", RECTS)
@pytest.mark.parametrize("inpaint", [True, False])
@pytest.mark.parametrize("poses", [None, [0], [1], [1, 0]])
def test_dp_rectangles_multi(synth, make_ds, rect, inpaint, poses):
    spec = synth.specs["multi"]
    _check(make_ds(spec), synth, spec, rect, poses=poses, inpaint=inpaint)


@pytest.mark.parametrize("rect", RECTS)
@pytest.mark.parametrize("inpaint", [True, False])
def test_dp_rectangles_single(synth, make_ds, rect, inpaint):
    spec = synth.specs["single"]
    _check(make_ds(spec), synth, spec, rect, inpaint=inpaint)


def test_dp_frame_counts_multi(make_ds):
    ds = make_ds("multi")
    # grid [1,7,1,10]; pose 0 at (gy+1, gx+1) on 6x9, pose 1 at (gy-1, gx-2) on 7x9
    assert ds.dp(0, 6, 0, 9)[1] == 5 * 8 + 5 * 7
    assert ds.dp(0, 6, 0, 9, poses=[0])[1] == 40
    assert ds.dp(0, 6, 0, 9, poses=[1])[1] == 35
    assert ds.dp(0, 1, 0, 9)[1] == 8                     # top row: pose 0 only
    assert ds.dp(5, 6, 0, 9)[1] == 7                     # bottom row: pose 1 only
    for corner in [(5, 6, 0, 1), (5, 6, 1, 2), (0, 1, 8, 9)]:   # no pose covers these
        img, n = ds.dp(*corner)
        assert n == 0 and not img.any()


def test_dp_empty_pose_list(make_ds):
    img, n = make_ds("multi").dp(0, 6, 0, 9, poses=[])
    assert n == 0 and img.dtype == np.float32 and not img.any()


def test_dp_empty_frame_counts_as_frame(synth, make_ds):
    ey, ex = synth.EMPTY[0]
    img, n = make_ds("single").dp(ey, ey + 1, ex, ex + 1)
    assert n == 1 and not img.any()


def test_dp_scan_and_detector_mapping_explicit(synth, make_ds):
    """pose-k scan coords = (gy + y0 - dy_k, gx + x0 - dx_k); pose-k pixel p -> frame-0 pixel p - dp_offset_k.

    Written per event (index arithmetic on the CSR entries) rather than with array shifts.
    """
    ds = make_ds("multi")
    y0, x0 = 1, 1
    shifts, offs = [(0, 0), (2, 3)], [(0, 0), (1, -2)]
    for k in (0, 1):
        vol = synth.vols[k]
        for gy in range(6):
            for gx in range(9):
                py, px = gy + y0 - shifts[k][0], gx + x0 - shifts[k][1]
                img, n = ds.dp(gy, gy + 1, gx, gx + 1, poses=[k], inpaint=False)
                if not (0 <= py < vol.shape[0] and 0 <= px < vol.shape[1]):
                    assert n == 0 and not img.any()
                    continue
                assert n == 1
                ref = np.zeros((SIG, SIG), np.float32)
                ys, xs = np.nonzero(vol[py, px])
                for sy, sx in zip(ys, xs):
                    qy, qx = sy - offs[k][0], sx - offs[k][1]
                    if 0 <= qy < SIG and 0 <= qx < SIG:
                        ref[qy, qx] += vol[py, px, sy, sx]
                assert np.array_equal(img, ref), (k, gy, gx)


def test_dp_inpaint_replaces_only_masked_pixels(synth, make_ds):
    spec = synth.specs["single"]
    ds = make_ds(spec)
    raw, _ = ds.dp(0, 6, 0, 9, inpaint=False)
    inp, _ = ds.dp(0, 6, 0, 9, inpaint=True)
    m = synth.mask
    assert np.array_equal(raw[~m], inp[~m])
    assert (raw[m] >= synth.GARBAGE).sum() > 10                      # hot garbage is really there ...
    assert inp[m].max() < synth.GARBAGE                              # ... and replaced by neighbour means
    assert np.array_equal(inp.ravel()[synth.mpix],
                          (raw.ravel().astype(np.float64)[synth.nbr] * synth.nbw).sum(1).astype(np.float32))


def test_dp_without_W_ignores_inpaint_flag(synth, make_ds):
    ds = make_ds("bare")
    assert ds.W is None
    for rect in [(0, 6, 0, 9), (3, 4, 4, 5)]:
        a, na = ds.dp(*rect, inpaint=True)
        b, nb = ds.dp(*rect, inpaint=False)
        assert na == nb and np.array_equal(a, b)
        assert np.array_equal(a, synth.vols[0][rect[0]:rect[1], rect[2]:rect[3]].sum((0, 1)))


def test_dp_dense_frame(synth, make_ds):
    dy, dx = synth.DENSE
    img, n = make_ds("single").dp(dy, dy + 1, dx, dx + 1, inpaint=False)
    assert n == 1 and np.count_nonzero(img) >= NPIX // 2


def test_shuffled_mask_idx_matches_sorted(synth, make_ds):
    """multi uses an explicit, shuffled mask_idx with W rows in that order; result must not depend on order."""
    spec = synth.specs["multi"]
    a = make_ds(spec)
    b = make_ds(spec.variant(prep=str(synth.files["prep"]), laplace=str(synth.files["W"])))
    assert not np.array_equal(a.mask_idx, b.mask_idx) and np.array_equal(np.sort(a.mask_idx), b.mask_idx)
    for rect in [(0, 6, 0, 9), (2, 3, 3, 4)]:
        assert np.array_equal(a.dp(*rect)[0], b.dp(*rect)[0])
    assert np.array_equal(a.pacbed, b.pacbed)


# --------------------------------------------------------------------------- PACBED
def test_pacbed_from_pacbed_npz(synth, make_ds):
    ds = make_ds("single")
    ref = synth.inpaint(synth.vols[0].sum((0, 1), dtype=np.float64).ravel()).reshape(SIG, SIG)
    assert ds.pacbed.dtype == np.float32 and ds.pacbed.shape == (SIG, SIG)
    assert np.array_equal(ds.pacbed, ref.astype(np.float32))
    # pacbed of a single pose == dp of the full grid (inpainting is linear)
    assert np.array_equal(ds.pacbed, ds.dp(0, 6, 0, 9)[0])


def test_pacbed_from_pose_pacbeds(synth, make_ds):
    ds = make_ds("multi")
    ref = np.zeros(NPIX)
    for k in range(2):
        s = synth.vols[k].sum((0, 1), dtype=np.float64).ravel()
        ref += synth.align(synth.inpaint(s), synth.specs["multi"].dp_offsets[k])
    assert ds.pacbed.dtype == np.float32 and ds.pacbed.shape == (SIG, SIG)
    assert np.array_equal(ds.pacbed, ref.reshape(SIG, SIG).astype(np.float32))


def test_pose_pacbeds_take_precedence_over_pacbed(synth, make_ds):
    spec = synth.specs["multi"]
    a = make_ds(spec)
    b = make_ds(spec.variant(pacbed=str(synth.files["pacbed"])))
    assert np.array_equal(a.pacbed, b.pacbed)


def test_pacbed_without_W_is_raw(synth, make_ds):
    spec = synth.specs["bare"].variant(pacbed=str(synth.files["pacbed"]))
    ds = make_ds(spec)
    assert np.array_equal(ds.pacbed, synth.vols[0].sum((0, 1)))
    assert make_ds("bare").pacbed is None
