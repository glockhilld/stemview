"""Dataset.effective_weight / Dataset.virtual vs independent dense-volume references.

Weight kinds: "dyadic" (k/8 in [-1, 1], every intermediate exactly representable -> bit-exact comparison),
"random" (float32 uniform [-1, 1) -> float32-tolerance comparison), "disk" (0/1 detector -> bit-exact).
"""
import numpy as np
import pytest

SIG = 512                                   # synthetic detector size (conftest)
NPIX = SIG * SIG

RTOL, ATOL = 2e-6, 1e-3


def _weight(kind, seed=0):
    rng = np.random.default_rng(seed)
    if kind == "dyadic":
        return (rng.integers(-8, 9, (SIG, SIG)) / 8).astype(np.float32)
    if kind == "random":
        return rng.uniform(-1, 1, (SIG, SIG)).astype(np.float32)
    if kind == "disk":
        yy, xx = np.mgrid[:SIG, :SIG]
        return (((yy - 240) ** 2 + (xx - 246) ** 2) < 20.5 ** 2).astype(np.float32)
    raise ValueError(kind)


def _compare(img, ref, kind):
    assert img.dtype == np.float32 and img.shape == ref.shape
    if kind == "random":
        np.testing.assert_allclose(img, ref, rtol=RTOL, atol=ATOL)
    else:
        assert np.array_equal(img, ref.astype(np.float32))


@pytest.fixture
def specs(synth):
    s = dict(synth.specs)
    s["multi0"] = s["multi"].variant("multi0", align=dict(dp_offsets=[[0, 0], [0, 0]]))   # aligned detectors
    return s


# --------------------------------------------------------------------------- effective weight
@pytest.mark.parametrize("name", ["single", "multi", "bare"])
@pytest.mark.parametrize("inpaint", [True, False])
@pytest.mark.parametrize("kind", ["dyadic", "random"])
def test_effective_weight_formula(synth, make_ds, name, inpaint, kind):
    """m_eff = m * valid + W^T m[mask]  (inpaint and W), else m * valid."""
    spec = synth.specs[name]
    ds = make_ds(spec)
    m = _weight(kind, 1)
    m0 = m.copy()
    eff = ds.effective_weight(m, inpaint)
    assert np.array_equal(m, m0)                                   # input untouched
    assert eff.dtype == np.float64 and eff.shape == (NPIX,)
    ref = synth.ref_effective_weight(m, inpaint, spec.has_W)
    if kind == "dyadic":
        assert np.array_equal(eff, ref)
    else:
        np.testing.assert_allclose(eff, ref, rtol=1e-12, atol=1e-12)
    assert not eff[synth.mpix].any()                               # masked pixels never weighted directly


def test_inpainting_identity(synth, make_ds):
    """sum(inpaint(f) * m) == f . m_eff for arbitrary frames: the identity virtual() relies on."""
    ds = make_ds("single")
    m = _weight("random", 2).astype(np.float64)
    eff = ds.effective_weight(m, True)
    for k, (py, px) in [(0, (1, 2)), (0, (3, 4)), (1, (5, 8)), (1, (0, 0))]:
        f = synth.raw(k, py, px)
        np.testing.assert_allclose(synth.inpaint(f) @ m.ravel(), f @ eff, rtol=1e-12)


# --------------------------------------------------------------------------- virtual: pinned current semantics
@pytest.mark.parametrize("name", ["single", "multi", "bare", "multi0"])
@pytest.mark.parametrize("inpaint", [True, False])
@pytest.mark.parametrize("kind", ["dyadic", "random", "disk"])
def test_virtual_matches_reference(synth, make_ds, specs, name, inpaint, kind):
    """Current behaviour: frames are aligned to frame 0 *first*, then the mask (frame-0 coordinates) is
    inpainted (inpaint=True and W present) or zeroed (otherwise)."""
    spec = specs[name]
    w = _weight(kind)
    img = make_ds(spec).virtual(w, inpaint)
    assert img.shape == spec.shape
    _compare(img, synth.ref_virtual(spec, w, inpaint, "code"), kind)


@pytest.mark.parametrize("name", ["single", "multi0"])
@pytest.mark.parametrize("kind", ["dyadic", "random"])
def test_virtual_equals_sum_of_dp_frames(synth, make_ds, specs, name, kind):
    """With zero DP offsets and inpainting: virtual == per-pixel sum(inpainted aligned frame * weight)."""
    spec = specs[name]
    w = _weight(kind, 3)
    ds = make_ds(spec)
    img = ds.virtual(w, True)
    _compare(img, synth.ref_virtual(spec, w, True, "dp"), kind)
    ny, nx = spec.shape
    from_dp = np.array([[float((ds.dp(gy, gy + 1, gx, gx + 1)[0].astype(np.float64) * w).sum())
                         for gx in range(nx)] for gy in range(ny)])
    np.testing.assert_allclose(img, from_dp, rtol=RTOL, atol=ATOL)


def test_virtual_multi_with_dp_offsets(synth, make_ds):
    """With nonzero dp_offsets the mask applies in each pose's own detector frame, before alignment, as in dp();
    correcting after alignment (in frame 0) would give another image."""
    spec = synth.specs["multi"]
    w = _weight("dyadic", 4)
    ds = make_ds(spec)
    for inpaint in (True, False):
        img = ds.virtual(w, inpaint)
        assert np.array_equal(img, synth.ref_virtual(spec, w, inpaint, "code").astype(np.float32))
        wrong = np.zeros(spec.shape)                                # align, then correct in frame 0
        for gy in range(spec.shape[0]):
            for gx in range(spec.shape[1]):
                for k in range(spec.n_poses):
                    f = synth.raw(spec.pose_ids[k], *spec.pose_coords(k, gy, gx))
                    if f is not None:
                        a = synth.align(f, spec.dp_offsets[k])
                        wrong[gy, gx] += (synth.inpaint(a) if inpaint else synth.zero_mask(a)) @ w.ravel()
        assert not np.allclose(img, wrong)


def test_virtual_consistent_with_dp_for_dp_offsets(synth, make_ds):
    # the virtual image is the virtual image of the frames dp() shows
    spec = synth.specs["multi"]
    w = _weight("dyadic", 4)
    img = make_ds(spec).virtual(w, True)
    assert np.array_equal(img, synth.ref_virtual(spec, w, True, "dp").astype(np.float32))


def test_virtual_inpaint_false_drops_masked_pixels(synth, make_ds):
    """Pin: virtual(inpaint=False) zeroes masked pixels, whereas dp(inpaint=False) shows their raw values."""
    spec = synth.specs["single"]
    ds = make_ds(spec)
    w = np.zeros((SIG, SIG), np.float32)
    w.ravel()[synth.mpix] = 1                                       # detector = exactly the masked pixels
    assert not ds.virtual(w, inpaint=False).any()
    raw_dp = ds.dp(0, 1, 1, 2, inpaint=False)[0]
    assert (raw_dp.ravel()[synth.mpix] * 1).sum() > 0               # dp still shows the hot pixels
    inp = ds.virtual(w, inpaint=True)
    assert np.array_equal(inp, synth.ref_virtual(spec, w, True, "dp").astype(np.float32))


def test_virtual_block_size_and_input_untouched(make_ds):
    ds = make_ds("multi")
    w = _weight("random", 5)
    w0 = w.copy()
    imgs = [ds.virtual(w, True, block=b) for b in (1, 2, 4, 16, 100)]
    assert np.array_equal(w, w0)
    for im in imgs[1:]:
        assert np.array_equal(im, imgs[0])


def test_virtual_rows_without_frames_are_zero(make_ds):
    img = make_ds("multi").virtual(np.ones((SIG, SIG), np.float32), False)
    assert img[5, 0] == 0 and img[5, 1] == 0 and img[0, 8] == 0       # no pose covers these
    assert (np.delete(img.ravel(), [5 * 9, 5 * 9 + 1, 8]) > 0).all()


# --------------------------------------------------------------------------- progress / cancel
def test_virtual_progress_per_block(synth, make_ds):
    spec = synth.specs["single"]
    ds = make_ds(spec)
    w = _weight("dyadic", 6)
    calls = []
    img = ds.virtual(w, True, block=2, progress=lambda im, done: calls.append((im.copy(), done)))
    assert [d for _, d in calls] == [2, 4, 6]
    for snap, done in calls:
        assert snap.shape == spec.shape and snap.dtype == np.float32
        assert np.array_equal(snap[:done], img[:done])
        assert not snap[done:].any()
    assert np.array_equal(img, synth.ref_virtual(spec, w, True, "code").astype(np.float32))


def test_virtual_progress_default_block_single_call(make_ds):
    calls = []
    make_ds("multi").virtual(_weight("disk"), True, progress=lambda im, done: calls.append(done))
    assert calls == [6]


def test_virtual_cancel_immediately(make_ds):
    calls = []
    out = make_ds("single").virtual(_weight("disk"), True, block=2, cancel=lambda: True,
                                    progress=lambda im, done: calls.append(done))
    assert out is None and calls == []


def test_virtual_cancel_after_first_block(make_ds):
    answers = iter([False, True, True])
    calls = []
    out = make_ds("single").virtual(_weight("disk"), True, block=2, cancel=lambda: next(answers),
                                    progress=lambda im, done: calls.append(done))
    assert out is None and calls == [2]


def test_virtual_cancel_false_completes(make_ds):
    ds = make_ds("single")
    w = _weight("disk")
    assert np.array_equal(ds.virtual(w, True, block=2, cancel=lambda: False), ds.virtual(w, True))


@pytest.mark.parametrize("inpaint", [True, False])
def test_k_detectors_equal_separate_calls(make_ds, inpaint):
    """Two poses with detector offsets, arbitrary float weights: every image is bit-identical to its own pass."""
    ds = make_ds("multi")
    w = np.random.default_rng(4).uniform(-1, 1, (3, SIG, SIG)).astype(np.float32)
    img = ds.virtual(w, inpaint, block=4)
    assert img.shape == (3, *ds.shape) and img.dtype == np.float32
    for k in range(3):
        assert np.array_equal(img[k], ds.virtual(w[k], inpaint)), k
    assert np.array_equal(ds.virtual(w.reshape(3, -1), inpaint), img)               # (K, n_sig) is accepted as well
