"""Centre of mass: the sums against plain numpy, the maps against a potential whose gradient was put into the data, the
rotation fit, bad pixels, and how all of it reaches the client and the command line."""
import json
import tomllib

import numpy as np
import pytest
import scipy.sparse as sp

from helpers import random_volume, write_raw_csr
from stemview import cli, headless
from stemview.com import (ComRequest, com_request, divergence, fit_rotation, integrate, noise, subtract_plane, to_scan)
from stemview.data import Dataset
from stemview.errors import ConfigError
from stemview.overview import bad_pixels
from test_server_ws import ask, connect, recv, ws_session

NAV, SIG, R = (40, 52), (48, 56), 9.0
CENTRE = (24.3, 27.6)
GY, GX = np.mgrid[:NAV[0], :NAV[1]].astype(float)
YY, XX = np.mgrid[:SIG[0], :SIG[1]].astype(float)


def potential(seed=1):
    rng = np.random.default_rng(seed)
    return sum(a * np.exp(-((GY - y) ** 2 + (GX - x) ** 2) / (2 * s * s)) for a, y, x, s in
               zip(rng.uniform(4, 9, 14), rng.uniform(0, NAV[0], 14), rng.uniform(0, NAV[1], 14), rng.uniform(3, 5, 14)))


def detector_shift(field, rotation, flip):
    """Scan axes -> detector axes, the inverse of what stemview does, written with a matrix."""
    t = np.radians(rotation)
    x, y = np.einsum("ij,j...->i...", np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]), field)
    return np.stack([x, -y if flip else y])


def frames(shift, counts=4000.0, seed=0, empty=()):
    """(ny, nx, sy, sx) Poisson counts of a soft disk moved by shift = (x, y)."""
    r = np.hypot(YY - (CENTRE[0] + shift[1][..., None, None]), XX - (CENTRE[1] + shift[0][..., None, None]))
    d = 1 / (1 + np.exp((r - R) / 0.5))
    vol = np.random.default_rng(seed).poisson(counts * d / (np.pi * R * R)).astype("<u2")
    for y, x in empty:
        vol[y, x] = 0
    return vol


@pytest.fixture(scope="module")
def scan(tmp_path_factory):
    """A rotated, flipped detector, a drifting beam and some empty frames, as a mapped .npy file."""
    phi = potential()
    field = np.stack([np.gradient(phi, axis=1), np.gradient(phi, axis=0)])
    drift = np.stack([0.02 * GX - 0.03 * GY, 0.01 * GX + 0.02 * GY]) + np.array([-0.4, 0.7])[:, None, None]
    vol = frames(detector_shift(field, 34.0, True) + drift, empty=[(0, 0), (7, 9), (7, 10), (33, 50)])
    root = tmp_path_factory.mktemp("com")
    np.save(root / "scan.npy", vol)
    return root, vol, phi, field


def dataset(path, **tables):
    return Dataset(dict(schema=1, id="scan", source=dict(reader="frames", poses=[str(path)]), **tables))


def corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(a[ok], b[ok])[0, 1]


def run(capsys, *argv):
    code = cli.main([str(a) for a in argv])
    return code, json.loads(capsys.readouterr().out)


# --------------------------------------------------------------------------- sums and vectors
def test_shifts_match_numpy(scan):
    root, vol, *_ = scan
    ds = dataset(root / "scan.npy", calib=dict(centre=list(CENTRE)))
    region = dict(kind="disk", cy=22.0, cx=30.0, r1=14.0)
    img, info = headless.com(ds, ("x", "y", "magnitude"), region, descan=False)
    v = vol.astype(float) * (np.hypot(YY - 22, XX - 30) < 14)
    with np.errstate(invalid="ignore"):
        x, y = (v * XX).sum((2, 3)) / v.sum((2, 3)) - CENTRE[1], (v * YY).sum((2, 3)) / v.sum((2, 3)) - CENTRE[0]
    np.testing.assert_allclose(img, np.stack([x, y, np.hypot(x, y)]), atol=2e-5)
    assert np.isnan(img[:, 7, 9]).all() and info["stats"][0]["nan"] == 4
    assert [d["unit"] for d in info["display"]] == ["px"] * 3 and info["com"]["bad"] == dict(hot=0, dead=0)
    assert "rotation not calibrated" in info["names"][0] and "disk r 14 px" in info["names"][0]


def test_one_pose_of_several(tmp_path):
    """Poses are never summed; pose 1 alone is the dataset made of it, seen through its shifts."""
    vols = [random_volume(np.random.default_rng(k), (6, 7), (20, 24), per_frame=60) for k in (1, 2)]
    tomls = [str(write_raw_csr(tmp_path, f"p{k}", v)) for k, v in enumerate(vols)]
    both = Dataset(dict(schema=1, id="both", source=dict(poses=tomls),
                        align=dict(scan_shifts=[[0, 0], [1, 2]], dp_offsets=[[0, 0], [2, -1]])))
    region = dict(kind="rect", y0=4, y1=16, x0=4, x1=18)
    img, info = headless.com(both, ("x", "y"), region, pose=1, descan=False)
    assert "pose 1" in info["names"][0]
    v, (y, x) = np.zeros((20, 24)), (3, 5)
    v[:-2, 1:] = vols[1][y - 1, x - 2][2:, :-1]                       # grid (3, 5) of pose 1, moved to frame 0
    v = v[4:16, 4:18]
    assert img[0, y, x] == pytest.approx((v.sum(0) @ np.arange(4, 18)) / v.sum() - 11.5, abs=1e-5)
    assert img[1, y, x] == pytest.approx((v.sum(1) @ np.arange(4, 16)) / v.sum() - 9.5, abs=1e-5)
    assert np.isnan(img[:, 0]).all() and np.isnan(img[:, :, 1]).all()  # outside pose 1's scan
    with pytest.raises(ConfigError, match="no pose 2"):
        headless.com(both, pose=2)


# --------------------------------------------------------------------------- physics
@pytest.mark.parametrize("rotation, flip", [(0, False), (34, True), (-71.5, False), (89, True), (12, False)])
def test_rotation_is_found_with_drift_and_empty_frames(rotation, flip):
    phi = potential(3)
    field = np.stack([np.gradient(phi, axis=1), np.gradient(phi, axis=0)])
    v = detector_shift(field, rotation, flip) + np.stack([0.05 * GX, 0.1 * GY - 0.02 * GX]) + 3
    v += np.random.default_rng(0).normal(0, 0.03, v.shape)
    v[:, 5:8, 9] = v[:, 20, 30:33] = np.nan
    f = fit_rotation(v)
    assert f["ok"] and f["flip"] == flip and abs((f["rotation_deg"] - rotation + 90) % 180 - 90) < 0.5, f
    back = to_scan(subtract_plane(v), f["rotation_deg"], flip)
    assert abs(corr(back[0], field[0])) > 0.9


def test_lamellae_do_not_tell_the_flip_and_noise_tells_nothing():
    v = detector_shift(np.stack([np.sin(GX / 4), 0 * GX]), 25, False) + np.random.default_rng(0).normal(0, 0.02, (2, *NAV))
    f = fit_rotation(v)
    assert f["ok"] and f["flip"] is None and abs(f["rotation_deg"] - 25) < 2, f
    for bad in (np.random.default_rng(1).normal(size=(2, *NAV)), np.full((2, *NAV), np.nan), np.zeros((2, *NAV)),
                np.random.default_rng(1).normal(size=(2, 1, 30))):
        assert not fit_rotation(bad)["ok"]


def test_icom_is_the_potential_whatever_the_centre(scan):
    root, _, phi, _ = scan
    imgs = []
    for off in (0, 1):
        ds = dataset(root / "scan.npy", calib=dict(centre=[CENTRE[0] + off, CENTRE[1] - off]))
        img, info = headless.com(ds, ("icom", "dcom"), rotation_deg="auto")
        assert info["com"]["fit"]["ok"] and info["com"]["flip"] is True
        assert abs((info["com"]["rotation_deg"] - 34 + 90) % 180 - 90) < 0.5
        imgs.append(img)
    assert corr(imgs[0][0], imgs[1][0]) > 0.99                          # (the region moved with the centre)
    want = phi - np.nanmean(phi)
    ramp = subtract_plane(np.stack([np.gradient(phi, axis=1), np.gradient(phi, axis=0)]))
    assert abs(corr(imgs[0][0], integrate(ramp))) > 0.995 and abs(corr(imgs[0][0], want)) > 0.9
    assert abs(corr(imgs[0][1], divergence(ramp))) > 0.9


def test_integrate_inverts_the_gradient():
    ny, nx = 30, 41
    y, x = np.arange(ny)[:, None], np.arange(nx)
    phi = np.zeros((ny, nx)); v = np.zeros((2, ny, nx))
    for a, m, n in ((2.0, 1, 0), (1.0, 0, 3), (0.7, 5, 2)):             # a field with an even continuation: exact
        ky, kx = np.pi * m / ny, np.pi * n / nx
        phi += a * np.cos(ky * (y + 0.5)) * np.cos(kx * (x + 0.5))
        v[0] -= a * kx * np.cos(ky * (y + 0.5)) * np.sin(kx * (x + 0.5))
        v[1] -= a * ky * np.sin(ky * (y + 0.5)) * np.cos(kx * (x + 0.5))
    np.testing.assert_allclose(integrate(v), phi, atol=1e-12)
    ramp = integrate(np.stack([np.ones((ny, nx)), np.zeros((ny, nx))]))  # not periodic: still a ramp, up to the edge
    np.testing.assert_allclose(np.diff(ramp, axis=1)[:, 5:-5], 1, atol=0.12)
    k = 2 * np.pi / 20
    wave = np.stack([np.broadcast_to(-k * np.sin(k * (np.arange(40) + 0.5)), (40, 40)), np.zeros((40, 40))])
    np.testing.assert_allclose(integrate(wave, 20), integrate(wave) / 2, atol=1e-12)
    wave[:, 3, 4] = np.nan
    assert np.isnan(integrate(wave)[3, 4]) and np.isfinite(integrate(wave)).sum() == 1599


def test_units(scan, tmp_path):
    """A phase in rad: shift [1/nm] = gradient / 2 pi."""
    root, *_ = scan
    kw = dict(k_per_px=0.05, k_unit="1/nm", ht_kv=200.0, scan_step=2.0, scan_unit="Å", rotation_deg=34.0, flip=True)
    px, _ = headless.com(dataset(root / "scan.npy", calib=dict(rotation_deg=34.0, flip=True)), ("x", "icom", "dcom"))
    img, info = headless.com(dataset(root / "scan.npy", calib=kw), ("x", "icom", "dcom"))
    assert [d["unit"] for d in info["display"]] == ["mrad", "rad", "mrad/Å"] and "rotation 34° flipped" in info["names"][0]
    mrad = 0.05 * 2.50793
    np.testing.assert_allclose(img[0], px[0] * mrad, rtol=1e-3)
    np.testing.assert_allclose(img[1], px[1] * 2 * np.pi * 0.05 * 0.2, rtol=1e-3)
    np.testing.assert_allclose(img[2], px[2] * mrad / 2, rtol=1e-3)


def test_direction_is_blank_where_there_is_only_noise():
    ds = type("D", (), {})()
    v = np.random.default_rng(0).normal(0, 0.1, (2, 40, 40))
    assert noise(v[0]) == pytest.approx(0.1, rel=0.1) and noise(GX * 3 + GY) < 1e-9
    v[0, :, 20:] += 5
    from stemview.com import Com
    from stemview.core import Calibration
    ds.calib, ds.sig_shape, ds.n_poses, ds.mrad_per_px, ds.centre = Calibration((0, 0)), (1, 1), 1, 0, (0, 0)
    sums = np.stack([np.ones((40, 40)), v[1], v[0]]).astype(np.float32)
    img, info = Com(ds, sums, {}).maps(ComRequest(("direction",), dict(kind="disk", cy=0, cx=0, r1=1), descan=False))
    assert np.isfinite(img[0, :, 20:]).all() and np.abs(img[0, :, 20:]).max() < 6
    assert np.isnan(img[0, :, :20]).mean() > 0.4 and info["display"][0]["range"] == [-180, 180]


# --------------------------------------------------------------------------- bad pixels
def test_bad_pixels_stand_alone():
    rng = np.random.default_rng(0)
    disk = 300.0 / (1 + np.exp((np.hypot(YY - 24, XX - 27) - R) / 0.6)) + 2
    spots = sum(900 * np.exp(-((YY - y) ** 2 + (XX - x) ** 2) / (2 * 0.6 ** 2)) for y, x in ((8, 8), (40.5, 44), (10.3, 47.6)))
    img = rng.poisson(disk + spots).astype(float)
    assert not any(b.any() for b in bad_pixels(img))
    for scale in (1.0, 0.01, 350.0):                                    # detector units are not counts
        bad = img * scale
        bad[30, 5] = bad[30, 6] = 300 * scale; bad[0, 20] = 400 * scale; bad[24, 27] = 9000 * scale; bad[22, 30] = 0
        hot, dead = bad_pixels(bad)
        assert np.argwhere(hot).tolist() == [[0, 20], [24, 27], [30, 5], [30, 6]] and np.argwhere(dead).tolist() == [[22, 30]]
    sparse = rng.poisson(0.05, (64, 64)).astype(float)                  # hardly any counts: nothing to say
    assert not any(b.any() for b in bad_pixels(sparse)) and not any(b.any() for b in bad_pixels(np.zeros((9, 9))))


@pytest.mark.parametrize("sigma", [0.3, 0.45])
def test_a_sharp_spot_is_no_hot_pixel(sigma):
    """A parallel beam on one pixel, or split between two."""
    from scipy.special import erf

    def part(at, n):                                                    # of the spot in every pixel of an axis
        return np.diff(erf((np.arange(n + 1) - 0.5 - at) / (sigma * 2 ** 0.5))) / 2
    for x in (31, 31.5):
        img = np.random.default_rng(0).poisson(2e5 * part(24, SIG[0])[:, None] * part(x, SIG[1]) + 1).astype(float)
        assert not any(b.any() for b in bad_pixels(img)), (sigma, x)


@pytest.mark.parametrize("background", [-1.0, 0.0, 0.05])
def test_a_subtracted_background_makes_no_dead_pixels(background):
    rng = np.random.default_rng(0)
    disk = 1e5 / (1 + np.exp((np.hypot(YY - 24, XX - 27) - R) / 0.6))
    img = disk + 2304 * background + rng.normal(0, 150, SIG)
    img[20, 25] = 0; img[2, 3] = 1e5
    hot, dead = bad_pixels(img)
    assert np.argwhere(hot).tolist() == [[2, 3]] and np.argwhere(dead).tolist() == [[20, 25]]


def masked(vol, root, rows, scale=1.0):
    """Config tables: detector rows masked, each inpainted as the mean of the rows around the gap."""
    mask = np.zeros(SIG, bool); mask[rows] = True
    a, b = min(rows) - 1, max(rows) + 1
    n = SIG[1]
    W = sp.csr_matrix((np.full(2 * n * len(rows), 0.5), (np.repeat(np.arange(n * len(rows)), 2),
                      np.concatenate([[a * n + x, b * n + x] for _ in rows for x in range(n)]))), (n * len(rows), n * SIG[0]))
    np.save(root / "mask.npy", mask); sp.save_npz(root / "W.npz", W)
    return dict(correction=dict(mask=str(root / "mask.npy"), inpaint=str(root / "W.npz")))


def test_a_hot_pixel_beside_an_inpainted_gap_is_left_out_as_well(scan, tmp_path):
    vol = scan[1].copy()
    hot = vol.copy()
    hot[:, :, 27, 30] = 3000 + (np.arange(NAV[1]) * 60).astype("<u2")
    np.save(tmp_path / "a.npy", vol); np.save(tmp_path / "b.npy", hot)
    tables = masked(vol, tmp_path, [28, 29])
    (a, _), (b, info) = (headless.com(dataset(tmp_path / f, **tables), ("x", "y")) for f in ("a.npy", "b.npy"))
    assert info["com"]["bad"] == dict(hot=1, dead=0) and np.nanmax(np.abs(a - b)) < 0.15 and corr(a[1], b[1]) > 0.99


def test_single_counts_beside_an_inpainted_gap_are_not_hot(tmp_path):
    rng = np.random.default_rng(0)
    img = rng.poisson(0.02, (96, 96)).astype(float)
    mask = np.zeros((96, 96), bool); mask[40:42] = True
    img[mask] = 1e-6                                                    # what an inpainting operator leaves behind
    assert not any(b.any() for b in bad_pixels(img, mask))


def test_a_defect_of_several_poses_is_found_on_the_detector(scan, tmp_path):
    """The aligned sum of poses with offsets dilutes a defect; the raw one does not."""
    vols = [scan[1].copy() for _ in range(3)]
    for v in vols:
        v[:, :, 20, 30] = 0; v[:, :, 5, 5] = 60
    tomls = [str(write_raw_csr(tmp_path, f"p{k}", v)) for k, v in enumerate(vols)]
    ds = Dataset(dict(schema=1, id="three", source=dict(poses=tomls), align=dict(dp_offsets=[[0, 0], [2, 1], [-1, 3]])))
    hot, dead = ds.overview().bad
    assert np.argwhere(hot).tolist() == [[5, 5]] and np.argwhere(dead).tolist() == [[20, 30]]
    for k in range(3):
        assert headless.com(ds, pose=k, region=dict(kind="disk", cy=24, cx=27, r1=14))[1]["com"]["bad"] == dict(hot=0, dead=1)


def test_float_data_with_nan_pixels_and_blank_frames(scan, tmp_path):
    """EMPAD-like: 150 units per electron, readout noise around 0, a broken pixel, some frames without beam."""
    vol = scan[1] * np.float32(150) + np.random.default_rng(0).normal(0, 40, scan[1].shape).astype("<f4")
    np.save(tmp_path / "clean.npy", vol)
    blank = [(3, 4), (3, 5), (20, 7), (31, 40)]
    for y, x in blank:
        vol[y, x] = np.random.default_rng(y + x).normal(0.02, 40, SIG)
    vol[:, :, 20, 30] = np.nan
    np.save(tmp_path / "f.npy", vol)
    good, _ = headless.com(dataset(tmp_path / "clean.npy"), ("x", "icom"))
    img, info = headless.com(dataset(tmp_path / "f.npy"), ("x", "icom"))
    empty = set(map(tuple, np.argwhere(np.isnan(img[0])).tolist()))
    assert empty == {(0, 0), (7, 9), (7, 10), (33, 50), *blank} and info["com"]["bad"]["dead"] == 1
    assert info["com"]["fit"]["ok"] and corr(img[0], good[0]) > 0.99 and corr(img[1], good[1]) > 0.99
    ds = dataset(tmp_path / "f.npy")                                    # NaN under a weight still shows
    assert np.isnan(ds.virtual(np.ones(SIG, np.float32))).all()


def test_a_hot_pixel_does_not_reach_the_com(scan, tmp_path, capsys):
    root, vol, *_ = scan
    broken = vol.copy()
    broken[:, :, 17, 30] = 5000 + (np.arange(NAV[1]) * 40).astype("<u2")   # inside the disk, varying over the scan
    np.save(tmp_path / "hot.npy", broken)
    good, _ = headless.com(dataset(root / "scan.npy"), ("x", "y"))
    img, info = headless.com(dataset(tmp_path / "hot.npy"), ("x", "y"))
    assert info["com"]["bad"] == dict(hot=1, dead=0)
    assert np.nanmax(np.abs(img - good)) < 0.1 and corr(img[0], good[0]) > 0.99
    _, out = run(capsys, "calibrate", tmp_path / "hot.npy")
    assert out["bad"] == dict(hot=[[17, 30]], dead=[])


# --------------------------------------------------------------------------- which rotation
def test_flip_given_calibrated_or_fitted(tmp_path):
    """Lamellae: the data give an angle for each flip; the calibrated or requested flip picks one, everywhere the same."""
    field = np.stack([1.2 * np.sin(GX / 3), 0 * GX])
    np.save(tmp_path / "lam.npy", frames(detector_shift(field, 25, True)))
    ds = dataset(tmp_path / "lam.npy", calib=dict(flip=True))
    c, _ = ds.com(ComRequest())
    assert c.fit["flip"] is None and abs(c.rotation()["rotation_deg"] - 25) < 3 and abs(c.rotation(False)["rotation_deg"] + 25) < 3
    info = headless.com(ds, rotation_deg="auto")[1]["com"]
    assert info["flip"] is True and abs(info["rotation_deg"] - 25) < 3 and abs(info["fit"]["rotation_deg"] - 25) < 3
    info = headless.com(ds, rotation_deg="auto", flip=False)[1]["com"]
    assert info["flip"] is False and abs(info["rotation_deg"] + 25) < 3
    new = headless.calibrate(ds, rotation_deg="auto")[1]["set"]
    assert "flip" not in new and abs(new["rotation_deg"] - 25) < 3
    assert "not calibrated flipped" in headless.com(dataset(tmp_path / "lam.npy", calib=dict(flip=True)))[1]["names"][0]


def test_names_follow_the_calibration_and_the_overview_does_not(scan):
    ds = dataset(scan[0] / "scan.npy", calib=dict(centre=list(CENTRE)))
    ds.calibrate(centre=[3, 3], k_per_px=1.0)
    assert ds.overview().fit["ok"]                                      # fitted at the configured centre
    region = dict(kind="ring", cy=24, cx=27, r0=2, r1=10)
    assert "(2-10 mrad)" in headless.com(ds, region=region)[1]["names"][0]
    ds.calibrate(k_per_px=2.0)
    assert "(4-20 mrad)" in headless.com(ds, region=region)[1]["names"][0]
    with pytest.raises(ConfigError, match="out of range"):
        ds.calibrate(ht_kv=1e-323)
    assert ds.meta()["calib"]["ht_kv"] is None


# --------------------------------------------------------------------------- requests, memory, cache
@pytest.mark.parametrize("req, text", [
    ([], "must be an object"), (dict(map="x"), "must be an object"), (dict(maps=[]), "com maps"), (dict(maps=["q"]), "com maps"),
    (dict(maps=[["x"]]), "com maps"), (dict(rotation_deg="40"), "rotation_deg"), (dict(rotation_deg=float("nan")), "rotation_deg"),
    (dict(highpass=-1), "highpass"), (dict(flip=1), "flip"), (dict(pose=True), "no pose"), (dict(pose=1), "no pose"),
    (dict(region=dict(kind="blob")), "unknown detector")])
def test_bad_requests(scan, req, text):
    with pytest.raises(ValueError, match=text):
        com_request(req, dataset(scan[0] / "scan.npy"))


def test_only_the_first_map_reads_the_data(scan, tmp_path, monkeypatch):
    from stemview.core import VirtualCache
    ds, cache = dataset(scan[0] / "scan.npy"), VirtualCache(tmp_path / "cache")
    first, info = headless.com(ds, ("x",), cache=cache)
    assert not info["cached"]
    monkeypatch.setattr(Dataset, "virtual", lambda *a, **k: pytest.fail("read the data again"))
    ds.calibrate(rotation_deg=90.0, flip=False, centre=[1.0, 2.0])
    turned, info = headless.com(ds, ("y",), highpass=3)
    np.testing.assert_allclose(turned, first, atol=1e-5)                # x became y; the centre does not matter
    again, info = headless.com(dataset(scan[0] / "scan.npy"), ("x",), cache=cache)
    assert info["cached"] and np.array_equal(again, first, equal_nan=True)


def test_a_preview_is_the_same_map_on_a_coarse_grid(scan):
    ds, r = dataset(scan[0] / "scan.npy"), ComRequest(("x", "icom", "dcom"), rotation_deg=34.0, flip=True, descan=False)
    coarse, cached = ds.com(r, step=2)
    assert not cached and not ds._com and coarse.step == 2
    a, info = coarse.maps(r)
    b, _ = ds.com(r)[0].maps(r)
    assert info["com"]["fit"] is None and np.array_equal(a[0], b[0, ::2, ::2], equal_nan=True)
    assert corr(a[1], b[1, ::2, ::2]) > 0.98 and np.nanstd(a[1]) == pytest.approx(np.nanstd(b[1]), rel=0.1)
    assert np.nanstd(a[2]) == pytest.approx(np.nanstd(b[2, ::2, ::2]), rel=0.3)


def test_calibrate_values(scan):
    ds = dataset(scan[0] / "scan.npy", calib=dict(ht_kv=200.0))
    ds.calibrate(k_per_px=0.5, centre=[3, 4], rotation_deg=10)
    c = ds.meta()["calib"]
    assert c["centre"] == [3, 4] and c["mrad_per_px"] == 0.5 and c["inv_nm_per_px"] > 0 and c["rotation_deg"] == 10
    assert c["source"] == dict(centre="session", k_per_px="session", rotation_deg="session", flip=None, ht_kv="config", scan_step=None)
    ds.calibrate(centre=None, rotation_deg=None, k_per_px=None)
    c = ds.meta()["calib"]
    assert c["centre"] == [23.5, 27.5] and c["rotation_deg"] is None and c["k_per_px"] == 0 and c["source"]["centre"] is None
    for bad, text in ((dict(centre="/etc/x.npy"), "centre"), (dict(centre=[1, float("inf")]), "finite"), (dict(what=1), "what"),
                      (dict(what=None), "unknown key"), (dict(k_per_px=-1), "k_per_px"), (dict(k_unit="deg"), "k_unit")):
        with pytest.raises(ConfigError, match=text):
            ds.calibrate(**bad)


# --------------------------------------------------------------------------- WebSocket
def test_com_over_the_websocket(scan, run_server, monkeypatch):
    ds = dataset(scan[0] / "scan.npy")
    want = {m: headless.com(dataset(scan[0] / "scan.npy"), (m,), rotation_deg=34.0, flip=True)[0] for m in ("icom", "direction")}
    com = dict(maps=["icom"], rotation_deg=34.0, flip=True)

    async def body(conn, base, client):
        early, _ = await ask(conn, dict(op="virtual", rid=1, com=dict(maps=["direction"]), preview=True))
        assert early["preview"] and early["final"] and early["step"] == 1 and early["com"]["maps"] == ["direction"]
        await conn.write_message(json.dumps(dict(op="virtual", rid=2, com=com, keep=False)))
        while not (got := await recv(conn, 30))[0]["final"]:
            assert got[0]["display"][0]["unit"] and len(got[1]) == 4 * NAV[0] * NAV[1]
        monkeypatch.setattr(ds.stack, "virtual", lambda *a, **k: pytest.fail("read the data again"))
        monkeypatch.setattr(ds.stack, "preview", lambda *a, **k: pytest.fail("read the data again"))
        live = await ask(conn, dict(op="virtual", rid=3, com=dict(com, highpass=9), preview=True))   # a slider moves
        turned = await ask(conn, dict(op="virtual", rid=4, com=dict(com, maps=["direction"]), keep=False))
        while not turned[0]["final"]:
            turned = await recv(conn)
        kept, _ = await ask(conn, dict(op="keep", rid=5, image=4))
        listed = ds.meta()["layers"]
        kept_range = (await client.fetch(f"{base}/api/v1/datasets/scan/layers/{kept['layers'][0]}")).headers["X-Range"]
        cal, _ = await ask(conn, dict(op="calib", rid=6, set=dict(rotation_deg=5, k_per_px=0.4)))
        bad = [await ask(conn, dict(op="calib", rid=7, set=v)) for v in (dict(centre="a.npy"), 3)]
        bad.append(await ask(conn, dict(op="virtual", rid=8, com=dict(maps=["what"]))))
        return got, live, turned, kept, listed, kept_range, cal, bad
    got, live, turned, kept, listed, kept_range, cal, bad = ws_session(run_server, {"scan": ds}, "scan", body)
    assert np.array_equal(np.frombuffer(got[1], "<f4").reshape(1, *NAV), want["icom"], equal_nan=True)
    assert got[0]["com"]["fit"]["flip"] is True and got[0]["com"]["bad"] == dict(hot=0, dead=0)
    assert live[0]["step"] == 1 and live[0]["com"]["highpass"] == 9 and len(live[1]) == len(got[1])
    assert np.array_equal(np.frombuffer(turned[1], "<f4").reshape(1, *NAV), want["direction"], equal_nan=True)
    assert turned[0]["ranges"] == [[-180, 180]] == [json.loads(kept_range)]
    assert kept["display"] == turned[0]["display"] and listed[-1]["cmap"] == "hue" and listed[-1]["unit"] == "°"
    assert cal["op"] == "calib" and cal["calib"]["rotation_deg"] == 5 and cal["calib"]["source"]["k_per_px"] == "session"
    assert all(h["op"] == "error" for h, _ in bad) and "com maps" in bad[2][0]["message"]


def test_a_calibration_reaches_every_window(scan, run_server):
    ds = dataset(scan[0] / "scan.npy")

    async def body(conn, base, client):
        other = await connect(base, "scan")
        await ask(other, dict(op="hello", protocol=1))
        mine, _ = await ask(conn, dict(op="calib", rid=3, set=dict(ht_kv=80)))
        theirs, _ = await recv(other)
        other.close()
        late = await connect(base, "scan")
        hello, _ = await ask(late, dict(op="hello", protocol=1))
        late.close()
        failed, _ = await ask(conn, dict(op="virtual", rid=4, com=dict(rotation_deg="auto", region=dict(kind="disk", cy=1, cx=1, r1=2))))
        while failed["op"] == "virtual" and not failed["final"]:
            failed, _ = await recv(conn)
        return mine, theirs, hello, failed
    mine, theirs, hello, failed = ws_session(run_server, {"scan": ds}, "scan", body)
    assert mine["rid"] == 3 and theirs["rid"] is None and mine["calib"] == theirs["calib"] == hello["calib"]
    assert failed["op"] == "error" and "rotation" in failed["message"]


def test_previews_of_chunked_data_start_once_the_sums_are_known(scan, run_server, monkeypatch):
    ds = dataset(scan[0] / "scan.npy")
    monkeypatch.setattr(ds.poses[0], "can_step", False)

    async def body(conn, *_):
        a = await ask(conn, dict(op="virtual", rid=1, com={}, preview=True))
        ds.com(com_request({}, ds))
        return a, await ask(conn, dict(op="virtual", rid=2, com={}, preview=True))
    a, b = ws_session(run_server, {"scan": ds}, "scan", body)
    assert a[0]["op"] == "error" and "no live previews" in a[0]["message"] and b[0]["final"] and b[0]["step"] == 1


# --------------------------------------------------------------------------- command line
def test_com_command(scan, tmp_path, capsys):
    f = scan[0] / "scan.npy"
    code, out = run(capsys, "com", f, "--map", "icom", "--map", "direction", "--rotation", "auto", "--highpass", "30",
                    "--no-cache", "-o", tmp_path / "m.png")
    assert code == 0 and out["files"] == [str(tmp_path / "m_0.png"), str(tmp_path / "m_1.png")]
    assert [r["cmap"] for r in out["render"]] == ["gray", "hue"] and [out["render"][1]["lo"], out["render"][1]["hi"]] == [-180, 180]
    assert "high-pass 30 px" in out["names"][0] and out["com"]["fit"]["ok"]
    code, out = run(capsys, "com", f, "--region", "BF", "--no-cache", "-o", tmp_path / "m.npy")
    assert code == 0 and np.load(tmp_path / "m.npy").shape == (2, *NAV) and out["com"]["rotation_deg"] is None
    code, out = run(capsys, "com", f, "--region", "what")
    assert code == 1 and "unknown detector" in out["error"] or "preset" in out["error"]


def test_calibrate_writes_the_config(scan, tmp_path, capsys):
    f, cfg = scan[0] / "scan.npy", tmp_path / "scan.toml"
    code, out = run(capsys, "calibrate", f, "--write")
    assert code == 1 and "stemview init" in out["error"]
    assert run(capsys, "init", f, "-o", cfg)[0] == 0
    text = "# my scan\n" + cfg.read_text() + "\n[calib]   # by hand\nscan_step = 0.1  # guess\n\n# --- maps ---\n[[layer]]\nid = \"a\"\nname = \"a\"\n" \
           f"array = \"{tmp_path / 'a.npy'}\"\n"
    np.save(tmp_path / "a.npy", np.zeros(NAV))
    cfg.write_text(text)
    code, out = run(capsys, "calibrate", cfg, "--semi-angle", "18", "--ht", "300", "--scan-step", "0.25")
    assert code == 0 and out["written"] is None and cfg.read_text() == text
    code, out = run(capsys, "calibrate", cfg, "--semi-angle", "18", "--ht", "300", "--scan-step", "0.25", "--rotation", "auto", "--write")
    assert code == 0 and out["written"] == str(cfg)
    new = tomllib.loads(cfg.read_text())
    assert new["calib"] == out["set"] and new["calib"]["flip"] is True and new["calib"]["scan_step"] == 0.25
    assert new["calib"]["k_per_px"] == pytest.approx(18 / R, rel=0.05) and np.allclose(new["calib"]["centre"], CENTRE, atol=1.5)
    assert cfg.read_text().startswith("# my scan\n") and "[calib]   # by hand\nscan_step = 0.25  # guess\n" in cfg.read_text()
    assert "\n\n# --- maps ---\n[[layer]]" in cfg.read_text() and new["layer"][0]["id"] == "a"
    before = cfg.read_bytes()
    code, out = run(capsys, "calibrate", cfg, "--ht", "80", "--write", "-o", tmp_path / "m.bad")
    assert code == 1 and cfg.read_bytes() == before                     # nothing is written if the output fails
    cfg.write_bytes(before.replace(b"\n", b"\r\n"))
    assert run(capsys, "calibrate", cfg, "--ht", "80", "--write")[0] == 0
    assert cfg.read_bytes().count(b"\n") == cfg.read_bytes().count(b"\r\n") == before.count(b"\n")
    code, out = run(capsys, "calibrate", cfg)
    assert out["calib"]["source"]["centre"] == "config" and out["set"] == {}


@pytest.mark.parametrize("calib", ["calib = {ht_kv = 80.0}\n[source]\nposes = ['x']", "[source]\nposes = ['x']\n[calib]\ncentre = [\n1,\n2]"])
def test_a_table_that_cannot_be_edited_is_left_alone(calib):
    from stemview.config import with_calib
    with pytest.raises(ConfigError, match=r"centre = \[3, 4\]"):
        with_calib("schema = 1\n" + calib, dict(centre=[3, 4]))
    assert tomllib.loads(with_calib("schema = 1\n[source]\nposes = ['x']", dict(flip=False)))["calib"] == dict(flip=False)
