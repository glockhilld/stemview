"""The first look: mean pattern (whole scan or sampled), bright-field disk fit, presets, and how they reach the
client and the command line. The fit must refuse what is not a filled central disk rather than guess."""
import json

import numpy as np
import pytest
import scipy.sparse as sp

from helpers import write_raw_csr
from stemview import cli, headless
from stemview.data import Dataset
from stemview.overview import disk_detectors, fit_disk

YY, XX = np.mgrid[:200, :220].astype(float)
DIFFUSE = 60 * np.exp(-np.hypot(YY - 100, XX - 110) / 50)


def disk(cy, cx, r, h, soft=0.7):
    return h / (1 + np.exp(np.clip((np.hypot(YY - cy, XX - cx) - r) / soft, -50, 50)))


def counts(a, seed=0):
    return np.random.default_rng(seed).poisson(a).astype(np.float32)


@pytest.mark.parametrize("cy, cx, r, h", [(95.3, 112.7, 30, 2000), (100, 110, 4, 900), (90, 100, 60, 50), (95.3, 112.7, 30, 6),
                                          (99.5, 109.5, 30, 2000), (99.5, 109.5, 4, 900)])
def test_disk_is_found(cy, cx, r, h):
    img = counts(disk(cy, cx, r, h) + DIFFUSE * h / 2000)
    img[20, 30] = 1e6                                                   # one hot pixel must not matter
    f = fit_disk(img)
    assert f["ok"], f
    assert abs(f["radius"] - r) < 0.03 * r + 0.4 and np.hypot(f["centre"][0] - cy, f["centre"][1] - cx) < 0.3


@pytest.mark.parametrize("cy", [99.5, 99.75, 100])
def test_any_centre_works_without_noise(cy):
    """(n - 1) / 2 on an even detector: no pixel lies within half a pixel of the centre."""
    img = 100.0 * (np.hypot(YY - cy, XX - 109.5) < 20)
    for centre in (None, (cy, 109.5)):
        f = fit_disk(img, centre)
        assert f["ok"] and abs(f["radius"] - 20) < 0.6, f


def test_dark_middle_of_the_disk_is_still_a_disk():
    img = disk(100, 110, 30, 2000) * (1 - 0.6 * np.exp(-((YY - 100) ** 2 + (XX - 110) ** 2) / 18))
    f = fit_disk(counts(img))
    assert f["ok"] and abs(f["radius"] - 30) < 0.5 and f["edge"] < 5, f


def test_thin_bragg_disks_give_the_radius_of_one_disk():
    spots = sum(disk(100 + 28 * i, 110 + 25 * j, 4, 1500 * np.exp(-(i * i + j * j) / 2))
                for i in range(-3, 4) for j in range(-3, 4))
    f = fit_disk(counts(spots + DIFFUSE))
    assert f["ok"] and abs(f["radius"] - 4) < 0.6 and np.allclose(f["centre"], [100, 110], atol=0.2)


@pytest.mark.parametrize("img, reason", [
    (np.zeros((200, 220)), "empty"),
    (np.full((200, 220), 50.0), "edge of the detector"),
    (disk(100, 100, 14, 2000) + disk(100, 120, 14, 1500) + DIFFUSE, "disk"),             # two-beam, overlapping
    (3000 * np.exp(-np.hypot(YY - 100, XX - 110) ** 2 / 450), "edge"),                    # a peak without a plateau
])
def test_what_is_not_a_disk_is_refused(img, reason):
    f = fit_disk(counts(img))
    assert not f["ok"] and reason in f["reason"], f
    assert [d["name"] for d in disk_detectors(f, (200, 220))] == ["total"]


def test_beam_stop_over_the_disk_is_refused():
    """The inpainted hole of a beam stop looks like a smooth disk; what covers it is masked."""
    img, stop = disk(100, 110, 14, 2000) + DIFFUSE, np.hypot(YY - 100, XX - 110) < 20
    img[stop] = img[~stop].max()
    assert not fit_disk(counts(img), masked=stop)["ok"]
    good = counts(disk(100, 110, 30, 2000) + DIFFUSE)
    assert "covers" in fit_disk(good, masked=np.hypot(YY - 100, XX - 110) < 10)["reason"]
    assert fit_disk(good, masked=np.hypot(YY - 100, XX - 110) < 3)["ok"]                  # 1 % of the disk


def test_configured_centre_is_kept_or_refused():
    img = counts(disk(100, 110, 30, 2000) + DIFFUSE)
    f = fit_disk(img, centre=(100.4, 110.2))
    assert f["ok"] and f["centre"] == [100.4, 110.2] and abs(f["radius"] - 30) < 0.5
    assert not fit_disk(img, centre=(88, 110))["ok"]
    assert "calib.centre" in fit_disk(img, centre=(20, 20))["reason"]


def test_presets_stay_on_the_detector():
    fit = dict(ok=True, centre=[60.0, 100.0], radius=25.0)
    d = {p["name"]: p["det"] for p in disk_detectors(fit, (200, 220))}
    assert d["BF"] == dict(kind="disk", cy=60.0, cx=100.0, r1=25.0)
    assert (d["ABF"]["r0"], d["ABF"]["r1"]) == (12.5, 25.0) and (d["ADF"]["r0"], d["ADF"]["r1"]) == (27.5, 50.0)
    assert (d["HAADF"]["r0"], d["HAADF"]["r1"]) == (50.0, 60.5)                           # largest full circle
    assert "HAADF" not in {p["name"] for p in disk_detectors(dict(fit, centre=[50.0, 100.0]), (200, 220))}


# --------------------------------------------------------------------------- datasets
@pytest.fixture(scope="module")
def scan(tmp_path_factory):
    """A 6 x 8 scan of a bright disk (R 12) on a 64 x 60 detector, without layers, pacbed or calibration."""
    root = tmp_path_factory.mktemp("scan")
    yy, xx = np.mgrid[:64, :60]
    mean = 40.0 * (np.hypot(yy - 30, xx - 28) < 12) + 0.3
    vol = np.random.default_rng(4).poisson(mean, (6, 8, 64, 60)).astype(np.float32)
    toml = write_raw_csr(root, "p", vol)
    (root / "scan.toml").write_text(f'schema = 1\n[source]\nposes = ["{toml.name}"]\n')
    return root, vol


def test_overview_sums_small_scans_and_samples_large_ones(scan, monkeypatch):
    root, vol = scan
    ds = headless.open_dataset(root / "scan.toml")
    ov = ds.overview()
    assert ov.frames == (48, 48) and np.array_equal(ov.pattern, vol.sum((0, 1))) and ds.overview() is ov
    assert ov.fit["ok"] and abs(ov.fit["radius"] - 12) < 0.6 and ds.calib.centre == (31.5, 29.5)     # not applied
    monkeypatch.setattr("stemview.overview.WHOLE_BYTES", 10)
    part = headless.open_dataset(root / "scan.toml").overview()
    assert part.frames == (48, 48)                                      # fewer positions than the sample size
    sums, n = ds.stack.sampled_sum(most=12)
    assert n == 12 and np.array_equal(ds.stack.aligned_sum(sums), vol[1::2, 1::2].sum((0, 1)))
    assert ds.stack.sampled_sum(seconds=0)[1] == 1


@pytest.mark.parametrize("nav", [(1, 60), (60, 1), (2, 30), (4, 15)])
def test_narrow_scans_are_sampled_along_their_length(tmp_path, nav):
    vol = np.random.default_rng(0).poisson(3, (*nav, 8, 8)).astype(np.float32)
    ds = headless.open_dataset(write_raw_csr(tmp_path, "p", vol))
    assert ds.stack.sampled_sum(most=20)[1] >= 15


def test_sampled_sum_is_corrected_and_aligned(scan, tmp_path):
    root, vol = scan
    rolled = np.roll(vol, (2, -3), (2, 3))
    rolled[:, :, 40, 40] = 999                                          # masked in the detector frame of every pose
    a, b = vol.copy(), rolled
    a[:, :, 40, 40] = 999
    mask = np.zeros((64, 60), bool); mask[40, 40] = True
    sp.save_npz(tmp_path / "W.npz", sp.csr_matrix(([0.5, 0.5], ([0, 0], [40 * 60 + 39, 40 * 60 + 41])), (1, 64 * 60)))
    np.save(tmp_path / "mask.npy", mask)
    ds = Dataset(dict(schema=1, id="two", source=dict(poses=[str(write_raw_csr(tmp_path, "a", a)),
                                                             str(write_raw_csr(tmp_path, "b", b))]),
                      align=dict(dp_offsets=[[0, 0], [2, -3]]),
                      correction=dict(mask=str(tmp_path / "mask.npy"), inpaint=str(tmp_path / "W.npz"))))
    want, m = ds.dp(0, 6, 0, 8)
    for sums, n in (ds.stack.sampled_sum(), ds.stack.pose_sums()):
        assert n == m == 96 and np.allclose(ds.stack.aligned_sum(sums), want, rtol=1e-6)


def test_detector_route_carries_the_overview(scan, run_server):
    root, vol = scan
    ds = headless.open_dataset(root / "scan.toml")

    async def go(base, client):
        return await client.fetch(f"{base}/api/v1/datasets/scan/detector")
    r = run_server({"scan": ds}, go)
    assert np.array_equal(np.frombuffer(r.body[:4 * 64 * 60], "<f4").reshape(64, 60), vol.sum((0, 1)))
    assert json.loads(r.headers["X-Frames"]) == [48, 48] and json.loads(r.headers["X-Fit"])["ok"]
    assert [d["name"] for d in json.loads(r.headers["X-Detectors"])][:2] == ["BF", "ABF"]


def test_meta_and_info_do_not_read_the_data(scan, monkeypatch, capsys):
    root, _ = scan
    monkeypatch.setattr("stemview.data.make_overview", lambda ds: pytest.fail("read the data"))
    assert cli.main(["info", str(root / "scan.toml")]) == 0
    assert json.loads(capsys.readouterr().out)["ok"]
    assert cli.main(["virtual", str(root / "scan.toml"), "--no-cache", "--det", '{"kind": "disk", "r1": 5}']) == 0


def test_calibrate_command_and_presets(scan, capsys, tmp_path):
    root, vol = scan
    assert cli.main(["calibrate", str(root / "scan.toml"), "-o", str(tmp_path / "mean.npy")]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] and out["fit"]["ok"] and out["frames"] == [48, 48] and not out["centre_configured"]
    assert np.array_equal(np.load(tmp_path / "mean.npy"), vol.sum((0, 1)))
    assert cli.main(["virtual", str(root / "scan.toml"), "--no-cache", "--det", "BF", "--det", "total",
                     "-o", str(tmp_path / "v.npy")]) == 0
    v, (cy, cx), r = np.load(tmp_path / "v.npy"), out["fit"]["centre"], out["fit"]["radius"]
    yy, xx = np.mgrid[:64, :60]
    assert np.array_equal(v[0], vol[..., np.hypot(yy - cy, xx - cx) < r].sum(-1))
    assert np.array_equal(v[1], vol.sum((2, 3)))
    capsys.readouterr()
    assert cli.main(["virtual", str(root / "scan.toml"), "--no-cache", "--det", "nope"]) == 1
    assert "BF" in json.loads(capsys.readouterr().out)["error"]
