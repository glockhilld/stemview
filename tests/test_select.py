"""Patterns of selected positions, the maximum over frames, detector segments and combinations, spectra of maps."""
import base64
import json

import numpy as np
import pytest
import scipy.sparse as sp

from helpers import random_volume, shift_image, write_raw_csr
from stemview import cli, headless
from stemview.data import Dataset
from stemview.detectors import detector_weight, normalize_detector
from stemview.errors import ConfigError
from stemview.readers.base import combine_frames, runs
from stemview.readers.raw_csr import RawCSRReader
from stemview.readers.testing import ArrayReader, check_reader
from test_server_ws import ask, ws_session

NAV, SIG = (7, 9), (12, 14)


@pytest.fixture(scope="module")
def two(tmp_path_factory):
    """Two poses with shifts, a masked pixel and its inpainting, as raw_csr; and the volumes."""
    root = tmp_path_factory.mktemp("select")
    vols = [random_volume(np.random.default_rng(k), NAV, SIG, per_frame=40, vmax=9) for k in (1, 2)]
    mask = np.zeros(SIG, bool); mask[5, 6] = True
    W = np.zeros((1, SIG[0] * SIG[1])); W[0, [5 * 14 + 5, 5 * 14 + 7]] = 0.5
    np.save(root / "mask.npy", mask); sp.save_npz(root / "W.npz", sp.csr_matrix(W))
    np.save(root / "map.npy", np.arange(NAV[0] * NAV[1], dtype=float).reshape(NAV))
    cfg = dict(schema=1, id="two", source=dict(poses=[str(write_raw_csr(root, f"p{k}", v)) for k, v in enumerate(vols)]),
               align=dict(scan_shifts=[[0, 0], [1, -1]], dp_offsets=[[0, 0], [2, 1]]),
               correction=dict(mask=str(root / "mask.npy"), inpaint=str(root / "W.npz")),
               layer=[dict(id="n", name="n", array=str(root / "map.npy"))])
    return root, vols, cfg


def frames_of(vols, pick):
    """(pose, frame) for every picked grid position that lies in the pose's scan (reference)."""
    for y, x in np.argwhere(pick):
        yield 0, vols[0][y, x]
        if y - 1 >= 0 and x + 1 < NAV[1]:
            yield 1, vols[1][y - 1, x + 1]


def test_runs():
    p = np.array([[1, 1, 0, 1], [0, 0, 0, 0], [1, 1, 1, 1]], bool)
    assert runs(p).tolist() == [[0, 0, 2], [0, 3, 4], [2, 0, 4]] and len(runs(np.zeros((2, 0), bool))) == 0


def test_every_reader_and_the_fallback(two, tmp_path):
    root, vols, _ = two
    check_reader(RawCSRReader(root / "p0.toml"), vols[0])                # (frames, HDF5: their own test modules)
    check_reader(ArrayReader(vols[0]), vols[0])                          # no combine_frames of its own
    with pytest.raises(ValueError, match="op"):
        combine_frames(ArrayReader(vols[0]), np.ones(NAV, bool), 0, 0, "mean")


def test_repeated_events_of_a_pixel_count_together(tmp_path):
    """Event lists: a frame names a pixel once per electron; the largest value is that of the frame, not of an event."""
    vol = random_volume(np.random.default_rng(0), (3, 4), (5, 5), per_frame=9, vmax=5)
    toml = write_raw_csr(tmp_path, "e", vol)
    n = vol.reshape(12, 25).astype(int)
    np.concatenate([[0], np.cumsum(n.sum(1))]).astype("<i8").tofile(tmp_path / "e_indptr.bin")
    ev = np.concatenate([np.repeat(np.arange(25), f) for f in n])
    np.random.default_rng(1).shuffle(ev[:n[0].sum()])
    ev.astype("<u4").tofile(tmp_path / "e_indices.bin"); np.ones(len(ev), "<u2").tofile(tmp_path / "e_data.bin")
    check_reader(RawCSRReader(toml), vol)


@pytest.mark.parametrize("op, inpaint", [("sum", True), ("sum", False), ("max", True)])
def test_selected_positions(two, op, inpaint):
    _, vols, cfg = two
    ds, pick = Dataset(cfg), np.random.default_rng(3).random(NAV) < 0.4
    acc = [np.zeros(SIG), np.zeros(SIG)]
    for k, f in frames_of(vols, pick):
        acc[k] = acc[k] + f if op == "sum" else np.maximum(acc[k], f)
    if op == "sum" and inpaint:
        for a in acc:
            a[5, 6] = (a[5, 5] + a[5, 7]) / 2
    moved = [acc[0], shift_image(acc[1], (2, 1))]
    img, n = ds.dp_where(pick, inpaint=inpaint, op=op)
    assert n == len(list(frames_of(vols, pick)))
    np.testing.assert_array_equal(img, (moved[0] + moved[1] if op == "sum" else np.maximum(*moved)).astype(np.float32))
    part, _ = ds.dp_where(pick[2:5, 1:6], 2, 1, inpaint=inpaint, op=op)
    inside = np.zeros(NAV, bool); inside[2:5, 1:6] = pick[2:5, 1:6]
    np.testing.assert_array_equal(part, ds.dp_where(inside, inpaint=inpaint, op=op)[0])
    everything = ds.dp_where(np.ones(NAV, bool), inpaint=inpaint)
    assert np.array_equal(everything[0], ds.dp(0, 7, 0, 9, inpaint=inpaint)[0]) and everything[1] == ds.dp(0, 7, 0, 9)[1]


def test_dp_request_with_mask_and_max(two, run_server):
    ds, pick = Dataset(two[2]), np.random.default_rng(4).random((3, 5)) < 0.5
    bits = base64.b64encode(np.packbits(pick).tobytes()).decode()
    rect = dict(op="dp", y0=2, y1=5, x0=1, x1=6)

    async def body(conn, *_):
        good = [await ask(conn, dict(rect, rid=1, mask=bits)), await ask(conn, dict(rect, rid=2, mask=bits, reduce="max")),
                await ask(conn, dict(rect, rid=3, reduce="max"))]
        bad = [await ask(conn, dict(rect, rid=4, mask=m)) for m in ("AAAA" * 9, "!", 5)]
        bad.append(await ask(conn, dict(rect, rid=5, x1=99, mask=bits)))
        bad.append(await ask(conn, dict(rect, rid=6, reduce="mean")))
        return good, bad
    good, bad = ws_session(run_server, {"two": ds}, "two", body)
    want = [ds.dp_where(pick, 2, 1), ds.dp_where(pick, 2, 1, op="max"), ds.dp_where(np.ones((3, 5), bool), 2, 1, op="max")]
    for (h, p), (img, n) in zip(good, want):
        got = np.zeros(SIG[0] * SIG[1], np.float32)
        if h["enc"] == "sparse":
            got[np.frombuffer(p[:4 * h["nnz"]], "<u4")] = np.frombuffer(p[4 * h["nnz"]:], "<f4")
        else:
            got[:] = np.frombuffer(p, "<f4")
        assert np.array_equal(got.reshape(SIG), img) and h["n"] == n and h["result"] is None
    assert all(h["op"] == "error" for h, _ in bad)


def test_dp_command_where_and_max(two, tmp_path, capsys):
    root, vols, cfg = two
    from stemview.config import dump_toml
    toml = tmp_path / "two.toml"
    toml.write_text(dump_toml(dict(cfg)))

    def run(*argv):
        code = cli.main([str(a) for a in argv])
        return code, json.loads(capsys.readouterr().out)
    code, out = run("dp", toml, "--where", "n", "10", "20.5", "-o", tmp_path / "a.npy")
    ds, m = Dataset(cfg), np.load(root / "map.npy")
    assert code == 0 and out["where"] == dict(layer="n", lo=10, hi=20.5, positions=11) and out["result"] is None
    assert np.array_equal(np.load(tmp_path / "a.npy"), ds.dp_where((m >= 10) & (m <= 20.5))[0])
    code, out = run("dp", toml, "--max", "-o", tmp_path / "b.npy")
    assert out["reduce"] == "max" and out["inpaint"] is False and out["rect"] == dict(y0=0, y1=7, x0=0, x1=9)
    assert np.array_equal(np.load(tmp_path / "b.npy"), ds.dp_where(np.ones(NAV, bool), op="max")[0])
    for argv, text in ((("--where", "n", "a", "3"), "LAYER LO HI"), (("--where", "q", "1", "3"), "no layer"), (("--y", "1"), "both")):
        code, out = run("dp", toml, *argv)
        assert code == 1 and text in out["error"]


# --------------------------------------------------------------------------- detectors
def test_segments_and_combinations(two):
    ds = Dataset(two[2])
    ring = dict(kind="ring", cy=5.2, cx=6.7, r0=1, r1=5)
    parts = [detector_weight(dict(ring, a0=a, a1=a + 90), ds) for a in (-45, 45, 135, 225)]
    assert np.array_equal(sum(parts), detector_weight(ring, ds))         # four quadrants, each pixel once
    yy, xx = np.mgrid[:12, :14]
    right = (np.hypot(yy - 5.2, xx - 6.7) >= 1) & (np.hypot(yy - 5.2, xx - 6.7) < 5) & (np.abs(yy - 5.2) < (xx - 6.7))
    assert np.array_equal(parts[0], right)                               # 0 degrees = x
    assert np.array_equal(detector_weight(dict(ring, a0=-10, a1=350), ds), detector_weight(ring, ds))
    both = dict(kind="combine", parts=[dict(det=dict(ring, a0=-45, a1=45)), dict(det=dict(ring, a0=135, a1=225), weight=-1)])
    assert np.array_equal(detector_weight(both, ds), parts[0] - parts[2])
    a, info = headless.virtual(ds, [both, dict(ring, a0=-45, a1=45), dict(ring, a0=135, a1=225)])
    assert np.array_equal(a[0], a[1] - a[2]) and info["names"][0].startswith("+[ring 1-5 px, -45 to 45°] −[ring")
    for bad, text in ((dict(kind="combine", parts=[]), "parts"), (dict(kind="combine", parts=[dict(det=both)]), "nested"),
                      (dict(kind="combine", parts=[dict(det=ring, weight="1")]), "weight"), (dict(ring, a0="x"), "a0"),
                      (dict(kind="combine", parts=[dict(weight=1)]), "detector must be an object")):
        with pytest.raises(ValueError, match=text):
            normalize_detector(bad, ds)
    with pytest.raises(ConfigError, match="combination"):
        headless.com(ds, region=both)


# --------------------------------------------------------------------------- spectra
def test_spectrum_of_a_lattice(two, tmp_path, capsys):
    y, x = np.mgrid[:60, :120]
    a = 5 + np.cos(2 * np.pi * x / 8) + 0.5 * np.cos(2 * np.pi * y / 5)
    a[3, 4] = np.nan
    ds = Dataset(two[2]); ds.calibrate(scan_step=0.05)
    s, info = headless.fft(ds, a)
    assert s.shape == (128, 128) and info == dict(zero=[64, 64], per_px=1 / (128 * 0.05), unit="1/nm")
    rows, cols = s.copy(), s.copy()
    rows[:, 60:69] = 0; cols[60:69] = 0                                  # off the axes: only the other wave
    assert abs(np.argmax(rows.max(0)) - 64) == 128 / 8 and abs(abs(np.argmax(cols.max(1)) - 64) - 128 / 5) < 1
    assert headless.fft(ds, np.stack([a, a]))[0].shape == (2, 128, 128) and s[64, 64] < 0.1 * s.max()
    toml = tmp_path / "t.toml"
    from stemview.config import dump_toml
    toml.write_text(dump_toml(two[2]))
    assert cli.main(["layer", str(toml), "n", "--fft", "-o", str(tmp_path / "f.npy")]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["fft"]["unit"] == "1/px" and np.load(tmp_path / "f.npy").shape == (16, 16)
