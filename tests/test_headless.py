"""Headless commands (`stemview info | schema | dp | layer | virtual`, `--json`) and the PNG writer."""
import json
import struct
import zlib

import numpy as np
import pytest

from helpers import random_volume, write_raw_csr
from stemview import cli, headless, render

NAV, SIG = (5, 7), (24, 32)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("headless")
    vol = random_volume(np.random.default_rng(7), NAV, SIG, per_frame=120)
    write_raw_csr(root / "raw", "pose", vol)
    total = vol.sum((2, 3))
    total[1, 2] = np.nan
    np.save(root / "total.npy", total)
    (root / "scan.toml").write_text(
        'schema = 1\nname = "Scan"\n[source]\nposes = ["raw/pose.toml"]\n[calib]\ncentre = [11.0, 15.0]\n'
        '[[layer]]\nid = "total"\nname = "total counts"\narray = "total.npy"\ncmap = "RdBu_r"\nsymmetric = true\n')
    (root / "broken.toml").write_text('schema = 1\n[source]\nposes = ["raw/pose.toml"]\n[calib]\nk_per_pix = 1\n')
    return root, vol, total


def run(capsys, *argv):
    """(exit code, parsed stdout, stderr) of `stemview argv`; stdout must be exactly one JSON object."""
    code = cli.main([str(a) for a in argv])
    out = capsys.readouterr()
    return code, json.loads(out.out), out.err


def read_png(path):
    """(width, height, RGB array, tEXt dict) of a PNG written by render.write_png."""
    b = path.read_bytes()
    assert b[:8] == b"\x89PNG\r\n\x1a\n"
    pos, chunks = 8, []
    while pos < len(b):
        n, tag = struct.unpack(">I4s", b[pos:pos + 8])
        body = b[pos + 8:pos + 8 + n]
        assert struct.unpack(">I", b[pos + 8 + n:pos + 12 + n])[0] == zlib.crc32(tag + body)
        chunks.append((tag, body)); pos += 12 + n
    w, h, depth, colour = struct.unpack(">IIBB", chunks[0][1][:10])
    assert (depth, colour) == (8, 2) and chunks[-1][0] == b"IEND"
    rows = np.frombuffer(zlib.decompress(b"".join(c for t, c in chunks if t == b"IDAT")), np.uint8).reshape(h, 1 + 3 * w)
    assert not rows[:, 0].any()
    text = dict(c.split(b"\0", 1) for t, c in chunks if t == b"tEXt")
    return w, h, rows[:, 1:].reshape(h, w, 3), text


def test_info_environment_and_datasets(data, capsys):
    root = data[0]
    code, out, _ = run(capsys, "info")
    assert code == 0 and out["ok"] and out["datasets"] == [] and "raw_csr" in out["readers"]
    code, out, _ = run(capsys, "info", root / "scan.toml")
    assert code == 0 and out["errors"] == []
    (ds,) = out["datasets"]
    assert (ds["id"], ds["name"], ds["shape"], ds["sig"]) == ("scan", "Scan", list(NAV), list(SIG))
    assert ds["config"].endswith("scan.toml") and [la["id"] for la in ds["layers"]] == ["total"]


def test_info_reports_broken_configs_without_hiding_good_ones(data, capsys):
    code, out, _ = run(capsys, "info", data[0])
    assert code == 1 and out["ok"] is False
    assert [d["id"] for d in out["datasets"]] == ["scan"]
    assert any("broken.toml: calib.k_per_pix" in e for e in out["errors"])


def test_schema(capsys):
    code, out, _ = run(capsys, "schema")
    assert code == 0
    assert {"source", "calib", "layer", "plugin"} <= set(out["config"]["properties"])
    assert "spot_strain" in out["plugins"] and set(out["detectors"]) == {"ring", "disk", "rect", "spots", "combine"}


def test_dp_pixel_and_region(data, capsys, tmp_path):
    root, vol, _ = data
    code, out, _ = run(capsys, "dp", root / "scan.toml", "--y", 2, "--x", 3, "-o", tmp_path / "dp.npy")
    assert code == 0 and out["frames"] == 1 and out["rect"] == dict(y0=2, y1=3, x0=3, x1=4)
    assert np.array_equal(np.load(out["files"][0]), vol[2, 3])
    assert out["stats"]["sum"] == vol[2, 3].sum() and out["stats"]["shape"] == list(SIG)
    code, out, _ = run(capsys, "dp", root / "scan.toml", "--y", 1, "--x", 2, "--h", 2, "--w", 3,
                       "-o", tmp_path / "roi.npy")
    assert out["frames"] == 6 and np.array_equal(np.load(out["files"][0]), vol[1:3, 2:5].sum((0, 1)))


def test_layer_png(data, capsys, tmp_path):
    root, _, total = data
    code, out, _ = run(capsys, "layer", root / "scan.toml", "total", "-o", tmp_path / "t.png", "--zoom", 3)
    assert code == 0 and out["stats"]["nan"] == 1
    r = out["render"]
    assert (r["cmap"], r["zoom"], r["size"]) == ("RdBu_r", 3, [NAV[1] * 3, NAV[0] * 3]) and r["lo"] == -r["hi"]
    w, h, rgb, text = read_png(tmp_path / "t.png")
    assert (w, h) == (NAV[1] * 3, NAV[0] * 3)
    assert tuple(rgb[1 * 3, 2 * 3]) == render.NAN_RGB                      # the NaN pixel
    meta = json.loads(text[b"stemview"])
    assert meta["dataset"] == "scan" and meta["render"]["cmap"] == "RdBu_r"


def test_virtual_matches_numpy_and_uses_the_cache(data, capsys, tmp_path):
    root, vol, _ = data
    yy, xx = np.mgrid[:SIG[0], :SIG[1]]
    r = np.hypot(yy - 11.0, xx - 15.0)
    ring, disk = ((r >= 4) & (r < 9)), (r < 3)
    argv = ("virtual", root / "scan.toml", "--det", '{"kind": "ring", "r0": 4, "r1": 9}',
            "--det", '{"kind": "disk", "r1": 3}', "--cache-dir", tmp_path / "cache")
    code, out, _ = run(capsys, *argv, "-o", tmp_path / "v.npy")
    assert code == 0 and out["cached"] is False and out["pixels"] == [int(ring.sum()), int(disk.sum())]
    img = np.load(out["files"][0])
    assert img.shape == (2, *NAV)
    assert np.array_equal(img[0], (vol * ring).sum((2, 3))) and np.array_equal(img[1], (vol * disk).sum((2, 3)))
    code, out, _ = run(capsys, *argv, "-o", tmp_path / "v.png")
    assert out["cached"] is True and [f.rsplit("/", 1)[-1] for f in out["files"]] == ["v_0.png", "v_1.png"]


@pytest.mark.parametrize("argv, message", [
    (("dp", "scan.toml", "--y", 4, "--x", 0, "--h", 2), "outside the grid"),
    (("layer", "scan.toml", "nope"), "no layer 'nope' (available: total)"),
    (("virtual", "scan.toml", "--no-cache", "--det", '{"kind": "ring"}'), "ring detector needs 'r1'"),
    (("virtual", "scan.toml", "--no-cache", "--det", "{oops"), "invalid JSON"),
    (("dp", "scan.toml", "--y", 0, "--x", 0, "-o", "out.tiff"), "use .npy (values) or .png (picture)"),
    (("dp", "broken.toml", "--y", 0, "--x", 0), "calib.k_per_pix"),
    (("dp", "missing.toml", "--y", 0, "--x", 0), "config not found"),
    (("dp", ".", "--y", 0, "--x", 0, "--dataset", "zzz"), "zzz"),
])
def test_errors_are_json_on_stdout_and_text_on_stderr(data, capsys, monkeypatch, argv, message):
    monkeypatch.chdir(data[0])
    code, out, err = run(capsys, *argv)
    assert code == 1 and out["ok"] is False and message in out["error"]
    assert err.startswith("stemview: error: ") and message in err


def test_status_and_stop_json(capsys, tmp_path):
    pid_file = tmp_path / "none.pid"
    code, out, _ = run(capsys, "status", "--pid-file", pid_file, "--json")
    assert code == 3 and out == dict(ok=True, running=False, pid=None, pid_file=str(pid_file))
    code, out, _ = run(capsys, "stop", "--pid-file", pid_file, "--json")
    assert code == 0 and out["stopped"] is False and out["running"] is False


def test_python_api(data):
    root, vol, _ = data
    ds = headless.open_dataset(root / "scan.toml")
    img, info = headless.dp(ds, 0, 0)
    assert np.array_equal(img, vol[0, 0]) and json.dumps(info, allow_nan=False)
    with pytest.raises(headless.ConfigError, match="no pose 3"):
        headless.dp(ds, 0, 0, poses=[3])


def test_render_scales_and_luts():
    for name in render.CMAPS:
        t = render.lut(name)
        assert t.shape == (256, 3) and t.dtype == np.uint8
    assert tuple(render.lut("gray")[[0, 255], 0]) == (0, 255)
    a = np.arange(12.0).reshape(3, 4)
    rgb, how = render.to_rgb(a, scale="log", percentile=(0, 100), zoom=1)
    assert rgb.shape == (3, 4, 3) and how["hi"] == pytest.approx(np.log1p(11)) and rgb[0, 0, 0] == 0
    assert render.to_rgb(np.full((2, 2), np.nan))[0][0, 0].tolist() == list(render.NAN_RGB)
    assert render.auto_zoom((6, 9)) == 43 and render.auto_zoom((512, 512)) == 1
    with pytest.raises(ValueError, match="unknown colormap"):
        render.to_rgb(a, cmap="jet")
