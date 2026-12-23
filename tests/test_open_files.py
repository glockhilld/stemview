"""Opening a data file without a config: format and scan shape found from the file, the config written by `init`,
calibration taken from the file, and every way it can go wrong reported in one line."""
import json
import logging

import h5py
import numpy as np
import pytest

from helpers import write_raw_csr
from stemview import cli, headless
from stemview.config import ConfigError, read_config
from stemview.data import Dataset
from stemview.readers import open_reader
from stemview.readers.formats import open_frames, scan_shape
from stemview.readers.testing import check_reader

NAV, SIG = (6, 6), (16, 12)


@pytest.fixture(scope="module")
def vol():
    return np.random.default_rng(5).poisson(2, (*NAV, *SIG)).astype(np.uint16)


def write_mib(path, frames, kind="U16", layout="1x1", hdr=None):
    """Merlin counting mode: ASCII header, then big-endian counts, for every frame."""
    out, (h, w) = b"", frames.shape[1:]
    for i, f in enumerate(frames):
        head = f"MQ1,{i + 1:06d},00384,01,{w:04d},{h:04d},{kind},   {layout},01,2026-12-22 10:00:00.000000,0.001,".encode()
        out += head.ljust(384, b"\0") + f.astype(f">u{int(kind[1:]) // 8}").tobytes()
    path.write_bytes(out)
    if hdr is not None:
        path.with_suffix(".hdr").write_text("HDR,\t\n" + "".join(f"{k}:\t{v}\n" for k, v in hdr.items()) + "End\t\n")
    return path


def write_empad(path, frames, xml=None):
    foot = np.full((2, 128), 7e7, "<f4")                             # metadata rows: must not reach the pattern
    path.write_bytes(b"".join(np.concatenate([f.astype("<f4"), foot]).tobytes() for f in frames))
    if xml is not None:
        modes = "".join(f'<scan_parameters mode="{m}"><scan_resolution_x>{x}</scan_resolution_x><scan_resolution_y>{y}'
                        f"</scan_resolution_y></scan_parameters>" for m, (y, x) in xml.items())
        path.with_suffix(".xml").write_text(f'<root><raw_file filename="../../etc/other.raw"/>{modes}</root>')
    return path


# --------------------------------------------------------------------------- formats
def test_npy(tmp_path, vol):
    np.save(tmp_path / "a.npy", vol)
    r = open_reader("frames", str(tmp_path / "a.npy"))
    check_reader(r, vol)
    assert r.can_step and r.metadata["scan_from"] is None
    np.save(tmp_path / "b.npy", vol.reshape(-1, *SIG).astype(">f4"))
    r = open_frames(str(tmp_path / "b.npy"))
    check_reader(r, vol)
    assert r.metadata["scan_from"] == "assumed square"
    np.save(tmp_path / "f.npy", np.asfortranarray(vol))
    np.save(tmp_path / "d.npy", vol[0, 0])
    np.save(tmp_path / "o.npy", np.array([{}], object), allow_pickle=True)
    for name, msg in (("f", "Fortran"), ("d", "4D"), ("o", "Python objects")):
        with pytest.raises(ValueError, match=msg):
            open_frames(str(tmp_path / f"{name}.npy"))


@pytest.mark.parametrize("kind", ["U08", "U16", "U32"])
def test_mib(tmp_path, vol, kind):
    p = write_mib(tmp_path / "m.mib", vol.reshape(-1, *SIG), kind, hdr={"ScanX": 6, "ScanY": 6})
    r = open_frames(str(p))
    check_reader(r, vol)
    assert r.metadata["scan_from"] == "header m.hdr" and r.can_step


def test_mib_headers(tmp_path, vol):
    stack = vol.reshape(-1, *SIG)
    p = write_mib(tmp_path / "t.mib", stack, hdr={"Frames in Acquisition (Number)": 36, "Frames per Trigger (Number)": 9})
    assert open_frames(str(p)).nav_shape == (4, 9)
    p = write_mib(tmp_path / "all.mib", stack, hdr={"Frames in Acquisition (Number)": 36, "Frames per Trigger (Number)": 36})
    assert open_frames(str(p)).nav_shape == (6, 6)                      # one trigger started everything: says nothing
    p = write_mib(tmp_path / "one.mib", stack, hdr={"Frames in Acquisition (Number)": 36, "Frames per Trigger (Number)": 1})
    assert open_frames(str(p)).metadata["scan_from"] == "assumed square"
    # a scan of 4 x 8 with one flyback frame per row whose header does not know about it
    p = write_mib(tmp_path / "fly.mib", stack, hdr={"ScanX": 8, "ScanY": 4})
    with pytest.raises(ValueError, match=r"header fly.hdr says 4 x 8 = 32 frames, there are 36.*be scan = \[4, 8\] with flyback = 1"):
        open_frames(str(p))
    r = open_frames(str(p), flyback=1)
    assert r.nav_shape == (4, 8)
    check_reader(r, stack.reshape(4, 9, *SIG)[:, :8])
    p = write_mib(tmp_path / "raw.mib", stack)
    p.write_bytes(p.read_bytes().replace(b"U16", b"R64"))
    with pytest.raises(ValueError, match="R64"):
        open_frames(str(p))


def test_empad(tmp_path):
    v = np.random.default_rng(1).normal(5, 2, (2, 3, 128, 128)).astype(np.float32)
    st = v.reshape(-1, 128, 128)
    r = open_frames(str(write_empad(tmp_path / "scan_x3_y2.raw", st)))
    check_reader(r, v)
    assert r.metadata["format"] == "empad" and r.metadata["scan_from"] == "file name"
    r = open_frames(str(write_empad(tmp_path / "a.raw", st, dict(search=(2, 3), acquire=(9, 9)))))
    assert r.nav_shape == (2, 3) and r.metadata["scan_from"] == "header a.xml"      # the mode that fits
    with pytest.raises(ValueError, match="header b.xml says 9 x 9"):
        open_frames(str(write_empad(tmp_path / "b.raw", st, dict(acquire=(9, 9)))))


def test_raw_binary(tmp_path, vol):
    p = tmp_path / "x.bin"
    p.write_bytes(b"HEAD" * 3 + vol.astype("<u2").tobytes())
    r = open_frames(str(p), dtype="<u2", sig=list(SIG), offset=12)
    check_reader(r, vol)
    for kw, msg in ((dict(dtype="<u2"), "both dtype and sig"), (dict(dtype="u7", sig=[1, 1]), "dtype"),
                    (dict(dtype="<u2", sig=[0, 3]), "sig must be"), (dict(dtype="<c8", sig=[4, 4]), "real numeric"),
                    ({}, "unknown layout"), (dict(dtype="<u2", sig=[16, 12], offset=-1), "negative")):
        with pytest.raises(ValueError, match=msg):
            open_frames(str(p), **kw)


# --------------------------------------------------------------------------- scan shape
@pytest.mark.parametrize("kw, want", [
    (dict(frames=65536), ((256, 256), "assumed square")),
    (dict(frames=65537, skip=1), ((256, 256), "assumed square")),
    (dict(frames=65792, flyback=1), ((256, 256), "assumed square")),
    (dict(frames=65791, flyback=1), ((256, 256), "assumed square")),       # no flyback after the last row
    (dict(frames=25000, name="scan_x250_y100.raw"), ((100, 250), "file name")),
    (dict(frames=25000, name="scan_x250_y100.raw", hint=((250, 100), "header")), ((250, 100), "header")),
    (dict(frames=12, scan=[3, 4], name="x9_y9"), ((3, 4), "option")),
])
def test_scan_shape(kw, want):
    assert scan_shape(**kw) == want


@pytest.mark.parametrize("kw, msg", [
    (dict(frames=65792), r"\[256, 257\] or \[257, 256\].*\[256, 256\] with flyback = 1"),
    (dict(frames=65792, hint=((256, 256), "header a.hdr")), "header a.hdr says 256 x 256 = 65536 frames, there are 65792"),
    (dict(frames=10, scan=[3, 4]), "needs 12 frames, there are 10"),
    (dict(frames=10, scan=[3]), "scan must be"),
    (dict(frames=0), "0 frames"),
    (dict(frames=9, skip=-1), "negative"),
])
def test_scan_shape_that_does_not_fit_is_an_error(kw, msg):
    with pytest.raises(ValueError, match=msg):
        scan_shape(**kw)


def test_leftover_frames():
    """A few after an explicit scan are fine and shown; one per row (a forgotten flyback) would shear the image."""
    assert scan_shape(14, scan=[3, 4]) == ((3, 4), "option, 2 frames at the end unused")
    for scan in ([256, 256], [256, 255]):
        with pytest.raises(ValueError, match="uses only .* of 65792 frames"):
            scan_shape(65792, scan=scan)
    with pytest.raises(ValueError, match=r"with flyback = 1"):
        scan_shape(10 * 257, scan=[10, 256])


def test_leftover_bytes(tmp_path, vol, caplog):
    """A forgotten header shifts every pattern of a raw file: refused. A cut last frame of a known format: warned."""
    p = tmp_path / "h.bin"
    p.write_bytes(bytes(100) + vol.astype("<u2").tobytes())
    with pytest.raises(ValueError, match="100 bytes are left over"):
        open_frames(str(p), dtype="<u2", sig=[16, 12])
    check_reader(open_frames(str(p), dtype="<u2", sig=[16, 12], offset=100), vol)
    p.write_bytes(b"".join(f.astype("<u2").tobytes() + bytes(6) for f in vol.reshape(-1, *SIG)))      # gap after the last
    check_reader(open_frames(str(p), dtype="<u2", sig=[16, 12], gap=6), vol)
    m = write_mib(tmp_path / "cut.mib", vol.reshape(-1, *SIG))
    m.write_bytes(m.read_bytes()[:-10])
    assert open_frames(str(m), scan=[5, 7]).count == 35
    assert "last frame is incomplete" in caplog.text


# --------------------------------------------------------------------------- commands
def run(capsys, *argv):
    code = cli.main([str(a) for a in argv])
    return code, json.loads(capsys.readouterr().out)


def test_stack_options_need_a_stack(tmp_path, vol):
    np.save(tmp_path / "a.npy", vol)
    for kw in (dict(scan=[6, 6]), dict(skip_frames=1), dict(flyback=1)):
        with pytest.raises(ValueError, match="are for 3D stacks"):
            open_frames(str(tmp_path / "a.npy"), **kw)


def test_every_command_takes_a_data_file(tmp_path, vol, capsys):
    with h5py.File(tmp_path / "scan.h5", "w") as f:
        f["g/data"] = vol
        f["g/other"] = vol[:2]
    np.save(tmp_path / "scan.npy", vol)
    toml = write_raw_csr(tmp_path, "csr", vol)
    for src in (f"{tmp_path / 'scan.h5'}:/g/data", tmp_path / "scan.npy", toml):
        code, out = run(capsys, "info", src)
        (d,) = out["datasets"]
        assert code == 0 and d["shape"] == [6, 6] and d["sig"] == [16, 12], src
        code, out = run(capsys, "virtual", src, "--det", "total", "--no-cache", "-o", tmp_path / "v.npy")
        assert code == 0 and np.array_equal(np.load(tmp_path / "v.npy"), vol.sum((2, 3)))
    code, out = run(capsys, "info", tmp_path / "scan.h5")
    assert code == 1 and "2 4D datasets" in out["errors"][0]


def test_source_options(tmp_path, vol, capsys):
    p = tmp_path / "a.bin"
    p.write_bytes(vol.astype("<u2").tobytes())
    opts = ["--source", "dtype=<u2", "--source", "sig=[16, 12]", "--source", "scan=[4,9]"]
    code, out = run(capsys, "dp", p, *opts, "--y", "1", "--x", "2", "-o", tmp_path / "d.npy")
    assert code == 0 and np.array_equal(np.load(tmp_path / "d.npy"), vol.reshape(4, 9, *SIG)[1, 2])
    ds = headless.open_dataset(p, source=dict(dtype="<u2", sig=[16, 12], scan=[4, 9]))
    assert ds.shape == (4, 9) and ds.meta()["scan_from"] == "option"
    for bad, msg in ((["--source", "scan"], "KEY=VALUE"), (["--source", "nope=1"], "nope"), ([], "unknown layout")):
        code, out = run(capsys, "dp", p, *bad, "--y", "0", "--x", "0")
        assert code == 1 and msg in out["error"]
    (tmp_path / "c.toml").write_text('schema = 1\n[source]\nreader = "frames"\nposes = ["a.bin"]\n')
    code, out = run(capsys, "info", tmp_path / "c.toml", *opts)
    assert code == 1 and "--source is for data files" in out["errors"][0]


def test_reader_and_shell_safe_options(tmp_path, vol, capsys):
    """scan=4,9 needs no quotes in any shell; a described raw file may have any suffix; `reader` picks the reader;
    whatever goes wrong, stdout holds one JSON object."""
    p = tmp_path / "a.dat"
    p.write_bytes(vol.astype("<u2").tobytes())
    code, out = run(capsys, "info", p, "--source", "dtype=uint16", "--source", "sig=16,12", "--source", "scan=4,9")
    assert code == 0 and out["datasets"][0]["shape"] == [4, 9]
    np.save(tmp_path / "b.npy", vol)
    (tmp_path / "b.npy").rename(tmp_path / "b.xyz")
    assert run(capsys, "info", tmp_path / "b.xyz", "--source", "reader=frames")[0] == 0
    code, out = run(capsys, "info", tmp_path / "b.xyz", "--source", "poses=1")
    assert code == 1 and "poses" in out["errors"][0]


def test_unexpected_errors_are_json_too(tmp_path, vol, capsys, monkeypatch):
    np.save(tmp_path / "a.npy", vol)
    monkeypatch.setattr("stemview.headless.dp", lambda *a: 1 / 0)
    code, out = run(capsys, "dp", tmp_path / "a.npy", "--y", 0, "--x", 0)
    assert code == 1 and out == dict(ok=False, error="ZeroDivisionError: division by zero")


def test_named_files_that_are_no_data_are_errors(tmp_path, capsys):
    """`info` used to answer ok: true with no datasets for a TOML that is not a config."""
    (tmp_path / "x.toml").write_text("a = 1\n")
    (tmp_path / "x.png").write_bytes(b"\x89PNG....")
    for name, msg in (("x.toml", "`schema = 1` is missing"), ("x.png", "neither a stemview config nor a data file"),
                      ("missing.h5", "config not found")):
        code = cli.main(["info", str(tmp_path / name)])
        out = json.loads(capsys.readouterr().out)
        assert code == 1 and not out["ok"] and msg in (out.get("error") or out["errors"][0])


def test_descriptors_in_a_config_directory_are_still_skipped(tmp_path, vol, capsys):
    write_raw_csr(tmp_path, "csr", vol)
    (tmp_path / "a.toml").write_text('schema = 1\n[source]\nposes = ["csr.toml"]\n')
    code, out = run(capsys, "info", tmp_path)
    assert code == 0 and [d["id"] for d in out["datasets"]] == ["a"]


def test_init_writes_a_config_that_means_the_same(tmp_path, vol, capsys):
    p = write_mib(tmp_path / "fly.mib", vol.reshape(-1, *SIG), hdr={"ScanX": 8, "ScanY": 4})
    (tmp_path / "cfg").mkdir()
    out_toml = tmp_path / "cfg" / "my scan.toml"
    code, out = run(capsys, "init", p, "--source", "flyback=1", "-o", out_toml)
    assert code == 0 and out["file"] == str(out_toml) and out["dataset"]["scan_from"] == "header fly.hdr"
    (cfg,) = read_config(out_toml)
    assert cfg.id == "my scan" and cfg.source.options == dict(flyback=1, scan=[4, 8])
    p.with_suffix(".hdr").unlink()                                    # the shape is in the config now
    assert np.array_equal(Dataset(cfg).dp(1, 2, 0, 1)[0], vol.reshape(-1, *SIG)[9])
    assert "../fly.mib" in out["toml"] or str(p) in out["toml"]
    code, out = run(capsys, "init", p, "--source", "flyback=1", "--source", "scan=[4,8]", "-o", out_toml)
    assert code == 1 and "--force" in out["error"]
    code, out = run(capsys, "init", out_toml)
    assert code == 1 and "is a config already" in out["error"]


def test_init_output(tmp_path, vol, capsys):
    """Creates the directory, cleans the id, follows symlinks, and never overwrites the data it describes."""
    (tmp_path / "data").mkdir()
    (tmp_path / "other" / "cfg").mkdir(parents=True)
    (tmp_path / "link").symlink_to(tmp_path / "other" / "cfg")
    np.save(tmp_path / "data" / "s#1.npy", vol)
    src = tmp_path / "data" / "s#1.npy"
    for out in (tmp_path / "new" / "dir" / "s#1.toml", tmp_path / "link" / "s.toml"):
        assert run(capsys, "init", src, "-o", out)[0] == 0
        code, info = run(capsys, "info", out)
        assert code == 0 and info["datasets"][0]["shape"] == [6, 6], info
    desc = write_raw_csr(tmp_path, "csr", vol)
    before = desc.read_text()
    for argv, msg in ((["init", src, "-o", tmp_path / "noext"], ".toml"), (["init", tmp_path / "data"], "is a directory"),
                      (["init", desc, "-o", desc, "--force"], "the data file itself")):
        code, out = run(capsys, *argv)
        assert code == 1 and msg in out["error"]
    assert desc.read_text() == before


def test_a_new_header_next_to_the_data_invalidates_cached_images(tmp_path, vol):
    """The scan shape of a pose comes from its .hdr, which the fingerprint of the data file does not cover."""
    p = write_mib(tmp_path / "m.mib", vol.reshape(-1, *SIG))
    cfg = dict(schema=1, id="m", source=dict(reader="frames", poses=[str(p)]), align=dict(grid=[0, 4, 0, 6]))
    w = np.ones((1, *SIG), np.float32)
    a = Dataset(cfg)
    p.with_suffix(".hdr").write_text("HDR,\t\nScanX:\t9\nScanY:\t4\nEnd\t\n")
    b = Dataset(cfg)
    assert a.shape == b.shape and a.fingerprint == b.fingerprint and a.virtual_key(w) != b.virtual_key(w)


def test_calibration_comes_from_the_file_unless_the_config_says_so(tmp_path, vol, capsys):
    with h5py.File(tmp_path / "s.hspy", "w") as f:
        g = f.create_group("Experiments/x")
        g["data"] = vol
        for i, (s, u) in enumerate([(2.0, "nm"), (2.0, "nm"), (0.05, "1/nm"), (0.05, "1/nm")]):
            a = g.create_group(f"axis-{i}")
            a.attrs.update(scale=s, offset=0.0, units=u, name="")
    code, out = run(capsys, "init", tmp_path / "s.hspy", "-o", tmp_path / "s.toml")
    c = out["dataset"]["calib"]
    assert (c["k_per_px"], c["k_unit"], c["scan_step"]) == (0.05, "1/nm", 2.0)
    assert c["source"] == dict(k_per_px="file", ht_kv=None, scan_step="file", centre=None, rotation_deg=None, flip=None)
    assert read_config(tmp_path / "s.toml")[0].calib.k_per_px == 0.05
    src = dict(reader="hdf5", poses=[str(tmp_path / "s.hspy")])
    ds = Dataset(dict(schema=1, id="s", source=src, calib=dict(k_per_px=0.0, ht_kv=200)))
    assert ds.calib.k_per_px == 0 and ds.calib.scan_step == 2.0
    assert ds.calib_source == dict(k_per_px="config", ht_kv="config", scan_step="file", centre=None, rotation_deg=None, flip=None)


def test_serve_passes_source_options_on(tmp_path, vol, monkeypatch):
    p = tmp_path / "a.bin"
    p.write_bytes(vol.astype("<u2").tobytes())
    got = {}
    monkeypatch.setattr("stemview.server.serve", lambda cfg, *a, **k: got.update(cfg=cfg))
    args = ["--source", "dtype=<u2", "--source", "sig=[16,12]"]
    assert cli.main(["serve", str(p), *args, "--cache-size", "0"]) == 0
    assert got["cfg"][0].source.options == dict(dtype="<u2", sig=[16, 12])
    monkeypatch.setattr("stemview.daemon.spawn", lambda child, log, t: (got.update(child=child), (1, None))[1])
    assert cli.main(["serve", str(p), *args, "--detach", "--port", "9999", "--pid-file", str(tmp_path / "pid")]) == 0
    assert got["child"][-4:] == args


def test_open_dataset_reports_one_line(tmp_path):
    (tmp_path / "bad.npy").write_bytes(b"\x93NUMPYgarbage")
    with pytest.raises(ConfigError) as e:
        headless.open_dataset(tmp_path / "bad.npy")
    assert "bad.npy" in str(e.value)


ACQUISITION = """<root name="run1"><raw_file filename="{raw}"/>
<scan_parameters mode="search"><scan_resolution_y>64</scan_resolution_y><scan_resolution_x>64</scan_resolution_x></scan_parameters>
<scan_parameters mode="acquire"><scan_resolution_y>2</scan_resolution_y><scan_resolution_x>3</scan_resolution_x>
<scan_size>0.4</scan_size></scan_parameters>
<iom_measurements><full_scan_field_of_view><scale_factor>0.72</scale_factor><x>{fx}</x><y>{fy}</y></full_scan_field_of_view>
<high_voltage>{hv}</high_voltage></iom_measurements></root>"""


@pytest.mark.parametrize("fx, fy, hv, calib", [
    ("1.2e-09", "8e-10", "300000.0", dict(ht_kv=300.0, scan_step=0.4, scan_unit="nm")),
    ("1.2e-09", "1.2e-09", "300000.0", dict(ht_kv=300.0)),             # other steps in y than in x: not one number
    ("None", "", "0.0", {})])
def test_empad_acquisition_xml(tmp_path, fx, fy, hv, calib):
    """The .xml is named after the acquisition and names its .raw; the field of view is that of the scan (scan_size is in
    it already)."""
    p = write_empad(tmp_path / "scan_x3_y2.raw", np.zeros((6, 128, 128), np.float32))
    (tmp_path / "a_other.xml").write_text(ACQUISITION.format(raw="scan_x9_y9.raw", fx="9e-9", fy="9e-9", hv="80000"))
    (tmp_path / "broken.xml").write_text("<root")
    (tmp_path / "run1.xml").write_text(ACQUISITION.format(raw="scan_x3_y2.raw", fx=fx, fy=fy, hv=hv))
    r = open_frames(str(p))
    assert r.nav_shape == (2, 3) and r.metadata["scan_from"] == "header run1.xml" and r.metadata["calib"] == calib
    c = Dataset(dict(schema=1, id="e", source=dict(reader="frames", poses=[str(p)]))).meta()["calib"]
    assert c["ht_kv"] == calib.get("ht_kv") and c["scan_step"] == calib.get("scan_step", 0) and \
        c["source"]["scan_step"] == ("file" if "scan_step" in calib else None)
