"""Config format v1: validation messages, relative paths, array references, legacy loading and convert-config.
Uses the synthetic data of conftest.py."""
import copy
import json
import logging
import os
import tomllib

import numpy as np
import pytest

from stemview import cli
from stemview.config import (ArrayRef, ConfigError, _toml_value, as_config, convert_legacy_file, dump_toml,
                             load_array, parse_ref, read_config)
from stemview.data import Dataset

RECTS = [(0, 1, 0, 1), (2, 3, 3, 4), (1, 2, 3, 4), (0, 6, 0, 9), (4, 6, 1, 5), (5, 6, 0, 1)]


def assert_same(a: Dataset, b: Dataset):
    """Everything the client can see is identical."""
    assert json.dumps(a.meta()) == json.dumps(b.meta())
    assert (a.pacbed is None and b.pacbed is None) or np.array_equal(a.pacbed, b.pacbed)
    assert np.array_equal(a.correction.codes(), b.correction.codes())
    for lid in a.layers:
        assert np.array_equal(a.layers[lid].array(), b.layers[lid].array(), equal_nan=True)
    for rect in RECTS:
        for inpaint in (True, False):
            (da, na), (db, nb) = a.dp(*rect, inpaint=inpaint), b.dp(*rect, inpaint=inpaint)
            assert na == nb and np.array_equal(da, db)
        assert json.dumps(a.point(*rect[::2]), allow_nan=False) == json.dumps(b.point(*rect[::2]), allow_nan=False)
        assert json.dumps(a.region(*rect)) == json.dumps(b.region(*rect))
    assert json.dumps(a.static_overlay()) == json.dumps(b.static_overlay())
    w = np.random.default_rng(0).uniform(-1, 1, (2, *a.sig_shape)).astype(np.float32)
    for inpaint in (True, False):
        assert np.array_equal(a.virtual(w, inpaint), b.virtual(w, inpaint))


def rel(p, start):
    return os.path.relpath(p, start)


# --------------------------------------------------------------------------- v1 files
def test_v1_relative_paths(synth, make_ds, tmp_path, monkeypatch):
    d = synth.root / "v1cfg"
    d.mkdir(exist_ok=True)
    f, r = synth.files, lambda p: rel(p, d)                                   # noqa: E731
    (d / "multi.toml").write_text(f"""schema = 1
name = "two poses merged"
[source]
poses = ["{r(synth.tomls[(0, 'full')])}", "{r(synth.tomls[(1, 'short')])}"]
[align]
scan_shifts = [[0, 0], [2, 3]]
dp_offsets = [[0, 0], [1, -2]]
grid = [1, 7, 1, 10]
[calib]
centre = "{r(f['centre'])}:centre"
k_per_px = 0.5
[correction]
mask = "{r(f['prep_multi'])}:mask"
beam_stop = "{r(f['prep_multi'])}:stop"
mask_idx = "{r(f['prep_multi'])}:mask_idx"
inpaint = "{r(f['W_shuffled'])}"
pacbed = ["{r(f['pose_pacbeds'][0])}:pacbed_sum", "{r(f['pose_pacbeds'][1])}:pacbed_sum"]
[[plugin]]
type = "spot_strain"
spotfit = "{r(f['spotfit'])}"
spot_ref = "{r(f['spot_ref'])}"
strain = "{r(f['strain'])}"
spot_r = 6
annulus = [8, 11]
""")
    monkeypatch.chdir(tmp_path)                                                # paths must not depend on the cwd
    (cfg,) = read_config(d / "multi.toml")
    assert cfg.id == "multi" and cfg.origin == str(d / "multi.toml")
    assert_same(make_ds("multi"), Dataset(cfg))


def test_v1_inline_values_and_calibration(synth, tmp_path):
    p = tmp_path / "scan 1.toml"
    p.write_text(f"""schema = 1
id = "inline"
[source]
poses = ["{synth.tomls[(0, 'short')]}"]
[calib]
centre = [255.5, 256.5]
k_per_px = 0.02
k_unit = "1/nm"
ht_kv = 200
scan_step = 1.5
""")
    ds = Dataset(read_config(p)[0])
    m = ds.meta()
    assert m["calib"]["centre"] == [255.5, 256.5] and m["calib"]["mrad_per_px"] == pytest.approx(0.02 * 2.50793,
                                                                                                rel=1e-5)
    assert ds.calib.inv_nm_per_px == 0.02 and ds.calib.scan_step == 1.5 and ds.calib.scan_unit == "nm"
    assert m["inpaint"] is False and m["plugins"] == [] and m["layers"] == [] and ds.pacbed is None
    p.write_text(f'schema = 1\n[source]\nposes = ["{synth.tomls[(0, "full")]}"]\n')
    ds = Dataset(read_config(p)[0])
    assert ds.id == "scan 1" and ds.meta()["calib"]["centre"] == [255.5, 255.5] and ds.mrad_per_px == 0.0


# --------------------------------------------------------------------------- validation messages
@pytest.mark.parametrize("body,msgs", [
    ('schema = 2\n[source]\nposes = ["a.toml"]', ["schema: Input should be 1"]),
    ("schema = 1\n[source]\nposes = []", ["source.poses: List should have at least 1 item"]),
    ("schema = 1", ["source: Field required"]),
    ('schema = 1\n[source]\nposes = ["a"]\n[calib]\ncentre = [1]\nk_unit = "A"',
     ["calib.centre: expected [cy, cx] or an array reference", "calib.k_unit: Input should be 'mrad' or '1/nm'"]),
    ('schema = 1\n[source]\nposes = ["a"]\n[[layer]]\nid = "t"\nname = "T"\narray = "m.txt"\ncmap = "jet"',
     ["layer[0].array: 'm.txt' is not an array reference", "layer[0].cmap: Input should be 'gray'"]),
    ('schema = 1\n[source]\nposes = ["a"]\n[align]\ndp_offsets = [[0, 0], [1, 1]]',
     ["align.dp_offsets has 2 entries but there are 1 poses"]),
    ('schema = 1\n[source]\nposes = ["a"]\n[align]\ngrid = [0, 1, 2]', ["align.grid[3]: Field required"]),
    ('schema = 1\n[source]\nposes = ["a"]\n[[plugin]]\ntype = "fancy"',
     ["plugin[0].type: unknown plugin type 'fancy' (installed: "]),
    ('schema = 1\n[source]\nposes = ["a"]\n[[plugin]]\ntype = "spot_strain"\nspot_r = "big"\nannulus = [1]\nzz = 1',
     ["plugin[0].spot_r: Input should be a valid number", "plugin[0].annulus[1]: Field required",
      "plugin[0].zz: Extra inputs are not permitted"]),
    ('schema = 1\nbogus = 3\n[source]\nposes = ["a"]', ["bogus: Extra inputs are not permitted"]),
])
def test_validation_messages(tmp_path, body, msgs):
    p = tmp_path / "bad.toml"
    p.write_text(body + "\n")
    (err,) = read_config(p)
    assert isinstance(err, ConfigError)
    for m in msgs:
        assert f"{p}: {m}" in str(err), str(err)


def test_load_time_messages(synth, tmp_path):
    base = f'schema = 1\n[source]\nposes = ["{synth.tomls[(0, "full")]}"]\n'
    cases = [
        ('[correction]\nmask = "nope.npz:mask"', "correction.mask: file not found"),
        (f'[correction]\nmask = "{synth.files["prep"]}:wrong"', "correction.mask: "),
        (f'[correction]\nmask = "{synth.files["prep"]}"', "holds mask, stop, centre; write 'file.npz:key'"),
        (f'[correction]\nmask = "{synth.files["prep"]}:centre"', "correction: mask has shape (2,)"),
        (f'[correction]\ninpaint = "{synth.files["prep"]}"', "correction.inpaint: cannot read"),
        (f'[calib]\ncentre = "{synth.files["stack"]}:stack[0]"', "calib.centre: expected (cy, cx)"),
        (f'[[layer]]\nid = "s"\nname = "S"\narray = "{synth.files["stack"]}:stack[7]"',
         "layer[0].array: cannot read"),
        (f'[[layer]]\nid = "s"\nname = "S"\narray = "{synth.files["stack"]}:stack"', "layer[0].array: a layer must"),
        ('[source]\nposes = ["nope.toml"]', "source.poses[0]: "),
    ]
    for extra, msg in cases:
        p = tmp_path / "c.toml"
        p.write_text(("schema = 1\n" + extra if extra.startswith("[source]") else base + extra) + "\n")
        (cfg,) = read_config(p)
        with pytest.raises(ConfigError) as e:
            Dataset(cfg)
        assert str(e.value).startswith(f"{p}: ") and msg in str(e.value), str(e.value)


def test_detector_mismatch_between_poses(synth, tmp_path):
    t = tmp_path / "small.toml"
    t.write_text(synth.tomls[(1, "full")].read_text().replace("sig_shape = [512, 512]", "sig_shape = [256, 1024]"))
    p = tmp_path / "c.toml"
    p.write_text(f'schema = 1\n[source]\nposes = ["{synth.tomls[(0, "full")]}", "small.toml"]\n')
    with pytest.raises(ConfigError, match=r"align: pose 1 has detector shape \(256, 1024\), pose 0 has \(512, 512\)"):
        Dataset(read_config(p)[0])


def test_array_refs(tmp_path):
    assert parse_ref("a/b.npz:k[1, -2]") == ArrayRef("a/b.npz", "k", (1, -2))
    assert parse_ref(r"C:\data\x.npz:mask") == ArrayRef(r"C:\data\x.npz", "mask", None)
    assert parse_ref("/d/foo.npz.d/x.npy[3]") == ArrayRef("/d/foo.npz.d/x.npy", None, (3,))
    assert str(ArrayRef("/a.npz", "k", (1, 2))) == "/a.npz:k[1, 2]"
    for bad in ("x.txt", "x.npz:k[a]", "x.npz:"):
        with pytest.raises(ValueError):
            parse_ref(bad)
    np.save(tmp_path / "a.npy", np.arange(6).reshape(2, 3))
    np.savez(tmp_path / "one.npz", only=np.ones(2))
    assert load_array(ArrayRef(str(tmp_path / "a.npy"), None, (1,)), "w").tolist() == [3, 4, 5]
    assert load_array(ArrayRef(str(tmp_path / "one.npz")), "w").tolist() == [1, 1]
    with pytest.raises(ConfigError, match="w: .* has no key 'k'"):
        load_array(ArrayRef(str(tmp_path / "a.npy"), "k"), "w")


def test_toml_writer_roundtrip():
    d = {"schema": 1, "id": 'odd "id" \\ é', "x": 0.1, "big": 1e-05, "flag": True,
         "source": {"poses": ["a b.toml", "c:/d"], "n": [[0, 0], [1, -2]]},
         "layer": [{"id": "a", "symmetric": False}, {"id": "b", "unit": "%"}]}
    assert tomllib.loads(dump_toml(d)) == d
    with pytest.raises(TypeError):
        _toml_value(None)


# --------------------------------------------------------------------------- legacy configs
def _write_legacy(path, entries):
    lines = []
    for e in entries:
        lines.append("[[dataset]]")
        lines += [f"{k} = {_toml_value(v)}" for k, v in e.items() if k != "layer" and v is not None]
        for lay in e.get("layer", []):
            lines += ["[[dataset.layer]]"] + [f"{k} = {_toml_value(v)}" for k, v in lay.items()]
        lines.append("")
    path.write_text("\n".join(lines))


def _relative_legacy(cfg, root):
    """The conftest dict config with every path relative to `root` (legacy: relative to the cwd)."""
    out = copy.deepcopy(cfg)
    r = lambda p: rel(p, root)                                                 # noqa: E731
    for k in ("prep", "laplace", "pacbed", "centre_from", "spotfit", "spot_ref", "strain"):
        if out.get(k):
            out[k] = r(out[k])
    for k in ("poses", "pose_pacbeds"):
        if out.get(k):
            out[k] = [r(p) for p in out[k]]
    for lay in out.get("layer", []):
        lay["file"] = r(lay["file"])
    return out


def test_convert_config(synth, make_ds, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(synth.root)                                               # legacy: relative to the cwd
    old = tmp_path / "datasets.toml"
    _write_legacy(old, [_relative_legacy(synth.specs[n].cfg, synth.root) for n in ("single", "multi", "bare")])
    out = synth.root / "converted"
    assert cli.main(["convert-config", str(old), str(out)]) == 0
    written = capsys.readouterr().out.split()
    assert written == [str(out / f"{n}.toml") for n in ("single", "multi", "bare")]
    text = (out / "multi.toml").read_text()
    assert "schema = 1" in text and '"../pose1_short.toml"' in text and str(synth.root) not in text.split("\n", 2)[2]
    assert cli.main(["convert-config", str(old), str(out)]) == 1                 # no silent overwrite
    assert cli.main(["convert-config", str(old), str(out), "--force"]) == 0
    monkeypatch.chdir(tmp_path)
    for n in ("single", "multi", "bare"):
        (cfg,) = read_config(out / f"{n}.toml")
        assert_same(make_ds(n), Dataset(cfg))


def test_convert_needs_readable_prep(synth, tmp_path, monkeypatch, caplog):
    """Whether prep holds mask_idx decides the [correction] table: an unreadable prep must not be guessed."""
    monkeypatch.chdir(synth.root)
    old = tmp_path / "old.toml"
    entry = dict(_relative_legacy(synth.specs["multi"].cfg, synth.root), prep="elsewhere/prep_multi.npz")
    _write_legacy(old, [entry])
    with pytest.raises(ConfigError, match=r"\(multi\): cannot open prep .*elsewhere/prep_multi.npz.*--allow-missing"):
        convert_legacy_file(old, tmp_path / "out")
    assert cli.main(["convert-config", str(old), str(tmp_path / "out")]) == 1
    assert not (tmp_path / "out" / "multi.toml").exists()
    with caplog.at_level(logging.WARNING, "stemview"):
        (p,) = convert_legacy_file(old, tmp_path / "out", allow_missing=True)
    text = p.read_text()
    assert "# WARNING: cannot open prep" in text and "mask_idx" not in tomllib.loads(text)["correction"]
    assert "cannot open prep" in caplog.text
    (cfg,) = read_config(p)
    assert not isinstance(cfg, ConfigError)


def test_mask_idx_must_match_mask(synth, tmp_path):
    p = tmp_path / "prep_bad.npz"
    mpix = np.flatnonzero(synth.mask.ravel())
    np.savez(p, mask=synth.mask, stop=synth.stop, centre=synth.CENTRE, mask_idx=np.r_[mpix[1:], 7])
    with pytest.raises(ConfigError, match=r"correction: mask_idx \(\d+ pixels\) and mask \(\d+ pixels\) do not "):
        Dataset(dict(copy.deepcopy(synth.specs["multi"].cfg), prep=str(p)))


def test_convert_far_paths_stay_absolute(synth, tmp_path):
    from stemview.config import legacy_to_v1
    v1 = legacy_to_v1(synth.specs["bare"].cfg, rel_to="/")                     # no common dir below the root
    assert v1["source"]["poses"] == [str(synth.tomls[(0, "short")])]
    assert v1["correction"]["mask"] == f"{synth.files['prep']}:mask" and "mask_idx" not in v1["correction"]


def test_legacy_file_loads_with_warning_and_isolation(synth, make_ds, tmp_path, monkeypatch, caplog):
    good = copy.deepcopy(synth.specs["single"].cfg)
    bad = dict(copy.deepcopy(good), id="bad", layer=[dict(id="x", file="a.npz", key="k", cmap="jet")])
    p = tmp_path / "old.toml"
    _write_legacy(p, [bad, good])
    with caplog.at_level(logging.WARNING, "stemview"):
        res = read_config(p)
    assert "deprecated" in caplog.text and "convert-config" in caplog.text
    assert isinstance(res[0], ConfigError) and str(res[0]) == f"{p} [[dataset]] #1 (bad): layer[0].name: Field required"
    assert "unknown colormap 'jet', using gray" in caplog.text                 # legacy: tolerated, as the client did
    assert_same(make_ds("single"), Dataset(res[1]))


def test_as_config_accepts_dicts(synth):
    cfg = as_config(copy.deepcopy(synth.specs["multi"].cfg))
    assert cfg.id == "multi" and cfg.origin == "dataset 'multi'" and len(cfg.source.poses) == 2
    assert as_config(cfg) is cfg
    v1 = as_config({"schema": 1, "id": "v", "source": {"poses": ["x.toml"]}})
    assert v1.source.poses == [os.path.join(os.getcwd(), "x.toml")]
    with pytest.raises(ConfigError, match="dataset 'q': source.poses"):
        as_config({"id": "q"})
    with pytest.raises(ConfigError, match="dataset 'q': source.poses: Input should be a valid list"):
        as_config({"id": "q", "poses": "x.toml"})
    with pytest.raises(ConfigError, match="dataset 'q': "):
        as_config({"id": "q", "poses": ["x.toml"], "prep": 3})


# --------------------------------------------------------------------------- CLI
def test_cli_serve_collects_and_skips(synth, tmp_path, monkeypatch, caplog):
    got = {}
    monkeypatch.setattr("stemview.server.serve",
                        lambda cfg, host, port, cache, hosts, on_ready=None: got.update(cfg=cfg, cache=cache, hosts=hosts))
    d = tmp_path / "cfgs"
    d.mkdir()
    (d / "a.toml").write_text(f'schema = 1\n[source]\nposes = ["{synth.tomls[(0, "full")]}"]\n')
    (d / "b.toml").write_text('schema = 1\n[source]\nposes = []\n')                  # invalid: skipped
    (d / "c.toml").write_text(f'schema = 1\nid = "a"\n[source]\nposes = ["{synth.tomls[(0, "full")]}"]\n')
    (d / "raw.toml").write_text('[params]\nfiletype = "raw_csr"\n')                  # not a config: skipped
    with caplog.at_level(logging.WARNING, "stemview"):
        assert cli.main(["serve", str(d), "--cache-size", "0"]) == 0
    assert [c.id for c in got["cfg"]] == ["a"] and got["cache"] is None
    assert "b.toml: source.poses" in caplog.text and "duplicate dataset id 'a'" in caplog.text
    assert cli.main(["serve", str(d), "--cache-dir", str(tmp_path / "vc"), "--cache-size", "0.5"]) == 0
    assert got["cache"].root == tmp_path / "vc" and got["cache"].max_bytes == 1 << 29 and got["hosts"] == []
    assert cli.main(["serve", str(d), "--allow-host", "WS1", "ws1.lab", "--cache-size", "0"]) == 0
    assert got["hosts"] == ["WS1", "ws1.lab"]
    assert cli.main(["serve", str(d), "--only", "zz"]) == 1
    assert cli.main(["serve", str(d / "b.toml")]) == 1
    assert cli.main(["serve", str(tmp_path / "missing.toml")]) == 1


def test_examples_validate():
    from pathlib import Path
    files = sorted((Path(__file__).parent.parent / "examples").glob("*.toml"))
    assert files
    for f in files:
        (cfg,) = read_config(f)
        assert not isinstance(cfg, ConfigError), cfg
        assert cfg.id == f.stem
