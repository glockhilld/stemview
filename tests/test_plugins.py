"""Plugin registry, the generic [[plugin]] config table and the Dataset wiring, with a third-party plugin defined
here and registered by monkeypatching the `stemview.plugins` entry points."""
import copy
import json
import os
from importlib.metadata import EntryPoint
from typing import Literal

import numpy as np
import pytest

import stemview.plugins as registry
from stemview import overlay as ov
from stemview.config import (ArrayRef, ConfigError, PathStr, Points, as_config, dump_toml, legacy_to_v1, load_array,
                             read_config)
from stemview.data import Dataset, Layer
from stemview.plugins import GROUP, PluginBase, PluginOptions, available_plugins, plugin_class
from stemview.plugins.spot_strain import SpotStrain


# --------------------------------------------------------------------------- a third-party plugin
class Dots(PluginBase):
    """Per-pixel dot positions and a score map from an .npz; static dots; no region()."""
    type = "dots"

    class Options(PluginOptions):
        table: PathStr                              # .npz: score (ny, nx), pos (ny, nx, 2)
        centres: Points = None                      # static dots
        radius: float = 3.0
        fail: Literal["no", "oserror", "valueerror", "keyerror"] = "no"

    def __init__(self, options, ctx):
        super().__init__(options, ctx)
        if options.fail == "oserror":
            raise OSError("disk on fire")
        if options.fail == "valueerror":
            raise ValueError("table is upside down")
        with np.load(options.table) as z:
            if options.fail == "keyerror":
                z["nope"]
            self.score, self.pos = z["score"], z["pos"]
        self.centres = [] if options.centres is None else np.asarray(load_array(options.centres,
                                                                                 ctx.where("centres")), float)

    def layers(self):
        return {f"{self.ctx.id}_score": Layer("score", "dots", lambda: self.score, "viridis")}

    def overlay_groups(self):
        return [dict(id="dots", visible=True), dict(id="fitted disks", visible=False)]

    def static_overlay(self):
        prims = [ov.marker(y, x, "dot", group="dots", style="accent", key=f"{self.ctx.id}:{j}")
                 for j, (y, x) in enumerate(self.centres)]
        return [q for q in prims if ov.drawable(q)]                             # NaN centres -> None -> skipped

    def point(self, gy, gx):
        y, x = self.pos[gy, gx]
        return ov.result([ov.circle(y, x, self.options.radius, group="dots", key=self.ctx.id)],
                         [ov.kv(f"{self.ctx.id} score", [ov.kv_row("score", self.score[gy, gx])])])

    def detectors(self):
        return [dict(name=f"{self.ctx.id} disk", det=dict(kind="disk", r1=self.options.radius))]


class Halfway:
    """Has an Options model but not the plugin methods."""
    Options = PluginOptions


def not_a_class():
    return None


def _ep(name, target):
    return EntryPoint(name=name, value=f"{__name__}:{target}" if ":" not in target else target, group=GROUP)


@pytest.fixture
def plugins(monkeypatch):
    """Install extra entry points: plugins(dots="Dots", broken="no_such_module:X")."""
    real = registry.entry_points

    def install(**extra):
        eps = [_ep(n, t) for n, t in extra.items()]
        monkeypatch.setattr(registry, "entry_points", lambda group: [*real(group=group), *eps])
    return install


@pytest.fixture(scope="module")
def dots_files(tmp_path_factory):
    d = tmp_path_factory.mktemp("third") / "cfg"
    (d / "res").mkdir(parents=True)
    rng = np.random.default_rng(5)
    score = rng.normal(size=(6, 9))
    score[1, 1] = np.nan
    pos = rng.uniform(100, 400, (6, 9, 2))
    np.savez(d / "res" / "dots.npz", score=score, pos=pos)
    centres = np.array([[250.0, 260.0], [np.nan, 1.0], [120.5, 300.25]])
    np.save(d / "res" / "centres.npy", centres)
    return d, score, pos, centres


def _toml(d, synth, plugins_text, name="third", extra=""):
    p = d / f"{name}.toml"
    pose = os.path.relpath(synth.tomls[(0, "full")], d)
    p.write_text(f'schema = 1\n[source]\nposes = ["{pose}"]\n{extra}\n{plugins_text}')
    return p


# --------------------------------------------------------------------------- registry
def test_registry_lists_spot_strain():
    assert "spot_strain" in available_plugins()
    assert plugin_class("spot_strain") is SpotStrain and SpotStrain.type == "spot_strain"


def test_registry_errors(plugins):
    plugins(func="not_a_class", half="Halfway", gone="stemview_no_such_module:X")
    with pytest.raises(ValueError, match=r"unknown plugin type 'nope' \(installed: .*func, gone, half, spot_strain"):
        plugin_class("nope")
    with pytest.raises(TypeError, match="plugin 'func': entry point must name a plugin class with an Options model"):
        plugin_class("func")
    with pytest.raises(TypeError, match=r"plugin 'half': Halfway lacks layers, overlay_groups, .*detectors"):
        plugin_class("half")
    with pytest.raises(ModuleNotFoundError):
        plugin_class("gone")


def test_registry_without_plugins(monkeypatch):
    monkeypatch.setattr(registry, "entry_points", lambda group: [])
    with pytest.raises(ValueError, match=r"unknown plugin type 'spot_strain' \(installed: none\)"):
        plugin_class("spot_strain")


# --------------------------------------------------------------------------- the [[plugin]] table
def test_options_resolve_relative_to_the_toml(synth, tmp_path, monkeypatch):
    d = tmp_path / "cfg"
    d.mkdir()
    p = _toml(d, synth, '[[plugin]]\ntype = "spot_strain"\nspotfit = "data/fit.npy"\n'
                        'spot_ref = "data/ref.npz:ref[1]"\nstrain = "data/strain.npz"\n')
    monkeypatch.chdir(synth.root)                                              # not the cwd
    (cfg,) = read_config(p)
    pc = cfg.plugin[0]
    assert (pc.type, pc.id) == ("spot_strain", "spot_strain") and isinstance(pc.options, SpotStrain.Options)
    o = pc.options
    assert o.spotfit == ArrayRef(os.path.join(str(d), "data/fit.npy"))
    assert o.spot_ref == ArrayRef(os.path.join(str(d), "data/ref.npz"), "ref", (1,))
    assert o.strain == os.path.join(str(d), "data/strain.npz")
    assert (o.spot_r, o.annulus) == (7.0, (9, 12))
    p.write_text(p.read_text().replace('"data/ref.npz:ref[1]"', "[[1, 2], [3.5, 4]]"))
    (cfg,) = read_config(p)
    assert cfg.plugin[0].options.spot_ref == [(1.0, 2.0), (3.5, 4.0)]


@pytest.mark.parametrize("body,msgs", [
    ('[[plugin]]\ntype = "fancy"', ["plugin[0].type: unknown plugin type 'fancy' (installed: "]),
    ('[[plugin]]\nid = "x"', ["plugin[0].type: Field required"]),
    ('[[plugin]]\ntype = "spot_strain"\n[[plugin]]\ntype = "spot_strain"\nspot_r = "x"',
     ["plugin[1].spot_r: Input should be a valid number"]),
    ('[[plugin]]\ntype = "spot_strain"\nannulus = [9, 12, 15]\nstrain = ""\nspotfit = "fit.txt"',
     ["plugin[0].annulus: Tuple should have at most 2 items", "plugin[0].strain: empty path",
      "plugin[0].spotfit: 'fit.txt' is not an array reference"]),
    ('[[plugin]]\ntype = "spot_strain"\n[[plugin]]\ntype = "spot_strain"',
     ["plugin[1].id: 'spot_strain' is already the id of plugin[0]"]),
    ('[[plugin]]\ntype = "spot_strain"\nid = "a"\n[[plugin]]\ntype = "spot_strain"\nid = "a"',
     ["plugin[1].id: 'a' is already the id of plugin[0]"]),
    ('[[plugin]]\ntype = "spot_strain"\nid = "a/b"', ["plugin[0].id: String should match pattern"]),
    ('[[plugin]]\ntype = "gone"', ["plugin[0].type: cannot load plugin 'gone': ModuleNotFoundError: "]),
    ('[[plugin]]\ntype = "func"', ["plugin[0].type: plugin 'func': entry point must name a plugin class"]),
    ('[[plugin]]\ntype = "dots"\nradius = 2', ["plugin[0].table: Field required"]),
    ('plugin = 3', ["plugin: Input should be a valid list"]),
])
def test_plugin_table_messages(plugins, tmp_path, body, msgs):
    plugins(dots="Dots", func="not_a_class", gone="stemview_no_such_module:X")
    p = tmp_path / "bad.toml"
    p.write_text('schema = 1\n' + ('plugin = 3\n[source]\nposes = ["a"]\n' if body == "plugin = 3"
                                   else '[source]\nposes = ["a"]\n' + body) + "\n")
    (err,) = read_config(p)
    assert isinstance(err, ConfigError)
    for m in msgs:
        assert f"{p}: {m}" in str(err), str(err)


def test_two_plugins_of_one_type_with_ids(synth, tmp_path):
    d = tmp_path / "two"
    d.mkdir()
    st = os.path.relpath(synth.files["strain"], d)
    p = _toml(d, synth, f'[[plugin]]\ntype = "spot_strain"\nid = "a"\nstrain = "{st}"\n'
                        f'[[plugin]]\ntype = "spot_strain"\nid = "b"\nspot_r = 4\n')
    (cfg,) = read_config(p)
    assert [(q.id, q.options.spot_r) for q in cfg.plugin] == [("a", 7.0), ("b", 4.0)]
    ds = Dataset(cfg)
    assert ds.meta()["plugins"] == [dict(id="a", type="spot_strain"), dict(id="b", type="spot_strain")]
    p.write_text(p.read_text().replace("spot_r = 4", f'strain = "{st}"'))          # both have exx, ...
    with pytest.raises(ConfigError, match=rf"^{p}: plugin\[1\] \(b\): layer id 'exx' is already used by "
                                          r"plugin\[0\] \(a\)$"):
        Dataset(read_config(p)[0])


def test_legacy_and_convert_unchanged(synth):
    """Legacy spot fields become one [[plugin]] table of type spot_strain, without an id (as in M1)."""
    f, cfg = synth.files, synth.specs["multi"].cfg
    v1 = legacy_to_v1(copy.deepcopy(cfg))
    assert v1["plugin"] == [dict(type="spot_strain", spotfit=str(f["spotfit"]), spot_ref=str(f["spot_ref"]),
                                 strain=str(f["strain"]), spot_r=6, annulus=[8, 11])]
    assert dump_toml(v1).split("[[plugin]]\n")[1] == (
        f'type = "spot_strain"\nspotfit = "{f["spotfit"]}"\nspot_ref = "{f["spot_ref"]}"\n'
        f'strain = "{f["strain"]}"\nspot_r = 6\nannulus = [8, 11]\n')
    pc = as_config(copy.deepcopy(cfg)).plugin[0]
    assert pc.id == "spot_strain" and isinstance(pc.options, SpotStrain.Options)
    assert dict(pc.options) == dict(spotfit=ArrayRef(str(f["spotfit"])), spot_ref=ArrayRef(str(f["spot_ref"])),
                                    strain=str(f["strain"]), spot_r=6.0, annulus=(8, 11))
    assert as_config(copy.deepcopy(synth.specs["single"].cfg)).plugin == []


# --------------------------------------------------------------------------- a third-party plugin end to end
THIRD = '''[[plugin]]
type = "dots"
id = "a"
table = "res/dots.npz"
centres = "res/centres.npy"

[[plugin]]
type = "spot_strain"
strain = "{strain}"
spot_r = 5

[[plugin]]
type = "dots"
id = "b"
table = "res/dots.npz"
centres = [[10, 20], [30.5, 40]]
radius = 4
'''


@pytest.fixture
def third(plugins, synth, dots_files, monkeypatch, tmp_path):
    plugins(dots="Dots")
    d, score, pos, centres = dots_files
    p = _toml(d, synth, THIRD.format(strain=os.path.relpath(synth.files["strain"], d)),
              extra='[[layer]]\nid = "total"\nname = "total"\narray = "' +
                    os.path.relpath(synth.files["pacbed"], d) + ':total"\n')
    monkeypatch.chdir(tmp_path)                                                # relative to the TOML, not the cwd
    (cfg,) = read_config(p)
    assert not isinstance(cfg, ConfigError), cfg
    return Dataset(cfg), score, pos, centres


def test_third_party_meta(synth, third):
    ds, score, pos, centres = third
    assert [type(p).__name__ for p in ds.plugins] == ["Dots", "SpotStrain", "Dots"]
    assert ds.plugins[0].options.table == os.path.join(str(ds.cfg.origin).rsplit("/", 1)[0], "res/dots.npz")
    m = ds.meta()
    assert m["plugins"] == [dict(id="a", type="dots"), dict(id="spot_strain", type="spot_strain"),
                            dict(id="b", type="dots")]
    assert [lay["id"] for lay in m["layers"]] == ["a_score", "exx", "eyy", "exy", "rot", "sig_exx", "sig_eyy",
                                                  "resid", "b_score", "total"]
    assert m["layers"][0] == dict(id="a_score", name="score", group="dots", cmap="viridis", symmetric=False, unit="")
    np.testing.assert_array_equal(ds.layers["b_score"].array(), score.astype(np.float32))
    # union of the groups in plugin order, the first declaration wins ("fitted disks" hidden by plugin a)
    assert m["overlay_groups"] == [dict(id="dots", visible=True), dict(id="fitted disks", visible=False),
                                   dict(id="reference spots", visible=False)]
    st = synth.strain
    assert m["detectors"] == [
        dict(name="a disk", det=dict(kind="disk", r1=3.0)),
        dict(name="strain spots", det=dict(kind="spots", points=st["p_ref"][[0, 2]].tolist(), r=5.0)),
        dict(name="b disk", det=dict(kind="disk", r1=4.0))]
    json.dumps(m, allow_nan=False)


def test_third_party_point_region_static(synth, third):
    ds, score, pos, centres = third
    res = ds.point(2, 3)
    assert [p["key"] for p in res["prims"]] == ["a", "b"]                      # spot_strain: no spotfit, no prims
    assert res["prims"][1] == dict(kind="circle", group="dots", style="primary", cy=float(pos[2, 3, 0]),
                                   cx=float(pos[2, 3, 1]), r=4.0, dash=False, key="b")
    assert [t["title"] for t in res["tables"]] == ["a score", "strain at pixel", "b score"]
    assert res["tables"][0]["rows"][0]["value"] == float(score[2, 3])
    assert ds.point(1, 1)["tables"][0]["rows"][0]["value"] is None              # NaN score -> null
    for gy in range(6):
        for gx in range(9):
            json.dumps(ds.point(gy, gx), allow_nan=False)
    reg = ds.region(0, 6, 0, 9)                                                # only spot_strain has region()
    assert reg["prims"] == [] and [t["title"] for t in reg["tables"]] == ["strain in ROI"]
    static = ds.static_overlay()
    assert [p.get("key") for p in static] == ["a:0", "a:2", 0, 1, 2, "b:0", "b:1"]   # NaN centre skipped
    a0 = [p for p in static if p["key"] == "a:0"][0]
    assert a0 == dict(kind="marker", group="dots", style="accent", cy=250.0, cx=260.0, shape="dot", key="a:0")
    json.dumps(static, allow_nan=False)


def test_region_none_when_no_plugin_answers(plugins, synth, dots_files):
    plugins(dots="Dots")
    d = dots_files[0]
    ds = Dataset(read_config(_toml(d, synth, '[[plugin]]\ntype = "dots"\ntable = "res/dots.npz"\n', "only"))[0])
    assert ds.region(0, 6, 0, 9) is None and ds.point(0, 0) is not None and ds.static_overlay() == []
    assert ds.meta()["plugins"] == [dict(id="dots", type="dots")]


@pytest.mark.parametrize("opts,msg", [
    ('fail = "oserror"', r"plugin\[0\]: disk on fire$"),
    ('fail = "valueerror"', r"plugin\[0\]: table is upside down$"),
    ('fail = "keyerror"', r"plugin\[0\]: KeyError: "),
    ('centres = "res/missing.npy"', r"plugin\[0\]\.centres: file not found: "),
])
def test_plugin_construction_errors(plugins, synth, dots_files, opts, msg):
    plugins(dots="Dots")
    d = dots_files[0]
    p = _toml(d, synth, f'[[plugin]]\ntype = "dots"\ntable = "res/dots.npz"\n{opts}\n', "failing")
    with pytest.raises(ConfigError, match=f"^{p}: {msg}"):
        Dataset(read_config(p)[0])


def test_layer_id_clashes(plugins, synth, dots_files):
    plugins(dots="Dots")
    d = dots_files[0]
    total = os.path.relpath(synth.files["pacbed"], d) + ":total"
    p = _toml(d, synth, f'[[plugin]]\ntype = "dots"\nid = "a"\ntable = "res/dots.npz"\n'
                        f'[[layer]]\nid = "a_score"\nname = "mine"\narray = "{total}"\n', "clash")
    with pytest.raises(ConfigError, match=rf"^{p}: layer\[0\]\.id: layer id 'a_score' is already used by "
                                          r"plugin\[0\] \(a\)$"):
        Dataset(read_config(p)[0])
    p = _toml(d, synth, f'[[layer]]\nid = "t"\nname = "1"\narray = "{total}"\n'
                        f'[[layer]]\nid = "t"\nname = "2"\narray = "{total}"\n', "clash2")
    with pytest.raises(ConfigError, match=rf"^{p}: layer\[1\]\.id: layer id 't' is already used by layer\[0\]$"):
        Dataset(read_config(p)[0])
