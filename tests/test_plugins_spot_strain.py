"""spot_strain plugin (protocol v1) on the synthetic `multi` dataset: overlay primitives and info tables at a grid
pixel, ROI statistics, static overlay, detector presets. Expected values are computed here from the npz arrays
(conftest), independently of stemview.plugins.spot_strain."""
import json

import numpy as np
import pytest

NX = 9                                       # multi grid (6, 9)
RECTS = [(0, 6, 0, 9), (1, 3, 2, 5), (4, 6, 1, 5), (3, 6, 0, 3)]


def _close(a, b, path="result"):
    """Structural equality; floats approximately, everything else exactly (with the same type)."""
    if isinstance(b, dict):
        assert isinstance(a, dict) and list(a) == list(b), (path, a, b)
        for k in b:
            _close(a[k], b[k], f"{path}.{k}")
    elif isinstance(b, list):
        assert isinstance(a, list) and len(a) == len(b), (path, a, b)
        for i, (x, y) in enumerate(zip(a, b)):
            _close(x, y, f"{path}[{i}]")
    elif isinstance(b, float):
        assert isinstance(a, float) and a == pytest.approx(b, rel=1e-12, abs=1e-12), (path, a, b)
    else:
        assert a == b and type(a) is type(b), (path, a, b)


def fnum(v):
    v = float(v)
    return v if np.isfinite(v) else None


# --------------------------------------------------------------------------- the reference implementation
def model(st, gy, gx):
    """(descan t, expected e (K, 2), predicted p (K, 2) or None) from the strain arrays."""
    t = np.array([st["ty"][gy, gx], st["tx"][gy, gx]]) if "ty" in st else np.zeros(2)
    e = st["p_ref"] + t
    exx, eyy, exy, rot = (st[k][gy, gx] for k in ("exx", "eyy", "exy", "rot"))
    if not np.isfinite([exx, eyy, exy, rot]).all():
        return t, e, None
    pred = []
    for (ey, ex), (gyy, gxx) in zip(e, st["g_ref"]):
        # displacement = -D g with D = [[eyy, exy - rot], [exy + rot, exx]] in (y, x)
        pred.append([ey - (eyy * gyy + (exy - rot) * gxx), ex - ((exy + rot) * gyy + exx * gxx)])
    return t, e, np.array(pred)


def expected_prims(st, fit, gy, gx, used, r=6.0, annulus=(8, 11)):
    t, e, pred = (None, None, None) if st is None else model(st, gy, gx)
    out = []
    for j, (y, x, n) in enumerate(fit[:, :3]):
        if not (np.isfinite([y, x, n]).all() and n > 0):
            continue
        style = "primary" if j in used else "muted"
        out.append(dict(kind="circle", group="fitted disks", style=style, cy=y, cx=x, r=r, dash=j not in used, key=j))
        for a in annulus:
            out.append(dict(kind="circle", group="bg annulus", style="muted", cy=y, cx=x, r=a, dash=True, key=j))
        if e is not None and np.isfinite(e[j]).all():
            out.append(dict(kind="marker", group="reference + model", style="fg", cy=e[j][0], cx=e[j][1],
                            shape="plus", key=j))
            if pred is not None:
                out.append(dict(kind="marker", group="reference + model", style="accent", cy=pred[j][0],
                                cx=pred[j][1], shape="cross", key=j))
            out.append(dict(kind="vector", group="displacement", style="secondary", cy=e[j][0], cx=e[j][1],
                            dy=y - e[j][0], dx=x - e[j][1], key=j))
        out.append(dict(kind="label", group="labels", style=style, cy=y - r + 1, cx=x + r + 1, text=str(j), key=j))
    return [{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in p.items()} for p in out]


def expected_strain_table(st, gy, gx):
    t, _, _ = model(st, gy, gx)
    rows = []
    for k, lab, sk in (("exx", "εxx", "sig_exx"), ("eyy", "εyy", "sig_eyy"), ("exy", "εxy", None),
                       ("rot", "rotation", None)):
        v = fnum(st[k][gy, gx] * 100)
        row = dict(label=lab, value=v, unit="%", digits=2, signed=True, warn=False)
        if sk and sk in st and v is not None and np.isfinite(st[sk][gy, gx]):
            row["sigma"] = float(st[sk][gy, gx] * 100)
        rows.append(row)
    if np.isfinite(t).all():
        rows.append(dict(label="descan", value=f"({t[0]:.2f}, {t[1]:.2f})", unit="px", digits=2, signed=False,
                         warn=False))
    note = None if np.isfinite(st["exx"][gy, gx]) else "no fit here (vacuum / too few spots)"
    return dict(kind="kv", title="strain at pixel", rows=rows, note=note)


def expected_spot_table(st, fit, gy, gx, used, centre, res_col):
    cols = [dict(name="#", unit="", digits=0), dict(name="|g|", unit="k", digits=0), dict(name="N", unit="", digits=0),
            dict(name="bg/px", unit="", digits=2), dict(name="Δy", unit="", digits=2),
            dict(name="Δx", unit="", digits=2), dict(name="res", unit="", digits=2)]
    rows = []
    _, e, _ = (None, None, None) if st is None else model(st, gy, gx)
    for j, (y, x, n, bg) in enumerate(fit[:, :4]):
        g = dy = dx = res = None
        if st is not None:
            g = float(np.sqrt(((st["p_ref"][j] - centre) ** 2).sum()))
            if np.isfinite(e[j]).all():
                dy, dx = fnum(y - e[j][0]), fnum(x - e[j][1])
            if j in used and "resid" in st:
                res = fnum(st["resid"][gy, gx, res_col[j]])
        rows.append(dict(key=j, cells=[j, g, fnum(n), fnum(bg), dy, dx, res], style=None if j in used else "muted",
                         warn=[6] if res is not None and res > 2 else []))
    return dict(kind="table", title="spots", key_label="spot", columns=cols, rows=rows, note=None)


def _variant(synth, make_ds, name, **changes):
    """multi with a modified strain.npz (None removes a key)."""
    st = dict(synth.strain)
    for k, v in changes.items():
        if v is None:
            st.pop(k)
        else:
            st[k] = v
    p = synth.root / f"strain_{name}.npz"
    np.savez(p, **st)
    return make_ds(synth.specs["multi"].variant(plugin=dict(strain=str(p)))), st


BOOL_USED = {0, 2}                                           # synth.strain["use"] = [True, False, True]
BOOL_RES_COL = {0: 0, 2: 2}                                  # resid is (ny, nx, K): one column per spot


# --------------------------------------------------------------------------- point()
@pytest.mark.parametrize("pix", [(0, 0), (2, 3), (1, 1), (5, 8), (1, 2), (4, 2)])
def test_point_golden(synth, make_ds, pix):
    gy, gx = pix
    res = make_ds("multi").point(gy, gx)
    st, fit = synth.strain, synth.spotfit[gy * NX + gx]
    assert list(res) == ["prims", "tables"]
    _close(res["prims"], expected_prims(st, fit, gy, gx, BOOL_USED))
    _close(res["tables"], [expected_strain_table(st, gy, gx),
                           expected_spot_table(st, fit, gy, gx, BOOL_USED, synth.CENTRE_FROM, BOOL_RES_COL)])
    json.dumps(res, allow_nan=False)


def test_point_nan_fit_skips_the_spot(make_ds):
    """spotfit row 10 = pixel (1, 1) has y = NaN for spot 1: no primitive for spot 1, an empty Δy cell, a row."""
    res = make_ds("multi").point(1, 1)
    assert {p["key"] for p in res["prims"]} == {0, 2}
    spots = res["tables"][1]
    assert [r["key"] for r in spots["rows"]] == [0, 1, 2]
    assert spots["rows"][1]["cells"][4] is None and spots["rows"][1]["style"] == "muted"
    assert spots["rows"][0]["cells"][6] is None                    # resid[1, 1, 0] is NaN


def test_point_failed_fit_pixel(make_ds):
    res = make_ds("multi").point(4, 2)                              # all strain components NaN
    kv = res["tables"][0]
    assert kv["note"] == "no fit here (vacuum / too few spots)"
    assert [r["value"] for r in kv["rows"][:4]] == [None] * 4 and all("sigma" not in r for r in kv["rows"][:4])
    assert not [p for p in res["prims"] if p["kind"] == "marker" and p["shape"] == "cross"]
    assert [p for p in res["prims"] if p["kind"] == "marker" and p["shape"] == "plus"]


def test_point_partial_nan_strain(synth, make_ds):
    eyy = synth.strain["eyy"].copy()
    eyy[2, 3] = np.nan
    ds, st = _variant(synth, make_ds, "partialnan", eyy=eyy)
    res = ds.point(2, 3)
    fit = synth.spotfit[2 * NX + 3]
    _close(res["prims"], expected_prims(st, fit, 2, 3, BOOL_USED))
    assert not [p for p in res["prims"] if p.get("shape") == "cross"]                 # no model without eyy
    kv = res["tables"][0]
    assert kv["note"] is None and kv["rows"][1] == dict(label="εyy", value=None, unit="%", digits=2, signed=True,
                                                        warn=False)


def test_point_nan_descan(synth, make_ds):
    """The case of test_server_ws.py (strain_ws_nandescan): no descan row, no reference / model / displacement,
    empty Δy / Δx; still valid JSON."""
    ty = synth.strain["ty"].copy()
    ty[1, 3] = np.nan
    ds, st = _variant(synth, make_ds, "ws_nandescan", ty=ty)
    res = ds.point(1, 3)
    json.dumps(res, allow_nan=False)
    assert {p["group"] for p in res["prims"]} == {"fitted disks", "bg annulus", "labels"}
    assert "descan" not in [r["label"] for r in res["tables"][0]["rows"]]
    assert all(r["cells"][4] is None and r["cells"][5] is None for r in res["tables"][1]["rows"])
    _close(res["tables"], [expected_strain_table(st, 1, 3),
                           expected_spot_table(st, synth.spotfit[NX + 3], 1, 3, BOOL_USED, synth.CENTRE_FROM,
                                               BOOL_RES_COL)])


def test_point_without_descan(synth, make_ds):
    ds, st = _variant(synth, make_ds, "notxy", ty=None, tx=None)
    res = ds.point(2, 3)
    assert res["tables"][0]["rows"][-1]["value"] == "(0.00, 0.00)"                # as before: descan 0
    _close(res["prims"], expected_prims(st, synth.spotfit[2 * NX + 3], 2, 3, BOOL_USED))


def test_integer_use_and_aligned_resid(synth, make_ds):
    """Real data: `use` holds spot indices, resid's last axis follows it."""
    resid = synth.strain["resid"][..., [2, 0]] + 1.5                 # columns: spot 2, spot 0
    ds, st = _variant(synth, make_ds, "intuse", use=np.array([2, 0]), resid=resid)
    for gy, gx in [(2, 3), (0, 0), (5, 8)]:
        res = ds.point(gy, gx)
        fit = synth.spotfit[gy * NX + gx]
        _close(res["prims"], expected_prims(st, fit, gy, gx, {0, 2}))
        _close(res["tables"][1], expected_spot_table(st, fit, gy, gx, {0, 2}, synth.CENTRE_FROM, {2: 0, 0: 1}))
    rows = ds.point(2, 3)["tables"][1]["rows"]
    assert rows[1]["style"] == "muted" and rows[1]["cells"][6] is None
    assert ds.meta()["detectors"][0]["det"]["points"] == st["p_ref"][[2, 0]].tolist()


def test_no_use_means_nothing_used(synth, make_ds):
    ds, st = _variant(synth, make_ds, "nouse2", use=None)
    res = ds.point(2, 3)
    assert {p["style"] for p in res["prims"] if p["group"] in ("fitted disks", "labels")} == {"muted"}
    assert all(r["style"] == "muted" and r["cells"][6] is None for r in res["tables"][1]["rows"])


def test_zero_counts_skip_the_spot(synth, make_ds, tmp_path):
    sf = synth.spotfit.copy()
    sf[2 * NX + 3, 0, 2] = 0.0                                       # N = 0: no disk for spot 0 here
    sf[2 * NX + 3, 2, 2] = np.nan                                    # N = NaN: none for spot 2 either
    p = tmp_path / "spotfit_zero.npy"
    np.save(p, sf)
    res = make_ds(synth.specs["multi"].variant(plugin=dict(spotfit=str(p)))).point(2, 3)
    assert {q["key"] for q in res["prims"]} == {1}
    assert res["tables"][1]["rows"][2]["cells"][2] is None


def test_strain_without_spotfit(synth, make_ds):
    ds = make_ds(synth.specs["multi"].variant(plugin=dict(spotfit=None)))
    res = ds.point(2, 3)
    assert res["prims"] == [] and [t["title"] for t in res["tables"]] == ["strain at pixel"]
    assert ds.meta()["overlay_groups"] == [dict(id="reference spots", visible=False)]


def test_all_pixels_json_safe(synth, make_ds):
    ds = make_ds("multi")
    for gy in range(6):
        for gx in range(9):
            json.dumps(ds.point(gy, gx), allow_nan=False)
    for rect in RECTS:
        json.dumps(ds.region(*rect), allow_nan=False)
    json.dumps(ds.static_overlay(), allow_nan=False)
    json.dumps(ds.meta(), allow_nan=False)


# --------------------------------------------------------------------------- region()
@pytest.mark.parametrize("rect", RECTS + [(4, 5, 2, 3)])
def test_region_golden(synth, make_ds, rect):
    gy0, gy1, gx0, gx1 = rect
    st = synth.strain
    res = make_ds("multi").region(*rect)
    rows = []
    n = int(np.isfinite(st["exx"][gy0:gy1, gx0:gx1]).sum())
    for k, lab in (("exx", "εxx"), ("eyy", "εyy"), ("exy", "εxy"), ("rot", "rotation")):
        a = st[k][gy0:gy1, gx0:gx1]
        row = dict(label=lab, value=None, unit="%", digits=2, signed=True, warn=False)
        if np.isfinite(a).any():
            row["value"] = float(np.nanmean(a) * 100)
            row["sigma"] = float(np.nanstd(a) * 100)
        rows.append(row)
    rows.append(dict(label="fitted pixels", value=f"{n} / {a.size}", unit="", digits=0, signed=False, warn=False))
    _close(res, dict(prims=[], tables=[dict(kind="kv", title="strain in ROI", rows=rows,
                                            note=None if n else "no fit in this ROI")]))
    json.dumps(res, allow_nan=False)


def test_region_without_strain_is_none(synth, make_ds):
    assert make_ds(synth.specs["multi"].variant(plugin=dict(strain=None))).region(0, 6, 0, 9) is None
    assert make_ds("single").region(0, 6, 0, 9) is None and make_ds("single").point(2, 3) is None


def test_region_is_fast(synth, make_ds, tmp_path):
    """A 600 x 600 ROI on a 600 x 600 grid of strain maps: vectorised, well under a frame."""
    import time

    from stemview.core.calibration import Calibration
    from stemview.plugins import PluginContext
    from stemview.plugins.spot_strain import SpotStrain
    rng = np.random.default_rng(0)
    st = {k: rng.normal(0, 0.01, (600, 600)) for k in ("exx", "eyy", "exy", "rot")}
    st["exx"][::7] = np.nan
    st.update(p_ref=synth.strain["p_ref"], g_ref=synth.strain["g_ref"])
    p = tmp_path / "big.npz"
    np.savez(p, **st)
    opts = SpotStrain.Options.model_validate({"strain": str(p)})
    plug = SpotStrain(opts, PluginContext("s", (600, 600), (512, 512), Calibration((256.0, 256.0)), lambda f: f))
    t0 = time.perf_counter()
    res = plug.region(0, 600, 0, 600)
    assert time.perf_counter() - t0 < 0.25
    assert res["tables"][0]["rows"][0]["value"] == pytest.approx(np.nanmean(st["exx"]) * 100)


# --------------------------------------------------------------------------- static overlay, detectors, groups
def test_static_overlay_and_detectors(synth, make_ds):
    ds = make_ds("multi")
    _close(ds.static_overlay(), [dict(kind="marker", group="reference spots", style="muted", cy=float(y),
                                      cx=float(x), shape="plus", key=j) for j, (y, x) in enumerate(synth.spot_ref)])
    assert ds.meta()["detectors"] == [dict(name="strain spots", det=dict(
        kind="spots", points=[synth.strain["p_ref"][0].tolist(), synth.strain["p_ref"][2].tolist()], r=6.0))]
    ds = make_ds(synth.specs["multi"].variant(plugin=dict(spot_ref=None)))      # fallback: p_ref
    assert [(q["cy"], q["cx"]) for q in ds.static_overlay()] == [tuple(p) for p in synth.strain["p_ref"].tolist()]


def test_static_overlay_skips_nonfinite(synth, make_ds, tmp_path):
    ref = synth.spot_ref.copy()
    ref[1, 0] = np.nan
    p = tmp_path / "spot_ref_nan.npy"
    np.save(p, ref)
    ds = make_ds(synth.specs["multi"].variant(plugin=dict(spot_ref=str(p), strain=None)))
    assert [q["key"] for q in ds.static_overlay()] == [0, 2]
    assert ds.meta()["detectors"][0]["det"]["points"] == [ref[0].tolist(), ref[2].tolist()]


def test_spot_ref_shape_checked(synth, make_ds, tmp_path):
    from stemview.config import ConfigError
    p = tmp_path / "spot_ref_bad.npy"
    np.save(p, np.zeros(6))
    with pytest.raises(ConfigError, match=r"plugin\[0\]\.spot_ref: expected \(K, 2\)"):
        make_ds(synth.specs["multi"].variant(plugin=dict(spot_ref=str(p))))


def test_layers_unchanged(synth, make_ds):
    ds = make_ds("multi")
    plug = ds.plugins[0]
    assert type(plug).__name__ == "SpotStrain" and plug.type == "spot_strain"
    assert list(plug.layers()) == list(ds.layers)
    np.testing.assert_array_equal(ds.layers["exx"].array(), (synth.strain["exx"] * 100).astype(np.float32))


def test_fewer_references_than_fitted_spots(synth, make_ds):
    """p_ref / g_ref shorter than spotfit's K with `use` naming the missing spot (review finding): meta, the preset,
    point and region still work; the spot without a reference has a disk but no model, preset entry or |g|."""
    st = synth.strain
    ds, _ = _variant(synth, make_ds, "shortref", p_ref=st["p_ref"][:2], g_ref=st["g_ref"][:2],
                     use=np.array([0, 2]), resid=st["resid"][..., :2] if "resid" in st else None)
    meta = json.loads(json.dumps(ds.meta(), allow_nan=False))
    (preset,) = meta["detectors"]
    assert preset["det"]["points"] == [st["p_ref"][0].tolist()]
    res = ds.point(2, 3)
    json.dumps(res, allow_nan=False)
    keys = {p["key"] for p in res["prims"] if p["group"] == "reference + model"}
    assert 2 not in keys
    spots = next(t for t in res["tables"] if t["title"] == "spots")
    assert spots["rows"][2]["cells"][1] is None                     # |g| unknown without a reference
    assert ds.region(0, 3, 0, 4) is not None
