"""Dataset metadata (protocol v1): layers (plugin layers, then [[layer]] tables), meta(), add_layer().
The spot_strain plugin's per-pixel results are tested in test_plugins_spot_strain.py."""
import json

import numpy as np

from stemview.data import Layer

SIG = 512                                   # synthetic detector size (conftest)

STRAIN_LAYERS = ["exx", "eyy", "exy", "rot", "sig_exx", "sig_eyy", "resid"]
ALL_GROUPS = [dict(id="fitted disks", visible=True), dict(id="bg annulus", visible=False),
              dict(id="reference + model", visible=True), dict(id="displacement", visible=True),
              dict(id="labels", visible=False), dict(id="reference spots", visible=False)]


def calib(centre, k_per_px=0.0, k_unit="mrad", mrad_per_px=None, inv_nm_per_px=0.0):
    return dict(centre=list(centre), k_per_px=k_per_px, k_unit=k_unit, ht_kv=None,
                mrad_per_px=k_per_px if mrad_per_px is None else mrad_per_px, inv_nm_per_px=inv_nm_per_px,
                scan_step=0.0, scan_unit="nm", rotation_deg=None, flip=None,
                source=dict(centre="config", rotation_deg=None, flip=None, k_per_px="config" if k_per_px else None,
                            ht_kv=None, scan_step=None))


def test_meta_single(synth, make_ds):
    m = make_ds("single").meta()
    assert m == dict(
        id="single", name="single pose", shape=[6, 9], grid=[0, 6, 0, 9], sig=[SIG, SIG], n_poses=1, inpaint=True,
        preview=True, scan_from=None,
        calib=calib(synth.CENTRE, 0.44),
        layers=[dict(id="total", name="total counts", group="images", cmap="gray", symmetric=False, unit=""),
                dict(id="stack1", name="stack slice 1", group="extra", cmap="viridis", symmetric=True,
                     unit="nm")],
        overlay_groups=[], detectors=[], plugins=[])
    assert list(m) == ["id", "name", "shape", "grid", "sig", "n_poses", "inpaint", "calib", "layers",
                       "overlay_groups", "detectors", "plugins", "preview", "scan_from"]
    json.dumps(m, allow_nan=False)                                   # JSON serialisable as is


def test_meta_bare(make_ds):
    m = make_ds("bare").meta()
    assert m == dict(id="bare", name="bare", shape=[6, 9], grid=[0, 6, 0, 9], sig=[SIG, SIG], n_poses=1, preview=True, scan_from=None,
                     inpaint=False, calib=calib([250.0, 228.4]), layers=[], overlay_groups=[], detectors=[],
                     plugins=[])
    json.dumps(m, allow_nan=False)


def test_meta_multi(synth, make_ds):
    m = make_ds("multi").meta()
    st = synth.strain
    layers = (
        [dict(id=k, name=n, group="strain", cmap="RdBu_r", symmetric=True, unit="%")
         for k, n in [("exx", "εxx"), ("eyy", "εyy"), ("exy", "εxy"), ("rot", "rotation")]]
        + [dict(id=k, name=n, group="strain", cmap="viridis", symmetric=False, unit="%")
           for k, n in [("sig_exx", "σ exx"), ("sig_eyy", "σ eyy")]]
        + [dict(id="resid", name="mean spot residual", group="strain", cmap="magma", symmetric=False, unit="px")]
        + [dict(id=f"spotN{j}", name=f"spot {j} net counts", group="spots", cmap="inferno", symmetric=False,
                unit="") for j in range(3)])
    used = [j for j in range(3) if st["use"][j]]                     # bool mask in the synthetic data -> [0, 2]
    assert m == dict(
        id="multi", name="two poses merged", shape=[6, 9], grid=[1, 7, 1, 10], sig=[SIG, SIG], n_poses=2, preview=True, scan_from=None,
        inpaint=True, calib=calib(synth.CENTRE_FROM, 0.5), layers=layers, overlay_groups=ALL_GROUPS,
        detectors=[dict(name="strain spots", det=dict(kind="spots", points=st["p_ref"][used].tolist(), r=6.0))],
        plugins=[dict(id="spot_strain", type="spot_strain")])
    json.dumps(m, allow_nan=False)


def test_meta_spots_without_spot_ref_or_use(synth, make_ds):
    """No `use`: no strain-spot preset; no spot_ref either: no detector preset at all; p_ref is the static
    reference overlay."""
    spec = synth.specs["multi"]
    st = {k: v for k, v in synth.strain.items() if k != "use"}
    p = synth.root / "strain_nouse.npz"
    np.savez(p, **st)
    ds = make_ds(spec.variant(plugin=dict(spot_ref=None, strain=str(p))))
    m = ds.meta()
    assert m["detectors"] == [] and m["overlay_groups"] == ALL_GROUPS
    assert [(q["cy"], q["cx"]) for q in ds.static_overlay()] == [tuple(r) for r in st["p_ref"].tolist()]
    ds = make_ds(spec.variant(plugin=dict(strain=str(p))))                        # spot_ref, but no `use`: all spot_ref points
    assert ds.meta()["detectors"] == [dict(name="spots", det=dict(kind="spots", points=synth.spot_ref.tolist(),
                                                                  r=6.0))]


def test_meta_spotfit_without_strain(synth, make_ds):
    ds = make_ds(synth.specs["multi"].variant(plugin=dict(strain=None)))
    m = ds.meta()
    assert m["overlay_groups"] == [g for g in ALL_GROUPS if g["id"] in ("fitted disks", "bg annulus", "labels",
                                                                         "reference spots")]
    assert m["detectors"] == [dict(name="spots", det=dict(kind="spots", points=synth.spot_ref.tolist(), r=6.0))]
    assert list(ds.layers) == ["spotN0", "spotN1", "spotN2"]
    res = ds.point(2, 3)
    assert [t["title"] for t in res["tables"]] == ["spots"] and ds.region(0, 2, 0, 2) is None
    assert {p["group"] for p in res["prims"]} == {"fitted disks", "bg annulus", "labels"}


def test_centre_from_and_prep(make_ds, synth):
    assert np.array_equal(make_ds("multi").centre, synth.CENTRE_FROM)
    c = make_ds("single").centre
    assert c.dtype == np.float64 and np.array_equal(c, synth.CENTRE)


def test_mask_stop_and_mask_idx(make_ds, synth):
    single, multi = make_ds("single"), make_ds("multi")
    for ds in (single, multi):
        assert ds.mask.dtype == bool and np.array_equal(ds.mask, synth.mask)
        assert ds.stop.dtype == bool and np.array_equal(ds.stop, synth.stop)
        assert ds.W.dtype == np.float32 and ds.W.shape == (len(synth.mpix), SIG * SIG)
    assert np.array_equal(single.mask_idx, synth.mpix)
    assert np.array_equal(np.sort(multi.mask_idx), synth.mpix) and not np.array_equal(multi.mask_idx, synth.mpix)
    assert make_ds("bare").W is None


# --------------------------------------------------------------------------- layers
def test_cfg_layers(synth, make_ds):
    ds = make_ds("single")
    assert list(ds.layers) == ["total", "stack1"]
    for lid in ("total", "stack1"):
        a = ds.layers[lid].array()
        assert a.dtype == np.float32 and a.flags.c_contiguous
        assert np.array_equal(a, synth.layer_arrays[lid].astype(np.float32))
        assert ds.layers[lid].array() is a                           # cached
    l1 = ds.layers["stack1"]
    assert (l1.name, l1.group, l1.cmap, l1.symmetric, l1.unit) == ("stack slice 1", "extra", "viridis", True, "nm")
    l0 = ds.layers["total"]
    assert (l0.name, l0.group, l0.cmap, l0.symmetric, l0.unit) == ("total counts", "images", "gray", False, "")


def test_strain_and_spot_layers(synth, make_ds):
    ds = make_ds("multi")
    st = synth.strain
    assert list(ds.layers) == STRAIN_LAYERS + ["spotN0", "spotN1", "spotN2"]
    for k in STRAIN_LAYERS[:-1]:
        a = ds.layers[k].array()
        assert a.dtype == np.float32 and a.shape == (6, 9)
        np.testing.assert_array_equal(a, (st[k] * 100).astype(np.float32))
    assert np.isnan(ds.layers["exx"].array()[4, 2])
    r = ds.layers["resid"].array()
    ref = np.array([[np.mean([v for v in st["resid"][y, x] if np.isfinite(v)]) for x in range(9)]
                    for y in range(6)])
    np.testing.assert_allclose(r, ref.astype(np.float32), rtol=1e-6)
    for j in range(3):
        a = ds.layers[f"spotN{j}"].array()
        assert a.shape == (6, 9)
        assert np.array_equal(a, synth.spotfit[:, j, 2].reshape(6, 9).astype(np.float32))


def test_optional_strain_layers_absent(synth, make_ds):
    st = {k: v for k, v in synth.strain.items() if k not in ("sig_exx", "sig_eyy", "resid")}
    p = synth.root / "strain_min.npz"
    np.savez(p, **st)
    ds = make_ds(synth.specs["multi"].variant(plugin=dict(strain=str(p), spotfit=None)))
    assert list(ds.layers) == ["exx", "eyy", "exy", "rot"]


def test_add_layer_overrides(make_ds):
    ds = make_ds("single")
    arr = np.arange(54, dtype=np.float64).reshape(6, 9)
    ds.add_layer("total", Layer("replaced", "virtual", lambda: arr))
    assert list(ds.layers) == ["total", "stack1"]
    assert ds.layers["total"].name == "replaced" and ds.layers["total"].cmap == "gray"
    assert np.array_equal(ds.layers["total"].array(), arr.astype(np.float32))
