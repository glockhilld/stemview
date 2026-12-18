"""open_csr: libertem raw_csr TOML reader (full vs short row pointer, relative/absolute paths, validation)."""
import tomllib

import numpy as np
import pytest

from stemview.data import Dataset, load_config, open_csr

SIG = 512                                   # synthetic detector size (conftest); stemview.data has no SIG since M1
NPIX = SIG * SIG


def test_no_detector_size_constant():
    # M1: the detector size comes from the readers; the module constants SIG / NPIX were removed
    import stemview.data
    assert not hasattr(stemview.data, "SIG") and not hasattr(stemview.data, "NPIX")


@pytest.mark.parametrize("k", [0, 1])
def test_full_and_short_pointer_identical(synth, k):
    nav_f, ptr_f, idx_f, val_f = open_csr(synth.tomls[(k, "full")])
    nav_s, ptr_s, idx_s, val_s = open_csr(synth.tomls[(k, "short")])
    assert nav_f == nav_s == tuple(synth.vols[k].shape[:2])
    assert isinstance(nav_f, tuple)
    assert ptr_f.dtype == ptr_s.dtype == np.int64
    assert np.array_equal(ptr_f, ptr_s)
    assert ptr_f[0] == 0 and ptr_f[-1] == len(val_f) and len(ptr_f) == nav_f[0] * nav_f[1] + 1
    assert idx_f.dtype == idx_s.dtype and val_f.dtype == val_s.dtype
    assert np.array_equal(idx_f, idx_s) and np.array_equal(val_f, val_s)


@pytest.mark.parametrize("k,kind", [(0, "full"), (0, "short"), (1, "full"), (1, "short")])
def test_csr_reproduces_dense_volume(synth, k, kind):
    nav, ptr, idx, val = open_csr(synth.tomls[(k, kind)])
    cfg = tomllib.loads(synth.tomls[(k, kind)].read_text())["raw_csr"]
    assert idx.dtype == np.dtype(cfg["indices_dtype"]) and val.dtype == np.dtype(cfg["data_dtype"])
    vol = synth.vols[k].reshape(nav[0] * nav[1], NPIX)
    for f in range(len(vol)):
        dense = np.zeros(NPIX, np.float64)
        np.add.at(dense, np.asarray(idx[ptr[f]:ptr[f + 1]], np.int64), val[ptr[f]:ptr[f + 1]])
        assert np.array_equal(dense, vol[f]), f


def test_relative_paths_resolve_against_toml_dir(synth, tmp_path, monkeypatch):
    # pose-0 TOMLs use relative file names; they must resolve against the TOML's directory, not the cwd
    assert "/" not in tomllib.loads(synth.tomls[(0, "full")].read_text())["raw_csr"]["data_file"]
    monkeypatch.chdir(tmp_path)
    nav, ptr, idx, val = open_csr(synth.tomls[(0, "full")])
    assert nav == (6, 9) and len(val) == ptr[-1]


def _write_bad_toml(synth, tmp_path, nav=(6, 9), sig=(512, 512)):
    src = tomllib.loads(synth.tomls[(0, "full")].read_text())["raw_csr"]
    text = (f"[params]\nnav_shape = [{nav[0]}, {nav[1]}]\nsig_shape = [{sig[0]}, {sig[1]}]\n[raw_csr]\n"
            + "".join(f'{k} = "{v if not k.endswith("_file") else synth.root / v}"\n' for k, v in src.items()))
    p = tmp_path / "bad.toml"
    p.write_text(text)
    return p


def test_pointer_length_mismatch_raises(synth, tmp_path):
    with pytest.raises(ValueError, match="inconsistent CSR"):              # M1: was an AssertionError
        open_csr(_write_bad_toml(synth, tmp_path, nav=(5, 9)))


def test_non_512_signal_accepted(synth, tmp_path):
    # M1: any detector size is accepted (was: AssertionError for anything but 512x512)
    from stemview.readers.raw_csr import open_raw_csr
    p = _write_bad_toml(synth, tmp_path, sig=(256, 256))
    nav, ptr, idx, val = open_csr(p)
    assert nav == (6, 9) and open_raw_csr(str(p)).sig_shape == (256, 256)


def test_dataset_short_vs_full_pointer_same_results(synth, make_ds):
    spec = synth.specs["single"]
    a = make_ds(spec)
    b = make_ds(spec.variant(poses=[str(synth.tomls[(0, "short")])]))
    for rect in [(0, 1, 0, 1), (3, 4, 4, 5), (0, 6, 0, 9), (2, 5, 1, 7)]:
        for inp in (True, False):
            da, na = a.dp(*rect, inpaint=inp)
            db, nb = b.dp(*rect, inpaint=inp)
            assert na == nb and np.array_equal(da, db)
    w = np.random.default_rng(0).random((SIG, SIG)).astype(np.float32)
    assert np.array_equal(a.virtual(w), b.virtual(w))


def test_load_config(tmp_path):
    p = tmp_path / "datasets.toml"
    p.write_text('[[dataset]]\nid = "a"\nposes = ["x.toml"]\n\n[[dataset.layer]]\nid = "t"\nkey = "total"\n\n'
                 '[[dataset]]\nid = "b"\nposes = ["y.toml", "z.toml"]\ngrid = [0, 5, 1, 9]\n')
    cfg = load_config(p)
    assert cfg == [dict(id="a", poses=["x.toml"], layer=[dict(id="t", key="total")]),
                   dict(id="b", poses=["y.toml", "z.toml"], grid=[0, 5, 1, 9])]
    q = tmp_path / "empty.toml"
    q.write_text('title = "nothing"\n')
    assert load_config(q) == []


def test_dataset_constructor_type(make_ds):
    assert isinstance(make_ds("single"), Dataset)
