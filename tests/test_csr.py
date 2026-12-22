"""open_csr: libertem raw_csr TOML reader (full vs short row pointer, relative/absolute paths, validation)."""
import tomllib

import numpy as np
import pytest

from stemview.data import Dataset, open_csr

SIG = 512                                   # synthetic detector size (conftest)
NPIX = SIG * SIG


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
    with pytest.raises(ValueError, match="inconsistent CSR"):
        open_csr(_write_bad_toml(synth, tmp_path, nav=(5, 9)))


def test_non_512_signal_accepted(synth, tmp_path):
    from stemview.readers.raw_csr import open_raw_csr
    p = _write_bad_toml(synth, tmp_path, sig=(256, 256))
    nav, ptr, idx, val = open_csr(p)
    assert nav == (6, 9) and open_raw_csr(str(p)).sig_shape == (256, 256)


def test_dataset_short_vs_full_pointer_same_results(synth, make_ds):
    spec = synth.specs["single"]
    a = make_ds(spec)
    b = make_ds(spec.variant(source=dict(poses=[str(synth.tomls[(0, "short")])])))
    for rect in [(0, 1, 0, 1), (3, 4, 4, 5), (0, 6, 0, 9), (2, 5, 1, 7)]:
        for inp in (True, False):
            da, na = a.dp(*rect, inpaint=inp)
            db, nb = b.dp(*rect, inpaint=inp)
            assert na == nb and np.array_equal(da, db)
    w = np.random.default_rng(0).random((SIG, SIG)).astype(np.float32)
    assert np.array_equal(a.virtual(w), b.virtual(w))


def test_dataset_constructor_type(make_ds):
    assert isinstance(make_ds("single"), Dataset)
