"""Hot-path timings on synthetic data: JSON on stdout, under a minute.

    uv run python tools/bench.py [--old /path/to/another/checkout]

Absolute numbers depend on the machine and on what else runs (easily a factor 2): use them only as ratios between
versions measured in the same run. `--old` runs the same measurements on another checkout's sources, alternating
with this one, and prints new / old per item (below 1 = faster).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

SIG = 192


def write_data(root: Path):
    """The same 128 x 128 scan of 192 x 192 px as dense HDF5 (contiguous and gzip) and as raw_csr."""
    import h5py

    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:SIG, :SIG] - (SIG - 1) / 2
    vol = rng.poisson(3 * np.exp(-np.hypot(yy, xx) / 12), (128, 128, SIG, SIG)).astype("<u2")
    with h5py.File(root / "dense.h5", "w") as f:
        f["data"] = vol
    with h5py.File(root / "gzip.h5", "w") as f:
        f.create_dataset("data", data=vol[:32], chunks=(1, 16, SIG, SIG), compression="gzip", compression_opts=1)
    flat = vol.reshape(128 * 128, -1)
    np.concatenate([[0], np.cumsum(np.count_nonzero(flat, axis=1))]).astype("<i8").tofile(root / "ptr.raw")
    f, p = np.nonzero(flat)
    p.astype("<u4").tofile(root / "idx.raw")
    flat[f, p].tofile(root / "val.raw")
    (root / "csr.toml").write_text(
        f'[params]\nfiletype = "raw_csr"\nnav_shape = [128, 128]\nsig_shape = [{SIG}, {SIG}]\n[raw_csr]\n'
        'indptr_file = "ptr.raw"\nindptr_dtype = "<i8"\nindices_file = "idx.raw"\nindices_dtype = "<u4"\n'
        'data_file = "val.raw"\ndata_dtype = "<u2"\n')
    return root


def measure(root: Path) -> dict:
    """{item: best of several runs, ms}. Uses only what every version since 0.3 has."""
    from stemview.data import Dataset

    def best(fn, runs):
        fn()
        out = []
        for _ in range(runs):
            t = time.perf_counter(); fn(); out.append(time.perf_counter() - t)
        return round(min(out) * 1e3, 3)

    yy, xx = np.mgrid[:SIG, :SIG].astype(np.float32) - (SIG - 1) / 2
    r = np.hypot(yy, xx)
    ring, com = ((r >= 20) & (r < 60)).astype(np.float32), np.stack([np.ones_like(yy), yy, xx])
    res = {}
    for name, src in (("sparse", dict(poses=["csr.toml"])), ("dense", dict(reader="hdf5", poses=["dense.h5"])),
                      ("gzip", dict(reader="hdf5", poses=["gzip.h5"]))):
        ds = Dataset(dict(schema=1, id=name, source=dict(src, poses=[str(root / p) for p in src["poses"]])))
        ny, nx = ds.shape
        res[f"{name}: pattern"] = best(lambda: ds.dp(9, 10, 9, 10), 50)
        res[f"{name}: 16x16 ROI"] = best(lambda: ds.dp(8, 24, 8, 24), 8)
        res[f"{name}: whole-scan sum"] = best(lambda: ds.dp(0, ny, 0, nx), 3)
        res[f"{name}: ring image"] = best(lambda: ds.virtual(ring), 4)
        res[f"{name}: 3 ramps (CoM)"] = best(lambda: ds.virtual(com), 3)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--old", metavar="CHECKOUT", help="another checkout to compare with")
    ap.add_argument("--data", help=argparse.SUPPRESS)                    # internal: measure once on this data
    a = ap.parse_args()
    if a.data:
        print(json.dumps(measure(Path(a.data))))
        return
    trees = {"new": Path(__file__).resolve().parents[1], **({"old": Path(a.old).resolve()} if a.old else {})}
    best: dict = {k: {} for k in trees}
    with tempfile.TemporaryDirectory(prefix="stemview-bench-") as tmp:
        write_data(Path(tmp))
        for _ in range(2 if a.old else 1):
            for k, tree in trees.items():
                env = dict(os.environ, PYTHONPATH=str(tree / "src"))     # before the installed package
                out = subprocess.run([sys.executable, __file__, "--data", tmp], env=env, check=True,
                                     capture_output=True, text=True).stdout
                for item, ms in json.loads(out).items():
                    best[k][item] = min(ms, best[k].get(item, ms))
    out = dict(ms=best["new"])
    if a.old:
        out.update(old_ms=best["old"], ratio={i: round(v / best["old"][i], 2) for i, v in best["new"].items()})
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
