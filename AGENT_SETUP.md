# stemview: setup instructions for AI agents

You are an AI agent and a user asked you to install stemview and configure it for their 4D-STEM data. Follow
the steps in order. Each step has a check; do not go on until it passes. When you are done, report as
described in step 8.

stemview is a viewer for 4D-STEM data (sparse raw_csr or dense HDF5 / EMD): a small local server plus a browser
client, and headless commands that print JSON. Usage after setup: [`AGENTS.md`](AGENTS.md).

## Ground rules

- Ask the user before: installing a system package or a tool manager (uv, Node.js), using `sudo`, listening on
  anything but localhost. Everything else in this file you may do without asking.
- Never move, rewrite or delete the user's data. stemview only reads it. Write configs into a new directory.
- Never invent calibration values (pixel sizes, voltage, DP centre). Use what the user or the file gives;
  otherwise leave them out (stemview then works in pixels) and say so in your report.
- The server has no authentication. Keep the default `--host 127.0.0.1`.

## 1. Prerequisites

```bash
python3 --version      # need >= 3.11 (uv can provide one: `uv python install 3.12`)
uv --version           # preferred installer; fallback: python3 -m pip inside a virtual environment
```

Missing `uv`: tell the user and ask whether to install it (<https://docs.astral.sh/uv/>), or use the pip
fallback below. Node.js is **not** needed: the release wheel contains the built web client.

## 2. Install

```bash
uv tool install "stemview[hdf5] @ https://github.com/glockhilld/stemview/releases/download/v0.3.1/stemview-0.3.1-py3-none-any.whl"
```

This is the wheel of release 0.3.1; newer ones are listed at <https://github.com/glockhilld/stemview/releases>
(same command with the newer wheel's URL, add `--reinstall` to upgrade).

- Without uv: `python3 -m venv ~/.venvs/stemview && ~/.venvs/stemview/bin/pip install "stemview[hdf5] @ https://github.com/glockhilld/stemview/releases/download/v0.3.1/stemview-0.3.1-py3-none-any.whl"`,
  then use `~/.venvs/stemview/bin/stemview`.
- From source instead (unreleased changes; this builds the web client and needs Node.js / npm):
  `uv tool install "stemview[hdf5] @ git+https://github.com/glockhilld/stemview.git"`, or `uv tool install '.[hdf5]'`
  inside a checkout.
- `stemview: command not found` after installing: run `uv tool update-shell` and open a new shell, or call
  `"$(uv tool dir --bin)/stemview"`.

**Check**

```bash
stemview --version
stemview info          # JSON: "ok": true, "readers" contains "hdf5" and "raw_csr"
```

If `info` is an unknown command, the installed version predates the headless commands: upgrade.

## 3. Find out what the data is

If the user did not say where the data is, ask. Then look (do not read whole files):

| You find | Reader | Pose location for the config |
|---|---|---|
| `*.h5`, `*.hdf5`, `*.emd`, `*.hspy` | `hdf5` | the file, or `file.h5:/internal/path` |
| `*.npy`, EMPAD `*.raw`, Merlin `*.mib` (keep the `.xml` / `.hdr` next to it) | `frames` | the file |
| another raw binary file whose layout the user knows | `frames` | the file, with `dtype`, `sig`, `offset`, `gap` |
| a TOML with `[params] filetype = "raw_csr"` next to binary files | `raw_csr` | that TOML |
| a TOML with `schema = 1` | it already is a stemview config | go to step 5 |
| a TOML with `[[dataset]]` tables | legacy stemview config | `stemview convert-config OLD.toml configs/`, then step 5 |
| anything else (`.dm4`, `.blo`, `.tpx3`, MIB raw mode, ...) | not supported | stop and tell the user it has to be converted to HDF5 or raw_csr first |

Several acquisitions of the *same* area (a tilt series to be aligned and summed) go into one config as several
poses and need `[align]` values from the user. Unrelated scans get one config file each.

## 4. Write the config

For one data file, let stemview write it, then check and complete it:

```bash
stemview init /data/scan.mib -o configs/scan.toml          # reader options: --source scan=[256,256] --source flyback=1
```

The JSON shows the scan shape and what it was taken from (`dataset.scan_from`). `assumed square` is a guess: ask the
user. If the number of frames does not fit, the error lists possible shapes; do not pick one without the user. To just
look at a file, no config is needed: `stemview serve /data/scan.mib`. By hand:

One TOML file per dataset, in a new directory (e.g. `configs/` next to the data or in the working directory).
The file name without `.toml` is the dataset id (keep it to letters, digits, `-`, `_`). **Paths are relative to
the TOML file's directory**, not to the working directory; absolute paths are fine.

HDF5 / EMD:

```toml
schema = 1
name = "My scan"                       # optional label

[source]
reader = "hdf5"
poses = ["/data/scan.h5"]              # add ":/internal/path" only if step 5 says there are several 4D datasets
# axes = "ny nx sy sx"                 # only if the on-disk order is different (step 6 shows how to tell)
```

raw_csr:

```toml
schema = 1

[source]
poses = ["/data/scan1/raw_csr.toml"]
```

Optional, only with real values:

```toml
[calib]
centre = [255.5, 256.5]                # DP centre (row, column) in detector px; default: the detector centre
k_per_px = 0.5                         # detector pixel size in k_unit
k_unit = "mrad"                        # or "1/nm"
ht_kv = 200                            # accelerating voltage: converts between mrad and 1/nm
scan_step = 1.5                        # real-space step
scan_unit = "nm"
```

Every other table (`[correction]`, `[[layer]]`, `[[plugin]]`, `[align]`): `stemview schema` gives the full JSON
Schema; commented examples are in
[`examples/`](https://github.com/glockhilld/stemview/tree/main/examples) and the table in the README section
"Configuration". Add them only if the user has such files (masks, strain results, extra maps).

## 5. Validate

```bash
stemview info configs/
```

**Check**: `"ok": true`, and for each dataset `shape` (scan rows, columns) and `sig` (detector rows, columns)
are what the user expects. Every entry of `errors` reads `file: field: problem`; fix that field and run it
again. Common ones:

| Error says | Fix |
|---|---|
| `file not found` | the path is relative to the TOML file; use an absolute path |
| lists several 4D datasets | append `:/internal/path` of the right one to the pose |
| `Extra inputs are not permitted` | misspelled or misplaced key; compare with `stemview schema` |
| `unknown reader 'hdf5'` / h5py missing | reinstall with the `[hdf5]` extra (step 2) |

## 6. Look at the data

```bash
stemview dp configs/NAME.toml --y 0 --x 0 --h NY --w NX -o pacbed.png     # NY, NX = "shape": mean pattern
stemview virtual configs/NAME.toml --det '{"kind": "disk", "r1": 10}' -o bf.png --no-cache
```

Open both PNGs. **Check**: `pacbed.png` looks like a diffraction pattern (a bright central disk, possibly Bragg
spots) and `bf.png` like a real-space image. If instead `pacbed.png` looks like the sample and `bf.png` like a
diffraction pattern, scan and detector axes are swapped: set `axes = "sy sx ny nx"` in `[source]` and repeat
step 5. For a large scan, use a smaller rectangle than the whole grid (it reads every frame in it).

If no centre was given, compare `"argmax"` of the `dp` output (brightest pixel, row and column) with `"centre"`.
When they differ by more than a few pixels, tell the user and suggest that value for `[calib] centre`; do not
set it without asking, since the brightest pixel is not always the direct beam.

## 7. Start the viewer

```bash
stemview serve configs/ --detach --json      # JSON: url, pid, log_file, pid_file
stemview status --json                       # "running": true
```

Port taken: add `--port N` (and to `status` / `stop`). Start fails: the reason is in the output and in
`log_file`. If the data is on a remote machine, the user reaches it from their own computer with
`ssh -L 9123:127.0.0.1:9123 HOST` and then <http://localhost:9123/>.

## 8. Report to the user

Tell them, briefly:

1. what you installed and the version (`stemview --version`);
2. the config files you wrote, and per dataset the scan and detector shape;
3. the URL to open (and the `ssh -L` line if the data is remote);
4. how to stop it: `stemview stop` (same `--port` if you changed it);
5. what you left out or could not verify: missing calibration, a suspected wrong centre, unsupported files.

From here on, [`AGENTS.md`](https://github.com/glockhilld/stemview/blob/main/AGENTS.md) lists what you can do
for the user without a browser (patterns, ROI sums, virtual images, strain tables as JSON / `.npy` / `.png`).

## Uninstall

```bash
stemview stop
uv tool uninstall stemview
rm -r ~/.cache/stemview ~/.local/state/stemview      # virtual-image cache, pid and log files (ask first)
```
