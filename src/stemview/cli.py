"""Command-line interface.

    stemview serve CONFIG [CONFIG ...] [--host 127.0.0.1] [--port 9123] [--only ID ...] [--allow-host NAME ...]
                   [--cache-size GB] [--cache-dir DIR]
                   [--detach] [--replace] [--pid-file PATH] [--log-file PATH] [--start-timeout S]
                   [--json]
    stemview stop   [--port 9123 | --pid-file PATH] [--timeout S] [--json]
    stemview status [--port 9123 | --pid-file PATH] [--json]
    stemview init FILE [-o OUT.toml] [--source KEY=VALUE ...] [--force]     write the config of a data file
    stemview --version

Headless (no server, no browser; for scripts and AI agents): one JSON object on stdout, logs on stderr.

    stemview info    [CONFIG ...] [--only ID ...]          what is installed; the datasets of the configs, validated
    stemview schema                                        JSON Schema of the config format, plugin options, detectors
    stemview dp      CONFIG [--y Y --x X [--h H] [--w W]] [--where LAYER LO HI] [--max] [--pose K ...] [--no-inpaint]
                     [-o OUT.npy|OUT.png]
    stemview layer   CONFIG LAYER [--fft] [-o OUT.npy|OUT.png]
    stemview virtual CONFIG --det JSON|PRESET [--det ...] [--no-inpaint] [--no-cache] [--fft] [-o OUT.npy|OUT.png]
    stemview com     CONFIG [--map x|y|magnitude|direction|icom|dcom ...] [--rotation DEG|auto] [-o OUT.npy|OUT.png]
    stemview calibrate CONFIG [--semi-angle MRAD] [--rotation DEG|auto] ... [--write] [-o OUT.npy|OUT.png]
                                                           mean pattern, bright-field disk, detectors made from it
        common: [--dataset ID] [--source KEY=VALUE ...] [--cmap NAME] [--scale linear|sqrt|log] [--percentile LO HI] [--zoom N]

Exit codes: 0 ok, 1 error (`stemview: error: ...` on stderr; commands that print JSON also print
{"ok": false, "error": ...}), 2 usage, 3 `status`: not running, 130 interrupted.

Each CONFIG is a dataset TOML (format v1: `schema = 1`, one dataset per file), a directory whose ``*.toml`` files are all loaded (in sorted order), or a data
file (HDF5 / EMD, .npy, EMPAD .raw, Merlin .mib, raw_csr descriptor, raw binary), opened with default settings;
``--source KEY=VALUE`` sets options of its reader, e.g. ``--source scan=256,256``.
A dataset whose config or data is broken is reported and skipped; `serve` fails only if no dataset loads.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import tomllib
from pathlib import Path

from . import __version__, daemon
from .errors import ConfigError

log = logging.getLogger("stemview")


def config_files(args) -> list[Path]:
    """Expand CONFIG arguments: a file is used as is (a data file may carry an internal path, scan.h5:/data), a
    directory contributes the configs among its ``*.toml`` files (sorted)."""
    from .config import toml_kind
    from .core.cache import file_part

    files = []
    for arg in args:
        p = Path(arg)
        if p.is_dir():
            found = sorted(f for f in p.glob("*.toml") if f.is_file())
            if not found:
                raise ConfigError(f"no *.toml files in directory {arg} (name a data file itself to open it)")
            for f in found:
                if toml_kind(f) in ("config", "broken"):                         # broken: reported when it is read
                    files.append(f)
                else:
                    log.warning("%s: not a stemview config (no `schema = 1`, no [[dataset]] tables), skipped", f)
        elif os.path.isfile(file_part(str(arg))):
            files.append(p)
        else:
            raise ConfigError(f"config not found: {arg}")
    return files


def source_options(pairs) -> dict:
    """``--source KEY=VALUE``: VALUE as in TOML, or a plain string (dtype=uint16), or numbers separated by commas
    (scan=256,256: needs no quotes in any shell)."""
    out = {}
    for pair in pairs or ():
        key, eq, value = pair.partition("=")
        if not eq or not key.strip().isidentifier():
            raise ConfigError(f"--source {pair!r}: expected KEY=VALUE, e.g. scan=256,256")
        if re.fullmatch(r"\s*\d+(\s*,\s*\d+)+\s*", value):
            value = f"[{value}]"
        try:
            out[key.strip()] = tomllib.loads(f"v = {value}")["v"]
        except tomllib.TOMLDecodeError:
            out[key.strip()] = value.strip()
    return out


def collect_datasets(args, only=None, source=None) -> list:
    """Validated dataset configs from the CONFIG arguments; invalid ones and duplicate ids are logged and skipped."""
    from .config import read_config        # imports pydantic / numpy: keep `stemview --version` / `--help` fast

    configs, ids = [], set()
    for f in config_files(args):
        for c in read_config(f, source):
            if isinstance(c, ConfigError):
                log.error("skipped: %s", c)
            elif c.id in ids:
                log.error("skipped: %s: duplicate dataset id %r", c.origin, c.id)
            else:
                ids.add(c.id)
                configs.append(c)
    if only:
        unknown = [i for i in only if i not in ids]
        if unknown:
            raise ConfigError(f"--only: unknown dataset id(s) {', '.join(unknown)} "
                              f"(available: {', '.join(sorted(ids)) or 'none'})")
        configs = [c for c in configs if c.id in only]
    if not configs:
        raise ConfigError("no usable dataset configs")
    return configs


def _abs(p) -> Path | None:
    return None if p is None else Path(p).expanduser().resolve()


def cmd_serve(a) -> int:
    pid_file = _abs(a.pid_file) or (daemon.default_pid_file(a.port) if a.detach else None)
    if (a.detach or pid_file) and os.name != "posix":
        raise ConfigError("--detach and --pid-file need a POSIX system (Linux, macOS)")
    if a.ready_fd is None and pid_file is not None:              # not the detached child: check the pid file
        pid = daemon.running(pid_file)
        if pid is not None and a.replace:
            pid, how = daemon.stop(pid_file)
            log.info("replaced the server in %s: pid %s %s", pid_file, pid, how)
        elif pid is not None:
            raise ConfigError(f"a server is already running (pid {pid}, pid file {pid_file}); stop it with "
                              f"`stemview stop --pid-file {pid_file}` or start with --replace")
    if a.detach:
        log_file = _abs(a.log_file) or daemon.default_log_file(a.port)
        child = ["serve", *a.configs, "--host", a.host, "--port", str(a.port), "--cache-size", str(a.cache_size),
                 "--pid-file", str(pid_file)]
        child += ["--only", *a.only] if a.only else []
        child += ["--allow-host", *a.allow_host] if a.allow_host else []
        child += ["--cache-dir", str(_abs(a.cache_dir))] if a.cache_dir else []
        child += [v for s in a.source or () for v in ("--source", s)]
        pid, err = daemon.spawn(child, log_file, a.start_timeout)
        if err:
            raise ConfigError(err)
        if a.json:
            _emit(dict(ok=True, running=True, url=f"http://{a.host}:{a.port}/", host=a.host, port=a.port, pid=pid,
                       log_file=str(log_file), pid_file=str(pid_file)))
        else:
            print(f"stemview: serving at http://{a.host}:{a.port}/ (pid {pid}; log {log_file}; pid file {pid_file})")
        return 0

    try:
        cfg = collect_datasets(a.configs, a.only, source_options(a.source))
        from .core import VirtualCache
        from .server import serve

        cache = None if a.cache_size <= 0 else VirtualCache(a.cache_dir, int(a.cache_size * (1 << 30)))
        if cache is not None:
            log.info("virtual-image cache: %s (max %.3g GB)", cache.root, a.cache_size)

        def ready():
            if pid_file is not None:
                daemon.write_pid(pid_file, os.getpid())
                log.info("pid %d in %s", os.getpid(), pid_file)
            daemon.report(a.ready_fd, daemon.READY)
        try:
            serve(cfg, a.host, a.port, cache, a.allow_host, on_ready=ready)
        except OSError as e:               # port already in use, ...
            raise ConfigError(str(e)) from None
        except KeyboardInterrupt:
            log.info("stopped")
            return 130
        finally:
            if pid_file is not None:
                daemon.remove_pid(pid_file, os.getpid())
    except Exception as e:                 # noqa: BLE001  the waiting `--detach` parent prints it
        daemon.report(a.ready_fd, f"error: {e}")
        raise
    log.info("stopped")
    if a.ready_fd is not None:             # detached: do not wait for worker threads (a running virtual image)
        logging.shutdown()
        os._exit(0)
    return 0


def _pid_file_of(a) -> Path:
    return _abs(a.pid_file) or daemon.default_pid_file(a.port)


def cmd_stop(a) -> int:
    path = _pid_file_of(a)
    pid, how = daemon.stop(path, a.timeout)
    if a.json:
        _emit(dict(ok=True, running=False, stopped=pid is not None, pid=pid, pid_file=str(path), detail=how))
    else:
        print(f"stemview: {how}" + (f" (pid {pid})" if pid is not None else ""))
    return 0


def cmd_status(a) -> int:
    path = _pid_file_of(a)
    pid = daemon.running(path)
    if a.json:
        _emit(dict(ok=True, running=pid is not None, pid=pid, pid_file=str(path)))
    elif pid is None:
        print(f"stemview: not running ({path})")
    else:
        print(f"stemview: running, pid {pid} ({path})")
    return 0 if pid is not None else 3


# ------------------------------------------------------------------ headless commands (JSON on stdout)

def _emit(obj) -> None:
    print(json.dumps(obj, allow_nan=False))                  # ASCII: a pipe may have any encoding


def cmd_info(a) -> int:
    from . import headless

    out = headless.environment()
    datasets, errors = headless.load(config_files(a.configs), a.only, source_options(a.source)) if a.configs else ({}, [])
    if a.only:
        errors += [f"--only: unknown dataset id {i}" for i in a.only if i not in datasets]
    out.update(ok=not errors, datasets=[headless.describe_dataset(d) for d in datasets.values()], errors=errors)
    _emit(out)
    return 0 if not errors else 1


def cmd_schema(a) -> int:
    from . import headless

    _emit(headless.schema())
    return 0


def cmd_init(a) -> int:
    from . import headless

    _emit(dict(ok=True, **headless.init(a.file, a.output, source_options(a.source), a.force)))
    return 0


def _open(a):
    from . import headless

    a.ds = headless.open_dataset(a.config, a.dataset, source_options(a.source))
    return a.ds


def _finish(a, img, info, each=None, then=None, **defaults) -> int:
    """Save `img` to --output (if given) and print `info`; rendering options the user left out come from
    `defaults`, or from `each`, one dict per image. then(info) runs once the output is written."""
    from . import headless

    info = dict(ok=True, **info)
    if getattr(a, "fft", False):
        img, info["fft"] = headless.fft(a.ds, img)
        info["stats"] = [headless.stats(s) for s in img] if img.ndim == 3 else headless.stats(img)      # of what is written
        info.pop("display", None)
        each, defaults = None, dict(scale="log")
    if a.output:
        render = dict(defaults, percentile=tuple(a.percentile), zoom=a.zoom)
        render.update({k: v for k, v in (("cmap", a.cmap), ("scale", a.scale)) if v is not None})
        meta = {k: v for k, v in info.items() if k not in ("ok", "result", "stats")}
        info["files"], how = headless.save(a.output, img, meta, each, **render)
        if how is not None:
            info["render"] = how
    if then is not None:
        then(info)
    _emit(info)
    return 0


def cmd_dp(a) -> int:
    from . import headless

    where = None
    if a.where:
        try:
            where = (a.where[0], float(a.where[1]), float(a.where[2]))
        except ValueError:
            raise ConfigError(f"--where {' '.join(a.where)}: expected LAYER LO HI, e.g. exx 0.01 0.03") from None
    img, info = headless.dp(_open(a), a.y, a.x, a.h, a.w, a.pose, not a.no_inpaint, where, a.max)
    return _finish(a, img, info, scale="sqrt")


def cmd_layer(a) -> int:
    from . import headless

    img, info = headless.layer(_open(a), a.layer)
    return _finish(a, img, info, cmap=info["layer"]["cmap"], symmetric=info["layer"]["symmetric"])


def cmd_virtual(a) -> int:
    from . import headless
    from .core import VirtualCache

    dets = [_detector(d, "--det") for d in a.det]
    ds = _open(a)
    cache = None if a.no_cache else VirtualCache(a.cache_dir)
    img, info = headless.virtual(ds, dets, not a.no_inpaint, cache)
    return _finish(a, img, info)


def _detector(text, option):
    """A detector given as JSON, or the name of a preset."""
    try:
        return json.loads(text) if text.lstrip().startswith("{") else text
    except json.JSONDecodeError as e:
        raise ConfigError(f"{option} {text!r}: invalid JSON: {e}") from None


def _rotation(text):
    return text if text == "auto" else float(text)


def cmd_com(a) -> int:
    from . import headless
    from .core import VirtualCache

    region = None if a.region is None else _detector(a.region, "--region")
    img, info = headless.com(_open(a), a.map or ("x", "y"), region, not a.no_inpaint,
                             None if a.no_cache else VirtualCache(a.cache_dir), pose=a.pose, rotation_deg=a.rotation,
                             flip=a.flip, descan=not a.no_descan, highpass=a.highpass)
    return _finish(a, img, info, [dict(cmap=d["cmap"], symmetric=d["symmetric"], limits=d["range"])
                                  for d in info["display"]])


def cmd_calibrate(a) -> int:
    from . import headless
    from .core import VirtualCache

    ds = _open(a)
    if a.write:
        headless.config_path(ds)                             # before any work: is there a config to write to?
    img, info = headless.calibrate(ds, a.semi_angle, VirtualCache(), centre=a.centre, ht_kv=a.ht,
                                   scan_step=a.scan_step, rotation_deg=a.rotation, flip=a.flip)
    return _finish(a, img, info, scale="log",
                   then=lambda out: out.update(written=headless.write_calib(ds, info["set"]) if a.write else None))


def _source_arg(p):
    p.add_argument("--source", action="append", metavar="KEY=VALUE",
                   help="reader option for a data file given instead of a config, e.g. scan=256,256, flyback=1, "
                        "dtype=uint16 (repeat for several)")


def _query_parser(sub, name, func, text, description):
    p = sub.add_parser(name, help=text, description=description)
    p.add_argument("config", metavar="CONFIG", help="dataset TOML file or data file (or a directory of configs, with "
                                                    "--dataset)")
    _source_arg(p)
    p._negative_number_matcher = re.compile(r"-(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$")      # -1e-3 is a value (Python < 3.13)
    p.add_argument("--dataset", metavar="ID", help="dataset id, when the config holds several")
    p.set_defaults(func=func, json=True)
    return p


def _virtual_args(p):
    p.add_argument("--no-inpaint", action="store_true", help="masked pixels count as zero instead of inpainted")
    p.add_argument("--no-cache", action="store_true", help="do not use the virtual-image disk cache")
    p.add_argument("--cache-dir", metavar="DIR", help="cache directory (default: as `serve`)")


def _rotation_args(p, what):
    p.add_argument("--rotation", type=_rotation, metavar="DEG|auto",
                   help=f"{what}: from detector to scan axes, from x towards y (clockwise on the screen); auto: the "
                        "angle that makes the CoM field curl-free (180 deg more is as good)")
    p.add_argument("--flip", action=argparse.BooleanOptionalAction, default=None,
                   help="the detector's y axis is mirrored, applied before the rotation")


def _fft_arg(p):
    p.add_argument("--fft", action="store_true", help="write the spectrum |FFT| of the map(s) instead (mean subtracted, "
                                                      "Hann window); the JSON's \"fft\" has its axes")


def _output_args(p, what):
    p.add_argument("-o", "--output", metavar="OUT",
                   help=f"write {what}: OUT.npy = float32 values (numpy.load), OUT.png = a picture to look at")
    g = p.add_argument_group("PNG rendering")
    g.add_argument("--cmap", help="gray, viridis, inferno, magma, RdBu_r, PiYG or hue (default: the map's, else gray)")
    g.add_argument("--scale", choices=("linear", "sqrt", "log"), help="default: sqrt for dp, linear otherwise")
    g.add_argument("--percentile", nargs=2, type=float, default=(0.5, 99.5), metavar=("LO", "HI"),
                   help="contrast limits as percentiles of the finite values (default: 0.5 99.5)")
    g.add_argument("--zoom", type=int, metavar="N",
                   help="output pixels per image pixel (default: enlarge small images to about 256 px)")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="stemview", description="Live 4D-STEM data viewer (tornado + browser client)",
                                 epilog="Scripts and AI agents: info, schema, dp, layer, virtual, com, calibrate and init need no server and "
                                        "print one JSON object on stdout (errors: exit 1 and {\"ok\": false, "
                                        "\"error\": ...}); start with `stemview info CONFIG`. Guide: AGENTS.md")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="command", metavar="COMMAND", required=True)

    sp = sub.add_parser("serve", help="serve datasets to the browser client",
                        description="Load the datasets from one or more configs and serve the browser client.",
                        epilog="The server listens on localhost by default; reach it from another machine through "
                               "an SSH tunnel, e.g. ssh -L 9123:127.0.0.1:9123 server, then open "
                               "http://localhost:9123/")
    sp.add_argument("configs", nargs="+", metavar="CONFIG",
                    help="dataset TOML file (one dataset per file), a data file, or "
                         "a directory: every config in it is loaded")
    _source_arg(sp)
    sp.add_argument("--host", default="127.0.0.1", help="listen address (default: localhost; use an SSH tunnel)")
    sp.add_argument("--port", type=int, default=9123, help="listen port (default: 9123)")
    sp.add_argument("--only", nargs="+", metavar="ID", help="dataset ids to load (default: all)")
    sp.add_argument("--allow-host", nargs="+", default=[], metavar="NAME",
                    help="further host names the server answers to (default: localhost, 127.0.0.1, [::1] and the "
                         "--host address), e.g. the machine's name when listening on 0.0.0.0")
    sp.add_argument("--cache-size", type=float, default=2.0, metavar="GB",
                    help="disk cache for finished virtual images, in GB (default: 2; 0 = off)")
    sp.add_argument("--cache-dir", metavar="DIR",
                    help="cache directory (default: $XDG_CACHE_HOME/stemview/virtual, i.e. ~/.cache/stemview/virtual)")
    sp.add_argument("--detach", action="store_true",
                    help="run in the background (own session, survives logout / ssh disconnect): returns once the "
                         "server listens, or fails with the reason; writes a pid file and a log file")
    sp.add_argument("--replace", action="store_true",
                    help="stop the server of the pid file first, if one is running (a restart)")
    sp.add_argument("--pid-file", metavar="PATH",
                    help="pid file (default with --detach: $XDG_STATE_HOME/stemview/stemview-PORT.pid, i.e. "
                         "~/.local/state/stemview/); removed when the server stops")
    sp.add_argument("--log-file", metavar="PATH",
                    help="log of a --detach server, appended (default: stemview-PORT.log next to the default pid file)")
    sp.add_argument("--start-timeout", type=float, default=300, metavar="S",
                    help="--detach: how long to wait for the server to listen (default: 300 s)")
    sp.add_argument("--json", action="store_true",
                    help="--detach: print one JSON object (url, pid, log_file, pid_file) instead of a sentence")
    sp.add_argument("--ready-fd", type=int, help=argparse.SUPPRESS)      # internal: the detached child reports here
    sp.set_defaults(func=cmd_serve)

    for name, func, text in (("stop", cmd_stop, "stop a server started with --detach (or with --pid-file)"),
                             ("status", cmd_status, "is the server of a pid file running? (exit 0 yes, 3 no)")):
        p = sub.add_parser(name, help=text, description=text[0].upper() + text[1:] + ".")
        p.add_argument("--port", type=int, default=9123, help="port of the server (default pid file name; default 9123)")
        p.add_argument("--pid-file", metavar="PATH", help="pid file (default: ~/.local/state/stemview/stemview-PORT.pid)")
        p.add_argument("--json", action="store_true", help="print one JSON object (running, pid, pid_file)")
        if name == "stop":
            p.add_argument("--timeout", type=float, default=10, metavar="S",
                           help="seconds to wait after SIGTERM before SIGKILL (default: 10)")
        p.set_defaults(func=func)

    np_ = sub.add_parser("init", help="write the config of a data file",
                         description="Open a data file, work out its layout and write it as a config (format v1): the "
                                     "scan shape, the calibration found in the file and the options given here. "
                                     "Prints JSON with the text and where each value comes from.")
    np_.add_argument("file", metavar="FILE", help="data file (scan.h5:/path names a dataset inside)")
    np_.add_argument("-o", "--output", metavar="OUT.toml", help="where to write it (default: only print)")
    np_.add_argument("--force", action="store_true", help="overwrite an existing file")
    _source_arg(np_)
    np_.set_defaults(func=cmd_init, json=True)

    ip = sub.add_parser("info", help="JSON: version, readers, plugins and the datasets of the configs (validated)",
                        description="Print one JSON object: what is installed and, for every CONFIG, the dataset "
                                    "metadata (shape, detector, calibration, layers, detector presets) or the "
                                    "reason it does not load (\"errors\"; exit 1). Use it to check a config.")
    ip.add_argument("configs", nargs="*", metavar="CONFIG", help="dataset TOML file, data file or directory of configs")
    _source_arg(ip)
    ip.add_argument("--only", nargs="+", metavar="ID", help="dataset ids to load (default: all)")
    ip.set_defaults(func=cmd_info, json=True)

    scp = sub.add_parser("schema", help="JSON Schema of the config format, plugin options and detectors",
                         description="Print the JSON Schema of a dataset config (format v1), of every installed "
                                     "plugin's options, and the virtual-detector kinds.")
    scp.set_defaults(func=cmd_schema, json=True)

    dp = _query_parser(sub, "dp", cmd_dp, "diffraction pattern of a scan pixel or rectangle (JSON, .npy, .png)",
                       "Diffraction pattern at grid pixel (Y, X), or summed over the H x W rectangle starting "
                       "there, as the client shows it (poses aligned and summed, inpainted). Prints JSON: "
                       "statistics and the plugins' result for that pixel or region.")
    dp.add_argument("--y", type=int, help="grid row (0-based); without --y and --x: the whole scan")
    dp.add_argument("--x", type=int, help="grid column (0-based)")
    dp.add_argument("--h", type=int, help="rows to sum (default: 1, or all without --y and --x)")
    dp.add_argument("--w", type=int, help="columns to sum (default: 1, or all without --y and --x)")
    dp.add_argument("--where", nargs=3, metavar=("LAYER", "LO", "HI"),
                    help="only positions where LO <= layer <= HI (ids as for `layer`)")
    dp.add_argument("--max", action="store_true",
                    help="per pixel the largest value of any single raw frame, instead of the sum: shows weak spots of few grains")
    dp.add_argument("--pose", type=int, nargs="+", metavar="K", help="only these poses (default: all, summed)")
    dp.add_argument("--no-inpaint", action="store_true", help="raw counts: no inpainting of masked pixels")
    _output_args(dp, "the pattern")

    lp = _query_parser(sub, "layer", cmd_layer, "a real-space map of a dataset (JSON, .npy, .png)",
                       "A real-space layer (ids: \"layers\" of `stemview info CONFIG`). Prints JSON statistics.")
    lp.add_argument("layer", metavar="LAYER", help="layer id")
    _fft_arg(lp)
    _output_args(lp, "the map")

    vp = _query_parser(sub, "virtual", cmd_virtual, "virtual images of 1-8 detectors (JSON, .npy, .png)",
                       "Virtual images over the whole scan, all detectors in one pass. Prints JSON statistics.")
    vp.add_argument("--det", action="append", required=True, metavar="JSON|PRESET",
                    help='detector in detector px, e.g. \'{"kind": "ring", "r0": 40, "r1": 90}\' (kinds: ring, disk, '
                         'rect, spots, combine; see `stemview schema`), or the name of a preset: a plugin\'s, or BF, ABF, ADF, HAADF, '
                         'total (see `calibrate`); repeat for several')
    _virtual_args(vp)
    _fft_arg(vp)
    _output_args(vp, "the image(s); several detectors: one .npy stack (K, ny, nx), or OUT_0.png, OUT_1.png, ...")

    mp = _query_parser(sub, "com", cmd_com, "centre of mass: vector maps, iCoM, dCoM (JSON, .npy, .png)",
                       "Maps made from the centre of mass of the pattern in every frame, one pass over the data. "
                       "Hot and dead pixels are left out, the beam drift over the scan (a plane) is subtracted. Prints "
                       "JSON: units, statistics, what was done and the detector rotation that fits the data.")
    mp.add_argument("--map", action="append", choices=("x", "y", "magnitude", "direction", "icom", "dcom"),
                    help="repeat for several (default: x and y)")
    mp.add_argument("--region", metavar="JSON|PRESET", help="detector pixels to use, as `virtual --det` but no combine "
                                                            "(default: a disk of 1.3 x the bright-field radius)")
    _rotation_args(mp, "instead of calib.rotation_deg")
    mp.add_argument("--no-descan", action="store_true", help="x, y, magnitude, direction, dcom: keep the offset and drift "
                                                             "of the beam (px from calib.centre)")
    mp.add_argument("--highpass", type=float, default=0, metavar="PX", help="icom: damp structures larger than this many "
                                                                            "scan px")
    mp.add_argument("--pose", type=int, default=0, metavar="K", help="which pose (default: 0; they are never summed)")
    _virtual_args(mp)
    _fft_arg(mp)
    _output_args(mp, "the map(s); several: one .npy stack (K, ny, nx), or OUT_0.png, OUT_1.png, ...")

    cp = _query_parser(sub, "calibrate", cmd_calibrate, "mean pattern and bright-field disk (JSON, .npy, .png)",
                       "Sum the scan (or evenly spaced frames of a large one) and fit the bright-field disk: centre and "
                       "radius in px, or the reason why there is none, and the detectors BF, ABF, ADF, HAADF made from "
                       "it. \"set\" lists the calibration values that follow from it and from the options; only --write "
                       "changes the config.")
    cp.add_argument("--semi-angle", type=float, metavar="MRAD", help="convergence semi-angle: gives mrad per px")
    cp.add_argument("--centre", type=float, nargs=2, metavar=("CY", "CX"), help="pattern centre, px (default: the "
                                                                                "configured one, else the fitted)")
    cp.add_argument("--ht", type=float, metavar="KV", help="accelerating voltage")
    cp.add_argument("--scan-step", type=float, metavar="LENGTH", help="scan step in calib.scan_unit (nm)")
    _rotation_args(cp, "calib.rotation_deg")
    cp.add_argument("--write", action="store_true", help="put the values into the [calib] table of the config")
    _output_args(cp, "the mean pattern")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    quiet = getattr(a, "json", False) and a.command != "serve"          # JSON commands: warnings only, on stderr
    logging.basicConfig(level=logging.WARNING if quiet else logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    try:
        return a.func(a)
    except ConfigError as e:
        if getattr(a, "json", False):
            _emit(dict(ok=False, error=str(e)))
        print(f"stemview: error: {e}", file=sys.stderr)
        return 1
    except Exception as e:                     # noqa: BLE001  a bug: scripts still get their JSON object
        if not quiet:
            raise
        log.error("unexpected error", exc_info=True)
        _emit(dict(ok=False, error=f"{type(e).__name__}: {e}"))
        return 1


if __name__ == "__main__":
    sys.exit(main())
