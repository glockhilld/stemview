"""Command-line interface.

    stemview serve CONFIG [CONFIG ...] [--host 127.0.0.1] [--port 9123] [--only ID ...] [--allow-host NAME ...]
                   [--cache-size GB] [--cache-dir DIR]
                   [--detach] [--replace] [--pid-file PATH] [--log-file PATH] [--start-timeout S]
    stemview stop   [--port 9123 | --pid-file PATH] [--timeout S]
    stemview status [--port 9123 | --pid-file PATH]
    stemview convert-config OLD.toml OUTDIR [--force] [--allow-missing]
    stemview --version

Each CONFIG is a dataset TOML (format v1: `schema = 1`, one dataset per file; or a pre-v1 file with
``[[dataset]]`` tables, deprecated), or a directory whose ``*.toml`` files are all loaded (in sorted order).
A dataset whose config or data is broken is reported and skipped; `serve` fails only if no dataset loads.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from . import __version__, daemon
from .errors import ConfigError

log = logging.getLogger("stemview")


def config_files(args) -> list[Path]:
    """Expand CONFIG arguments: a file is used as is, a directory contributes its ``*.toml`` files (sorted)."""
    files = []
    for arg in args:
        p = Path(arg)
        if p.is_dir():
            found = sorted(f for f in p.glob("*.toml") if f.is_file())
            if not found:
                raise ConfigError(f"no *.toml files in directory {arg}")
            files += found
        elif p.is_file():
            files.append(p)
        else:
            raise ConfigError(f"config not found: {arg}")
    return files


def collect_datasets(args, only=None) -> list:
    """Validated dataset configs from the CONFIG arguments; invalid ones and duplicate ids are logged and skipped."""
    from .config import read_config        # imports pydantic / numpy: keep `stemview --version` / `--help` fast

    configs, ids = [], set()
    for f in config_files(args):
        for c in read_config(f):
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
        pid, err = daemon.spawn(child, log_file, a.start_timeout)
        if err:
            raise ConfigError(err)
        print(f"stemview: serving at http://{a.host}:{a.port}/ (pid {pid}; log {log_file}; pid file {pid_file})")
        return 0

    try:
        cfg = collect_datasets(a.configs, a.only)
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
    pid, how = daemon.stop(_pid_file_of(a), a.timeout)
    print(f"stemview: {how}" + (f" (pid {pid})" if pid is not None else ""))
    return 0


def cmd_status(a) -> int:
    path = _pid_file_of(a)
    pid = daemon.running(path)
    if pid is None:
        print(f"stemview: not running ({path})")
        return 3
    print(f"stemview: running, pid {pid} ({path})")
    return 0


def cmd_convert(a) -> int:
    from .config import convert_legacy_file

    for p in convert_legacy_file(a.old, a.outdir, force=a.force, allow_missing=a.allow_missing):
        print(p)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="stemview", description="Live 4D-STEM data viewer (tornado + browser client)")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="command", metavar="COMMAND", required=True)

    sp = sub.add_parser("serve", help="serve datasets to the browser client",
                        description="Load the datasets from one or more configs and serve the browser client.",
                        epilog="The server listens on localhost by default; reach it from another machine through "
                               "an SSH tunnel, e.g. ssh -L 9123:127.0.0.1:9123 server, then open "
                               "http://localhost:9123/")
    sp.add_argument("configs", nargs="+", metavar="CONFIG",
                    help="dataset TOML file (v1: one dataset per file; or legacy [[dataset]] tables), or a "
                         "directory: every *.toml in it is loaded")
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
    sp.add_argument("--ready-fd", type=int, help=argparse.SUPPRESS)      # internal: the detached child reports here
    sp.set_defaults(func=cmd_serve)

    for name, func, text in (("stop", cmd_stop, "stop a server started with --detach (or with --pid-file)"),
                             ("status", cmd_status, "is the server of a pid file running? (exit 0 yes, 3 no)")):
        p = sub.add_parser(name, help=text, description=text[0].upper() + text[1:] + ".")
        p.add_argument("--port", type=int, default=9123, help="port of the server (default pid file name; default 9123)")
        p.add_argument("--pid-file", metavar="PATH", help="pid file (default: ~/.local/state/stemview/stemview-PORT.pid)")
        if name == "stop":
            p.add_argument("--timeout", type=float, default=10, metavar="S",
                           help="seconds to wait after SIGTERM before SIGKILL (default: 10)")
        p.set_defaults(func=func)

    cp = sub.add_parser("convert-config", help="convert a legacy [[dataset]] config into v1 files",
                        description="Write one v1 config (schema = 1) per [[dataset]] table of OLD into OUTDIR, "
                                    "named <id>.toml. Relative paths in OLD are taken relative to the current "
                                    "directory (as `serve` did); the new files use paths relative to OUTDIR where "
                                    "the data shares a directory with it, else absolute paths.")
    cp.add_argument("old", metavar="OLD.toml")
    cp.add_argument("outdir", metavar="OUTDIR")
    cp.add_argument("--force", action="store_true", help="overwrite existing files")
    cp.add_argument("--allow-missing", action="store_true",
                    help="convert even if a prep .npz cannot be opened (it decides whether mask_idx is used); "
                         "the file then carries a warning to check [correction] by hand")
    cp.set_defaults(func=cmd_convert)
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    try:
        return a.func(a)
    except ConfigError as e:
        print(f"stemview: error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
