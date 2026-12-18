"""Hatch build hook: build the web client (frontend/, Svelte + Vite) into src/stemview/web/ for sdists and wheels.

Skipped for editable installs (`uv sync`, `pip install -e`: build the client yourself with npm, see README; the
server explains at / when it is missing), when src/stemview/web/ is newer than every frontend source (e.g.
building a wheel from an sdist, which ships the built client) and when STEMVIEW_SKIP_FRONTEND=1 and a built
client exists. Needs Node.js (npm) only when the client has to be (re)built.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

SOURCES = ("src", "index.html", "package.json", "package-lock.json", "vite.config.ts", "svelte.config.js",
           "tsconfig.json")


def _newest(fe: Path) -> float:
    t = 0.0
    for name in SOURCES:
        p = fe / name
        files = p.rglob("*") if p.is_dir() else [p]
        t = max([t] + [f.stat().st_mtime for f in files if f.is_file()])
    return t


class FrontendBuildHook(BuildHookInterface):
    PLUGIN_NAME = "custom"

    def initialize(self, version, build_data):
        if version == "editable":                 # development: Python work must not need Node
            return
        root = Path(self.root)
        fe, index = root / "frontend", root / "src" / "stemview" / "web" / "index.html"
        built = index.is_file()
        if built and os.environ.get("STEMVIEW_SKIP_FRONTEND") == "1":
            return
        if not (fe / "package.json").is_file() or (built and index.stat().st_mtime >= _newest(fe)):
            if not built:
                raise RuntimeError("stemview: the web client is missing (src/stemview/web/) and there is no "
                                   "frontend/ to build it from")
            return
        npm = shutil.which("npm")
        if npm is None:
            raise RuntimeError("stemview: building the web client needs Node.js (npm), see https://nodejs.org; "
                               "or build it once with `npm --prefix frontend ci && npm --prefix frontend run build`")
        installed = fe / "node_modules" / ".package-lock.json"     # written by npm ci / install
        lock = fe / "package-lock.json"
        if not installed.is_file() or (lock.is_file() and lock.stat().st_mtime > installed.stat().st_mtime):
            subprocess.run([npm, "ci", "--no-audit", "--no-fund"], cwd=fe, check=True)
        subprocess.run([npm, "run", "build"], cwd=fe, check=True)
