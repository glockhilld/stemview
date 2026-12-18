"""Background servers: `stemview serve --detach`, `stemview stop`, `stemview status` (POSIX).

A detached server is a child process in its own session (no controlling terminal, survives the shell or ssh
session that started it) with its output in a log file. It writes a pid file once it listens and removes it
when it stops. Stopping goes by the pid file and only signals a live process whose command line is a stemview
server, so a stale pid file (crash, reboot, reused pid) is never a danger.
"""
from __future__ import annotations

import os
import select
import signal
import subprocess
import sys
import time
from pathlib import Path

READY = "ready"


def state_dir() -> Path:
    """$XDG_STATE_HOME/stemview, i.e. ~/.local/state/stemview by default."""
    base = os.environ.get("XDG_STATE_HOME") or os.path.join(os.path.expanduser("~"), ".local", "state")
    return Path(base) / "stemview"


def default_pid_file(port: int) -> Path:
    return state_dir() / f"stemview-{port}.pid"


def default_log_file(port: int) -> Path:
    return state_dir() / f"stemview-{port}.log"


# ------------------------------------------------------------------ pid files and processes

def read_pid(path: Path) -> int | None:
    try:
        text = Path(path).read_text().strip()
    except OSError:
        return None
    return int(text) if text.isdigit() and int(text) > 0 else None


def write_pid(path: Path, pid: int) -> None:
    """Atomically (temporary file + rename), creating the directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(f"{pid}\n")
    os.replace(tmp, path)


def remove_pid(path: Path, pid: int) -> None:
    """Remove the pid file if it still names `pid` (a newer server may have taken it over)."""
    if read_pid(path) == pid:
        try:
            Path(path).unlink()
        except OSError:
            pass


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:                         # exists, but another user's
        return True
    return True


def command_line(pid: int) -> str:
    """The process's command line ("" if unknown): /proc on Linux, `ps` elsewhere."""
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
    except OSError:
        pass
    try:
        out = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True, timeout=5)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def is_server(pid: int) -> bool:
    """A live process that is a stemview server (`stemview serve` / `python -m stemview serve`)."""
    if not alive(pid):
        return False
    cmd = command_line(pid)
    return "stemview" in cmd and " serve" in cmd


def running(path: Path) -> int | None:
    """Pid of the server the pid file names, if that server is running."""
    pid = read_pid(path)
    return pid if pid is not None and is_server(pid) else None


def stop(path: Path, timeout: float = 10.0) -> tuple[int | None, str]:
    """Stop the server of pid file `path`: SIGTERM, then SIGKILL after `timeout` s. Returns (pid or None, what
    happened); a pid file that names no running server is removed."""
    pid = read_pid(path)
    if pid is None:
        return None, f"not running (no pid file {path})" if not Path(path).exists() else f"not running ({path} is empty or invalid)"
    if not is_server(pid):
        try:
            Path(path).unlink()
        except OSError:
            pass
        return None, f"not running (removed stale pid file {path}, pid {pid})"
    os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not alive(pid):
            break
        time.sleep(0.1)
    how = "stopped"
    if alive(pid):
        os.kill(pid, signal.SIGKILL)
        for _ in range(50):
            if not alive(pid):
                break
            time.sleep(0.1)
        how = f"killed (no exit within {timeout:g} s of SIGTERM)"
    remove_pid(path, pid)
    return pid, how


# ------------------------------------------------------------------ starting in the background

def spawn(child_argv: list[str], log_file: Path, timeout: float) -> tuple[int, str | None]:
    """Start `python -m stemview <child_argv> --ready-fd N` in a new session, output appended to `log_file`, and
    wait until it reports ready (pid, None) or fails (pid, error). After `timeout` s the error says it is still
    starting (the process is left running)."""
    log_file = Path(log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    r, w = os.pipe()
    with open(log_file, "ab") as log:
        log.write(f"\n--- {time.strftime('%Y-%m-%d %H:%M:%S')} stemview {' '.join(child_argv)}\n".encode())
        log.flush()
        proc = subprocess.Popen([sys.executable, "-m", "stemview", *child_argv, "--ready-fd", str(w)],
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True, pass_fds=(w,), close_fds=True)
    os.close(w)
    buf, deadline = b"", time.monotonic() + timeout
    try:
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                return proc.pid, f"not ready after {timeout:g} s; still starting (pid {proc.pid}), see {log_file}"
            ready, _, _ = select.select([r], [], [], min(left, 1.0))
            if not ready:
                continue
            chunk = os.read(r, 4096)
            if not chunk:                                       # the child closed the pipe: exited or done
                break
            buf += chunk
            if b"\n" in buf:
                break
    finally:
        os.close(r)
    msg = buf.decode(errors="replace").strip()
    if msg == READY:
        return proc.pid, None
    if msg.startswith("error:"):
        return proc.pid, msg[len("error:"):].strip()
    code = proc.wait(timeout=5) if proc.poll() is None else proc.returncode
    return proc.pid, f"the server exited during start-up (code {code}); see {log_file}:\n{tail(log_file)}"


def tail(path: Path, n: int = 15) -> str:
    try:
        return "\n".join(Path(path).read_text(errors="replace").splitlines()[-n:])
    except OSError:
        return ""


def report(fd: int | None, message: str) -> None:
    """Tell the waiting parent (fd from --ready-fd) that start-up succeeded (READY) or failed ("error: ...")."""
    if fd is None:
        return
    try:
        os.write(fd, (message.replace("\n", " ") + "\n").encode())
        os.close(fd)
    except OSError:
        pass
