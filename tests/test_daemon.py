"""`stemview serve --detach` / `stop` / `status`: pid files, background start, replace, stop, failures."""
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request

import pytest

from stemview import daemon

pytestmark = pytest.mark.skipif(os.name != "posix", reason="detached servers need POSIX")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def cli(*args, env=None, timeout=120):
    return subprocess.run([sys.executable, "-m", "stemview", *map(str, args)], capture_output=True, text=True,
                          timeout=timeout, env=env)


@pytest.fixture
def config(synth, tmp_path):
    p = tmp_path / "scan.toml"
    p.write_text(f'schema = 1\nid = "scan"\n[source]\nposes = ["{synth.tomls[(0, "full")]}"]\n')
    return p


@pytest.fixture
def files(tmp_path):
    return tmp_path / "state" / "s.pid", tmp_path / "state" / "s.log"


def info(port):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/v1/info", timeout=5) as r:
        return json.loads(r.read())


def wait_gone(pid, secs=10):
    end = time.monotonic() + secs
    while time.monotonic() < end and daemon.alive(pid):
        time.sleep(0.05)
    return not daemon.alive(pid)


# ------------------------------------------------------------------ pid files

def test_default_paths_follow_xdg_state_home(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    assert daemon.default_pid_file(9200) == tmp_path / "stemview" / "stemview-9200.pid"
    assert daemon.default_log_file(9200) == tmp_path / "stemview" / "stemview-9200.log"
    monkeypatch.delenv("XDG_STATE_HOME")
    assert daemon.state_dir() == daemon.Path(os.path.expanduser("~/.local/state/stemview"))


def test_pid_file_helpers(tmp_path):
    p = tmp_path / "a" / "x.pid"
    daemon.write_pid(p, 12345)
    assert p.read_text() == "12345\n" and daemon.read_pid(p) == 12345
    daemon.remove_pid(p, 999)                                   # another pid: kept
    assert p.exists()
    daemon.remove_pid(p, 12345)
    assert not p.exists()
    p.write_text("garbage")
    assert daemon.read_pid(p) is None
    assert daemon.read_pid(tmp_path / "missing.pid") is None


def test_stale_and_foreign_pids_are_not_servers(tmp_path):
    p = tmp_path / "s.pid"
    done = subprocess.Popen([sys.executable, "-c", "pass"]); done.wait()
    daemon.write_pid(p, done.pid)                               # a finished process
    assert daemon.running(p) is None
    pid, how = daemon.stop(p)
    assert pid is None and "stale" in how and not p.exists()
    sleeper = subprocess.Popen(["sleep", "30"])                 # alive, but not stemview: never signalled
    try:
        daemon.write_pid(p, sleeper.pid)
        assert daemon.alive(sleeper.pid) and not daemon.is_server(sleeper.pid) and daemon.running(p) is None
        assert daemon.stop(p)[0] is None and sleeper.poll() is None
    finally:
        sleeper.kill(); sleeper.wait()


# ------------------------------------------------------------------ the background server

def test_detach_status_replace_stop(config, files):
    pid_file, log_file = files
    port = free_port()
    common = ("--port", port, "--pid-file", pid_file)
    r = cli("serve", config, *common, "--log-file", log_file, "--detach", "--cache-size", 0)
    assert r.returncode == 0, r.stderr
    pid = daemon.read_pid(pid_file)
    assert pid and f"pid {pid}" in r.stdout and f"http://127.0.0.1:{port}/" in r.stdout
    try:
        assert os.getsid(pid) == pid                            # own session: survives the shell / ssh session
        assert info(port)["name"] == "stemview"
        assert "stemview at http://127.0.0.1" in log_file.read_text()
        st = cli("status", *common)
        assert st.returncode == 0 and f"pid {pid}" in st.stdout

        again = cli("serve", config, *common, "--detach")       # already running: refused
        assert again.returncode == 1 and "already running" in again.stderr and daemon.read_pid(pid_file) == pid

        rep = cli("serve", config, *common, "--log-file", log_file, "--detach", "--replace", "--cache-size", 0)
        assert rep.returncode == 0, rep.stderr
        new = daemon.read_pid(pid_file)
        assert new != pid and wait_gone(pid) and info(port)["name"] == "stemview"
        pid = new
    finally:
        stop = cli("stop", *common)
    assert stop.returncode == 0 and "stopped" in stop.stdout
    assert wait_gone(pid) and not pid_file.exists()
    assert cli("status", *common).returncode == 3
    assert "not running" in cli("stop", *common).stdout       # stopping twice is fine


def test_sigterm_removes_the_pid_file(config, files):
    pid_file, log_file = files
    port = free_port()
    assert cli("serve", config, "--port", port, "--pid-file", pid_file, "--log-file", log_file, "--detach",
               "--cache-size", 0).returncode == 0
    pid = daemon.read_pid(pid_file)
    os.kill(pid, signal.SIGTERM)
    assert wait_gone(pid) and not pid_file.exists()
    assert "SIGTERM: stopping" in log_file.read_text()


def test_startup_failures_are_reported_and_leave_nothing(config, files, tmp_path):
    pid_file, log_file = files
    bad = tmp_path / "bad.toml"
    bad.write_text('schema = 1\n[source]\nposes = ["/nonexistent/x.toml"]\n')
    r = cli("serve", bad, "--port", free_port(), "--pid-file", pid_file, "--log-file", log_file, "--detach")
    assert r.returncode == 1 and "no dataset could be loaded" in r.stderr and not pid_file.exists()

    with socket.socket() as s:                                  # the port is taken
        s.bind(("127.0.0.1", 0)); s.listen()
        port = s.getsockname()[1]
        r = cli("serve", config, "--port", port, "--pid-file", pid_file, "--log-file", log_file, "--detach",
                "--cache-size", 0)
    assert r.returncode == 1 and "in use" in r.stderr.lower() and not pid_file.exists()


def test_foreground_pid_file(config, files):
    pid_file, _ = files
    port = free_port()
    p = subprocess.Popen([sys.executable, "-m", "stemview", "serve", str(config), "--port", str(port),
                          "--pid-file", str(pid_file), "--cache-size", "0"], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    try:
        end = time.monotonic() + 60
        while time.monotonic() < end and daemon.read_pid(pid_file) != p.pid:
            time.sleep(0.1)
        assert daemon.running(pid_file) == p.pid and info(port)["name"] == "stemview"
    finally:
        p.terminate()
        p.wait(20)
    assert not pid_file.exists()
