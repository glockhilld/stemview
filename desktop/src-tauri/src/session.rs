//! Bringing a connection up and down: child processes (ssh tunnel, remote start command, local server),
//! the HTTP health check, and teardown.
//!
//! Plain Rust (no Tauri types): used by the GUI and by the headless `--connect` mode, and unit-tested.
//!
//! Every child is started in its own process group and recorded in a global registry, so the whole
//! group (e.g. `sh` → `uv` → `python`) can be killed on disconnect, on app exit, on a fatal signal and
//! from the panic hook.

use std::collections::VecDeque;
use std::fmt;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::config::{self, Connection, Kind};

/// Health-check endpoints, relative to the server URL, tried in this order. `api/v1/info` is the
/// planned versioned endpoint; `api/datasets/` is what current servers answer.
pub const HEALTH_PATHS: &[&str] = &["api/v1/info", "api/datasets/"];
/// Pause between health-check attempts.
pub const POLL_INTERVAL: Duration = Duration::from_millis(300);

// ---------------------------------------------------------------------------------------------------
// Log

/// Bounded, shared log of progress messages and child-process output (shown on the Connections page).
#[derive(Clone, Default)]
pub struct Log(Arc<Mutex<VecDeque<String>>>);

impl Log {
    const MAX_LINES: usize = 500;

    pub fn push(&self, line: impl Into<String>) {
        let mut q = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if q.len() == Self::MAX_LINES {
            q.pop_front();
        }
        q.push_back(line.into());
    }

    pub fn lines(&self) -> Vec<String> {
        let q = self.0.lock().unwrap_or_else(|e| e.into_inner());
        q.iter().cloned().collect()
    }

    /// The last `n` lines, newline-separated (empty string if there are none).
    pub fn tail(&self, n: usize) -> String {
        let q = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let skip = q.len().saturating_sub(n);
        q.iter().skip(skip).cloned().collect::<Vec<_>>().join("\n")
    }
}

fn pipe_to_log(r: impl Read + Send + 'static, log: Log, label: &'static str) {
    std::thread::spawn(move || {
        let mut r = BufReader::new(r);
        let mut buf = Vec::new();
        loop {
            buf.clear();
            match r.read_until(b'\n', &mut buf) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    let line = String::from_utf8_lossy(&buf);
                    let line = line.trim_end_matches(['\n', '\r']);
                    if !line.trim().is_empty() {
                        log.push(format!("[{label}] {line}"));
                    }
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------------------------------
// Child processes

static PGIDS: Mutex<Vec<i32>> = Mutex::new(Vec::new());

fn registry() -> std::sync::MutexGuard<'static, Vec<i32>> {
    PGIDS.lock().unwrap_or_else(|e| e.into_inner())
}

fn signal_group(pgid: i32, sig: i32) {
    #[cfg(unix)]
    // SAFETY: plain syscall; a negative/zero pgid is never stored.
    unsafe {
        libc::killpg(pgid, sig);
    }
    #[cfg(not(unix))]
    let _ = (pgid, sig);
}

#[cfg(unix)]
const SIGTERM: i32 = libc::SIGTERM;
#[cfg(unix)]
const SIGKILL: i32 = libc::SIGKILL;
#[cfg(not(unix))]
const SIGTERM: i32 = 15;
#[cfg(not(unix))]
const SIGKILL: i32 = 9;

/// Kill every process group we started. For the panic hook, fatal signals and app exit: does not wait
/// for or reap the children. Must not block: uses `try_lock` (the panicking thread may hold the lock).
pub fn kill_all_registered() {
    let mut pgids = Vec::new();
    for _ in 0..20 {
        match PGIDS.try_lock() {
            Ok(g) => {
                pgids = g.clone();
                break;
            }
            Err(std::sync::TryLockError::Poisoned(e)) => {
                pgids = e.into_inner().clone();
                break;
            }
            Err(std::sync::TryLockError::WouldBlock) => {
                std::thread::sleep(Duration::from_millis(5))
            }
        }
    }
    if pgids.is_empty() {
        return;
    }
    for &g in &pgids {
        signal_group(g, SIGTERM);
    }
    std::thread::sleep(Duration::from_millis(300));
    for &g in &pgids {
        signal_group(g, SIGKILL);
    }
}

/// A child process running in its own process group; killed (whole group) on `kill()` or drop.
pub struct Proc {
    pub label: &'static str,
    child: Child,
    pgid: i32,
    status: Option<ExitStatus>,
    killed: bool,
}

/// `PATH` for children. GUI apps on macOS start with a minimal PATH (/usr/bin:/bin:...), so append
/// the usual places for user-installed tools (uv, pixi, ...) that are not on it yet.
fn child_path() -> std::ffi::OsString {
    let cur = std::env::var_os("PATH").unwrap_or_default();
    let mut dirs: Vec<std::path::PathBuf> = std::env::split_paths(&cur).collect();
    let mut extra: Vec<std::path::PathBuf> = Vec::new();
    if let Some(h) = config::home_dir() {
        extra.push(h.join(".local/bin"));
        extra.push(h.join(".cargo/bin"));
        extra.push(h.join(".pixi/bin"));
    }
    extra.push("/opt/homebrew/bin".into());
    extra.push("/usr/local/bin".into());
    for d in extra {
        if !dirs.contains(&d) && d.is_dir() {
            dirs.push(d);
        }
    }
    std::env::join_paths(dirs).unwrap_or(cur)
}

impl Proc {
    pub fn spawn(label: &'static str, mut cmd: Command, log: &Log) -> io::Result<Proc> {
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .env("PATH", child_path());
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }
        // Register under the lock that also covers the spawn, so kill_all_registered() cannot run
        // between fork and registration and miss this child.
        let mut reg = registry();
        let mut child = cmd.spawn()?;
        let pgid = child.id() as i32;
        reg.push(pgid);
        drop(reg);
        if let Some(out) = child.stdout.take() {
            pipe_to_log(out, log.clone(), label);
        }
        if let Some(err) = child.stderr.take() {
            pipe_to_log(err, log.clone(), label);
        }
        Ok(Proc {
            label,
            child,
            pgid,
            status: None,
            killed: false,
        })
    }

    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    /// `Some(status)` once the process has exited.
    pub fn exited(&mut self) -> Option<ExitStatus> {
        if self.status.is_none() {
            self.status = self.child.try_wait().ok().flatten();
        }
        self.status
    }

    /// SIGTERM to the whole group, SIGKILL after `grace`, then reap.
    pub fn kill_with_grace(&mut self, grace: Duration) {
        if self.killed {
            return;
        }
        self.killed = true;
        // Signal the group even if the leader already exited: other members may still run.
        signal_group(self.pgid, SIGTERM);
        let t0 = Instant::now();
        while self.exited().is_none() && t0.elapsed() < grace {
            std::thread::sleep(Duration::from_millis(20));
        }
        signal_group(self.pgid, SIGKILL);
        if self.status.is_none() {
            self.status = self.child.wait().ok();
        }
        registry().retain(|&g| g != self.pgid);
    }

    pub fn kill(&mut self) {
        self.kill_with_grace(Duration::from_secs(2));
    }
}

impl Drop for Proc {
    fn drop(&mut self) {
        self.kill();
    }
}

fn describe_status(s: ExitStatus) -> String {
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(sig) = s.signal() {
            return format!("killed by signal {sig}");
        }
    }
    match s.code() {
        Some(c) => format!("exit status {c}"),
        None => "unknown exit status".into(),
    }
}

// ---------------------------------------------------------------------------------------------------
// Health check

/// Where the health check is sent: `http://host:port/base`.
#[derive(Debug, Clone, PartialEq)]
pub struct Target {
    pub host: String,
    pub port: u16,
    /// Path prefix, always ending in `/`.
    pub base: String,
    /// https cannot be checked with the minimal HTTP client; only a TCP connect is tried.
    pub tls: bool,
}

impl Target {
    pub fn local(port: u16) -> Target {
        Target {
            host: "127.0.0.1".into(),
            port,
            base: "/".into(),
            tls: false,
        }
    }

    pub fn from_url(u: &url::Url) -> Option<Target> {
        let mut base = u.path().to_string();
        if !base.ends_with('/') {
            base.push('/');
        }
        Some(Target {
            host: u.host_str()?.trim_matches(['[', ']']).to_string(),
            port: u.port_or_known_default()?,
            base,
            tls: u.scheme() == "https",
        })
    }

    fn addr(&self) -> io::Result<std::net::SocketAddr> {
        (self.host.as_str(), self.port)
            .to_socket_addrs()?
            .next()
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "host not found"))
    }

    fn host_header(&self) -> String {
        if self.host.contains(':') {
            format!("[{}]:{}", self.host, self.port)
        } else {
            format!("{}:{}", self.host, self.port)
        }
    }
}

impl fmt::Display for Target {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.host_header())
    }
}

/// Status code of `GET path` (HTTP/1.0, no redirects).
pub fn http_status(t: &Target, path: &str, timeout: Duration) -> io::Result<u16> {
    let mut s = TcpStream::connect_timeout(&t.addr()?, timeout)?;
    s.set_read_timeout(Some(timeout))?;
    s.set_write_timeout(Some(timeout))?;
    // one write: a request split over several segments can make simple servers reset the connection
    let req = format!(
        "GET {path} HTTP/1.0\r\nHost: {}\r\nUser-Agent: stemview-desktop\r\nAccept: */*\r\nConnection: close\r\n\r\n",
        t.host_header()
    );
    s.write_all(req.as_bytes())?;
    let mut head = Vec::new();
    let mut buf = [0u8; 256];
    while !head.contains(&b'\n') && head.len() < 1024 {
        let n = s.read(&mut buf)?;
        if n == 0 {
            break;
        }
        head.extend_from_slice(&buf[..n]);
    }
    let line = String::from_utf8_lossy(&head);
    let line = line.lines().next().unwrap_or("");
    let mut parts = line.split_whitespace();
    match (
        parts.next(),
        parts.next().and_then(|c| c.parse::<u16>().ok()),
    ) {
        (Some(v), Some(code)) if v.starts_with("HTTP/") => Ok(code),
        _ if head.is_empty() => Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "connection closed without a response",
        )),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "not an HTTP response: {:?}",
                line.chars().take(60).collect::<String>()
            ),
        )),
    }
}

#[derive(Debug, PartialEq)]
pub enum Probe {
    /// A health endpoint answered 200 (the path that did).
    Healthy(String),
    /// The server answers, but not 200 on any health endpoint (last status and path).
    Answered(u16, String),
    /// No HTTP answer (connection refused / reset, timeout, ...).
    Down(String),
}

/// One health-check attempt: the first of `paths` that answers 200 wins.
pub fn probe(t: &Target, paths: &[&str], timeout: Duration) -> Probe {
    if t.tls {
        return match t
            .addr()
            .and_then(|a| TcpStream::connect_timeout(&a, timeout))
        {
            Ok(_) => Probe::Healthy("(TCP connect only; https is not checked further)".into()),
            Err(e) => Probe::Down(e.to_string()),
        };
    }
    let mut last = Probe::Down("no health paths".into());
    for p in paths {
        let path = format!("{}{}", t.base, p);
        match http_status(t, &path, timeout) {
            Ok(200) => return Probe::Healthy(path),
            Ok(code) => last = Probe::Answered(code, path),
            // A connection-level failure on the first path will repeat on the next one.
            Err(e) => return Probe::Down(e.to_string()),
        }
    }
    last
}

// ---------------------------------------------------------------------------------------------------
// Connect / session

#[derive(Debug, PartialEq)]
pub enum Error {
    Cancelled,
    Failed(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Cancelled => f.write_str("cancelled"),
            Error::Failed(m) => f.write_str(m),
        }
    }
}

/// What `connect` reports to its caller while it runs.
pub struct Ctx<'a> {
    pub cancel: &'a AtomicBool,
    pub log: Log,
    /// Current stage, one line (also appended to the log when it changes).
    pub progress: &'a (dyn Fn(&str) + Sync),
}

impl Ctx<'_> {
    fn stage(&self, msg: &str) {
        self.log.push(format!("› {msg}"));
        (self.progress)(msg);
    }

    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::SeqCst)
    }
}

/// A live connection. Dropping it tears it down (kills the tunnel / local server).
pub struct Session {
    pub name: String,
    /// Server URL to show (always ends in `/`).
    pub url: url::Url,
    pub log: Log,
    procs: Vec<Proc>,
}

impl Session {
    /// `Err(reason)` if a process this connection depends on has exited.
    pub fn check(&mut self) -> Result<(), String> {
        for p in &mut self.procs {
            if let Some(s) = p.exited() {
                let what = match p.label {
                    "ssh" => "the SSH tunnel",
                    "server" => "the local server",
                    other => other,
                };
                return Err(format!("{what} exited ({})", describe_status(s)));
            }
        }
        Ok(())
    }

    pub fn pids(&self) -> Vec<u32> {
        self.procs.iter().map(Proc::pid).collect()
    }

    pub fn close(&mut self) {
        for p in &mut self.procs {
            p.kill();
        }
        self.procs.clear();
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.close();
    }
}

fn failed_with_log(msg: String, log: &Log) -> Error {
    let tail = log.tail(15);
    if tail.is_empty() {
        Error::Failed(msg)
    } else {
        Error::Failed(format!("{msg}\n\n{tail}"))
    }
}

/// Bring up `c` and wait until the server answers. On error or cancellation every process started
/// so far is killed again.
pub fn connect(c: &Connection, ctx: &Ctx) -> Result<Session, Error> {
    match &c.kind {
        Kind::Url { url } => {
            let t = Target::from_url(url)
                .ok_or_else(|| Error::Failed(format!("cannot use url {url}")))?;
            ctx.stage(&format!("Checking {url}"));
            let mut procs = Vec::new();
            wait_healthy(&t, &mut procs, c.timeout, ctx)?;
            let mut url = url.clone();
            if !url.path().ends_with('/') {
                url.set_path(&format!("{}/", url.path()));
            }
            Ok(Session {
                name: c.name.clone(),
                url,
                log: ctx.log.clone(),
                procs,
            })
        }
        Kind::Local { command } => {
            let port = free_port()?;
            let cmdline = config::substitute_port(command, port);
            ctx.stage(&format!("Starting local server on port {port}"));
            ctx.log.push(format!("$ {cmdline}"));
            let mut cmd = Command::new("/bin/sh");
            cmd.arg("-c").arg(&cmdline);
            if let Some(h) = config::home_dir() {
                cmd.current_dir(h);
            }
            let p = Proc::spawn("server", cmd, &ctx.log)
                .map_err(|e| Error::Failed(format!("cannot run /bin/sh: {e}")))?;
            let mut procs = vec![p];
            wait_healthy(&Target::local(port), &mut procs, c.timeout, ctx)?;
            Ok(Session {
                name: c.name.clone(),
                url: local_url(port),
                log: ctx.log.clone(),
                procs,
            })
        }
        Kind::Ssh(s) => {
            if let Some(args) = s.start_args() {
                ctx.stage(&format!("Running the start command on {}", s.host));
                ctx.log.push(format!("$ ssh {}", shell_words(&args)));
                run_start(args, ctx)?;
            }
            let port = free_port()?;
            ctx.stage(&format!(
                "Opening SSH tunnel 127.0.0.1:{port} → {}:{}",
                s.host, s.remote_port
            ));
            let args = s.tunnel_args(port);
            ctx.log.push(format!("$ ssh {}", shell_words(&args)));
            let mut cmd = Command::new("ssh");
            cmd.args(&args);
            let p = Proc::spawn("ssh", cmd, &ctx.log)
                .map_err(|e| Error::Failed(format!("cannot run ssh: {e}")))?;
            let mut procs = vec![p];
            wait_healthy(&Target::local(port), &mut procs, c.timeout, ctx)?;
            Ok(Session {
                name: c.name.clone(),
                url: local_url(port),
                log: ctx.log.clone(),
                procs,
            })
        }
    }
}

fn free_port() -> Result<u16, Error> {
    config::free_port().map_err(|e| Error::Failed(format!("no free local port: {e}")))
}

fn local_url(port: u16) -> url::Url {
    url::Url::parse(&format!("http://127.0.0.1:{port}/")).expect("valid url")
}

/// For display only.
fn shell_words(args: &[String]) -> String {
    args.iter()
        .map(|a| {
            if !a.is_empty()
                && a.chars()
                    .all(|c| c.is_ascii_alphanumeric() || "-_./:=@,+%".contains(c))
            {
                a.clone()
            } else {
                format!("'{}'", a.replace('\'', r"'\''"))
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn run_start(args: Vec<String>, ctx: &Ctx) -> Result<(), Error> {
    let mut cmd = Command::new("ssh");
    cmd.args(&args);
    let mut p = Proc::spawn("start", cmd, &ctx.log)
        .map_err(|e| Error::Failed(format!("cannot run ssh: {e}")))?;
    let t0 = Instant::now();
    loop {
        if ctx.cancelled() {
            return Err(Error::Cancelled);
        }
        if let Some(s) = p.exited() {
            // let the pipe readers catch the last lines
            std::thread::sleep(Duration::from_millis(50));
            return if s.success() {
                ctx.log.push(format!(
                    "[start] finished in {:.1} s",
                    t0.elapsed().as_secs_f64()
                ));
                Ok(())
            } else {
                Err(failed_with_log(
                    format!("The start command failed ({}).", describe_status(s)),
                    &ctx.log,
                ))
            };
        }
        if t0.elapsed() > config::START_TIMEOUT {
            return Err(failed_with_log(
                format!(
                    "The start command did not finish within {} s. It must return: start the \
                     server in the background with its output redirected (nohup ... >log 2>&1 &).",
                    config::START_TIMEOUT.as_secs()
                ),
                &ctx.log,
            ));
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn wait_healthy(t: &Target, procs: &mut [Proc], timeout: Duration, ctx: &Ctx) -> Result<(), Error> {
    let t0 = Instant::now();
    let mut last: String;
    let mut attempt = 0u32;
    loop {
        if ctx.cancelled() {
            return Err(Error::Cancelled);
        }
        for p in procs.iter_mut() {
            if let Some(s) = p.exited() {
                std::thread::sleep(Duration::from_millis(50));
                let what = if p.label == "ssh" {
                    "ssh"
                } else {
                    "The server command"
                };
                return Err(failed_with_log(
                    format!(
                        "{what} exited ({}) before the server answered.",
                        describe_status(s)
                    ),
                    &ctx.log,
                ));
            }
        }
        attempt += 1;
        match probe(t, HEALTH_PATHS, Duration::from_secs(3)) {
            Probe::Healthy(path) => {
                ctx.log.push(format!(
                    "› Server answered GET {path} after {:.1} s",
                    t0.elapsed().as_secs_f64()
                ));
                return Ok(());
            }
            Probe::Answered(code, path) => last = format!("HTTP {code} for {path}"),
            Probe::Down(e) => last = e,
        }
        let el = t0.elapsed();
        if el >= timeout {
            let mut msg = format!(
                "No answer from the server at {t} within {} s (last attempt: {last}).",
                timeout.as_secs_f64().round()
            );
            if ctx
                .log
                .lines()
                .iter()
                .any(|l| l.contains("open failed: connect failed"))
            {
                msg.push_str(
                    " ssh is connected, but nothing listens on the remote port: is `stemview \
                     serve` running there (or add a `start` command)?",
                );
            }
            return Err(failed_with_log(msg, &ctx.log));
        }
        if attempt == 1 || attempt % 3 == 0 {
            (ctx.progress)(&format!(
                "Waiting for {t} to answer … {:.0} s ({last})",
                el.as_secs_f64()
            ));
        }
        std::thread::sleep(POLL_INTERVAL);
    }
}

// ---------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::path::PathBuf;

    /// Tiny HTTP server: answers each request with the status returned by `f(path)`.
    fn serve(f: fn(&str) -> u16) -> u16 {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for s in l.incoming() {
                let Ok(mut s) = s else { continue };
                let mut r = BufReader::new(s.try_clone().unwrap());
                let mut line = String::new();
                let _ = r.read_line(&mut line);
                let path = line.split_whitespace().nth(1).unwrap_or("").to_string();
                // consume the headers before answering
                let mut h = String::new();
                while r.read_line(&mut h).is_ok_and(|n| n > 2) {
                    h.clear();
                }
                let code = f(&path);
                let _ = write!(s, "HTTP/1.1 {code} X\r\nContent-Length: 0\r\n\r\n");
            }
        });
        port
    }

    fn ctx_parts() -> (AtomicBool, Log) {
        (AtomicBool::new(false), Log::default())
    }

    fn nop(_: &str) {}

    fn conn(name: &str, kind: Kind, timeout_s: f64) -> Connection {
        Connection {
            name: name.into(),
            kind,
            timeout: Duration::from_secs_f64(timeout_s),
        }
    }

    fn pid_alive(pid: u32) -> bool {
        unsafe { libc::kill(pid as i32, 0) == 0 }
    }

    fn port_open(port: u16) -> bool {
        TcpStream::connect(("127.0.0.1", port)).is_ok()
    }

    fn have(cmd: &str) -> bool {
        Command::new("/bin/sh")
            .arg("-c")
            .arg(format!("command -v {cmd}"))
            .stdout(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }

    #[test]
    fn log_is_bounded() {
        let l = Log::default();
        for i in 0..(Log::MAX_LINES + 10) {
            l.push(i.to_string());
        }
        let v = l.lines();
        assert_eq!(v.len(), Log::MAX_LINES);
        assert_eq!(v[0], "10");
        assert_eq!(
            l.tail(2),
            format!("{}\n{}", Log::MAX_LINES + 8, Log::MAX_LINES + 9)
        );
    }

    #[test]
    fn target_from_url() {
        let t = Target::from_url(&url::Url::parse("http://127.0.0.1:9123").unwrap()).unwrap();
        assert_eq!(t, Target::local(9123));
        let t = Target::from_url(&url::Url::parse("https://example.org/sv").unwrap()).unwrap();
        assert_eq!((t.port, t.base.as_str(), t.tls), (443, "/sv/", true));
    }

    #[test]
    fn probe_falls_back_to_datasets() {
        // current servers: no /api/v1/info yet
        let port = serve(|p| if p == "/api/datasets/" { 200 } else { 404 });
        let t = Target::local(port);
        assert_eq!(
            http_status(&t, "/api/v1/info", Duration::from_secs(2)).unwrap(),
            404
        );
        assert_eq!(
            probe(&t, HEALTH_PATHS, Duration::from_secs(2)),
            Probe::Healthy("/api/datasets/".into())
        );
        // future servers: v1 answers first
        let port = serve(|p| if p == "/api/v1/info" { 200 } else { 500 });
        assert_eq!(
            probe(&Target::local(port), HEALTH_PATHS, Duration::from_secs(2)),
            Probe::Healthy("/api/v1/info".into())
        );
        // something else on the port
        let port = serve(|_| 404);
        assert_eq!(
            probe(&Target::local(port), HEALTH_PATHS, Duration::from_secs(2)),
            Probe::Answered(404, "/api/datasets/".into())
        );
    }

    #[test]
    fn probe_down_when_nothing_listens() {
        let port = config::free_port().unwrap();
        assert!(matches!(
            probe(&Target::local(port), HEALTH_PATHS, Duration::from_secs(1)),
            Probe::Down(_)
        ));
    }

    #[test]
    fn url_connection() {
        let port = serve(|p| if p == "/sub/api/datasets/" { 200 } else { 404 });
        let (cancel, log) = ctx_parts();
        let ctx = Ctx {
            cancel: &cancel,
            log,
            progress: &nop,
        };
        let u = url::Url::parse(&format!("http://127.0.0.1:{port}/sub")).unwrap();
        let s = connect(&conn("u", Kind::Url { url: u }, 5.0), &ctx).unwrap();
        assert_eq!(s.url.as_str(), format!("http://127.0.0.1:{port}/sub/"));

        // nothing listening: fails after the timeout with a clear message
        let dead = config::free_port().unwrap();
        let u = url::Url::parse(&format!("http://127.0.0.1:{dead}/")).unwrap();
        let t0 = Instant::now();
        let Err(Error::Failed(m)) = connect(&conn("d", Kind::Url { url: u }, 0.7), &ctx) else {
            panic!("expected failure")
        };
        assert!(m.contains("No answer from the server"), "{m}");
        assert!(t0.elapsed() < Duration::from_secs(3));
    }

    /// The real "local" flow against `python3 -m http.server`, serving a directory that contains
    /// `api/datasets/index.html` (so the fallback health path answers 200). The command backgrounds
    /// python under `sh`, so the test also checks that the whole process group is killed.
    #[test]
    fn local_connection_with_python_http_server() {
        if !have("python3") {
            eprintln!("python3 not found, skipped");
            return;
        }
        let dir: PathBuf = std::env::temp_dir().join(format!("svd-http-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("api/datasets")).unwrap();
        std::fs::write(dir.join("api/datasets/index.html"), "[]").unwrap();
        let cmd = format!(
            "python3 -m http.server {{port}} --bind 127.0.0.1 --directory '{}' & wait",
            dir.display()
        );
        let (cancel, log) = ctx_parts();
        let stages = Mutex::new(Vec::<String>::new());
        let progress = |m: &str| stages.lock().unwrap().push(m.to_string());
        let ctx = Ctx {
            cancel: &cancel,
            log: log.clone(),
            progress: &progress,
        };
        let mut s = connect(&conn("py", Kind::Local { command: cmd }, 20.0), &ctx)
            .unwrap_or_else(|e| panic!("{e}\n{}", log.tail(30)));
        let port = s.url.port().unwrap();
        assert_eq!(s.url.as_str(), format!("http://127.0.0.1:{port}/"));
        assert!(s.check().is_ok());
        assert_eq!(
            http_status(
                &Target::local(port),
                "/api/datasets/",
                Duration::from_secs(2)
            )
            .unwrap(),
            200
        );
        assert!(stages.lock().unwrap()[0].starts_with("Starting local server"));
        assert!(log.lines().iter().any(|l| l.contains("GET /api/datasets/")));
        let pid = s.pids()[0];
        drop(s);
        assert!(!pid_alive(pid));
        // python (a child of sh in the same group) is gone too
        let t0 = Instant::now();
        while port_open(port) && t0.elapsed() < Duration::from_secs(3) {
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(!port_open(port), "python http.server still listening");
        assert!(!registry().contains(&(pid as i32)));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn local_command_that_exits_reports_its_output() {
        let (cancel, log) = ctx_parts();
        let ctx = Ctx {
            cancel: &cancel,
            log,
            progress: &nop,
        };
        let c = conn(
            "bad",
            Kind::Local {
                command: "echo boom-{port} >&2; exit 3".into(),
            },
            10.0,
        );
        let t0 = Instant::now();
        let Err(Error::Failed(m)) = connect(&c, &ctx) else {
            panic!("expected failure")
        };
        assert!(m.contains("exit status 3"), "{m}");
        assert!(m.contains("[server] boom-"), "{m}");
        assert!(t0.elapsed() < Duration::from_secs(3));
    }

    #[test]
    fn timeout_and_cancel_kill_the_child() {
        let (cancel, log) = ctx_parts();
        let ctx = Ctx {
            cancel: &cancel,
            log,
            progress: &nop,
        };
        let c = conn(
            "slow",
            Kind::Local {
                command: "sleep 30 # {port}".into(),
            },
            0.8,
        );
        let Err(Error::Failed(m)) = connect(&c, &ctx) else {
            panic!("expected failure")
        };
        assert!(m.contains("No answer"), "{m}");

        let cancel = Arc::new(AtomicBool::new(false));
        let c2 = cancel.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(400));
            c2.store(true, Ordering::SeqCst);
        });
        let ctx = Ctx {
            cancel: &cancel,
            log: Log::default(),
            progress: &nop,
        };
        let c = conn(
            "slow",
            Kind::Local {
                command: "sleep 30 # {port}".into(),
            },
            20.0,
        );
        let t0 = Instant::now();
        assert_eq!(connect(&c, &ctx).err(), Some(Error::Cancelled));
        assert!(t0.elapsed() < Duration::from_secs(4));
    }

    #[test]
    fn ssh_failure_is_reported() {
        if !have("ssh") {
            return;
        }
        // An unresolvable host fails fast, without touching the network beyond DNS.
        let (cancel, log) = ctx_parts();
        let ctx = Ctx {
            cancel: &cancel,
            log,
            progress: &nop,
        };
        let c = conn(
            "nohost",
            Kind::Ssh(config::Ssh {
                host: "nonexistent.invalid".into(),
                remote_port: 9123,
                ssh_args: vec!["-F".into(), "/dev/null".into()],
                start: None,
            }),
            20.0,
        );
        let Err(Error::Failed(m)) = connect(&c, &ctx) else {
            panic!("expected failure")
        };
        assert!(m.contains("ssh exited"), "{m}");
        assert!(m.contains("[ssh]"), "{m}");
    }

    #[test]
    fn shell_words_quotes() {
        let v: Vec<String> = ["-o", "BatchMode=yes", "bash ~/x.sh", "it's"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(shell_words(&v), r"-o BatchMode=yes 'bash ~/x.sh' 'it'\''s'");
    }
}
