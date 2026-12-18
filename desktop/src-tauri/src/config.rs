//! `connections.toml`: location, parsing, validation and the argv/command lines built from it.
//!
//! Plain Rust (no Tauri types), so it is unit-tested with `cargo test`.

use std::fmt;
use std::net::{Ipv4Addr, TcpListener};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Remote port used when an ssh connection does not set `remote_port`.
pub const DEFAULT_REMOTE_PORT: u16 = 9123;
/// Default time allowed for the server to answer the health check.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);
/// Time allowed for the optional remote `start` command of an ssh connection.
pub const START_TIMEOUT: Duration = Duration::from_secs(60);

/// Shown on the Connections page when the config file does not exist yet.
pub const EXAMPLE: &str = r#"[[connection]]
name = "workstation"
type = "ssh"              # ssh | local | url
host = "myalias"          # ~/.ssh/config alias
remote_port = 9123
ssh_args = ["-i", "~/.ssh/key"]   # optional extra ssh args
start = "bash ~/stemview/start_remote.sh 9123"   # optional: run on the remote before tunnelling

[[connection]]
name = "local data"
type = "local"
command = "uv run stemview serve ~/data/configs --port {port}"   # {port} = free local port chosen by the app

[[connection]]
name = "already running"
type = "url"
url = "http://127.0.0.1:9123/"
"#;

/// Written by "Create template". Only the `url` entry is active; the others are commented out.
pub const TEMPLATE: &str = r#"# stemview desktop connections.
#
# One [[connection]] table per server. The desktop app lists them on its Connections page; picking one
# opens an SSH tunnel / starts a server as needed and then shows the server's own web UI.
# The file is re-read every time the Connections page is shown, so edit it and press "Reload".
#
# Common keys:
#   name     = "..."   label on the Connections page (must be unique)
#   type     = "ssh" | "local" | "url"
#   timeout  = 30      optional: seconds to wait for the server to answer (default 30)
#
# type = "ssh": tunnel to a stemview server on another machine, using the system `ssh`
# (so ~/.ssh/config, keys, ssh-agent and ProxyJump all apply). The app runs, in this order:
#   1. optional: ssh <ssh_args> <host> <start>          (e.g. start the server if it is not running;
#      the command must return, so background the server and redirect its output)
#   2. ssh -N -L <free local port>:127.0.0.1:<remote_port> <ssh_args> <host>
# ssh runs with BatchMode=yes: authentication must work without a password prompt (key / agent).
#
# [[connection]]
# name = "workstation"
# type = "ssh"
# host = "myalias"                                   # host or ~/.ssh/config alias
# remote_port = 9123                                 # port of `stemview serve` on the remote (default 9123)
# ssh_args = ["-i", "~/.ssh/id_ed25519"]             # optional extra ssh arguments
# start = "bash ~/stemview/start_remote.sh 9123"     # optional; {remote_port} is replaced by remote_port

# type = "local": start a server on this machine. The command runs via `sh -c`; {port} is replaced by a
# free local port chosen by the app. The server is stopped when you disconnect or quit the app.
#
# [[connection]]
# name = "local data"
# type = "local"
# command = "uv run stemview serve ~/data/configs --port {port}"
# timeout = 120                                      # first start (numba compilation) can be slow

# type = "url": a server that is already reachable, e.g. through a tunnel you opened yourself
# (ssh -L 9123:127.0.0.1:9123 server).

[[connection]]
name = "localhost:9123 (tunnel opened by hand)"
type = "url"
url = "http://127.0.0.1:9123/"
"#;

/// Location of `connections.toml`: `$XDG_CONFIG_HOME/stemview/connections.toml`, falling back to
/// `~/.config/stemview/connections.toml` (on macOS too, not `~/Library`).
pub fn config_path() -> PathBuf {
    config_path_from(
        std::env::var_os("XDG_CONFIG_HOME").map(PathBuf::from),
        home_dir(),
    )
}

fn config_path_from(xdg: Option<PathBuf>, home: Option<PathBuf>) -> PathBuf {
    // The XDG spec says relative values must be ignored.
    let base = match xdg {
        Some(p) if p.is_absolute() => p,
        _ => home.unwrap_or_else(|| PathBuf::from(".")).join(".config"),
    };
    base.join("stemview").join("connections.toml")
}

pub fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .map(PathBuf::from)
}

/// Expand a leading `~` or `~/` to the home directory (`~user` is left alone).
pub fn expand_tilde(s: &str) -> String {
    match home_dir() {
        Some(h) => expand_tilde_with(s, &h),
        None => s.to_string(),
    }
}

pub fn expand_tilde_with(s: &str, home: &Path) -> String {
    let home = home.to_string_lossy();
    let home = home.trim_end_matches('/');
    if s == "~" {
        home.to_string()
    } else if let Some(rest) = s.strip_prefix("~/") {
        format!("{home}/{rest}")
    } else {
        s.to_string()
    }
}

/// Replace every `{port}` in a `local` command.
pub fn substitute_port(command: &str, port: u16) -> String {
    command.replace("{port}", &port.to_string())
}

/// A free TCP port on 127.0.0.1, chosen by the OS (bind to port 0). The listener is closed again, so
/// there is a short window in which another program could take it; ssh's `ExitOnForwardFailure` and
/// the health check turn that into a clear error.
pub fn free_port() -> std::io::Result<u16> {
    let l = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
    Ok(l.local_addr()?.port())
}

#[derive(Debug, Clone, PartialEq)]
pub struct Ssh {
    pub host: String,
    pub remote_port: u16,
    pub ssh_args: Vec<String>,
    pub start: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Kind {
    Ssh(Ssh),
    Local { command: String },
    Url { url: url::Url },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Connection {
    pub name: String,
    pub kind: Kind,
    pub timeout: Duration,
}

impl Connection {
    pub fn type_name(&self) -> &'static str {
        match self.kind {
            Kind::Ssh(_) => "ssh",
            Kind::Local { .. } => "local",
            Kind::Url { .. } => "url",
        }
    }

    /// One-line description for the Connections page.
    pub fn summary(&self) -> String {
        match &self.kind {
            Kind::Ssh(s) => {
                let mut t = format!("{} → 127.0.0.1:{}", s.host, s.remote_port);
                if s.start.is_some() {
                    t.push_str(" (runs start command)");
                }
                t
            }
            Kind::Local { command } => command.clone(),
            Kind::Url { url } => url.to_string(),
        }
    }
}

/// Options that make the tunnel fail fast and clearly instead of hanging:
/// no password prompts, exit if the port forward cannot be set up, detect dead links.
/// `ControlPath=none`: never multiplex the tunnel over an existing ControlMaster. Through a master the
/// forward would be registered in the master process and would outlive our ssh process, so tearing
/// the connection down would not free the port. It also keeps the tunnel from becoming a master that
/// other ssh sessions then depend on.
#[rustfmt::skip]
const TUNNEL_OPTS: &[&str] = &[
    "-o", "BatchMode=yes",
    "-o", "ExitOnForwardFailure=yes",
    "-o", "ServerAliveInterval=30",
    "-o", "ServerAliveCountMax=3",
    "-o", "ConnectTimeout=15",
    "-o", "ControlMaster=no",
    "-o", "ControlPath=none",
];

/// For the one-shot `start` command an existing ControlMaster may be used, but never created
/// (a persisting master would keep our output pipes open).
#[rustfmt::skip]
const START_OPTS: &[&str] = &[
    "-o", "BatchMode=yes",
    "-o", "ConnectTimeout=15",
    "-o", "ControlMaster=no",
];

impl Ssh {
    fn user_args(&self) -> impl Iterator<Item = String> + '_ {
        self.ssh_args.iter().map(|a| expand_tilde(a))
    }

    /// argv (without the leading `ssh`) of the tunnel process.
    pub fn tunnel_args(&self, local_port: u16) -> Vec<String> {
        let mut v: Vec<String> = vec!["-N".into()];
        v.extend(TUNNEL_OPTS.iter().map(|s| s.to_string()));
        v.push("-L".into());
        v.push(format!("{local_port}:127.0.0.1:{}", self.remote_port));
        v.extend(self.user_args());
        v.push("--".into());
        v.push(self.host.clone());
        v
    }

    /// argv (without the leading `ssh`) of the optional start command.
    pub fn start_args(&self) -> Option<Vec<String>> {
        let start = self.start.as_ref()?;
        let mut v: Vec<String> = START_OPTS.iter().map(|s| s.to_string()).collect();
        v.extend(self.user_args());
        v.push("--".into());
        v.push(self.host.clone());
        // ssh hands the command to the remote shell as one string.
        v.push(start.replace("{remote_port}", &self.remote_port.to_string()));
        Some(v)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ConfigError(pub String);

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ConfigError {}

/// Read and parse the config. `Ok(None)` if the file does not exist.
pub fn load(path: &Path) -> Result<Option<Vec<Connection>>, ConfigError> {
    match std::fs::read_to_string(path) {
        Ok(text) => parse(&text)
            .map(Some)
            .map_err(|e| ConfigError(format!("{}: {}", path.display(), e.0))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(ConfigError(format!("{}: cannot read: {e}", path.display()))),
    }
}

/// Create the commented template. Never overwrites: returns `false` if the file already exists.
pub fn write_template(path: &Path) -> std::io::Result<bool> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    match std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
    {
        Ok(mut f) => {
            use std::io::Write;
            f.write_all(TEMPLATE.as_bytes())?;
            Ok(true)
        }
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(false),
        Err(e) => Err(e),
    }
}

const COMMON_KEYS: &[&str] = &["name", "type", "timeout"];
const SSH_KEYS: &[&str] = &["host", "remote_port", "ssh_args", "start"];
const LOCAL_KEYS: &[&str] = &["command"];
const URL_KEYS: &[&str] = &["url"];

/// Parse the text of `connections.toml`. Strict: unknown keys and wrong types are errors, so typos are
/// reported instead of silently ignored.
pub fn parse(text: &str) -> Result<Vec<Connection>, ConfigError> {
    let doc: toml::Table = text
        .parse()
        .map_err(|e: toml::de::Error| ConfigError(format!("invalid TOML: {}", e.message())))?;
    for key in doc.keys() {
        if key != "connection" {
            return Err(ConfigError(format!(
                "unknown top-level key '{key}' (expected [[connection]] tables)"
            )));
        }
    }
    let list = match doc.get("connection") {
        None => return Ok(Vec::new()),
        Some(toml::Value::Array(a)) => a,
        Some(_) => {
            return Err(ConfigError(
                "'connection' must be an array of tables ([[connection]])".into(),
            ))
        }
    };
    let mut out: Vec<Connection> = Vec::new();
    for (i, item) in list.iter().enumerate() {
        let t = item
            .as_table()
            .ok_or_else(|| ConfigError(format!("[[connection]] #{}: not a table", i + 1)))?;
        let c = parse_one(t).map_err(|m| {
            let label = match t.get("name").and_then(|v| v.as_str()) {
                Some(n) => format!("[[connection]] #{} ('{n}')", i + 1),
                None => format!("[[connection]] #{}", i + 1),
            };
            ConfigError(format!("{label}: {m}"))
        })?;
        if out.iter().any(|o| o.name == c.name) {
            return Err(ConfigError(format!(
                "[[connection]] #{}: duplicate name '{}'",
                i + 1,
                c.name
            )));
        }
        out.push(c);
    }
    Ok(out)
}

fn get_str<'a>(t: &'a toml::Table, key: &str) -> Result<Option<&'a str>, String> {
    match t.get(key) {
        None => Ok(None),
        Some(toml::Value::String(s)) => Ok(Some(s.as_str())),
        Some(_) => Err(format!("'{key}' must be a string")),
    }
}

fn req_str<'a>(t: &'a toml::Table, key: &str) -> Result<&'a str, String> {
    match get_str(t, key)? {
        Some(s) if !s.trim().is_empty() => Ok(s),
        _ => Err(format!("missing '{key}'")),
    }
}

fn parse_one(t: &toml::Table) -> Result<Connection, String> {
    let name = req_str(t, "name")?.trim().to_string();
    let typ = req_str(t, "type")?;
    let allowed: &[&str] = match typ {
        "ssh" => SSH_KEYS,
        "local" => LOCAL_KEYS,
        "url" => URL_KEYS,
        other => {
            return Err(format!(
                "unknown type '{other}' (expected ssh, local or url)"
            ))
        }
    };
    for key in t.keys() {
        if !COMMON_KEYS.contains(&key.as_str()) && !allowed.contains(&key.as_str()) {
            return Err(format!("unknown key '{key}' for type '{typ}'"));
        }
    }
    let timeout = match t.get("timeout") {
        None => DEFAULT_TIMEOUT,
        Some(v) => {
            let secs = match v {
                toml::Value::Integer(i) => *i as f64,
                toml::Value::Float(f) => *f,
                _ => return Err("'timeout' must be a number of seconds".into()),
            };
            if !(secs > 0.0 && secs <= 3600.0) {
                return Err("'timeout' must be between 0 and 3600 seconds".into());
            }
            Duration::from_secs_f64(secs)
        }
    };
    let kind = match typ {
        "ssh" => {
            let host = req_str(t, "host")?.trim().to_string();
            if host.starts_with('-') {
                return Err("'host' must not start with '-'".into());
            }
            let remote_port = match t.get("remote_port") {
                None => DEFAULT_REMOTE_PORT,
                Some(toml::Value::Integer(p)) if (1..=65535).contains(p) => *p as u16,
                Some(_) => return Err("'remote_port' must be a port number (1-65535)".into()),
            };
            let ssh_args = match t.get("ssh_args") {
                None => Vec::new(),
                Some(toml::Value::Array(a)) => a
                    .iter()
                    .map(|v| v.as_str().map(str::to_string))
                    .collect::<Option<Vec<_>>>()
                    .ok_or("'ssh_args' must be a list of strings")?,
                Some(_) => return Err("'ssh_args' must be a list of strings".into()),
            };
            let start = get_str(t, "start")?
                .filter(|s| !s.trim().is_empty())
                .map(str::to_string);
            Kind::Ssh(Ssh {
                host,
                remote_port,
                ssh_args,
                start,
            })
        }
        "local" => {
            let command = req_str(t, "command")?.to_string();
            if !command.contains("{port}") {
                return Err(
                    "'command' must contain {port} (the free local port chosen by the app)".into(),
                );
            }
            Kind::Local { command }
        }
        _ => {
            let raw = req_str(t, "url")?.trim();
            let url = url::Url::parse(raw).map_err(|e| format!("invalid url '{raw}': {e}"))?;
            if url.scheme() != "http" && url.scheme() != "https" {
                return Err(format!(
                    "url must start with http:// or https:// (got '{raw}')"
                ));
            }
            if url.host_str().is_none() {
                return Err(format!("url has no host: '{raw}'"));
            }
            Kind::Url { url }
        }
    };
    Ok(Connection {
        name,
        kind,
        timeout,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn err(text: &str) -> String {
        parse(text).unwrap_err().0
    }

    #[test]
    fn example_and_template_parse() {
        let ex = parse(EXAMPLE).unwrap();
        assert_eq!(ex.len(), 3);
        assert_eq!(
            ex[0],
            Connection {
                name: "workstation".into(),
                kind: Kind::Ssh(Ssh {
                    host: "myalias".into(),
                    remote_port: 9123,
                    ssh_args: vec!["-i".into(), "~/.ssh/key".into()],
                    start: Some("bash ~/stemview/start_remote.sh 9123".into()),
                }),
                timeout: DEFAULT_TIMEOUT,
            }
        );
        assert_eq!(ex[1].type_name(), "local");
        assert_eq!(ex[2].summary(), "http://127.0.0.1:9123/");

        let tpl = parse(TEMPLATE).unwrap();
        assert_eq!(tpl.len(), 1);
        assert_eq!(tpl[0].type_name(), "url");
        // every commented-out example in the template must be valid once uncommented
        let mut uncommented = String::new();
        let mut in_block = false;
        for line in TEMPLATE.lines() {
            in_block = line == "# [[connection]]" || (in_block && line.starts_with("# "));
            if in_block {
                uncommented.push_str(&line[2..]);
                uncommented.push('\n');
            }
        }
        let all = parse(&uncommented).unwrap();
        assert_eq!(all.len(), 2, "{uncommented}");
        assert_eq!(all[1].timeout, Duration::from_secs(120));
    }

    #[test]
    fn empty_file_is_no_connections() {
        assert_eq!(parse("").unwrap(), vec![]);
        assert_eq!(parse("# nothing\n").unwrap(), vec![]);
    }

    #[test]
    fn defaults_and_timeout() {
        let c = parse(
            "[[connection]]\nname='a'\ntype='ssh'\nhost='h'\n\
             [[connection]]\nname='b'\ntype='url'\nurl='http://localhost:1/'\ntimeout=2.5\n",
        )
        .unwrap();
        match &c[0].kind {
            Kind::Ssh(s) => {
                assert_eq!(s.remote_port, DEFAULT_REMOTE_PORT);
                assert!(s.ssh_args.is_empty());
                assert_eq!(s.start, None);
            }
            k => panic!("{k:?}"),
        }
        assert_eq!(c[0].timeout, DEFAULT_TIMEOUT);
        assert_eq!(c[1].timeout, Duration::from_millis(2500));
    }

    #[test]
    fn validation_errors() {
        assert!(err("[[connection]]\ntype='url'\nurl='http://x/'").contains("missing 'name'"));
        assert!(err("[[connection]]\nname='a'\ntype='sftp'").contains("unknown type 'sftp'"));
        assert!(err("[[connection]]\nname='a'\ntype='ssh'").contains("missing 'host'"));
        assert!(
            err("[[connection]]\nname='a'\ntype='ssh'\nhost='h'\nremote_prot=1")
                .contains("unknown key 'remote_prot'")
        );
        assert!(
            err("[[connection]]\nname='a'\ntype='ssh'\nhost='h'\nremote_port=70000")
                .contains("remote_port")
        );
        assert!(
            err("[[connection]]\nname='a'\ntype='ssh'\nhost='h'\nssh_args='-v'")
                .contains("list of strings")
        );
        assert!(
            err("[[connection]]\nname='a'\ntype='ssh'\nhost='-oProxyCommand=x'")
                .contains("must not start with '-'")
        );
        assert!(
            err("[[connection]]\nname='a'\ntype='local'\ncommand='serve --port 1'")
                .contains("{port}")
        );
        assert!(err("[[connection]]\nname='a'\ntype='url'\nurl='ftp://x/'").contains("http://"));
        assert!(
            err("[[connection]]\nname='a'\ntype='url'\nurl='not a url'").contains("invalid url")
        );
        assert!(
            err("[[connection]]\nname='a'\ntype='url'\nurl='http://x/'\ntimeout=0")
                .contains("timeout")
        );
        assert!(
            err("[[connection]]\nname='a'\ntype='url'\nurl='http://x/'\n\
                     [[connection]]\nname='a'\ntype='url'\nurl='http://y/'")
            .contains("duplicate name 'a'")
        );
        assert!(err("connection = 1").contains("array of tables"));
        assert!(err("[[connections]]\nname='a'").contains("unknown top-level key 'connections'"));
        assert!(err("[[connection]\n").contains("invalid TOML"));
        // the entry is identified by its name in the message
        assert!(
            err("[[connection]]\nname='box'\ntype='ssh'").starts_with("[[connection]] #1 ('box')")
        );
    }

    #[test]
    fn port_substitution() {
        assert_eq!(
            substitute_port("stemview serve c.toml --port {port} # {port}", 5001),
            "stemview serve c.toml --port 5001 # 5001"
        );
        assert_eq!(substitute_port("no placeholder", 1), "no placeholder");
    }

    #[test]
    fn tilde_expansion() {
        let h = Path::new("/home/u");
        assert_eq!(expand_tilde_with("~/.ssh/key", h), "/home/u/.ssh/key");
        assert_eq!(expand_tilde_with("~", h), "/home/u");
        assert_eq!(expand_tilde_with("~other/x", h), "~other/x");
        assert_eq!(expand_tilde_with("/abs/~/x", h), "/abs/~/x");
        assert_eq!(expand_tilde_with("-i", h), "-i");
        assert_eq!(expand_tilde_with("~/x", Path::new("/home/u/")), "/home/u/x");
    }

    #[test]
    fn config_location() {
        let home = Some(PathBuf::from("/home/u"));
        assert_eq!(
            config_path_from(None, home.clone()),
            PathBuf::from("/home/u/.config/stemview/connections.toml")
        );
        assert_eq!(
            config_path_from(Some("/xdg".into()), home.clone()),
            PathBuf::from("/xdg/stemview/connections.toml")
        );
        // relative XDG_CONFIG_HOME is ignored (XDG base directory spec)
        assert_eq!(
            config_path_from(Some("rel".into()), home),
            PathBuf::from("/home/u/.config/stemview/connections.toml")
        );
    }

    #[test]
    fn ssh_argv() {
        let home = home_dir().unwrap();
        let s = Ssh {
            host: "box".into(),
            remote_port: 9123,
            ssh_args: vec![
                "-i".into(),
                "~/.ssh/k".into(),
                "-o".into(),
                "IdentitiesOnly=yes".into(),
            ],
            start: Some("bash ~/start.sh {remote_port}".into()),
        };
        let key = format!("{}/.ssh/k", home.to_string_lossy().trim_end_matches('/'));
        let t = s.tunnel_args(40001);
        assert_eq!(t[0], "-N");
        let l = t.iter().position(|a| a == "-L").unwrap();
        assert_eq!(t[l + 1], "40001:127.0.0.1:9123");
        for opt in [
            "BatchMode=yes",
            "ExitOnForwardFailure=yes",
            "ServerAliveInterval=30",
            "ControlPath=none",
        ] {
            let i = t
                .iter()
                .position(|a| a == opt)
                .unwrap_or_else(|| panic!("{opt} missing"));
            assert_eq!(t[i - 1], "-o");
        }
        // our options come first (ssh uses the first value it sees), user args next, host last
        let user = t.iter().position(|a| *a == key).unwrap();
        assert!(user > l);
        assert_eq!(&t[t.len() - 2..], ["--", "box"]);
        assert!(!t.iter().any(|a| a.contains('~')));

        let st = s.start_args().unwrap();
        assert_eq!(&st[st.len() - 3..], ["--", "box", "bash ~/start.sh 9123"]);
        assert!(st.contains(&"BatchMode=yes".to_string()));
        assert!(st.contains(&key));
        assert!(!st.contains(&"ControlPath=none".to_string()));

        let no_start = Ssh { start: None, ..s };
        assert_eq!(no_start.start_args(), None);
    }

    #[test]
    fn free_ports_are_bindable_and_distinct_enough() {
        let a = free_port().unwrap();
        assert!(a >= 1024);
        // the port is really free: we can bind it again
        let l = TcpListener::bind((Ipv4Addr::LOCALHOST, a)).unwrap();
        // while it is held, the OS hands out another one
        let b = free_port().unwrap();
        assert_ne!(a, b);
        drop(l);
    }

    #[test]
    fn template_is_never_overwritten() {
        let dir = std::env::temp_dir().join(format!("svd-tpl-{}", std::process::id()));
        let p = dir.join("sub").join("connections.toml");
        let _ = std::fs::remove_dir_all(&dir);
        assert!(load(&p).unwrap().is_none());
        assert!(write_template(&p).unwrap());
        std::fs::write(&p, "# mine\n").unwrap();
        assert!(!write_template(&p).unwrap());
        assert_eq!(std::fs::read_to_string(&p).unwrap(), "# mine\n");
        assert_eq!(load(&p).unwrap(), Some(vec![]));
        std::fs::write(&p, "[[connection]]\nname=1\n").unwrap();
        assert!(load(&p).unwrap_err().0.contains("connections.toml"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
