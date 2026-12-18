// Prevents an additional console window on Windows in release builds.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{mpsc, Mutex};
use std::time::Duration;

use stemview_desktop_lib::{config, session};

const USAGE: &str = "\
stemview-desktop: desktop shell for the stemview 4D-STEM viewer

usage:
  stemview-desktop [--config FILE]                 open the window (Connections page)
  stemview-desktop [--config FILE] --list          print the configured connections
  stemview-desktop [--config FILE] --connect NAME  headless: bring connection NAME up, print the server
                                                   URL on stdout once it answers, keep it up until
                                                   stdin is closed or Enter / Ctrl-C is pressed
  stemview-desktop --help | --version

The config defaults to $XDG_CONFIG_HOME/stemview/connections.toml (~/.config/stemview/connections.toml).
";

fn main() {
    let mut args = std::env::args().skip(1);
    let mut config_path: Option<PathBuf> = None;
    let mut connect: Option<String> = None;
    let mut list = false;
    while let Some(a) = args.next() {
        match a.as_str() {
            "-h" | "--help" => {
                print!("{USAGE}");
                return;
            }
            "-V" | "--version" => {
                println!("stemview-desktop {}", env!("CARGO_PKG_VERSION"));
                return;
            }
            "--config" => {
                config_path = Some(
                    args.next()
                        .unwrap_or_else(|| die("--config needs a FILE"))
                        .into(),
                )
            }
            "--connect" => {
                connect = Some(args.next().unwrap_or_else(|| die("--connect needs a NAME")))
            }
            "--list" => list = true,
            // macOS may pass a process serial number when launched from Finder
            s if s.starts_with("-psn_") => {}
            other => die(&format!("unknown argument '{other}' (see --help)")),
        }
    }
    let path = config_path
        .map(|p| PathBuf::from(config::expand_tilde(&p.to_string_lossy())))
        .unwrap_or_else(config::config_path);

    if list {
        std::process::exit(list_connections(&path));
    }
    if let Some(name) = connect {
        std::process::exit(headless(&path, &name));
    }
    stemview_desktop_lib::run(path);
}

fn die(msg: &str) -> ! {
    eprintln!("stemview-desktop: {msg}");
    std::process::exit(2);
}

fn load(path: &std::path::Path) -> Result<Vec<config::Connection>, String> {
    match config::load(path) {
        Ok(Some(c)) => Ok(c),
        Ok(None) => Err(format!(
            "{} does not exist (open the app to create a template)",
            path.display()
        )),
        Err(e) => Err(e.0),
    }
}

fn list_connections(path: &std::path::Path) -> i32 {
    match load(path) {
        Ok(list) => {
            println!("# {}", path.display());
            for c in list {
                println!("{:<24} {:<6} {}", c.name, c.type_name(), c.summary());
            }
            0
        }
        Err(e) => {
            eprintln!("stemview-desktop: {e}");
            1
        }
    }
}

/// `--connect NAME`: the GUI's connect logic without a window.
fn headless(path: &std::path::Path, name: &str) -> i32 {
    stemview_desktop_lib::install_emergency_teardown();
    let conn = match load(path).and_then(|l| {
        l.into_iter()
            .find(|c| c.name == name)
            .ok_or_else(|| format!("no connection named '{name}' in {}", path.display()))
    }) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("stemview-desktop: {e}");
            return 1;
        }
    };

    let cancel = AtomicBool::new(false);
    let log = session::Log::default();
    let last = Mutex::new(String::new());
    let progress = |m: &str| {
        let mut l = last.lock().unwrap();
        if *l != m {
            eprintln!("… {m}");
            *l = m.to_string();
        }
    };
    let ctx = session::Ctx {
        cancel: &cancel,
        log: log.clone(),
        progress: &progress,
    };
    let mut s = match session::connect(&conn, &ctx) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("stemview-desktop: connection '{name}' failed: {e}");
            return 1;
        }
    };
    println!("{}", s.url);
    let _ = std::io::stdout().flush();
    eprintln!(
        "connected (child pids {:?}); press Enter, close stdin or Ctrl-C to disconnect",
        s.pids()
    );

    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut line = String::new();
        let _ = std::io::stdin().read_line(&mut line);
        let _ = tx.send(());
    });
    let code = loop {
        if rx.recv_timeout(Duration::from_millis(500)).is_ok() {
            break 0;
        }
        if let Err(why) = s.check() {
            eprintln!("stemview-desktop: connection lost: {why}\n{}", log.tail(10));
            break 1;
        }
    };
    let pids = s.pids();
    s.close();
    eprintln!("disconnected (stopped {pids:?})");
    code
}
