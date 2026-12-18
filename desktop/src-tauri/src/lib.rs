//! stemview desktop: a connection manager plus one or more windows on one connection.
//!
//! The main window first shows the bundled Connections page (`ui/`). Connecting brings up an SSH
//! tunnel / local server ([`session`]), waits until the server answers, then navigates the window to
//! the server's own frontend at `http://127.0.0.1:<port>/`. A server page can open more windows on the
//! same server with `window.open` ([`windows`]); they all share the connection. Only the bundled page
//! may call the commands below (see `capabilities/connections.json`); server pages have no Tauri API
//! access. Downloads that a server page starts (image / data exports) go through a native save dialog
//! ([`downloads`]).

pub mod config;
pub mod downloads;
pub mod session;
pub mod windows;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use serde::Serialize;
use tauri::menu::{Menu, MenuItem, MenuItemBuilder, SubmenuBuilder};
use tauri::webview::{DownloadEvent, NewWindowResponse};
use tauri::{
    AppHandle, Manager, RunEvent, State, Url, WebviewUrl, WebviewWindow, WebviewWindowBuilder,
    WindowEvent, Wry,
};

pub(crate) const WINDOW: &str = windows::MAIN;
const TITLE: &str = windows::APP_TITLE;

/// URL of the bundled Connections page, set once in `setup`.
static HOME: std::sync::OnceLock<Url> = std::sync::OnceLock::new();

/// Number of the next extra window (`server-<n>`); labels are never reused.
static NEXT_WINDOW: AtomicU64 = AtomicU64::new(1);

/// Where the bundled page is served from: Tauri's custom protocol (`http://tauri.localhost` on
/// Windows), or under `tauri dev` the CLI's dev server for `ui/` (`build.devUrl`).
fn init_home(app: &tauri::App) -> Url {
    #[cfg(dev)]
    if let Some(u) = app.config().build.dev_url.as_ref() {
        return u.join("index.html").unwrap_or_else(|_| u.clone());
    }
    let _ = app;
    let s = if cfg!(windows) {
        "http://tauri.localhost/index.html"
    } else {
        "tauri://localhost/index.html"
    };
    Url::parse(s).expect("valid url")
}

fn home_url() -> Url {
    HOME.get().cloned().expect("home URL is set in setup")
}

fn is_home(u: &Url) -> bool {
    u.scheme() == "tauri"
        || (u.scheme() == "http" && u.host_str() == Some("tauri.localhost"))
        || HOME.get().is_some_and(|h| h.origin() == u.origin())
}

fn log_window(msg: &str) {
    eprintln!("stemview-desktop: window: {msg}");
}

// ---------------------------------------------------------------------------------------------------
// State

#[derive(Serialize, Clone)]
struct Status {
    /// idle | connecting | connected | failed
    state: &'static str,
    name: Option<String>,
    url: Option<String>,
    stage: String,
    error: Option<String>,
    log: Vec<String>,
}

impl Status {
    fn idle() -> Status {
        Status {
            state: "idle",
            name: None,
            url: None,
            stage: String::new(),
            error: None,
            log: Vec::new(),
        }
    }
}

struct Inner {
    status: Status,
    log: Option<session::Log>,
    session: Option<session::Session>,
    cancel: Option<Arc<AtomicBool>>,
    /// Bumped on every connect / disconnect, so stale connect tasks and watchers can tell.
    generation: u64,
}

struct MenuHandles {
    new_window: MenuItem<Wry>,
    open_browser: MenuItem<Wry>,
    reload: MenuItem<Wry>,
    /// macOS "Window" menu; made NSApp's windows menu once the menu bar is installed.
    #[cfg(target_os = "macos")]
    window_menu: tauri::menu::Submenu<Wry>,
}

/// The connected server, as the window handlers see it.
#[derive(Clone)]
struct Connected {
    /// e.g. `http://127.0.0.1:50123`; windows may navigate within it
    origin: String,
    /// the server's start page
    url: Url,
    /// connection name, for window titles
    name: String,
}

impl Connected {
    fn new(url: &Url, name: &str) -> Connected {
        Connected {
            origin: url.origin().ascii_serialization(),
            url: url.clone(),
            name: name.to_string(),
        }
    }
}

pub struct Shared {
    config_path: PathBuf,
    inner: Mutex<Inner>,
    /// The connected server. Separate small lock, read on the main thread by the navigation,
    /// new-window, download and title handlers of every window.
    connected: Mutex<Option<Connected>>,
    menu: Mutex<Option<MenuHandles>>,
    downloads: downloads::Downloads,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Shared {
    fn new(config_path: PathBuf) -> Shared {
        Shared {
            config_path,
            inner: Mutex::new(Inner {
                status: Status::idle(),
                log: None,
                session: None,
                cancel: None,
                generation: 0,
            }),
            connected: Mutex::new(None),
            menu: Mutex::new(None),
            downloads: downloads::Downloads::default(),
        }
    }

    /// Cancel a pending connect and detach the current session (dropping it kills its processes).
    fn detach(g: &mut Inner) -> Option<session::Session> {
        g.generation += 1;
        if let Some(c) = g.cancel.take() {
            c.store(true, Ordering::SeqCst);
        }
        g.session.take()
    }

    /// Tear down whatever is there and go idle. Returns the old session for the caller to drop.
    fn reset(&self) -> Option<session::Session> {
        let mut g = lock(&self.inner);
        let old = Self::detach(&mut g);
        g.status = Status::idle();
        g.log = None;
        old
    }

    /// Start a new connection attempt: its generation, cancel flag, log, and the replaced session.
    fn begin(&self, name: &str) -> (u64, Arc<AtomicBool>, session::Log, Option<session::Session>) {
        let mut g = lock(&self.inner);
        let old = Self::detach(&mut g);
        let cancel = Arc::new(AtomicBool::new(false));
        let log = session::Log::default();
        g.cancel = Some(cancel.clone());
        g.log = Some(log.clone());
        g.status = Status {
            state: "connecting",
            name: Some(name.to_string()),
            stage: "Starting".into(),
            ..Status::idle()
        };
        (g.generation, cancel, log, old)
    }

    fn set_stage(&self, gen: u64, stage: &str) {
        let mut g = lock(&self.inner);
        if g.generation == gen {
            g.status.stage = stage.to_string();
        }
    }

    /// Store a session that came up. Hands it back if the attempt was superseded meanwhile.
    fn finish_ok(&self, gen: u64, s: session::Session) -> Option<session::Session> {
        let mut g = lock(&self.inner);
        if g.generation != gen {
            return Some(s);
        }
        g.cancel = None;
        g.status.state = "connected";
        g.status.url = Some(s.url.to_string());
        g.status.stage = "Connected".into();
        g.session = Some(s);
        None
    }

    fn finish_err(&self, gen: u64, error: Option<String>) {
        let mut g = lock(&self.inner);
        if g.generation != gen {
            return;
        }
        g.cancel = None;
        match error {
            Some(e) => {
                g.status.state = "failed";
                g.status.error = Some(e);
            }
            None => g.status = Status::idle(),
        }
    }

    fn status(&self) -> Status {
        let g = lock(&self.inner);
        let mut s = g.status.clone();
        if let Some(l) = &g.log {
            s.log = l.lines();
        }
        s
    }

    #[cfg(debug_assertions)]
    fn current_url(&self) -> Option<Url> {
        lock(&self.inner).session.as_ref().map(|s| s.url.clone())
    }

    fn connected(&self) -> Option<Connected> {
        lock(&self.connected).clone()
    }

    fn set_connected_ui(&self, c: Option<Connected>) {
        let on = c.is_some();
        *lock(&self.connected) = c;
        // Clone the handles out of the lock: set_enabled may wait for the main thread, which may be
        // about to take this lock itself (menu event → go_home).
        let items = lock(&self.menu).as_ref().map(|m| {
            [
                m.new_window.clone(),
                m.open_browser.clone(),
                m.reload.clone(),
            ]
        });
        for item in items.into_iter().flatten() {
            let _ = item.set_enabled(on);
        }
    }

    /// Where a window may go: the bundled page (main window only), the connected server's origin, and
    /// `about:` / `blob:` / `data:`.
    fn navigation_allowed(&self, u: &Url, main_window: bool) -> bool {
        if main_window && is_home(u) {
            return true;
        }
        if matches!(u.scheme(), "about" | "blob" | "data") {
            return true;
        }
        lock(&self.connected)
            .as_ref()
            .is_some_and(|c| windows::same_origin(u, &c.origin))
    }

    fn on_download(&self, webview: &tauri::Webview<Wry>, event: DownloadEvent<'_>) -> bool {
        let origin = lock(&self.connected).as_ref().map(|c| c.origin.clone());
        self.downloads.on_event(webview, origin.as_deref(), event)
    }

    /// The page title changed: a server window shows `<page title> — <connection name>`. The
    /// Connections page (and a page that is just being left) keep the window title.
    fn on_page_title(&self, w: &WebviewWindow, title: &str) {
        let Some(c) = self.connected() else { return };
        if !w.url().is_ok_and(|u| windows::same_origin(&u, &c.origin)) {
            return;
        }
        let _ = w.set_title(&windows::compose_title(title, &c.name));
    }
}

/// Kill `s` off the calling thread (SIGTERM, then SIGKILL after a grace period).
fn drop_in_background(s: Option<session::Session>) {
    if let Some(s) = s {
        std::thread::spawn(move || drop(s));
    }
}

/// Open a URL or file with the system's default handler (`open` on macOS, `xdg-open` elsewhere).
fn open_external(target: &str, text_editor: bool) -> std::io::Result<()> {
    #[cfg(debug_assertions)]
    if !text_editor && selftest::intercept_external(target) {
        return Ok(());
    }
    #[cfg(target_os = "macos")]
    let mut cmd = {
        let mut c = std::process::Command::new("open");
        if text_editor {
            c.arg("-t");
        }
        c
    };
    #[cfg(not(target_os = "macos"))]
    let mut cmd = {
        let _ = text_editor;
        std::process::Command::new("xdg-open")
    };
    let mut child = cmd
        .arg(target)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()?;
    std::thread::spawn(move || child.wait());
    Ok(())
}

fn open_link(u: &Url) {
    if matches!(u.scheme(), "http" | "https" | "mailto") {
        let _ = open_external(u.as_str(), false);
    }
}

/// Show the Connections page in the main window (opening it again if it was closed) and close the
/// other windows.
fn go_home(app: &AppHandle, shared: &Shared) {
    shared.set_connected_ui(None);
    match app.get_webview_window(WINDOW) {
        Some(w) => {
            let _ = w.set_title(TITLE);
            let _ = w.navigate(home_url());
        }
        None => {
            if let Err(e) = create_main_window(app) {
                log_window(&format!("cannot open the main window again: {e}"));
            }
        }
    }
    // Only now: closing the last window would quit the app.
    close_extra_windows(app);
}

/// Menu "Connections…": tear down the current connection, close the extra windows and show the
/// Connections page in the main window.
fn back_to_connections(app: &AppHandle, shared: &Shared) {
    let old = shared.reset();
    go_home(app, shared);
    if let Some(w) = app.get_webview_window(WINDOW) {
        let _ = w.unminimize();
        let _ = w.set_focus();
    }
    drop_in_background(old);
}

/// Poll the session's processes; if the tunnel / server dies, go back to the Connections page,
/// which then shows why.
fn spawn_watcher(app: AppHandle, shared: Arc<Shared>, gen: u64) {
    std::thread::spawn(move || loop {
        std::thread::sleep(std::time::Duration::from_secs(1));
        let lost = {
            let mut g = lock(&shared.inner);
            if g.generation != gen {
                return;
            }
            let Some(s) = g.session.as_mut() else { return };
            let Err(why) = s.check() else { continue };
            let s = g.session.take();
            g.generation += 1;
            g.status.state = "failed";
            g.status.error = Some(format!("Connection lost: {why}."));
            s
        };
        go_home(&app, &shared);
        drop_in_background(lost);
        return;
    });
}

// ---------------------------------------------------------------------------------------------------
// Windows

/// A window with the handlers every window gets: navigation only within the connected server (and, for
/// the main window, the bundled page), other links to the system browser, `window.open` through
/// [`on_new_window`], downloads through [`downloads`], the window title from the page title.
fn window_builder<'a>(
    app: &'a AppHandle,
    label: &str,
    url: WebviewUrl,
) -> WebviewWindowBuilder<'a, Wry, AppHandle> {
    let shared = app.state::<Arc<Shared>>().inner().clone();
    let main_window = label == WINDOW;
    let (nav, dl, title) = (shared.clone(), shared.clone(), shared);
    let handle = app.clone();
    let opener = label.to_string();
    let b = WebviewWindowBuilder::new(app, label, url)
        .min_inner_size(720.0, 480.0)
        .on_navigation(move |u| {
            if nav.navigation_allowed(u, main_window) {
                return true;
            }
            open_link(u); // links to other sites go to the system browser
            false
        })
        .on_new_window(move |u, _| {
            on_new_window(&handle, &opener, u);
            NewWindowResponse::Deny
        })
        // <a download> exports of the server page: save dialog (see downloads.rs)
        .on_download(move |webview, event| dl.on_download(&webview, event))
        .on_document_title_changed(move |w, t| {
            title.on_page_title(&w, &t);
            #[cfg(debug_assertions)]
            selftest::on_title(&w, &t);
        });
    #[cfg(debug_assertions)]
    let b = b.on_page_load(|w, p| selftest::on_page_load(&w, &p));
    b
}

/// The main window, on the Connections page. The only window the capability grants commands to.
fn create_main_window(app: &AppHandle) -> tauri::Result<WebviewWindow> {
    window_builder(app, WINDOW, WebviewUrl::App("index.html".into()))
        .title(TITLE)
        .inner_size(1440.0, 900.0)
        .build()
}

/// `window.open` / `target="_blank"` from any window. Runs inside WebKit's delegate call on the main
/// thread; WebKit itself never opens a window (the caller answers Deny). A page of the connected server
/// asking for a URL of that server gets a new app window; other web URLs go to the system browser.
fn on_new_window(app: &AppHandle, opener: &str, target: Url) {
    let shared = app.state::<Arc<Shared>>().inner().clone();
    let server = shared.connected().map(|c| c.origin);
    let page = app.get_webview_window(opener).and_then(|w| w.url().ok());
    match windows::new_window_action(page.as_ref(), server.as_deref(), &target) {
        windows::NewWindow::App => {
            let (handle, opener) = (app.clone(), opener.to_string());
            // On the next turn of the event loop, not inside WebKit's callback.
            let posted = app.run_on_main_thread(move || {
                if let Err(e) = open_server_window(&handle, Some(&opener), target.clone()) {
                    log_window(&format!("not opened: {target}: {e}"));
                }
            });
            if let Err(e) = posted {
                log_window(&format!("not opened: {e}"));
            }
        }
        windows::NewWindow::Browser => open_link(&target),
        windows::NewWindow::Ignore => {
            let mut s = target.to_string();
            if let Some((i, _)) = s.char_indices().nth(80) {
                s.truncate(i);
                s.push('…');
            }
            log_window(&format!("ignored a request to open {s}"));
        }
    }
}

/// Open an extra window `server-<n>` on `url`, which must belong to the connected server. It gets the
/// size of `source` (the window that asked, else the focused one), cascaded from it.
fn open_server_window(
    app: &AppHandle,
    source: Option<&str>,
    url: Url,
) -> Result<WebviewWindow, String> {
    let shared = app.state::<Arc<Shared>>().inner().clone();
    let Some(conn) = shared.connected() else {
        return Err("not connected".into());
    };
    if !windows::same_origin(&url, &conn.origin) {
        return Err(format!("not on the connected server {}", conn.origin));
    }
    let open = app.webview_windows();
    if open.len() >= windows::MAX_WINDOWS {
        return Err(format!(
            "{} windows are open, the most this app allows",
            open.len()
        ));
    }
    let label = windows::server_label(NEXT_WINDOW.fetch_add(1, Ordering::SeqCst));
    let builder = window_builder(app, &label, WebviewUrl::External(url.clone()))
        .title(windows::compose_title("", &conn.name));
    let src = source
        .and_then(|l| open.get(l).cloned())
        .or_else(|| focused_window(app));
    let builder = match src.and_then(|s| cascade_geometry(&s, &open)) {
        Some(((x, y), (w, h))) => builder.inner_size(w, h).position(x, y),
        None => builder.inner_size(1440.0, 900.0),
    };
    let w = builder.build().map_err(|e| e.to_string())?;
    log_window(&format!("opened {label}: {url}"));
    Ok(w)
}

/// Position and inner size (logical pixels) for a window cascaded from `src`, see [`windows::cascade`].
type Geometry = ((f64, f64), (f64, f64));

fn cascade_geometry(
    src: &WebviewWindow,
    open: &std::collections::HashMap<String, WebviewWindow>,
) -> Option<Geometry> {
    let scale = src.scale_factor().ok()?;
    let inner = src.inner_size().ok()?.to_logical::<f64>(scale);
    let outer = src.outer_size().ok()?.to_logical::<f64>(scale);
    let pos = src.outer_position().ok()?.to_logical::<f64>(scale);
    let area = src.current_monitor().ok().flatten().map(|m| {
        let a = m.work_area();
        let p = a.position.to_logical::<f64>(m.scale_factor());
        let z = a.size.to_logical::<f64>(m.scale_factor());
        windows::Frame {
            x: p.x,
            y: p.y,
            w: z.width,
            h: z.height,
        }
    });
    let taken: Vec<(f64, f64)> = open
        .values()
        .filter_map(|w| {
            let p = w
                .outer_position()
                .ok()?
                .to_logical::<f64>(w.scale_factor().ok()?);
            Some((p.x, p.y))
        })
        .collect();
    let from = windows::Frame {
        x: pos.x,
        y: pos.y,
        w: outer.width,
        h: outer.height,
    };
    let f = windows::cascade(from, area, &taken);
    // the frame may have been cut: the content area by as much
    let size = (
        inner.width - (outer.width - f.w),
        inner.height - (outer.height - f.h),
    );
    Some(((f.x, f.y), size))
}

/// The window the menu acts on: the focused one, else the main window, else the oldest other one.
pub(crate) fn focused_window(app: &AppHandle) -> Option<WebviewWindow> {
    let open = app.webview_windows();
    if let Some(w) = open.values().find(|w| w.is_focused().unwrap_or(false)) {
        return Some(w.clone());
    }
    if let Some(w) = open.get(WINDOW) {
        return Some(w.clone());
    }
    open.into_iter()
        .min_by_key(|(l, _)| (l.len(), l.clone()))
        .map(|(_, w)| w)
}

/// Close every window except the main one.
fn close_extra_windows(app: &AppHandle) {
    for (label, w) in app.webview_windows() {
        if label != WINDOW {
            let _ = w.close();
        }
    }
}

/// Menu "New Window": a copy of `source` (its URL with the hash, i.e. the same dataset and view).
fn duplicate_window(app: &AppHandle, source: Option<&WebviewWindow>) {
    let Some(conn) = app.state::<Arc<Shared>>().connected() else {
        return;
    };
    let current = source.and_then(|w| w.url().ok());
    let url = windows::page_or_root(current.as_ref(), &conn.origin, &conn.url);
    if let Err(e) = open_server_window(app, source.map(|w| w.label()), url) {
        log_window(&format!("New Window: {e}"));
    }
}

// ---------------------------------------------------------------------------------------------------
// Commands (callable from the bundled Connections page only)

#[derive(Serialize)]
struct ConnInfo {
    name: String,
    #[serde(rename = "type")]
    kind: &'static str,
    summary: String,
}

#[derive(Serialize)]
struct ListResult {
    path: String,
    exists: bool,
    connections: Vec<ConnInfo>,
    error: Option<String>,
    example: &'static str,
}

#[tauri::command]
fn list_connections(state: State<'_, Arc<Shared>>) -> ListResult {
    let path = state.config_path.clone();
    let (exists, connections, error) = match config::load(&path) {
        Ok(None) => (false, Vec::new(), None),
        Ok(Some(list)) => (
            true,
            list.iter()
                .map(|c| ConnInfo {
                    name: c.name.clone(),
                    kind: c.type_name(),
                    summary: c.summary(),
                })
                .collect(),
            None,
        ),
        Err(e) => (path.exists(), Vec::new(), Some(e.0)),
    };
    ListResult {
        path: path.display().to_string(),
        exists,
        connections,
        error,
        example: config::EXAMPLE,
    }
}

/// Create the commented template (never overwrites). Returns its path.
#[tauri::command]
fn create_template(state: State<'_, Arc<Shared>>) -> Result<String, String> {
    let p = &state.config_path;
    config::write_template(p).map_err(|e| format!("cannot write {}: {e}", p.display()))?;
    Ok(p.display().to_string())
}

/// Open the config file in the default text editor (creating the template first if needed).
#[tauri::command]
fn open_config(state: State<'_, Arc<Shared>>) -> Result<(), String> {
    let p = &state.config_path;
    config::write_template(p).map_err(|e| format!("cannot write {}: {e}", p.display()))?;
    open_external(&p.display().to_string(), true).map_err(|e| format!("cannot open editor: {e}"))
}

#[tauri::command]
fn status(state: State<'_, Arc<Shared>>) -> Status {
    state.status()
}

/// Bring up connection `name`; on success the window navigates to the server. Resolves with the
/// server URL, rejects with a message that includes the tail of the ssh / server output.
#[tauri::command]
async fn connect(
    app: AppHandle,
    state: State<'_, Arc<Shared>>,
    name: String,
) -> Result<String, String> {
    let shared = state.inner().clone();
    let conn = config::load(&shared.config_path)
        .map_err(|e| e.0)?
        .ok_or_else(|| format!("{} does not exist", shared.config_path.display()))?
        .into_iter()
        .find(|c| c.name == name)
        .ok_or_else(|| format!("no connection named '{name}' (config changed?)"))?;

    let (gen, cancel, log, old) = shared.begin(&conn.name);
    shared.set_connected_ui(None);
    close_extra_windows(&app);
    drop_in_background(old);

    let sh = shared.clone();
    let result = tauri::async_runtime::spawn_blocking(move || {
        let progress = |m: &str| sh.set_stage(gen, m);
        let ctx = session::Ctx {
            cancel: &cancel,
            log,
            progress: &progress,
        };
        session::connect(&conn, &ctx)
    })
    .await
    .map_err(|e| e.to_string())?;

    match result {
        Ok(s) => {
            let url = s.url.clone();
            let connected = Connected::new(&url, &s.name);
            let title = windows::compose_title("", &s.name);
            if let Some(stale) = shared.finish_ok(gen, s) {
                drop_in_background(Some(stale));
                return Err("cancelled".into());
            }
            shared.set_connected_ui(Some(connected));
            if let Some(w) = app.get_webview_window(WINDOW) {
                let _ = w.set_title(&title);
                w.navigate(url.clone()).map_err(|e| e.to_string())?;
            }
            spawn_watcher(app, shared, gen);
            Ok(url.to_string())
        }
        Err(session::Error::Cancelled) => {
            shared.finish_err(gen, None);
            Err("cancelled".into())
        }
        Err(session::Error::Failed(m)) => {
            shared.finish_err(gen, Some(m.clone()));
            Err(m)
        }
    }
}

/// Cancel a pending connect / close the current connection (and the extra windows on it).
#[tauri::command]
fn disconnect(app: AppHandle, state: State<'_, Arc<Shared>>) {
    let old = state.reset();
    state.set_connected_ui(None);
    close_extra_windows(&app);
    drop_in_background(old);
}

// ---------------------------------------------------------------------------------------------------
// Menu

fn build_menu(app: &AppHandle) -> tauri::Result<(Menu<Wry>, MenuHandles)> {
    let new_window = MenuItemBuilder::with_id("new_window", "New Window")
        .accelerator("CmdOrCtrl+N")
        .enabled(false)
        .build(app)?;
    let connections = MenuItemBuilder::with_id("connections", "Connections…")
        .accelerator("CmdOrCtrl+Shift+K")
        .build(app)?;
    let open_browser = MenuItemBuilder::with_id("open_browser", "Open in Browser")
        .accelerator("CmdOrCtrl+Shift+O")
        .enabled(false)
        .build(app)?;
    let reload = MenuItemBuilder::with_id("reload", "Reload")
        .accelerator("CmdOrCtrl+R")
        .enabled(false)
        .build(app)?;

    let conn_menu = SubmenuBuilder::new(app, "Connection")
        .item(&new_window)
        .item(&connections)
        .item(&open_browser)
        .item(&reload)
        .separator();
    #[cfg(target_os = "macos")]
    let conn_menu = conn_menu.close_window();
    #[cfg(not(target_os = "macos"))]
    let conn_menu = conn_menu.quit();
    let conn_menu = conn_menu.build()?;

    let edit = SubmenuBuilder::new(app, "Edit");
    #[cfg(target_os = "macos")]
    let edit = edit.undo().redo().separator();
    let edit = edit.cut().copy().paste().select_all().build()?;

    let menu = Menu::new(app)?;
    #[cfg(target_os = "macos")]
    {
        let about = tauri::menu::AboutMetadata {
            name: Some(TITLE.into()),
            version: Some(app.package_info().version.to_string()),
            comments: Some("Desktop shell for the stemview 4D-STEM viewer".into()),
            ..Default::default()
        };
        let app_menu = SubmenuBuilder::new(app, TITLE)
            .about(Some(about))
            .separator()
            .services()
            .separator()
            .hide()
            .hide_others()
            .show_all()
            .separator()
            .quit()
            .build()?;
        menu.append(&app_menu)?;
    }
    menu.append(&conn_menu)?;
    menu.append(&edit)?;
    #[cfg(target_os = "macos")]
    let window_menu = {
        let view = SubmenuBuilder::new(app, "View").fullscreen().build()?;
        let window = SubmenuBuilder::new(app, "Window")
            .minimize()
            .maximize()
            .separator()
            .close_window()
            .build()?;
        menu.append(&view)?;
        menu.append(&window)?;
        window
    };
    Ok((
        menu,
        MenuHandles {
            new_window,
            open_browser,
            reload,
            #[cfg(target_os = "macos")]
            window_menu,
        },
    ))
}

/// Menu actions. "New Window", "Open in Browser" and "Reload" act on the focused window.
fn on_menu(app: &AppHandle, id: &str) {
    let shared = app.state::<Arc<Shared>>().inner().clone();
    match id {
        "connections" => back_to_connections(app, &shared),
        "new_window" => duplicate_window(app, focused_window(app).as_ref()),
        "open_browser" => {
            if let Some(c) = shared.connected() {
                let current = focused_window(app).and_then(|w| w.url().ok());
                let u = windows::page_or_root(current.as_ref(), &c.origin, &c.url);
                let _ = open_external(u.as_str(), false);
            }
        }
        "reload" => {
            if let Some(w) = focused_window(app) {
                let _ = w.reload();
            }
        }
        _ => {}
    }
}

// ---------------------------------------------------------------------------------------------------
// App

/// Kill all children on fatal signals (Ctrl-C in a terminal, `kill`, logout) and on panics. Signals also
/// remove the staging directory of unfinished downloads.
/// SIGKILL cannot be caught: children then survive (see README).
pub fn install_emergency_teardown() {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        session::kill_all_registered();
        prev(info);
    }));
    #[cfg(unix)]
    {
        use signal_hook::consts::{SIGHUP, SIGINT, SIGTERM};
        if let Ok(mut signals) = signal_hook::iterator::Signals::new([SIGINT, SIGTERM, SIGHUP]) {
            std::thread::spawn(move || {
                if let Some(sig) = signals.forever().next() {
                    session::kill_all_registered();
                    downloads::cleanup();
                    std::process::exit(128 + sig);
                }
            });
        }
    }
}

/// Run the GUI. Does not return.
pub fn run(config_path: PathBuf) {
    install_emergency_teardown();
    let shared = Arc::new(Shared::new(config_path));
    let setup_shared = shared.clone();

    let app = tauri::Builder::default()
        .manage(shared.clone())
        .invoke_handler(tauri::generate_handler![
            list_connections,
            create_template,
            open_config,
            status,
            connect,
            disconnect
        ])
        .on_menu_event(|app, ev| on_menu(app, ev.id().as_ref()))
        .setup(move |app| {
            let _ = HOME.set(init_home(app));
            let (menu, handles) = build_menu(app.handle())?;
            app.set_menu(menu)?;
            // After set_menu: installing the menu bar replaces NSApp's main menu, and with it a windows
            // menu set earlier. macOS then lists every open window (title) in the Window menu.
            #[cfg(target_os = "macos")]
            handles.window_menu.set_as_windows_menu_for_nsapp()?;
            *lock(&setup_shared.menu) = Some(handles);
            #[cfg(debug_assertions)]
            selftest::start(app.handle().clone(), setup_shared.clone());
            create_main_window(app.handle())?;
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building the stemview desktop app");

    app.run(move |_app, event| match event {
        // Tauri drops the download events of a closed window: give up its unfinished downloads.
        RunEvent::WindowEvent {
            label,
            event: WindowEvent::Destroyed,
            ..
        } => shared.downloads.forget_window(&label),
        // Cmd-Q, last window closed, app.exit(): stop tunnels and local servers.
        RunEvent::Exit => {
            drop(shared.reset());
            session::kill_all_registered();
            downloads::cleanup();
        }
        _ => {}
    });
}

// ---------------------------------------------------------------------------------------------------
// Debug-only GUI self-test. STEMVIEW_DESKTOP_SELFTEST=<connection name> drives the real windows: it
// clicks the connection on the Connections page, checks that the bundled page can call the commands and
// the server page cannot, opens a second window with window.open (URL, title, no IPC), checks that a
// cross-origin window.open stays out of the app, duplicates a window ("New Window"), goes back via
// "Connections…" (the extra windows must close) and exits. Results are printed to stderr as
// `SELFTEST ...` lines; a failed check prints `SELFTEST FAIL ...` and exits with status 1.
//
// STEMVIEW_DESKTOP_SELFTEST_END=close|reopen|lost|exit|stay ends differently:
// - close: close the main window (the connection and the other windows stay), then the others (the app
//   quits);
// - reopen: close the main window, then "Connections…" (opens it again);
// - lost: close the main window, then kill the local server / tunnel (the main window comes back with
//   the reason; needs a local or ssh connection);
// - exit: quit; stay: stay connected.
//
// STEMVIEW_DESKTOP_SELFTEST_DOWNLOADS=<dir> also starts downloads from the Connections page, the main
// window and the second window and answers the save dialog itself (saves into <dir>, cancels names with
// "cancel"). =dialog starts one download and shows the real dialog; =dialog-close shows the real dialog
// on the second window and closes that window (the file must go to Downloads: set HOME to a scratch
// directory). Not compiled into release builds.

#[cfg(debug_assertions)]
mod selftest {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::mpsc;
    use std::sync::OnceLock;
    use std::time::{Duration, Instant};
    use tauri::webview::{PageLoadEvent, PageLoadPayload};

    /// What the window handlers report to the driver thread.
    enum Ev {
        Load(String, Url),
        Title(String, String),
    }

    static EVENTS: OnceLock<mpsc::Sender<Ev>> = OnceLock::new();
    /// URLs that would have gone to the system browser.
    static EXTERNAL: Mutex<Vec<String>> = Mutex::new(Vec::new());
    /// Set when the page has started all test downloads.
    static DOWNLOADS_STARTED: AtomicBool = AtomicBool::new(false);

    fn active() -> bool {
        EVENTS.get().is_some()
    }

    fn send(ev: Ev) {
        if let Some(tx) = EVENTS.get() {
            let _ = tx.send(ev);
        }
    }

    /// While the self-test runs, nothing is opened in the system browser; the URL is recorded.
    pub fn intercept_external(target: &str) -> bool {
        if !active() {
            return false;
        }
        eprintln!("SELFTEST browser would open {target}");
        lock(&EXTERNAL).push(target.to_string());
        true
    }

    pub fn on_page_load(w: &WebviewWindow, p: &PageLoadPayload<'_>) {
        if !active() || p.event() != PageLoadEvent::Finished {
            return;
        }
        eprintln!("SELFTEST page loaded: {} {}", w.label(), p.url());
        send(Ev::Load(w.label().to_string(), p.url().clone()));
    }

    pub fn on_title(w: &WebviewWindow, title: &str) {
        if !active() {
            return;
        }
        if title.starts_with("SELFTEST") {
            eprintln!("{title} [{}]", w.label());
        }
        if title.starts_with("SELFTEST downloads started") {
            DOWNLOADS_STARTED.store(true, Ordering::SeqCst);
        } else if title.starts_with("SELFTEST FAIL") {
            fail(title);
        }
        send(Ev::Title(w.label().to_string(), title.to_string()));
    }

    fn fail(msg: &str) -> ! {
        eprintln!("SELFTEST FAIL {msg}");
        session::kill_all_registered();
        downloads::cleanup();
        std::process::exit(1);
    }

    fn check(ok: bool, what: &str) {
        if ok {
            eprintln!("SELFTEST ok: {what}");
        } else {
            fail(what);
        }
    }

    /// Events not yet consumed: a wait takes the first one that matches and keeps the others.
    struct Inbox {
        rx: mpsc::Receiver<Ev>,
        backlog: VecDeque<Ev>,
    }

    impl Inbox {
        fn wait<T>(&mut self, what: &str, secs: u64, pick: impl Fn(&Ev) -> Option<T>) -> T {
            self.try_wait(Duration::from_secs(secs), pick)
                .unwrap_or_else(|| fail(&format!("timeout waiting for {what}")))
        }

        /// The first event `pick` accepts within `timeout` (backlog first), or None.
        fn try_wait<T>(&mut self, timeout: Duration, pick: impl Fn(&Ev) -> Option<T>) -> Option<T> {
            if let Some(i) = self.backlog.iter().position(|e| pick(e).is_some()) {
                let e = self.backlog.remove(i).expect("index from position");
                return pick(&e);
            }
            let deadline = Instant::now() + timeout;
            loop {
                let left = deadline.saturating_duration_since(Instant::now());
                match self.rx.recv_timeout(left) {
                    Ok(e) => match pick(&e) {
                        Some(t) => return Some(t),
                        None => self.backlog.push_back(e),
                    },
                    Err(_) => return None,
                }
            }
        }

        /// The newest page title of window `label` received so far (taking every title event of it from
        /// the backlog and the channel), or None.
        fn last_title(&mut self, label: &str) -> Option<String> {
            while let Ok(e) = self.rx.try_recv() {
                self.backlog.push_back(e);
            }
            let mut last = None;
            self.backlog.retain(|e| match e {
                Ev::Title(l, t) if l == label => {
                    last = Some(t.clone());
                    false
                }
                _ => true,
            });
            last
        }

        fn load(
            &mut self,
            what: &str,
            secs: u64,
            pred: impl Fn(&str, &Url) -> bool,
        ) -> (String, Url) {
            self.wait(what, secs, |e| match e {
                Ev::Load(l, u) if pred(l, u) => Some((l.clone(), u.clone())),
                _ => None,
            })
        }

        fn title(&mut self, what: &str, label: &str, prefix: &str) -> String {
            self.wait(what, 30, |e| match e {
                Ev::Title(l, t) if l == label && t.starts_with(prefix) => Some(t.clone()),
                _ => None,
            })
        }
    }

    const PROBE_REMOTE: &str = r#"(async () => {
      const out = { has_TAURI: typeof window.__TAURI__ !== 'undefined',
                    has_INTERNALS: typeof window.__TAURI_INTERNALS__ !== 'undefined' };
      const tryCmd = async (cmd, args) => {
        try { await window.__TAURI_INTERNALS__.invoke(cmd, args || {}); return 'ALLOWED'; }
        catch (e) { return 'denied: ' + String(e).slice(0, 100); }
      };
      if (out.has_INTERNALS) {
        out.list_connections = await tryCmd('list_connections');
        out.status = await tryCmd('status');
        out.disconnect = await tryCmd('disconnect');
        out.event_listen = await tryCmd('plugin:event|listen', { event: 'x', target: { kind: 'Any' }, handler: 0 });
      }
      document.title = 'SELFTEST remote ' + JSON.stringify(out);
    })();"#;

    /// The probe result of a server page: no `window.__TAURI__`, every call refused.
    fn check_no_ipc(probe: &str, label: &str) {
        check(
            probe.contains(r#""has_TAURI":false"#) && !probe.contains("ALLOWED"),
            &format!("no Tauri API in {label}"),
        );
    }

    /// `<a download>` click, as the web client does it.
    const SAVE_JS: &str = r#"const save = (href, name) => { const a = document.createElement('a');
        a.href = href; a.download = name; document.body.appendChild(a); a.click(); a.remove(); };"#;

    /// On the Connections page: must be refused.
    fn probe_home_download() -> String {
        format!("{SAVE_JS} save(URL.createObjectURL(new Blob(['home'])), 'from-home.txt');")
    }

    /// On the server page: a 20 MB blob, a data: URL with a hostile name, one to cancel, the first
    /// name again (replaces the file), and a same-origin http: URL, which must be refused. With
    /// `all == false` only the first.
    fn probe_downloads(all: bool) -> String {
        format!(
            r#"(async () => {{
          {SAVE_JS}
          const sleep = ms => new Promise(r => setTimeout(r, ms));
          const big = new Uint8Array(20 * 1024 * 1024);
          for (let i = 0; i < big.length; i += 4096) big[i] = (i >> 12) & 255;
          big.set([137, 80, 78, 71, 13, 10, 26, 10]);
          save(URL.createObjectURL(new Blob([big], {{ type: 'image/png' }})), 'scan1_exx.png');
          if ({all}) {{
            await sleep(700);
            save('data:application/octet-stream;base64,' + btoa('\x93NUMPY selftest'),
                 '../../etc/evil\u0007\u202e.npy');
            await sleep(700);
            save(URL.createObjectURL(new Blob(['cancel me'])), 'selftest-cancel.npy');
            await sleep(700);
            save(URL.createObjectURL(new Blob(['second version'], {{ type: 'image/png' }})), 'scan1_exx.png');
            await sleep(700);
            save('/api/v1/info', 'info.json');
            await sleep(700);
          }}
          document.title = 'SELFTEST downloads started';
        }})();"#
        )
    }

    fn probe_home(name: &str) -> String {
        format!(
            r#"(async () => {{
          let r;
          try {{ const l = await window.__TAURI_INTERNALS__.invoke('list_connections');
                 r = 'list_connections ok, ' + l.connections.length + ' connection(s)'; }}
          catch (e) {{ r = 'list_connections FAILED: ' + e; }}
          document.title = 'SELFTEST home ' + r;
          for (let i = 0; i < 50; i++) {{
            const b = [...document.querySelectorAll('[data-name]')].find(x => x.dataset.name === {name});
            if (b) {{ b.click(); return; }}
            await new Promise(res => setTimeout(res, 100));
          }}
          document.title = 'SELFTEST FAIL no button for the connection';
        }})();"#,
            name = js(name)
        )
    }

    fn js(s: &str) -> String {
        serde_json::to_string(s).expect("a string serialises")
    }

    fn labels(app: &AppHandle) -> Vec<String> {
        let mut l: Vec<String> = app.webview_windows().into_keys().collect();
        l.sort();
        l
    }

    fn window(app: &AppHandle, label: &str) -> WebviewWindow {
        app.get_webview_window(label)
            .unwrap_or_else(|| fail(&format!("no window {label}")))
    }

    fn sleep_ms(ms: u64) {
        std::thread::sleep(Duration::from_millis(ms));
    }

    pub fn start(app: AppHandle, shared: Arc<Shared>) {
        let Ok(name) = std::env::var("STEMVIEW_DESKTOP_SELFTEST") else {
            return;
        };
        let (tx, rx) = mpsc::channel();
        let _ = EVENTS.set(tx);
        eprintln!("SELFTEST connecting to {name:?}");
        std::thread::spawn(|| {
            std::thread::sleep(Duration::from_secs(120));
            eprintln!("SELFTEST FAIL timeout");
            session::kill_all_registered();
            std::process::exit(2);
        });
        let inbox = Inbox {
            rx,
            backlog: VecDeque::new(),
        };
        std::thread::spawn(move || run(&app, &shared, &name, inbox));
    }

    fn run(app: &AppHandle, shared: &Shared, name: &str, mut inbox: Inbox) {
        let downloads = std::env::var("STEMVIEW_DESKTOP_SELFTEST_DOWNLOADS").ok();

        // Connections page: the commands work; click the connection
        inbox.load("the Connections page", 30, |l, u| l == WINDOW && is_home(u));
        let main = window(app, WINDOW);
        if downloads.is_some() {
            let _ = main.eval(probe_home_download());
        }
        let _ = main.eval(probe_home(name));
        inbox.title("the Connections page probe", WINDOW, "SELFTEST home");

        // server page in the main window: no IPC
        inbox.load("the server page", 110, |l, u| l == WINDOW && !is_home(u));
        let st = shared.status();
        eprintln!("SELFTEST status state={} url={:?}", st.state, st.url);
        let _ = main.eval(PROBE_REMOTE);
        let probe = inbox.title("the server page probe", WINDOW, "SELFTEST remote");
        check_no_ipc(&probe, WINDOW);
        let pids = lock(&shared.inner)
            .session
            .as_ref()
            .map(|s| s.pids())
            .unwrap_or_default();
        eprintln!("SELFTEST session pids {pids:?}");

        match downloads.as_deref() {
            None | Some("dialog-close") => {}
            Some(mode) => test_downloads(&main, shared, mode == "dialog"),
        }
        test_windows(app, shared, &mut inbox, downloads.as_deref());
        end(app, shared, &mut inbox);
    }

    /// Start the test downloads in the main window and wait until they are handled. With the real
    /// dialog, also check that the main thread keeps running while the dialog is open.
    fn test_downloads(w: &WebviewWindow, shared: &Shared, dialog: bool) {
        let done = shared.downloads.done.clone();
        let base = done.load(Ordering::SeqCst);
        let _ = w.eval(probe_downloads(!dialog));
        let expected = if dialog { 1 } else { 4 };
        let t0 = Instant::now();
        let mut alive_probe = dialog;
        let finished = || {
            DOWNLOADS_STARTED.load(Ordering::SeqCst)
                && done.load(Ordering::SeqCst) >= base + expected
        };
        while !finished() && t0.elapsed().as_secs() < 100 {
            sleep_ms(100);
            if alive_probe && t0.elapsed().as_secs() >= 4 {
                alive_probe = false;
                let _ =
                    w.eval("document.title = 'SELFTEST main thread alive, page title set by eval'");
            }
        }
        eprintln!(
            "SELFTEST downloads handled: {} of {expected}",
            done.load(Ordering::SeqCst) - base
        );
        sleep_ms(500);
    }

    /// A second window via window.open: URL, title, no IPC; cross-origin window.open; "New Window";
    /// a download from the second window.
    fn test_windows(app: &AppHandle, shared: &Shared, inbox: &mut Inbox, downloads: Option<&str>) {
        let main = window(app, WINDOW);
        let conn = shared.connected().unwrap_or_else(|| fail("not connected"));
        let want = conn.url.join("/#ds=selftest&k=mrad").expect("a valid URL");

        // window.open of a server URL from the server page: an app window on it
        let _ = main.eval(format!("window.open({}, '_blank');", js(want.as_str())));
        let (second, url) = inbox.load("a second window", 20, |l, _| windows::is_server_label(l));
        check(
            url == want,
            &format!("window.open opened {second} on {url} (asked for {want})"),
        );
        let w2 = window(app, &second);

        // title: <page title> — <connection name>. A real page sets its own title while it loads (the web
        // client names its dataset once the list has arrived): wait until the window's title has been quiet
        // for a second, then set a title (again, should WebKit coalesce it with a late change of the page)
        // until its event arrives, and compare with the newest page title.
        let quiet = Instant::now() + Duration::from_secs(10);
        while Instant::now() < quiet
            && inbox
                .try_wait(Duration::from_secs(1), |e| match e {
                    Ev::Title(l, _) if *l == second => Some(()),
                    _ => None,
                })
                .is_some()
        {}
        inbox.last_title(&second);
        let page_title = "selftest dataset — stemview";
        let seen = (0..20).any(|_| {
            let _ = w2.eval(format!("document.title = {};", js(page_title)));
            inbox
                .try_wait(Duration::from_millis(500), |e| match e {
                    Ev::Title(l, t) if *l == second && t == page_title => Some(()),
                    _ => None,
                })
                .is_some()
        });
        check(seen, &format!("title change reported for {second}"));
        std::thread::sleep(Duration::from_millis(300));
        let last = inbox
            .last_title(&second)
            .unwrap_or_else(|| page_title.to_string());
        let got = w2.title().unwrap_or_default();
        let expect = windows::compose_title(&last, &conn.name);
        check(got == expect, &format!("title of {second}: {got:?}"));

        // no IPC in the second window
        let _ = w2.eval(PROBE_REMOTE);
        let probe = inbox.title("the probe of the second window", &second, "SELFTEST remote");
        check_no_ipc(&probe, &second);

        // cross-origin window.open: the browser (intercepted), no app window
        let before = labels(app);
        lock(&EXTERNAL).clear();
        let cross = [
            "http://127.0.0.1:1/selftest-cross-origin",
            "https://example.org/selftest",
        ];
        let _ = w2.eval(format!(
            "window.open({}, '_blank'); window.open({}, '_blank'); \
             document.title = 'SELFTEST cross-origin window.open called';",
            js(cross[0]),
            js(cross[1])
        ));
        inbox.title("the cross-origin probe", &second, "SELFTEST cross-origin");
        sleep_ms(1500);
        let after = labels(app);
        let external = lock(&EXTERNAL).clone();
        check(
            after == before && cross.iter().all(|c| external.iter().any(|e| e == c)),
            &format!("cross-origin window.open: windows {after:?}, to the browser {external:?}"),
        );

        // "New Window" with the second window focused: a copy, hash included, cascaded
        let src_url = w2
            .url()
            .unwrap_or_else(|e| fail(&format!("url of {second}: {e}")));
        duplicate_window(app, Some(&w2));
        let (third, url3) = inbox.load("New Window", 20, |l, _| {
            windows::is_server_label(l) && l != second
        });
        let w3 = window(app, &third);
        let pos = |w: &WebviewWindow| {
            w.outer_position()
                .ok()
                .zip(w.scale_factor().ok())
                .map(|(p, s)| p.to_logical::<f64>(s))
                .map(|p| (p.x, p.y))
        };
        let size = |w: &WebviewWindow| {
            w.inner_size()
                .ok()
                .zip(w.scale_factor().ok())
                .map(|(z, s)| z.to_logical::<f64>(s))
                .map(|z| (z.width.round(), z.height.round()))
        };
        let (p1, p2, p3) = (pos(&main), pos(&w2), pos(&w3));
        let (z2, z3) = (size(&w2), size(&w3));
        // about the same size: cut by at most a quarter where it would leave the screen
        let similar = z2.zip(z3).is_some_and(|(a, b)| {
            b.0 <= a.0 && b.1 <= a.1 && b.0 >= 0.75 * a.0 && b.1 >= 0.75 * a.1
        });
        check(
            url3 == src_url && p1 != p2 && p2 != p3 && p1 != p3 && similar,
            &format!(
                "New Window: {third} on {url3} at {p3:?}, size {z3:?} (from {second} at {p2:?}, \
                 size {z2:?}; main at {p1:?})"
            ),
        );

        // a download from the second window: the dialog belongs to it
        if let Some(dir) = downloads.filter(|d| !d.starts_with("dialog")) {
            let done = shared.downloads.done.clone();
            let base = done.load(Ordering::SeqCst);
            let _ = w2.eval(format!(
                "{SAVE_JS} save(URL.createObjectURL(new Blob(['second window'])), 'second-window.txt');"
            ));
            let t0 = Instant::now();
            while done.load(Ordering::SeqCst) <= base && t0.elapsed().as_secs() < 20 {
                sleep_ms(100);
            }
            let parent = lock(&downloads::SELFTEST_PARENT).clone();
            let saved = std::path::Path::new(dir).join("second-window.txt");
            check(
                parent.as_deref() == Some(second.as_str())
                    && std::fs::read_to_string(&saved).is_ok_and(|s| s == "second window"),
                &format!(
                    "download from {second}: dialog on {parent:?}, saved {}",
                    saved.display()
                ),
            );
        }

        // the real save sheet on the second window, which is closed while the sheet is open: the file
        // goes to the Downloads folder (run this with HOME set to a scratch directory)
        if downloads == Some("dialog-close") {
            let done = shared.downloads.done.clone();
            let base = done.load(Ordering::SeqCst);
            let dir = app
                .path()
                .download_dir()
                .unwrap_or_else(|e| fail(&format!("no Downloads folder: {e}")));
            let _ = w2.eval(format!(
                "{SAVE_JS} save(URL.createObjectURL(new Blob(['dialog close'])), 'dialog-close.txt');"
            ));
            sleep_ms(3000);
            let _ = w2.close();
            let t0 = Instant::now();
            while done.load(Ordering::SeqCst) <= base && t0.elapsed().as_secs() < 20 {
                sleep_ms(100);
            }
            let saved = dir.join("dialog-close.txt");
            check(
                std::fs::read_to_string(&saved).is_ok_and(|s| s == "dialog close"),
                &format!(
                    "window closed with its save sheet open: saved {}",
                    saved.display()
                ),
            );
        }
    }

    fn end(app: &AppHandle, shared: &Shared, inbox: &mut Inbox) {
        let end = std::env::var("STEMVIEW_DESKTOP_SELFTEST_END").unwrap_or_default();
        eprintln!("SELFTEST end: {end:?}");
        match end.as_str() {
            // closing the main window keeps the connection and the other windows; closing the last
            // one quits the app and stops the connection (checked from outside)
            "close" => {
                close_main(app, shared);
                for w in app.webview_windows().into_values() {
                    let _ = w.close();
                }
            }
            // closing the main window, then "Connections…" opens it again
            "reopen" => {
                close_main(app, shared);
                back_to_connections(app, shared);
                back_home(app, shared, inbox);
            }
            // the main window is closed and the local server / tunnel dies: the main window comes
            // back on the Connections page, which says why, and the other windows close
            "lost" => {
                close_main(app, shared);
                let pids = lock(&shared.inner)
                    .session
                    .as_ref()
                    .map(|s| s.pids())
                    .unwrap_or_default();
                check(
                    !pids.is_empty(),
                    &format!("session processes {pids:?} to kill"),
                );
                for pid in pids {
                    // each child leads its own process group
                    unsafe { libc::killpg(pid as i32, libc::SIGKILL) };
                }
                inbox.load("the Connections page after the loss", 20, |l, u| {
                    l == WINDOW && is_home(u)
                });
                sleep_ms(500);
                let st = shared.status();
                let open = labels(app);
                check(
                    open == [WINDOW]
                        && st.state == "failed"
                        && st
                            .error
                            .as_deref()
                            .is_some_and(|e| e.starts_with("Connection lost")),
                    &format!(
                        "connection lost: state={} error={:?} windows {open:?}",
                        st.state, st.error
                    ),
                );
                eprintln!("SELFTEST done");
                app.exit(0);
            }
            "exit" => app.exit(0),
            // stay connected (e.g. to test signals from outside)
            "stay" => {}
            // default: menu action "Connections…"
            _ => {
                back_to_connections(app, shared);
                back_home(app, shared, inbox);
            }
        }
    }

    fn close_main(app: &AppHandle, shared: &Shared) {
        let _ = window(app, WINDOW).close();
        sleep_ms(1000);
        let open = labels(app);
        let up = shared.current_url().is_some();
        check(
            !open.is_empty() && !open.iter().any(|l| l == WINDOW) && up,
            &format!("main window closed: windows {open:?}, connected {up}"),
        );
    }

    /// After "Connections…": the main window shows the Connections page, the others are closed.
    fn back_home(app: &AppHandle, shared: &Shared, inbox: &mut Inbox) {
        inbox.load("the Connections page again", 20, |l, u| {
            l == WINDOW && is_home(u)
        });
        sleep_ms(500);
        let st = shared.status();
        let open = labels(app);
        let up = shared.current_url().is_some();
        check(
            open == [WINDOW] && st.state == "idle" && !up,
            &format!(
                "back home: state={} session={up} windows {open:?}",
                st.state
            ),
        );
        eprintln!("SELFTEST done");
        app.exit(0);
    }
}
