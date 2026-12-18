//! Downloads from the server page, with a native save dialog.
//!
//! The web client exports images and data the standard way, `<a download="name.png" href="blob:…">`.
//! WebKit hands every download to [`Downloads::on_event`]. Only downloads that the connected server's page
//! starts for its own `blob:` URLs (or for `data:` URLs) are accepted; everything else is refused.
//!
//! An accepted download is first written to a private staging directory. When WebKit reports it
//! finished, a native save dialog (a sheet on the window that started the download) asks where to put
//! it, and the file is moved there; Cancel deletes it. The dialog cannot come first: the hook must
//! return the destination synchronously, on the main thread, inside a WebKit delegate call. A blocking
//! dialog there would deadlock (the async dialog needs the main thread) or run a nested modal loop
//! inside WebKit's callback. So a worker thread asks the event loop to open the dialog and waits for the
//! answer; one dialog at a time, for all windows.
//!
//! If the window that started the download was closed before it finished, Tauri no longer reports
//! it: [`Downloads::forget_window`] drops it. If the window was closed after, the dialog attaches to
//! another window. If the dialog cannot be shown (no window, event loop gone, or
//! `STEMVIEW_DESKTOP_SAVE_DIALOG=0`), its window closes while it is open, or the file cannot be moved
//! where the user chose, the file goes to the Downloads folder under a free name (`name (1).png`).
//! Everything is logged on stderr.

use std::future::Future;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex, MutexGuard};
use std::task::{Context, Poll, Wake, Waker};
use std::time::{Duration, Instant};

use tauri::webview::DownloadEvent;
use tauri::{AppHandle, Manager, Url, Webview, Wry};

/// Name used when the page suggests nothing usable.
pub const FALLBACK_NAME: &str = "stemview-export";

/// File systems allow 255 bytes per name.
const MAX_NAME_BYTES: usize = 255;

// ---------------------------------------------------------------------------------------------------
// Policy and names (pure, unit-tested)

/// Whether a download may be saved: the window shows the connected server's page (`server_origin`, e.g.
/// `http://127.0.0.1:50123`), and the URL is a `blob:` URL of that origin or a `data:` URL. The error
/// says why not, for the log.
pub fn check(
    page: Option<&Url>,
    server_origin: Option<&str>,
    url: &Url,
) -> Result<(), &'static str> {
    let Some(server) = server_origin else {
        return Err("no server is connected");
    };
    // opaque origins (data:, blob:null/…) serialise as "null" and never match
    let same = |u: &Url| crate::windows::same_origin(u, server);
    if !page.is_some_and(same) {
        return Err("the window does not show the server page");
    }
    match url.scheme() {
        "blob" if same(url) => Ok(()),
        "blob" => Err("blob: URL of another origin"),
        "data" => Ok(()),
        _ => Err("only blob: and data: URLs are saved"),
    }
}

/// A safe file name from the page's suggestion: the last path component only (`/` and `\` both
/// count), no control or bidi-override characters, no leading dots (so no `..` and no hidden files),
/// at most 255 bytes, never empty ([`FALLBACK_NAME`]).
pub fn sanitize_name(suggested: &str) -> String {
    let base = suggested
        .rsplit(['/', '\\'])
        .find(|s| !s.trim().is_empty())
        .unwrap_or("");
    let cleaned: String = base
        .chars()
        .filter(|&c| !c.is_control() && !is_bidi_control(c))
        .collect();
    let cleaned = cleaned.trim().trim_start_matches('.').trim_start();
    if cleaned.is_empty() {
        return FALLBACK_NAME.to_string();
    }
    truncate_name(cleaned, MAX_NAME_BYTES)
}

fn is_bidi_control(c: char) -> bool {
    matches!(c, '\u{200e}' | '\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}')
}

/// Shorten `name` to at most `max` bytes at a character boundary, keeping a short extension.
fn truncate_name(name: &str, max: usize) -> String {
    if name.len() <= max {
        return name.to_string();
    }
    let (stem, ext) = match split_ext(name) {
        (stem, ext) if ext.len() <= 16 => (stem, ext),
        _ => (name, ""),
    };
    let mut end = (max - ext.len()).min(stem.len());
    while !stem.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}{ext}", stem[..end].trim_end())
}

/// `"a.b.png"` → (`"a.b"`, `".png"`); `"name"` and `".hidden"` have no extension.
fn split_ext(name: &str) -> (&str, &str) {
    match name.rfind('.') {
        Some(i) if i > 0 => name.split_at(i),
        _ => (name, ""),
    }
}

/// `name` for `n == 0`, else `stem (n).ext`, the numbering browsers use for duplicates.
pub fn numbered_name(name: &str, n: u32) -> String {
    if n == 0 {
        return name.to_string();
    }
    let (stem, ext) = split_ext(name);
    format!("{stem} ({n}){ext}")
}

/// The name the page suggested, recovered from the destination WebKit proposes. wry puts downloads in
/// the Downloads folder and, if `name.ext` exists there, numbers them `name (1).ext`, `name (2).ext`, …
/// (splitting at the first dot). The save dialog should offer the page's own name, so this undoes the
/// numbering when all lower-numbered files exist (as they must if wry numbered it).
pub fn suggested_name(destination: &Path) -> String {
    let name = destination
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let Some(dir) = destination.parent() else {
        return name;
    };
    let (base, ext) = match name.find('.') {
        Some(i) => name.split_at(i),
        None => (name.as_str(), ""),
    };
    let Some((stem, n)) = base
        .strip_suffix(')')
        .and_then(|b| b.rsplit_once(" ("))
        .and_then(|(stem, digits)| Some((stem, digits.parse::<u32>().ok()?)))
    else {
        return name;
    };
    let numbered = |k: u32| match k {
        0 => format!("{stem}{ext}"),
        k => format!("{stem} ({k}){ext}"),
    };
    // numbered(n) == name rejects "+1" and "01"
    if n == 0 || n > 1000 || numbered(n) != name {
        return name;
    }
    if (0..n).all(|k| dir.join(numbered(k)).exists()) {
        numbered(0)
    } else {
        name
    }
}

/// Move `src` into `dir` as `name`, or as the first free `name (n).ext`. Never overwrites: the hard link
/// or the `create_new` copy fails if the target exists, so there is no race with other writers.
pub fn move_unique(src: &Path, dir: &Path, name: &str) -> io::Result<PathBuf> {
    for n in 0..10_000 {
        let dest = dir.join(numbered_name(name, n));
        match std::fs::hard_link(src, &dest) {
            Ok(()) => {
                let _ = std::fs::remove_file(src);
                return Ok(dest);
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(_) => {} // another file system, or no hard links there: copy
        }
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&dest)
        {
            Ok(mut out) => {
                let copied = std::fs::File::open(src).and_then(|mut f| io::copy(&mut f, &mut out));
                drop(out);
                if let Err(e) = copied {
                    let _ = std::fs::remove_file(&dest);
                    return Err(e);
                }
                let _ = std::fs::remove_file(src);
                return Ok(dest);
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "no free file name",
    ))
}

/// Move `src` to `dest`, replacing it (the save dialog already asked). Copies across file systems.
fn move_replace(src: &Path, dest: &Path) -> io::Result<()> {
    if std::fs::rename(src, dest).is_ok() {
        return Ok(());
    }
    std::fs::copy(src, dest)?;
    let _ = std::fs::remove_file(src);
    Ok(())
}

/// Create a directory only we can read (`create`, not `create_all`: fails if it already exists).
fn create_private_dir(p: &Path) -> io::Result<()> {
    let mut b = std::fs::DirBuilder::new();
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut b, 0o700);
    b.create(p)
}

/// URLs in log lines: `data:` URLs can be megabytes long.
fn short(u: &Url) -> String {
    let s = u.as_str();
    match s.char_indices().nth(80) {
        Some((i, _)) => format!("{}…", &s[..i]),
        None => s.to_string(),
    }
}

fn log(msg: &str) {
    eprintln!("stemview-desktop: download: {msg}");
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

// ---------------------------------------------------------------------------------------------------
// State and WebKit hook

/// A download WebKit is writing into the staging directory.
struct Pending {
    url: Url,
    staged: PathBuf,
    name: String,
    /// label of the window that started it
    window: String,
}

/// A staged download, complete, waiting for the save dialog.
struct Ready {
    staged: PathBuf,
    name: String,
    window: String,
}

enum Answer {
    Save(PathBuf),
    Cancel,
    Unavailable(String),
}

/// Private directory for in-flight downloads, created on first use. Global, so that the signal handler
/// can remove it too ([`cleanup`]).
static STAGING: Mutex<Option<PathBuf>> = Mutex::new(None);

/// Remove the staging directory and any download still in it (on exit and on fatal signals).
pub fn cleanup() {
    if let Some(root) = lock(&STAGING).take() {
        let _ = std::fs::remove_dir_all(root);
    }
}

#[derive(Default)]
pub struct Downloads {
    pending: Mutex<Vec<Pending>>,
    seq: AtomicU64,
    worker: Mutex<Option<mpsc::Sender<Ready>>>,
    /// Downloads handled to the end (saved, cancelled or failed); the self-test waits on it.
    pub done: Arc<AtomicUsize>,
}

impl Downloads {
    /// The download hook of every window. `server_origin` is the connected server's origin, if any.
    /// Returns whether WebKit may go on with the download.
    pub fn on_event(
        &self,
        webview: &Webview<Wry>,
        server_origin: Option<&str>,
        event: DownloadEvent<'_>,
    ) -> bool {
        match event {
            DownloadEvent::Requested { url, destination } => {
                let page = webview.url().ok();
                if let Err(why) = check(page.as_ref(), server_origin, &url) {
                    let from = page.as_ref().map_or("?".to_string(), |p| p.to_string());
                    log(&format!("refused {} from {from}: {why}", short(&url)));
                    return false;
                }
                let name = sanitize_name(&suggested_name(destination));
                match self.stage(&name) {
                    Ok(staged) => {
                        *destination = staged.clone();
                        lock(&self.pending).push(Pending {
                            url,
                            staged,
                            name,
                            window: webview.label().to_string(),
                        });
                    }
                    Err(e) => {
                        // Let WebKit write straight into the Downloads folder (wry's destination, numbered
                        // if taken), under the sanitised name.
                        let dir = destination
                            .parent()
                            .map(Path::to_path_buf)
                            .unwrap_or_else(|| PathBuf::from("."));
                        let dest = (0..10_000)
                            .map(|n| dir.join(numbered_name(&name, n)))
                            .find(|p| p.symlink_metadata().is_err())
                            .unwrap_or_else(|| dir.join(&name));
                        log(&format!(
                            "cannot stage ({e}); saving {} directly to {}",
                            short(&url),
                            dest.display()
                        ));
                        *destination = dest;
                    }
                }
                true
            }
            DownloadEvent::Finished { url, path, success } => {
                let Some(p) = self.take(webview.label(), &url, path.as_deref()) else {
                    return true; // refused or saved directly
                };
                if success {
                    self.enqueue(
                        webview.app_handle(),
                        Ready {
                            staged: p.staged,
                            name: p.name,
                            window: p.window,
                        },
                    );
                } else {
                    log(&format!(
                        "WebKit failed to download {}; nothing saved",
                        short(&url)
                    ));
                    remove_staged(&p.staged);
                    self.done.fetch_add(1, Ordering::SeqCst);
                }
                true
            }
            _ => true,
        }
    }

    /// A fresh path `<staging>/<n>/<name>` (the file must not exist: WebKit does not overwrite).
    fn stage(&self, name: &str) -> io::Result<PathBuf> {
        let mut g = lock(&STAGING);
        for _ in 0..2 {
            if g.is_none() {
                *g = Some(Self::create_staging_root()?);
            }
            let root = g.as_ref().unwrap();
            let dir = root.join(self.seq.fetch_add(1, Ordering::SeqCst).to_string());
            match create_private_dir(&dir) {
                Ok(()) => return Ok(dir.join(name)),
                // the temp cleaner removed the root (app open for days): make a new one
                Err(e) if e.kind() == io::ErrorKind::NotFound => *g = None,
                Err(e) => return Err(e),
            }
        }
        Err(io::Error::other("staging directory keeps disappearing"))
    }

    fn create_staging_root() -> io::Result<PathBuf> {
        let base = std::env::temp_dir();
        let pid = std::process::id();
        let mut last = io::Error::other("no attempt");
        for i in 0..100 {
            let p = base.join(format!("stemview-desktop-{pid}-{i}"));
            match create_private_dir(&p) {
                Ok(()) => return Ok(p),
                Err(e) => last = e,
            }
        }
        Err(last)
    }

    /// The pending entry of a finished download: by path where WebKit reports one (Linux), else the
    /// oldest of this window with this URL (macOS reports no path; the same blob: URL always has the
    /// same content, and a blob: URL belongs to one page anyway).
    fn take(&self, window: &str, url: &Url, path: Option<&Path>) -> Option<Pending> {
        let mut g = lock(&self.pending);
        let i = path
            .and_then(|p| g.iter().position(|e| e.staged == p))
            .or_else(|| g.iter().position(|e| e.window == window && &e.url == url))?;
        Some(g.remove(i))
    }

    /// Window `window` was closed. Tauri drops the events of its webview from now on, so its unfinished
    /// downloads would never complete: remove them and their staged files.
    pub fn forget_window(&self, window: &str) {
        let gone: Vec<Pending> = {
            let mut g = lock(&self.pending);
            let (gone, keep) = g.drain(..).partition(|e| e.window == window);
            *g = keep;
            gone
        };
        for p in gone {
            log(&format!(
                "window {window} closed before {} was complete; nothing saved",
                short(&p.url)
            ));
            remove_staged(&p.staged);
            self.done.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn enqueue(&self, app: &AppHandle, item: Ready) {
        let mut w = lock(&self.worker);
        let tx = w.get_or_insert_with(|| {
            let (tx, rx) = mpsc::channel();
            let app = app.clone();
            let done = self.done.clone();
            std::thread::spawn(move || worker(app, rx, done));
            tx
        });
        if let Err(mpsc::SendError(item)) = tx.send(item) {
            log("save worker is gone");
            remove_staged(&item.staged);
        }
    }
}

/// Remove a staged file and its per-download directory.
fn remove_staged(staged: &Path) {
    let _ = std::fs::remove_file(staged);
    if let Some(d) = staged.parent() {
        let _ = std::fs::remove_dir(d);
    }
}

/// Ask for a place for each finished download in turn; the save dialog starts in the folder used last
/// (in this app session), at first in Downloads.
fn worker(app: AppHandle, rx: mpsc::Receiver<Ready>, done: Arc<AtomicUsize>) {
    let downloads = app
        .path()
        .download_dir()
        .ok()
        .or_else(crate::config::home_dir)
        .unwrap_or_else(|| PathBuf::from("."));
    let mut last_dir: Option<PathBuf> = None;
    for item in rx {
        let start = last_dir.clone().unwrap_or_else(|| downloads.clone());
        let to_downloads = |why: &str| match move_unique(&item.staged, &downloads, &item.name) {
            Ok(p) => log(&format!("{why}; saved to {}", p.display())),
            Err(e) => log(&format!(
                "{why}; cannot save {} to {} either: {e}",
                item.name,
                downloads.display()
            )),
        };
        let size = std::fs::metadata(&item.staged).map_or(0, |m| m.len());
        match ask(&app, &item, &start) {
            Answer::Save(dest) => match move_replace(&item.staged, &dest) {
                Ok(()) => {
                    log(&format!("saved {} ({size} bytes)", dest.display()));
                    last_dir = dest.parent().map(Path::to_path_buf);
                }
                Err(e) => to_downloads(&format!("cannot write {}: {e}", dest.display())),
            },
            Answer::Cancel => log(&format!("{} cancelled", item.name)),
            Answer::Unavailable(why) => to_downloads(&format!("no save dialog ({why})")),
        }
        remove_staged(&item.staged);
        done.fetch_add(1, Ordering::SeqCst);
    }
}

/// Show the save dialog and wait for the answer. It is a sheet on the window that started the download,
/// or, if that one was closed meanwhile, on the focused / main window. Runs on the worker thread; the
/// dialog itself is opened by the event loop on the main thread, which stays free.
fn ask(app: &AppHandle, item: &Ready, dir: &Path) -> Answer {
    let parent = app
        .get_webview_window(&item.window)
        .or_else(|| crate::focused_window(app));
    #[cfg(debug_assertions)]
    if let Some(a) = selftest_answer(&item.name, parent.as_ref().map(|w| w.label()), dir) {
        return a;
    }
    if std::env::var("STEMVIEW_DESKTOP_SAVE_DIALOG").as_deref() == Ok("0") {
        return Answer::Unavailable("STEMVIEW_DESKTOP_SAVE_DIALOG=0".into());
    }
    let Some(parent) = parent else {
        return Answer::Unavailable("no window".into());
    };
    let label = parent.label().to_string();
    let (tx, rx) = mpsc::channel();
    let handle = app.clone();
    let (name, dir, l) = (item.name.clone(), dir.to_path_buf(), label.clone());
    let posted = app.run_on_main_thread(move || {
        // Closed in the meantime: tx is dropped and the download goes to the Downloads folder.
        let Some(w) = handle.get_webview_window(&l) else {
            return;
        };
        let dialog = rfd::AsyncFileDialog::new()
            .set_title("Save")
            .set_file_name(&name)
            .set_directory(&dir)
            .set_can_create_directories(true)
            .set_parent(&w)
            .save_file();
        let _ = tx.send(dialog);
    });
    if let Err(e) = posted {
        return Answer::Unavailable(e.to_string());
    }
    let Ok(dialog) = rx.recv() else {
        return Answer::Unavailable(format!("window {label} was closed"));
    };
    let open = || app.get_webview_window(&label).is_some();
    match wait_while(dialog, open, Duration::from_secs(1)) {
        Some(Some(f)) => Answer::Save(f.path().to_path_buf()),
        Some(None) if open() => Answer::Cancel,
        // The sheet went away with its window: not the user's Cancel.
        _ => Answer::Unavailable(format!("window {label} closed while the dialog was open")),
    }
}

/// Run `fut` on this thread until it is ready, or give up (`None`) once `still_open` has been false for
/// `grace`: a sheet whose window is closed may never answer.
fn wait_while<F: Future>(
    fut: F,
    still_open: impl Fn() -> bool,
    grace: Duration,
) -> Option<F::Output> {
    struct Unpark(std::thread::Thread);
    impl Wake for Unpark {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
    }
    let waker = Waker::from(Arc::new(Unpark(std::thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut fut = std::pin::pin!(fut);
    let mut closed_since: Option<Instant> = None;
    loop {
        if let Poll::Ready(v) = fut.as_mut().poll(&mut cx) {
            return Some(v);
        }
        std::thread::park_timeout(Duration::from_millis(200));
        if still_open() {
            closed_since = None;
        } else if closed_since.get_or_insert_with(Instant::now).elapsed() >= grace {
            return None;
        }
    }
}

/// Debug builds: the window the last self-test dialog would have been attached to.
#[cfg(debug_assertions)]
pub static SELFTEST_PARENT: Mutex<Option<String>> = Mutex::new(None);

/// Debug builds: `STEMVIEW_DESKTOP_SELFTEST_DOWNLOADS=<dir>` answers the dialog without showing it:
/// names containing "cancel" are cancelled, others are saved into `<dir>`. With `=dialog` (or
/// `=dialog-close`) the real dialog is shown.
#[cfg(debug_assertions)]
fn selftest_answer(name: &str, parent: Option<&str>, dir: &Path) -> Option<Answer> {
    let target = std::env::var("STEMVIEW_DESKTOP_SELFTEST_DOWNLOADS").ok()?;
    eprintln!(
        "SELFTEST dialog name={name:?} parent={parent:?} dir={:?}",
        dir.display().to_string()
    );
    *lock(&SELFTEST_PARENT) = parent.map(str::to_string);
    if target.starts_with("dialog") {
        return None;
    }
    Some(if name.contains("cancel") {
        Answer::Cancel
    } else {
        Answer::Save(PathBuf::from(target).join(name))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const SERVER: &str = "http://127.0.0.1:50123";

    fn u(s: &str) -> Url {
        Url::parse(s).unwrap()
    }

    fn allowed(page: &str, url: &str) -> Result<(), &'static str> {
        check(Some(&u(page)), Some(SERVER), &u(url))
    }

    #[test]
    fn blob_and_data_of_the_server_page_are_allowed() {
        let page = "http://127.0.0.1:50123/?dataset=scan1#view";
        assert_eq!(
            allowed(
                page,
                "blob:http://127.0.0.1:50123/5f0c6c43-2a7e-4f6b-a2c3-0d6b1c6c9b1e"
            ),
            Ok(())
        );
        assert_eq!(allowed(page, "data:image/png;base64,iVBORw0KGgo="), Ok(()));
        assert_eq!(allowed(page, "data:,hello"), Ok(()));
    }

    #[test]
    fn other_origins_and_schemes_are_refused() {
        let page = "http://127.0.0.1:50123/";
        for url in [
            "blob:http://127.0.0.1:50124/uuid",         // other port
            "blob:http://localhost:50123/uuid",         // other host
            "blob:https://127.0.0.1:50123/uuid",        // other scheme
            "blob:tauri://localhost/uuid",              // the Connections page
            "blob:null/uuid",                           // opaque origin
            "blob:file:///tmp/x",                       // opaque origin
            "http://127.0.0.1:50123/api/v1/export.png", // same origin, but not blob:
            "https://example.org/x.png",
            "file:///etc/passwd",
            "javascript:alert(1)",
        ] {
            assert!(allowed(page, url).is_err(), "{url} should be refused");
        }
    }

    #[test]
    fn only_while_the_window_shows_the_server() {
        let blob = u("blob:http://127.0.0.1:50123/uuid");
        let data = u("data:,x");
        // the bundled Connections page (also its own blob: URLs)
        for page in [
            "tauri://localhost/index.html",
            "http://tauri.localhost/index.html",
        ] {
            assert!(check(Some(&u(page)), Some(SERVER), &blob).is_err());
            assert!(check(Some(&u(page)), Some(SERVER), &data).is_err());
        }
        assert!(check(
            Some(&u("tauri://localhost/index.html")),
            Some(SERVER),
            &u("blob:tauri://localhost/uuid")
        )
        .is_err());
        // another site in the window, unknown page, nothing connected
        assert!(check(Some(&u("https://example.org/")), Some(SERVER), &data).is_err());
        assert!(check(Some(&u("http://127.0.0.1:50124/")), Some(SERVER), &data).is_err());
        assert!(check(None, Some(SERVER), &blob).is_err());
        let page = u("http://127.0.0.1:50123/");
        assert!(check(Some(&page), None, &blob).is_err());
        assert!(check(Some(&u("data:,x")), Some("null"), &u("data:,y")).is_err());
    }

    #[test]
    fn sanitize_keeps_ordinary_names() {
        assert_eq!(sanitize_name("scan1_exx.png"), "scan1_exx.png");
        assert_eq!(
            sanitize_name("strain map (exx).npy"),
            "strain map (exx).npy"
        );
        assert_eq!(sanitize_name("Größe_µm.png"), "Größe_µm.png");
        assert_eq!(sanitize_name("  spaced.png  "), "spaced.png");
        assert_eq!(sanitize_name("name."), "name.");
    }

    #[test]
    fn sanitize_strips_paths_and_dots() {
        assert_eq!(sanitize_name("../../etc/passwd"), "passwd");
        assert_eq!(sanitize_name("/abs/path/x.png"), "x.png");
        assert_eq!(sanitize_name("C:\\Users\\x\\y.npy"), "y.npy");
        assert_eq!(sanitize_name("dir/sub/"), "sub");
        assert_eq!(sanitize_name(".bashrc"), "bashrc");
        assert_eq!(sanitize_name("..hidden.png"), "hidden.png");
        for bad in [
            "",
            "   ",
            ".",
            "..",
            "...",
            "/",
            "a/..",
            "../",
            "\\",
            "\u{7}\u{1b}",
        ] {
            assert_eq!(sanitize_name(bad), FALLBACK_NAME, "{bad:?}");
        }
    }

    #[test]
    fn sanitize_strips_control_and_bidi_characters() {
        assert_eq!(sanitize_name("a\nb\tc\u{0}.png"), "abc.png");
        assert_eq!(sanitize_name("x\u{7f}\u{85}y.png"), "xy.png");
        assert_eq!(sanitize_name("invoice\u{202e}gnp.exe"), "invoicegnp.exe");
        assert_eq!(sanitize_name("\u{2066}a\u{2069}.npy"), "a.npy");
    }

    #[test]
    fn sanitize_limits_the_length() {
        let long = format!("{}.png", "a".repeat(400));
        let s = sanitize_name(&long);
        assert_eq!(s.len(), 255);
        assert!(s.ends_with("aaa.png"));
        // multi-byte characters are not split
        let long = format!("{}.npy", "µ".repeat(300));
        let s = sanitize_name(&long);
        assert!(s.len() <= 255 && s.ends_with(".npy"), "{}", s.len());
        // a huge "extension" is not kept
        let long = format!("x.{}", "e".repeat(400));
        assert_eq!(sanitize_name(&long).len(), 255);
    }

    #[test]
    fn numbering() {
        assert_eq!(numbered_name("a.png", 0), "a.png");
        assert_eq!(numbered_name("a.png", 1), "a (1).png");
        assert_eq!(numbered_name("a.b.npy", 2), "a.b (2).npy");
        assert_eq!(numbered_name("README", 3), "README (3)");
        assert_eq!(numbered_name("stemview-export", 1), "stemview-export (1)");
    }

    struct TmpDir(PathBuf);
    impl TmpDir {
        fn new(tag: &str) -> TmpDir {
            let p = std::env::temp_dir().join(format!("svd-dl-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&p);
            std::fs::create_dir_all(&p).unwrap();
            TmpDir(p)
        }
        fn touch(&self, name: &str, content: &str) -> PathBuf {
            let p = self.0.join(name);
            std::fs::write(&p, content).unwrap();
            p
        }
    }
    impl Drop for TmpDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn move_unique_never_overwrites() {
        let src = TmpDir::new("src");
        let dst = TmpDir::new("dst");
        let a = src.touch("one", "1");
        assert_eq!(
            move_unique(&a, &dst.0, "x.png").unwrap(),
            dst.0.join("x.png")
        );
        assert!(!a.exists());
        let b = src.touch("two", "2");
        assert_eq!(
            move_unique(&b, &dst.0, "x.png").unwrap(),
            dst.0.join("x (1).png")
        );
        let c = src.touch("three", "3");
        assert_eq!(
            move_unique(&c, &dst.0, "x.png").unwrap(),
            dst.0.join("x (2).png")
        );
        assert_eq!(std::fs::read_to_string(dst.0.join("x.png")).unwrap(), "1");
        assert_eq!(
            std::fs::read_to_string(dst.0.join("x (1).png")).unwrap(),
            "2"
        );
        assert_eq!(
            std::fs::read_to_string(dst.0.join("x (2).png")).unwrap(),
            "3"
        );
        // a dangling symlink also counts as taken
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(dst.0.join("nowhere"), dst.0.join("y.npy")).unwrap();
            let d = src.touch("four", "4");
            assert_eq!(
                move_unique(&d, &dst.0, "y.npy").unwrap(),
                dst.0.join("y (1).npy")
            );
        }
        // a missing source leaves nothing behind
        assert!(move_unique(&src.0.join("missing"), &dst.0, "z.png").is_err());
        assert!(!dst.0.join("z.png").exists());
    }

    #[test]
    fn staging_is_private_and_cleaned_up() {
        let d = Downloads::default();
        let a = d.stage("x.png").unwrap();
        let b = d.stage("x.png").unwrap();
        assert_ne!(a, b, "every download gets its own directory");
        assert!(a.parent().unwrap().is_dir() && !a.exists());
        let root = a.parent().unwrap().parent().unwrap().to_path_buf();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&root).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o700);
        }
        // the root vanishes (temp cleaner): a new one is made
        std::fs::remove_dir_all(&root).unwrap();
        let c = d.stage("y.npy").unwrap();
        assert!(c.parent().unwrap().is_dir());
        cleanup();
        assert!(!c.parent().unwrap().exists());
    }

    /// A pending download of `window` (staged in `tmp`, not the shared staging directory, which
    /// another test removes).
    fn pending(d: &Downloads, tmp: &TmpDir, window: &str, url: &str) -> PathBuf {
        let dir = tmp.0.join(d.seq.fetch_add(1, Ordering::SeqCst).to_string());
        std::fs::create_dir(&dir).unwrap();
        let staged = dir.join("x.npy");
        std::fs::write(&staged, window).unwrap();
        lock(&d.pending).push(Pending {
            url: u(url),
            staged: staged.clone(),
            name: "x.npy".into(),
            window: window.into(),
        });
        staged
    }

    #[test]
    fn finished_downloads_are_matched_per_window() {
        let (d, tmp) = (Downloads::default(), TmpDir::new("take"));
        let data = "data:,same";
        let a = pending(&d, &tmp, "main", data);
        let b = pending(&d, &tmp, "server-1", data);
        // macOS reports no path: the same data: URL from two windows
        assert_eq!(d.take("server-1", &u(data), None).unwrap().staged, b);
        assert!(d.take("server-1", &u(data), None).is_none());
        // Linux reports the path
        assert_eq!(d.take("other", &u("data:,x"), Some(&a)).unwrap().staged, a);
        assert!(lock(&d.pending).is_empty());
    }

    #[test]
    fn a_closed_window_drops_its_unfinished_downloads() {
        let (d, tmp) = (Downloads::default(), TmpDir::new("forget"));
        let a = pending(&d, &tmp, "server-1", "blob:http://127.0.0.1:50123/a");
        let b = pending(&d, &tmp, "server-2", "blob:http://127.0.0.1:50123/b");
        let c = pending(&d, &tmp, "server-1", "data:,c");
        d.forget_window("server-1");
        assert!(!a.exists() && !a.parent().unwrap().exists());
        assert!(!c.exists());
        assert!(b.exists());
        assert_eq!(d.done.load(Ordering::SeqCst), 2);
        assert!(d
            .take("server-1", &u("blob:http://127.0.0.1:50123/a"), None)
            .is_none());
        assert_eq!(
            d.take("server-2", &u("blob:http://127.0.0.1:50123/b"), None)
                .unwrap()
                .staged,
            b
        );
    }

    #[test]
    fn waiting_for_the_dialog() {
        // ready at once
        assert_eq!(
            wait_while(async { 7 }, || true, Duration::from_secs(1)),
            Some(7)
        );
        // answered later from another thread: the waker wakes the waiting thread
        struct Later(Arc<Mutex<(Option<u8>, Option<Waker>)>>);
        impl Future for Later {
            type Output = u8;
            fn poll(self: std::pin::Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<u8> {
                let mut g = lock(&self.0);
                match g.0 {
                    Some(v) => Poll::Ready(v),
                    None => {
                        g.1 = Some(cx.waker().clone());
                        Poll::Pending
                    }
                }
            }
        }
        let slot = Arc::new(Mutex::new((None, None::<Waker>)));
        let s2 = slot.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            let mut g = lock(&s2);
            g.0 = Some(3);
            if let Some(w) = g.1.take() {
                w.wake();
            }
        });
        let t0 = Instant::now();
        assert_eq!(
            wait_while(Later(slot), || true, Duration::from_secs(1)),
            Some(3)
        );
        assert!(
            t0.elapsed() < Duration::from_millis(180),
            "{:?}",
            t0.elapsed()
        );
        // never answered, and the window is gone: give up after the grace period
        let t0 = Instant::now();
        assert_eq!(
            wait_while(
                std::future::pending::<u8>(),
                || false,
                Duration::from_millis(300)
            ),
            None
        );
        assert!(t0.elapsed() >= Duration::from_millis(300));
    }

    #[test]
    fn suggested_name_undoes_wry_numbering() {
        let d = TmpDir::new("sugg");
        // nothing there: unchanged
        assert_eq!(suggested_name(&d.0.join("a.png")), "a.png");
        assert_eq!(suggested_name(&d.0.join("a (1).png")), "a (1).png");
        d.touch("a.png", "");
        assert_eq!(suggested_name(&d.0.join("a (1).png")), "a.png");
        // (2) needs (1) as well
        assert_eq!(suggested_name(&d.0.join("a (2).png")), "a (2).png");
        d.touch("a (1).png", "");
        assert_eq!(suggested_name(&d.0.join("a (2).png")), "a.png");
        // wry splits at the first dot
        d.touch("m.tar.gz", "");
        assert_eq!(suggested_name(&d.0.join("m (1).tar.gz")), "m.tar.gz");
        d.touch("README", "");
        assert_eq!(suggested_name(&d.0.join("README (1)")), "README");
        // not wry's format
        assert_eq!(suggested_name(&d.0.join("a (01).png")), "a (01).png");
        assert_eq!(suggested_name(&d.0.join("a (+1).png")), "a (+1).png");
        assert_eq!(suggested_name(&d.0.join("a (0).png")), "a (0).png");
        assert_eq!(suggested_name(&d.0.join("a(1).png")), "a(1).png");
    }
}
