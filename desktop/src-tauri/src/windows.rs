//! Several windows on one connection: the pure decisions (unit-tested). The Tauri glue is in `lib.rs`.
//!
//! The main window shows the bundled Connections page or the server page. A server page asks for more
//! windows with `window.open(<url of its own server>)` ("open in new window" for a dataset); the app
//! then opens an extra window `server-<n>` on that URL. Every other `window.open` goes to the system
//! browser as before. All windows share the one connection.

use url::Url;

/// Label of the main window (Connections page / server page).
pub const MAIN: &str = "main";

/// Label prefix of the extra server windows: `server-1`, `server-2`, … (never reused).
pub const SERVER_PREFIX: &str = "server-";

/// At most this many app windows at once (the main window included); further requests are refused.
pub const MAX_WINDOWS: usize = 16;

/// Offset of a cascaded window from the one that asked for it (logical pixels, right and down).
pub const CASCADE_STEP: f64 = 28.0;

/// The window title without a connection (the Connections page).
pub const APP_TITLE: &str = "stemview";

/// Page titles longer than this (in characters) are cut in the window title.
const MAX_TITLE_CHARS: usize = 200;

pub fn server_label(n: u64) -> String {
    format!("{SERVER_PREFIX}{n}")
}

pub fn is_server_label(label: &str) -> bool {
    label
        .strip_prefix(SERVER_PREFIX)
        .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

/// Whether `u` belongs to `origin` (e.g. `http://127.0.0.1:50123`). Opaque origins (`data:`, `about:`,
/// `blob:null/…`) serialise as "null" and never match.
pub fn same_origin(u: &Url, origin: &str) -> bool {
    let o = u.origin();
    o.is_tuple() && o.ascii_serialization() == origin
}

/// What to do with a `window.open` / `target="_blank"` request.
#[derive(Debug, PartialEq, Eq)]
pub enum NewWindow {
    /// A new app window on this URL.
    App,
    /// The system browser.
    Browser,
    /// Nothing (`about:`, `blob:`, `data:`, `javascript:`, `file:`, …).
    Ignore,
}

/// `opener` is the page that asked (the URL its window shows), `server_origin` the connected server's
/// origin, `target` the URL to open. Only a page of the connected server gets an app window, and only
/// for a URL of that same server; other web URLs go to the system browser, the rest is ignored.
pub fn new_window_action(
    opener: Option<&Url>,
    server_origin: Option<&str>,
    target: &Url,
) -> NewWindow {
    let web = matches!(target.scheme(), "http" | "https");
    if let Some(server) = server_origin {
        if web && same_origin(target, server) && opener.is_some_and(|p| same_origin(p, server)) {
            return NewWindow::App;
        }
    }
    if web || target.scheme() == "mailto" {
        NewWindow::Browser
    } else {
        NewWindow::Ignore
    }
}

/// The URL that "New Window" and "Open in Browser" use: what the window shows (hash included) if that
/// is a page of the server, else the server's start page.
pub fn page_or_root(current: Option<&Url>, server_origin: &str, root: &Url) -> Url {
    match current {
        Some(u) if same_origin(u, server_origin) => u.clone(),
        _ => root.clone(),
    }
}

/// Window title of a server window: `<page title> — <connection name>`. The page title is reduced to
/// one line (control characters and runs of white space become one space) and cut at 200 characters;
/// an empty one becomes "stemview".
pub fn compose_title(page_title: &str, connection: &str) -> String {
    let one_line: String = page_title
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let mut t = one_line.split_whitespace().collect::<Vec<_>>().join(" ");
    if let Some((i, _)) = t.char_indices().nth(MAX_TITLE_CHARS) {
        t.truncate(i);
        t = format!("{}…", t.trim_end());
    }
    if t.is_empty() {
        t = APP_TITLE.to_string();
    }
    format!("{t} — {connection}")
}

/// A window frame in logical pixels: top-left corner and size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

/// A cascaded window may shrink to this fraction of the window it comes from, to stay on the screen.
const MIN_SHRINK: f64 = 0.75;

/// Frame for a new window cascaded from `from`, the window that asked for it: one [`CASCADE_STEP`]
/// down and right of it, then further steps while another window already sits there (`taken`: top-left
/// corners of the open windows). The new window has the size of `from`, cut where it would reach past
/// the right or bottom edge of the screen's work area (`area`). If that would leave less than 3/4 of
/// the width or height, or the place is off the area, the cascade starts again at the area's top-left
/// corner.
pub fn cascade(from: Frame, area: Option<Frame>, taken: &[(f64, f64)]) -> Frame {
    let free = |x: f64, y: f64| {
        !taken
            .iter()
            .any(|t| (t.0 - x).abs() < CASCADE_STEP / 2.0 && (t.1 - y).abs() < CASCADE_STEP / 2.0)
    };
    let fit = |x: f64, y: f64| match area {
        Some(a) => Frame {
            x,
            y,
            w: from.w.min(a.x + a.w - x),
            h: from.h.min(a.y + a.h - y),
        },
        None => Frame {
            x,
            y,
            w: from.w,
            h: from.h,
        },
    };
    let (mut x, mut y) = (from.x, from.y);
    for _ in 0..(MAX_WINDOWS * 4) {
        (x, y) = (x + CASCADE_STEP, y + CASCADE_STEP);
        if let Some(a) = area {
            let f = fit(x, y);
            let fits =
                x >= a.x && y >= a.y && f.w >= from.w * MIN_SHRINK && f.h >= from.h * MIN_SHRINK;
            if !fits {
                (x, y) = (a.x, a.y);
            }
        }
        if free(x, y) {
            break;
        }
    }
    fit(x, y)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SERVER: &str = "http://127.0.0.1:50123";

    fn u(s: &str) -> Url {
        Url::parse(s).unwrap()
    }

    #[test]
    fn labels() {
        assert_eq!(server_label(1), "server-1");
        assert!(is_server_label("server-1"));
        assert!(is_server_label("server-16"));
        for l in [
            "main",
            "server-",
            "server-x",
            "server-1a",
            "Server-1",
            "server--1",
        ] {
            assert!(!is_server_label(l), "{l}");
        }
    }

    #[test]
    fn same_server_page_and_url_opens_an_app_window() {
        let page = u("http://127.0.0.1:50123/#ds=a&k=mrad");
        for target in [
            "http://127.0.0.1:50123/#ds=scan1&k=mrad",
            "http://127.0.0.1:50123/",
            "http://127.0.0.1:50123/?x=1#ds=b&k=nm",
        ] {
            assert_eq!(
                new_window_action(Some(&page), Some(SERVER), &u(target)),
                NewWindow::App,
                "{target}"
            );
        }
    }

    #[test]
    fn other_origins_go_to_the_browser() {
        let page = u("http://127.0.0.1:50123/");
        for target in [
            "http://127.0.0.1:50124/",  // other port
            "http://localhost:50123/",  // other host name, same server
            "https://127.0.0.1:50123/", // other scheme
            "https://example.org/paper.pdf",
            "mailto:someone@example.org",
        ] {
            assert_eq!(
                new_window_action(Some(&page), Some(SERVER), &u(target)),
                NewWindow::Browser,
                "{target}"
            );
        }
    }

    #[test]
    fn only_a_server_page_may_ask() {
        let target = u("http://127.0.0.1:50123/#ds=a");
        for opener in [
            "tauri://localhost/index.html",
            "http://tauri.localhost/index.html",
            "about:blank",
            "http://127.0.0.1:50124/",
            "https://example.org/",
        ] {
            assert_eq!(
                new_window_action(Some(&u(opener)), Some(SERVER), &target),
                NewWindow::Browser,
                "{opener}"
            );
        }
        assert_eq!(
            new_window_action(None, Some(SERVER), &target),
            NewWindow::Browser
        );
        // nothing connected: as before, the browser
        let page = u("http://127.0.0.1:50123/");
        assert_eq!(
            new_window_action(Some(&page), None, &target),
            NewWindow::Browser
        );
    }

    #[test]
    fn non_web_urls_are_ignored() {
        let page = u("http://127.0.0.1:50123/");
        for target in [
            "about:blank",
            "blob:http://127.0.0.1:50123/5f0c6c43",
            "data:text/html,<p>x",
            "javascript:alert(1)",
            "file:///etc/passwd",
            "tauri://localhost/index.html",
        ] {
            assert_eq!(
                new_window_action(Some(&page), Some(SERVER), &u(target)),
                NewWindow::Ignore,
                "{target}"
            );
        }
        // opaque origins never count as the server
        assert_eq!(
            new_window_action(Some(&u("data:,x")), Some("null"), &u("data:,y")),
            NewWindow::Ignore
        );
    }

    #[test]
    fn page_or_root_keeps_the_hash() {
        let root = u("http://127.0.0.1:50123/");
        let cur = u("http://127.0.0.1:50123/#ds=scan1&k=mrad");
        assert_eq!(page_or_root(Some(&cur), SERVER, &root), cur);
        for other in [
            "tauri://localhost/index.html",
            "about:blank",
            "http://127.0.0.1:1/",
        ] {
            assert_eq!(
                page_or_root(Some(&u(other)), SERVER, &root),
                root,
                "{other}"
            );
        }
        assert_eq!(page_or_root(None, SERVER, &root), root);
    }

    #[test]
    fn titles() {
        assert_eq!(
            compose_title("scan1 — stemview", "workstation"),
            "scan1 — stemview — workstation"
        );
        assert_eq!(compose_title("", "local data"), "stemview — local data");
        assert_eq!(compose_title("  \n\t ", "w"), "stemview — w");
        assert_eq!(compose_title(" a\n\tb\u{7}  c ", "w"), "a b c — w");
        let long = "µ".repeat(300);
        let t = compose_title(&long, "w");
        assert_eq!(t, format!("{}… — w", "µ".repeat(200)));
    }

    const AREA: Frame = Frame {
        x: 0.0,
        y: 25.0,
        w: 1920.0,
        h: 1055.0,
    };

    fn frame(x: f64, y: f64, w: f64, h: f64) -> Frame {
        Frame { x, y, w, h }
    }

    #[test]
    fn cascade_steps_down_right() {
        let from = frame(100.0, 100.0, 800.0, 600.0);
        let next = frame(128.0, 128.0, 800.0, 600.0);
        assert_eq!(cascade(from, Some(AREA), &[(100.0, 100.0)]), next);
        assert_eq!(cascade(from, None, &[]), next);
        // the place is taken (a window opened from here before): one step further
        assert_eq!(
            cascade(from, Some(AREA), &[(100.0, 100.0), (128.0, 128.0)]),
            frame(156.0, 156.0, 800.0, 600.0)
        );
        // "taken" is approximate (window managers round positions)
        assert_eq!(
            cascade(from, Some(AREA), &[(100.0, 100.0), (130.0, 127.0)]),
            frame(156.0, 156.0, 800.0, 600.0)
        );
    }

    #[test]
    fn cascade_shrinks_a_little_at_the_screen_edge() {
        // a window almost as big as the screen (as on a laptop): a step, a bit smaller
        let area = frame(0.0, 33.0, 1465.0, 949.0);
        let main = frame(12.0, 46.0, 1440.0, 900.0);
        let second = cascade(main, Some(area), &[(12.0, 46.0)]);
        assert_eq!(second, frame(40.0, 74.0, 1425.0, 900.0));
        let third = cascade(second, Some(area), &[(12.0, 46.0), (40.0, 74.0)]);
        assert_eq!(third, frame(68.0, 102.0, 1397.0, 880.0));
        // a new window from the main window again: the next free place
        let taken = [(12.0, 46.0), (40.0, 74.0), (68.0, 102.0)];
        assert_eq!(
            cascade(main, Some(area), &taken),
            frame(96.0, 130.0, 1369.0, 852.0)
        );
    }

    #[test]
    fn cascade_wraps_at_the_screen_edge() {
        // 1428 + 800 > 1920 by far: back to the area's top-left corner, full size
        let from = frame(1400.0, 400.0, 800.0, 600.0);
        assert_eq!(
            cascade(from, Some(AREA), &[]),
            frame(0.0, 25.0, 800.0, 600.0)
        );
        assert_eq!(
            cascade(from, Some(AREA), &[(0.0, 25.0)]),
            frame(28.0, 53.0, 800.0, 600.0)
        );
        // bottom edge
        let from = frame(0.0, 700.0, 800.0, 600.0);
        assert_eq!(
            cascade(from, Some(AREA), &[]),
            frame(0.0, 25.0, 800.0, 600.0)
        );
        // a window on another screen, left of the area
        let from = frame(-2000.0, 100.0, 800.0, 600.0);
        assert_eq!(
            cascade(from, Some(AREA), &[]),
            frame(0.0, 25.0, 800.0, 600.0)
        );
    }

    #[test]
    fn cascade_of_a_window_bigger_than_the_screen() {
        let from = frame(0.0, 25.0, 2000.0, 1200.0);
        assert_eq!(
            cascade(from, Some(AREA), &[(0.0, 25.0)]),
            frame(28.0, 53.0, 1892.0, 1027.0)
        );
        // much bigger: only the corner is left, cut to the area
        let from = frame(0.0, 25.0, 4000.0, 3000.0);
        assert_eq!(
            cascade(from, Some(AREA), &[]),
            frame(0.0, 25.0, 1920.0, 1055.0)
        );
    }

    #[test]
    fn cascade_ends_even_when_everything_is_taken() {
        let taken: Vec<(f64, f64)> = (0..200)
            .map(|k| (k as f64 * CASCADE_STEP, 25.0 + k as f64 * CASCADE_STEP))
            .collect();
        let from = frame(0.0, 25.0, 1000.0, 800.0);
        let f = cascade(from, Some(AREA), &taken);
        assert!(f.x >= AREA.x && f.y >= AREA.y && f.w <= 1000.0, "{f:?}");
    }
}
