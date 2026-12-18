# stemview desktop

A small [Tauri v2](https://v2.tauri.app) app for macOS and Linux that connects to a stemview server and
shows its web UI in native windows, so you no longer open an SSH tunnel and a browser by hand.

The app is a connection manager plus one or more windows on one connection:

1. The main window opens on the bundled **Connections** page (`ui/`: plain HTML/CSS/JS, no framework, no build
   step). It lists the entries of `connections.toml`.
2. Picking one brings the connection up: SSH tunnel, local server, or nothing for a plain URL. The app then
   polls the server until it answers.
3. The main window navigates to `http://127.0.0.1:<port>/`, the frontend **served by the server itself**. The
   app does not bundle the stemview frontend, so client and server versions always match and no CORS
   setup is needed.
4. The server page can open more windows on the same server, e.g. one per dataset (see
   [Windows](#windows)).

Menu **Connection**:

| Item | Keys | Does |
|---|---|---|
| **New Window** | <kbd>⌘N</kbd> / <kbd>Ctrl+N</kbd> | a copy of the focused window: same URL, hash included (same dataset and view); disabled while not connected |
| **Connections…** | <kbd>⇧⌘K</kbd> / <kbd>Ctrl+Shift+K</kbd> | closes the connection and the extra windows and shows the list in the main window (opens it again if it was closed) |
| **Open in Browser** | <kbd>⇧⌘O</kbd> / <kbd>Ctrl+Shift+O</kbd> | opens the focused window's page in the system browser; the tunnel stays up for as long as the app runs. This matters on Linux, where WebGL in WebKitGTK is weak |
| **Reload** | <kbd>⌘R</kbd> / <kbd>Ctrl+R</kbd> | reloads the focused window |

On macOS the **Window** menu lists the open windows.

## Configuration

`$XDG_CONFIG_HOME/stemview/connections.toml`, by default `~/.config/stemview/connections.toml`. This
location is the same on macOS and Linux (not `~/Library`). If the file does not exist, the Connections
page shows an example and can create a commented template. The file is read again every time the page is
shown, so you can edit it and press **Reload**.

```toml
[[connection]]
name = "workstation"
type = "ssh"              # ssh | local | url
host = "myalias"          # host or ~/.ssh/config alias
remote_port = 9123        # port of `stemview serve` on the remote (default 9123)
ssh_args = ["-i", "~/.ssh/key"]                  # optional extra ssh arguments
start = "~/.local/bin/stemview serve ~/configs --port {remote_port} --detach --replace"   # optional

[[connection]]
name = "local data"
type = "local"
command = "uv run stemview serve ~/data/configs --port {port}"   # {port} = free local port chosen by the app
timeout = 120             # optional, seconds to wait for the server (default 30)

[[connection]]
name = "already running"
type = "url"
url = "http://127.0.0.1:9123/"
```

| Key | Types | Meaning |
|---|---|---|
| `name` | all | Label on the Connections page; must be unique |
| `type` | all | `ssh`, `local` or `url` |
| `timeout` | all | Seconds to wait for the server to answer the health check (default 30) |
| `host` | ssh | Host name or `~/.ssh/config` alias |
| `remote_port` | ssh | Port the stemview server listens on (on the remote's 127.0.0.1), default 9123 |
| `ssh_args` | ssh | Extra arguments for every `ssh` call, e.g. `["-i", "~/.ssh/key", "-o", "IdentitiesOnly=yes"]`; a leading `~` is expanded |
| `start` | ssh | Command run on the remote before the tunnel is opened; `{remote_port}` is replaced |
| `command` | local | Shell command (`sh -c`) that starts a server; must contain `{port}` |
| `url` | url | `http://` URL of a running server (https: only a TCP connect is checked) |

Unknown keys and wrong types are reported as errors on the Connections page, so typos do not go unnoticed.

### ssh

The app uses the **system `ssh`**, so `~/.ssh/config`, keys, ssh-agent and ProxyJump all work as they do
in a terminal. If `start` is set, the app first runs

```text
ssh -o BatchMode=yes -o ConnectTimeout=15 -o ControlMaster=no <ssh_args> -- <host> '<start>'
```

and waits up to 60 s for it to finish. If it exits with a non-zero status, the app shows its output. The
command must return: `stemview serve ... --detach --replace` does that. It restarts the server in the
background, returns once the new one listens (or fails with the reason, e.g. a broken config or a busy
port), and keeps a pid file and a log in `~/.local/state/stemview/` on the remote. Then the tunnel is
opened:

```text
ssh -N -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3
    -o ConnectTimeout=15 -o ControlMaster=no -o ControlPath=none
    -L <free local port>:127.0.0.1:<remote_port> <ssh_args> -- <host>
```

- The local port is chosen by the OS (bind `127.0.0.1:0`), so it never clashes with a hand-made
  `-L 9123:...` tunnel used with a browser.
- `BatchMode=yes`: there is no password prompt, so authentication must work non-interactively (key,
  agent). An auth failure is reported at once, with ssh's message.
- `ControlPath=none`: the tunnel never runs through an existing ControlMaster. Through a master, the port
  forward would belong to the master process and would outlive the tunnel, so closing the connection would
  not free the port. This option also keeps the tunnel from becoming a master that your other sessions then
  depend on. The `start` command may use an existing master.
- The remote server is never stopped by the app. It keeps running after you disconnect or quit.

### local

`command` runs via `/bin/sh -c` in your home directory, with `{port}` replaced by a free local port. GUI
apps on macOS start with a minimal `PATH`, so `~/.local/bin`, `~/.cargo/bin`, `~/.pixi/bin`,
`/opt/homebrew/bin` and `/usr/local/bin` are appended when they exist. Use absolute paths for anything
else. The server is stopped when you disconnect or quit the app.

### Health check

Every 300 ms the app sends `GET /api/v1/info` and, if that is not 200 (the current server does not have it
yet), `GET /api/datasets/`. The first 200 means the server is ready. While it waits, the page shows the
stage, the elapsed time and the live ssh / server output. If a process exits early, or no answer comes
within `timeout`, the page shows the reason and the last lines of output.

## Windows

The main window (`main`) shows the Connections page and, once connected, the server page. A server page
opens another window on the same server with `window.open`; the web client does this for "open in new
window" on a dataset:

```js
window.open(`${location.origin}/#ds=${id}&k=${unit}`, "_blank");
```

In a browser this opens a tab. In the app, a `window.open` (or a `target="_blank"` link) whose URL has
the **connected server's origin**, requested **by a page of that server**, opens a new app window
`server-<n>` on that URL. Everything else goes to the system browser as before (`http:`, `https:`,
`mailto:`) or is ignored (`about:`, `blob:`, `data:`, …). WebKit itself never opens the window, so
`window.open` returns `null` in the page, as with `noopener`: the page must not take that for a blocked
popup.

- A new window has the size of the window that asked and is cascaded from it (28 px right and down,
  past windows already there). Where that would reach past the screen edge, it is made a little smaller
  (down to 3/4); if that is not enough, the cascade starts again at the top-left of the screen.
- At most 16 windows are open at once (the main window included). Further requests are refused and
  logged (`stemview-desktop: window: …` on stderr).
- Each window's title is `<page title> — <connection name>`; the page sets `document.title`
  (`"<dataset name> — stemview"`), so a window shows e.g. `scan1 — stemview — workstation`. The
  Connections page keeps the title `stemview`.
- Every window gets the same guards as the main window's server page: navigation only within the server
  origin, other links to the system browser, the same `window.open` rule, downloads through the save
  dialog. Only the main window may show the bundled Connections page.

All windows share the one connection.

| Event | Result |
|---|---|
| Close an extra window | only that window closes |
| Close the main window while extra windows are open | the connection and the extra windows stay; **Connections…** opens the main window again |
| Close the last window, Cmd-Q / Quit | the connection is torn down and the app quits |
| **Connections…**, disconnect | the extra windows close; the main window shows the Connections page |
| The tunnel or local server dies | the same; the Connections page says why (the main window is opened again if it was closed) |

## Lifecycle

- Every child (`ssh`, the `start` command, the local server) runs in its own process group. Disconnecting
  sends SIGTERM to the whole group (e.g. `sh` → `uv` → `python`), then SIGKILL after 2 s.
- Closing the last window, Cmd-Q / Quit, SIGINT / SIGTERM / SIGHUP and panics all kill every child.
  SIGKILL on the app cannot be caught; children survive it.
- If the tunnel or local server dies while you view it, the extra windows close and the main window
  returns to the Connections page and shows why.

## Downloads

The web client exports images and data the way a browser expects, `<a download="name.png" href="blob:…">`.
In the app this opens a native save dialog:

1. WebKit hands the download to the app. It is accepted only while the window that starts it shows the
   connected server's page, and only for `blob:` URLs of that server's origin or for `data:` URLs.
   Everything else is refused and logged: downloads from the Connections page or any other origin,
   `http:` links with `download`, responses with `Content-Disposition: attachment`.
2. WebKit writes the file into a private staging directory (`$TMPDIR/stemview-desktop-<pid>-<n>/`, mode
   0700).
3. When the file is complete, a save dialog offers the page's file name, as a sheet on the window that
   started the download (macOS). It opens in the folder you used last in this app session, at first in
   Downloads. **Save** moves the file there; the dialog asks before replacing a file. **Cancel** deletes
   it. If several downloads arrive, from one window or several, the dialogs come one after another.

The suggested name is reduced to a plain file name: the last path component, without control or bidi
characters and leading dots, at most 255 bytes. If nothing is left, the name is `stemview-export`.

The dialog appears after the transfer, not before. The download hook must name the destination
synchronously, inside a WebKit callback on the main thread. A blocking dialog there would deadlock or run a
nested modal loop. So a worker thread asks the event loop to open the dialog and waits for the answer, and
the window stays responsive.

Closed windows: if the window that started a download is closed before the file is complete, WebKit no
longer reports it, so the download is dropped and its staged file removed. If the window is closed after
that, while the file waits for its turn, the dialog opens on the focused (or main) window instead.

Fallback: the file goes to Downloads as `name.png`, `name (1).png`, … (never overwriting) if the dialog
cannot be shown (no window, event loop gone, or `STEMVIEW_DESKTOP_SAVE_DIALOG=0`), if its window is
closed while the dialog is open (the dialog then gives up after a second), or if the chosen place cannot
be written. If the staging directory cannot be created, WebKit writes straight to Downloads under
such a name. If WebKit reports a failed download, nothing is saved. Every case is logged on stderr
(`stemview-desktop: download: …`). The staging directory is removed on exit and on SIGINT / SIGTERM /
SIGHUP.

| | macOS (WKWebView) | Linux (WebKitGTK 4.1) |
|---|---|---|
| Path | staging, then save dialog: `NSSavePanel` sheet via `rfd` | the same, with the GTK 3 file chooser via `rfd` (the backend Tauri's dialog plugin uses) |
| Status | tested with the self-test below: `blob:` up to 20 MB, `data:`, refusals, Downloads fallback, a second window, a window closed with its sheet open | untested. If the dialog misbehaves, `STEMVIEW_DESKTOP_SAVE_DIALOG=0` saves straight to Downloads |

On macOS, WebKit marks downloaded files with the quarantine attribute, as Safari does.

## Security

- Only the bundled Connections page can call the app's six commands (`list_connections`,
  `create_template`, `open_config`, `status`, `connect`, `disconnect`). `build.rs` declares them in an app
  manifest, which makes Tauri enforce the ACL for app commands. The only capability
  (`capabilities/connections.json`) grants them to the local `tauri://` origin and has no `remote` entry.
- The server page (`http://127.0.0.1:<port>/`) gets no Tauri API, in any window: `withGlobalTauri` is
  off, and every IPC call from that origin is rejected, including core plugin commands. The capability
  names only the window `main` (`"windows": ["main"]`), so the extra windows `server-<n>` get no command
  at all, whatever they show.
- The main window may only navigate within the bundled page and the connected server's origin; the extra
  windows only within the server's origin (never to the bundled page). Other links go to the system
  browser.
- `window.open` opens an app window only for a URL of the connected server's origin, asked for by a page
  of that origin; every other URL goes to the system browser (web URLs) or nowhere. Each new window is a
  fresh webview built by the app with the same handlers as the main window, not a child webview sharing
  its opener's WebKit configuration (which on macOS would also share the opener's IPC handler). At most
  16 windows.
- Downloads (see above) are accepted only from a server page and only for its own `blob:` URLs or
  `data:` URLs. The suggested name is reduced to a plain file name, and the file goes only where you pick
  it in the save dialog (or, as a fallback, to Downloads under a new name). All of this runs in Rust
  (`downloads.rs`). The page gets no API for it, and no dialog plugin is registered, so there are no new
  IPC commands.
- The bundled page has a strict CSP. Remote pages are not affected by it.

## Build and run

Requirements: Rust ≥ 1.77 and the Tauri CLI. You don't need to install the CLI globally: from `desktop/`, run it
with `pnpm dlx @tauri-apps/cli@^2 <cmd>` or `npx @tauri-apps/cli@^2 <cmd>`.

```bash
cd desktop
pnpm dlx @tauri-apps/cli@^2 dev                          # run in development
pnpm dlx @tauri-apps/cli@^2 build                        # release bundles (.app/.dmg, .deb/.AppImage/.rpm)
pnpm dlx @tauri-apps/cli@^2 build --debug --bundles app  # quick debug .app

cd src-tauri
cargo test        # config parsing, argv, port substitution, health check, local/url flows, teardown,
                  # download policy, file names, new-window policy, window titles, cascade
cargo run         # debug build of the window; the Connections page is embedded (no dev server)
```

The app icon is generated from `icon.svg` with `pnpm dlx @tauri-apps/cli@^2 icon icon.svg -o src-tauri/icons`.
Only the desktop sizes are kept.

### Headless use

The binary can bring a connection up without a window. This is handy for scripts and for checking a
config:

```bash
stemview-desktop --list                    # print the configured connections
stemview-desktop --connect workstation     # prints http://127.0.0.1:<port>/ once the server answers,
                                           # keeps the tunnel until Enter / EOF on stdin / Ctrl-C
stemview-desktop --config other.toml ...   # use another config file
```

In the bundled macOS app the binary is `stemview.app/Contents/MacOS/stemview-desktop`.

### GUI self-test (debug builds only)

`STEMVIEW_DESKTOP_SELFTEST=<connection name> stemview-desktop` drives the real windows and prints
`SELFTEST ...` lines on stderr; a failed check prints `SELFTEST FAIL ...` and exits with status 1. It
clicks the connection on the Connections page, waits for the server page, then checks that the bundled
page can call the commands and the server page cannot. Then it tests windows:

- `window.open(<server>/#ds=selftest&k=mrad)` from the server page opens `server-<n>` on exactly that URL;
  its title follows the page title (`<page title> — <connection name>`), and it has no Tauri API;
- `window.open` of another origin (another port, `https://example.org/`) opens no window and would go to
  the browser (during the self-test, URLs for the browser are only logged: `SELFTEST browser would open …`);
- **New Window** on the second window opens a copy on the same URL, cascaded, about the same size.

Finally it runs **Connections…**, checks that only the main window is left, on the Connections page,
and quits. `STEMVIEW_DESKTOP_SELFTEST_END` ends differently:

| Value | Ending |
|---|---|
| `close` | closes the main window (the connection and the other windows must stay), then the others: the app quits by itself and tears the connection down (check from outside that the children are gone) |
| `reopen` | closes the main window, then runs **Connections…**: the main window opens again |
| `lost` | closes the main window, then kills the local server / tunnel (needs a `local` or `ssh` connection): the main window comes back with "Connection lost", the others close |
| `exit` | quits |
| `stay` | stays connected (to test signals from outside) |

`STEMVIEW_DESKTOP_SELFTEST_DOWNLOADS=<dir>` also tests downloads. It starts one download on the Connections
page (must be refused). On the server page it starts a 20 MB `blob:`, a `data:` URL with a hostile name, one
to cancel, the first name again, and an `http:` link (must be refused); then one from the second window,
whose dialog must belong to that window. The save dialog is answered without showing it: saved into
`<dir>`, or cancelled if the name contains "cancel". `SELFTEST dialog name=… parent=… dir=…` lines show
what the dialog would offer and on which window. With `=dialog` it starts one download and shows the real
dialog; click Save or Cancel within 100 s. It also checks that the main thread keeps running while the
dialog is open (`SELFTEST main thread alive`). With `=dialog-close` it shows the real dialog on the second
window and closes that window after 3 s: the file must land in Downloads. Run that one with `HOME` set to
a scratch directory, so that "Downloads" is `$HOME/Downloads` there.

A quick stand-in for a server is enough: anything that answers `GET /api/v1/info` with 200 and serves a
page at `/`, plus a `url` connection to it in a config passed with `--config`. Use a `local` connection
running such a server for `lost` and `close`.

None of this is compiled into release builds.

### Linux

Tauri on Linux uses WebKitGTK 4.1. Build dependencies:

```bash
# Debian / Ubuntu (22.04+)
sudo apt install libwebkit2gtk-4.1-dev build-essential curl wget file libxdo-dev libssl-dev librsvg2-dev
# Fedora
sudo dnf install webkit2gtk4.1-devel openssl-devel curl wget file libxdo-devel librsvg2-devel
sudo dnf group install "c-development"
# Arch
sudo pacman -S webkit2gtk-4.1 base-devel curl wget file openssl xdotool librsvg
```

At runtime the app needs `libwebkit2gtk-4.1-0`, `libgtk-3-0`, `openssh-client` (the `.deb` declares them)
and `xdg-open` (for **Open in Browser** and **Edit…**).

The Linux build has not been tested yet. Known WebKitGTK issues:

- WebGL can be slow or missing. Use **Open in Browser**.
- On some NVIDIA / Wayland setups the window stays blank. Try `WEBKIT_DISABLE_DMABUF_RENDERER=1` or
  `WEBKIT_DISABLE_COMPOSITING_MODE=1`.

## Files

| Path | Purpose |
|---|---|
| `ui/` | bundled Connections page (`index.html`, `app.js`, `style.css`) |
| `src-tauri/src/config.rs` | `connections.toml`: location, parsing/validation, template, `{port}`, `~`, ssh argv, free port |
| `src-tauri/src/session.rs` | child processes and process groups, health check, connect / teardown |
| `src-tauri/src/lib.rs` | Tauri glue: commands, windows, navigation policy, menu, lifecycle, debug self-test |
| `src-tauri/src/windows.rs` | several windows: `window.open` policy, window titles, cascade (pure, unit-tested) |
| `src-tauri/src/downloads.rs` | downloads: URL / origin policy, file names, staging, save dialog per window, fallback |
| `src-tauri/src/main.rs` | CLI: GUI, `--list`, `--connect`, `--config` |
| `src-tauri/capabilities/connections.json` | the only capability: app commands for the local page in the window `main` |
| `src-tauri/tests/panic_teardown.rs` | the panic hook kills child process groups |
| `icon.svg` | icon source |
