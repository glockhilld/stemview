// Connections page of the stemview desktop app. Plain script, no framework, no build step.
// Talks to the Rust side only through the app's own commands (see src-tauri/src/lib.rs).
'use strict';

const invoke = (cmd, args) => {
  const t = window.__TAURI_INTERNALS__;
  if (!t) return Promise.reject(new Error('This page only works inside the stemview desktop app.'));
  return t.invoke(cmd, args || {});
};

const $ = (id) => document.getElementById(id);
const show = (el, on) => el.classList.toggle('hidden', !on);
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
};

let conns = [];
let attempt = 0;      // id of the current connect attempt; 0 = none
let pollTimer = null;
let t0 = 0;

const isMac = /Mac/.test(navigator.platform || navigator.userAgent);
$('kbdConn').textContent = isMac ? '⇧⌘K' : 'Ctrl+Shift+K';

function showView(name) {
  show($('listView'), name === 'list');
  show($('missingView'), name === 'missing');
  show($('busyView'), name === 'busy');
}

function showBanner(msg, log) {
  $('bannerText').textContent = msg;
  const text = (log || []).join('\n');
  $('bannerLog').textContent = text;
  show($('bannerLogWrap'), text.length > 0);
  show($('banner'), true);
}

function hideBanner() {
  show($('banner'), false);
}

async function refresh() {
  let r;
  try {
    r = await invoke('list_connections');
  } catch (e) {
    showBanner(String(e));
    return;
  }
  $('cfgPath').textContent = r.path;
  show($('footer'), r.exists);
  if (!r.exists) {
    $('missingPath').textContent = r.path;
    $('example').textContent = r.example;
    showView('missing');
    return;
  }
  conns = r.connections;
  if (r.error) showBanner('The connections file has an error:\n' + r.error);
  render();
  showView('list');
  const first = document.querySelector('.conn');
  if (first && !attempt) first.focus();
}

function render() {
  const list = $('list');
  list.textContent = '';
  conns.forEach((c, i) => {
    const b = el('button', 'conn');
    b.dataset.name = c.name;
    b.setAttribute('role', 'option');
    const summary = el('span', 'summary', c.summary);
    summary.title = c.summary;
    b.append(el('span', 'badge ' + c.type, c.type), el('span', 'name', c.name),
             el('span', 'go', i < 9 ? `${i + 1}  ↵` : '↵'), summary);
    b.addEventListener('click', () => connect(c.name));
    b.addEventListener('focus', () => select(b));
    b.addEventListener('mouseenter', () => b.focus({ preventScroll: true }));
    list.append(b);
  });
  show($('empty'), conns.length === 0);
}

function select(b) {
  document.querySelectorAll('.conn.sel').forEach((x) => x.classList.remove('sel'));
  b.classList.add('sel');
}

function stopPoll() {
  clearInterval(pollTimer);
  pollTimer = null;
}

async function poll() {
  let st;
  try {
    st = await invoke('status');
  } catch {
    return;
  }
  if (st.stage) $('busyStage').textContent = st.stage;
  $('busyTime').textContent = `${Math.round((Date.now() - t0) / 1000)} s`;
  const log = $('busyLog');
  const text = st.log.join('\n');
  if (log.textContent !== text) {
    const atEnd = log.scrollTop + log.clientHeight >= log.scrollHeight - 4;
    log.textContent = text;
    if (atEnd) log.scrollTop = log.scrollHeight;
  }
  return st;
}

function startBusy(name) {
  hideBanner();
  $('busyName').textContent = name;
  $('busyStage').textContent = 'Starting…';
  $('busyLog').textContent = '';
  $('busyTime').textContent = '';
  showView('busy');
  t0 = Date.now();
  stopPoll();
  poll();
  pollTimer = setInterval(poll, 250);
  $('cancelBtn').focus();
}

async function connect(name) {
  if (attempt) return;
  const id = (attempt = Date.now());
  startBusy(name);
  try {
    const url = await invoke('connect', { name });
    if (attempt !== id) return;
    stopPoll();
    $('busyStage').textContent = `Connected — loading ${url}`;   // the window now navigates there
  } catch (e) {
    if (attempt !== id) return;   // cancelled by the user meanwhile
    stopPoll();
    attempt = 0;
    const msg = String(e);
    if (msg === 'cancelled') {
      showView('list');
      return;
    }
    let log = [];
    try { log = (await invoke('status')).log; } catch { /* ignore */ }
    await refresh();
    showBanner(`Could not connect to “${name}”.\n\n${msg}`, log);
  }
}

async function cancel() {
  if (!attempt) return;
  attempt = 0;
  stopPoll();
  try { await invoke('disconnect'); } catch { /* ignore */ }
  await refresh();
}

/** After a reload of this page while a connection attempt is still running in the app. */
async function followRunning(name) {
  const id = (attempt = Date.now());
  startBusy(name);
  const tick = async () => {
    if (attempt !== id) return;
    const st = await poll();
    if (st && st.state !== 'connecting') {
      stopPoll();
      attempt = 0;
      if (st.state === 'failed') showBanner(st.error || 'Connection failed', st.log);
      if (st.state !== 'connected') await refresh();
    }
  };
  stopPoll();
  pollTimer = setInterval(tick, 300);
}

$('cancelBtn').addEventListener('click', cancel);
$('reloadBtn').addEventListener('click', () => { hideBanner(); refresh(); });
$('createBtn').addEventListener('click', async () => {
  try { await invoke('create_template'); } catch (e) { showBanner(String(e)); }
  refresh();
});
const openConfig = async () => {
  try { await invoke('open_config'); } catch (e) { showBanner(String(e)); }
  refresh();
};
$('openBtn').addEventListener('click', openConfig);
$('openBtn2').addEventListener('click', openConfig);

document.addEventListener('keydown', (ev) => {
  if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
  if (attempt) {
    if (ev.key === 'Escape') { ev.preventDefault(); cancel(); }
    return;
  }
  const items = [...document.querySelectorAll('.conn')];
  if (!items.length || $('listView').classList.contains('hidden')) return;
  const cur = items.indexOf(document.activeElement);
  if (ev.key === 'ArrowDown' || ev.key === 'ArrowUp') {
    ev.preventDefault();
    const d = ev.key === 'ArrowDown' ? 1 : -1;
    items[(cur + d + items.length) % items.length].focus();
  } else if (/^[1-9]$/.test(ev.key) && items[+ev.key - 1]) {
    ev.preventDefault();
    connect(items[+ev.key - 1].dataset.name);
  }
});

(async () => {
  let st = null;
  try { st = await invoke('status'); } catch { /* shown by refresh() */ }
  await refresh();
  if (!st) return;
  if (st.state === 'failed' && st.error) showBanner(st.error, st.log);
  else if (st.state === 'connecting' && st.name) followRunning(st.name);
})();
