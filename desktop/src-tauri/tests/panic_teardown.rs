//! The panic hook kills every child process group. Separate test binary (= separate process), because
//! the hook kills *all* registered children, which would disturb tests running in parallel.

use std::process::Command;
use std::time::{Duration, Instant};

use stemview_desktop_lib::session::{Log, Proc};

#[test]
fn panic_hook_kills_child_process_groups() {
    stemview_desktop_lib::install_emergency_teardown();
    let mut cmd = Command::new("/bin/sh");
    cmd.arg("-c").arg("sleep 30 & wait"); // leader + a background member in the same group
    let mut p = Proc::spawn("server", cmd, &Log::default()).unwrap();
    let pgid = p.pid() as i32;
    std::thread::sleep(Duration::from_millis(200));
    assert_eq!(
        unsafe { libc::killpg(pgid, 0) },
        0,
        "group should be running"
    );

    let r = std::thread::spawn(|| panic!("simulated crash")).join();
    assert!(r.is_err());

    let t0 = Instant::now();
    while p.exited().is_none() && t0.elapsed() < Duration::from_secs(3) {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(
        p.exited().is_some(),
        "leader still running after the panic hook"
    );
    // the background `sleep` is gone too: no process left in the group
    assert_eq!(
        unsafe { libc::killpg(pgid, 0) },
        -1,
        "group member survived"
    );
}
