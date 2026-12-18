fn main() {
    // Declaring the app commands makes Tauri generate `allow-<command>` permissions for them and
    // enforce the ACL: a command can then only be called from a webview that a capability grants it to
    // (here: the bundled Connections page, see capabilities/connections.json).
    tauri_build::try_build(tauri_build::Attributes::new().app_manifest(
        tauri_build::AppManifest::new().commands(&[
            "list_connections",
            "create_template",
            "open_config",
            "status",
            "connect",
            "disconnect",
        ]),
    ))
    .expect("failed to run tauri-build");
}
