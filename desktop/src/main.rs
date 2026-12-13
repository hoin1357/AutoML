#![windows_subsystem = "windows"]

mod server;

use server::Server;
use std::{
    ptr,
    sync::atomic::{AtomicUsize, Ordering},
    thread,
};
use tauri::{
    menu::{Menu, MenuItem},
    tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent},
    webview::{DownloadEvent, NewWindowResponse},
    AppHandle, DragDropEvent, Manager, RunEvent, Url, WebviewUrl, WebviewWindowBuilder,
    WindowEvent,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{MessageBoxW, MB_ICONERROR, MB_OK};

fn error(message: &str) {
    let text: Vec<_> = message.encode_utf16().chain([0]).collect();
    let title: Vec<_> = "AutoML Studio".encode_utf16().chain([0]).collect();
    // This also works when WebView2 itself fails to initialize.
    unsafe {
        MessageBoxW(
            ptr::null_mut(),
            text.as_ptr(),
            title.as_ptr(),
            MB_ICONERROR | MB_OK,
        );
    }
}

fn show(app: &AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.show();
        let _ = window.unminimize();
        let _ = window.set_focus();
    }
}

fn tray(app: &AppHandle) -> tauri::Result<()> {
    let open = MenuItem::with_id(app, "open", "작업실 열기", true, None::<&str>)?;
    let hide = MenuItem::with_id(app, "hide", "트레이로 숨기기", true, None::<&str>)?;
    let quit = MenuItem::with_id(app, "quit", "AutoML Studio 종료", true, None::<&str>)?;
    let menu = Menu::with_items(app, &[&open, &hide, &quit])?;
    TrayIconBuilder::new()
        .icon(app.default_window_icon().expect("bundled icon").clone())
        .tooltip("AutoML Studio · 클릭해서 열기")
        .menu(&menu)
        .show_menu_on_left_click(false)
        .on_tray_icon_event(|tray, event| {
            if matches!(
                event,
                TrayIconEvent::Click {
                    button: MouseButton::Left,
                    button_state: MouseButtonState::Up,
                    ..
                }
            ) {
                show(tray.app_handle());
            }
        })
        .on_menu_event(|app, event| match event.id.as_ref() {
            "open" => show(app),
            "hide" => {
                if let Some(window) = app.get_webview_window("main") {
                    let _ = window.hide();
                }
            }
            "quit" => app.exit(0),
            _ => {}
        })
        .build(app)?;
    Ok(())
}

// Report windows share the session cookie, but never get the launch fragment or a native API.
fn window(app: &AppHandle, url: Url, main: bool) -> tauri::Result<()> {
    static NEXT: AtomicUsize = AtomicUsize::new(1);
    let label = if main {
        "main".to_owned()
    } else {
        format!("report-{}", NEXT.fetch_add(1, Ordering::Relaxed))
    };
    let local = url.origin();
    let downloads = local.clone();
    let reports = local.clone();
    let handle = app.clone();
    let builder = WebviewWindowBuilder::new(app, label, WebviewUrl::External(url))
        .title(if main {
            "AutoML Studio"
        } else {
            "분석 보고서 · AutoML Studio"
        })
        .inner_size(if main { 1240.0 } else { 960.0 }, 820.0)
        .min_inner_size(480.0, 500.0)
        .center();
    let builder = if main {
        builder
    } else {
        builder.disable_drag_drop_handler()
    };
    builder
        .on_navigation(move |url| url.origin() == local)
        .on_download(move |_, event| match event {
            DownloadEvent::Requested { url, .. } => url.origin() == downloads,
            _ => true,
        })
        .on_new_window(move |url, _| {
            if main
                && url.origin() == reports
                && url.path().starts_with("/api/projects/")
                && url.path().ends_with("/files/report")
                && url.query() == Some("inline=true")
            {
                let app = handle.clone();
                // WebView2 must not create the next webview inside a synchronous callback.
                thread::spawn(move || {
                    if window(&app, url, false).is_err() {
                        error("보고서를 새 창에서 열 수 없습니다. 작업실에서 다운로드해 주세요.");
                    }
                });
            }
            NewWindowResponse::Deny
        })
        .build()?;
    Ok(())
}

fn setup(app: &AppHandle) -> Result<(), &'static str> {
    let (server, url) = Server::start()?;
    app.manage(server);
    tray(app).map_err(|_| "시스템 트레이를 준비할 수 없습니다.")?;
    window(app, url, true)
        .map_err(|_| "작업실을 열 수 없습니다. Microsoft Edge WebView2 설치를 확인해 주세요.")
}

fn main() {
    let application = tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _, _| show(app)))
        .setup(|app| {
            if let Err(message) = setup(app.handle()) {
                error(message);
                app.handle().exit(1);
            }
            Ok(())
        })
        .on_window_event(|window, event| {
            if window.label() != "main" {
                return;
            }
            match event {
                WindowEvent::CloseRequested { api, .. } => {
                    api.prevent_close();
                    let _ = window.hide();
                }
                WindowEvent::DragDrop(event) => {
                    let active = match event {
                        DragDropEvent::Enter { .. } => true,
                        DragDropEvent::Drop { .. } | DragDropEvent::Leave => false,
                        _ => return,
                    };
                    let Some(view) = window.get_webview_window("main") else {
                        return;
                    };
                    let _ = view.eval(format!(
                        "window.dispatchEvent(new CustomEvent('studio-drag',{{detail:{active}}}))"
                    ));
                    if let DragDropEvent::Drop { paths, .. } = event {
                        let paths = paths.clone();
                        // A long selection can fill the OS pipe. Keep the UI thread responsive.
                        thread::spawn(move || {
                            let id = view
                                .try_state::<Server>()
                                .and_then(|server| server.submit_drop(&paths))
                                .unwrap_or_default();
                            let _ = view.eval(format!(
                                "window.dispatchEvent(new CustomEvent('studio-drop',{{detail:'{id}'}}))"
                            ));
                        });
                    }
                }
                _ => {}
            }
        })
        .build(tauri::generate_context!());
    match application {
        Ok(app) => app.run(|handle, event| {
            if let RunEvent::Exit = event {
                if let Some(server) = handle.try_state::<Server>() {
                    server.stop();
                }
            }
        }),
        Err(_) => error(
            "AutoML Studio를 시작하지 못했습니다. Microsoft Edge WebView2 설치를 확인해 주세요.",
        ),
    }
}
