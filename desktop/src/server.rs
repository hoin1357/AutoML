use std::{
    env,
    io::{self, BufRead, BufReader, Write},
    os::windows::process::CommandExt,
    path::PathBuf,
    process::{Child, ChildStdin, Command, Stdio},
    sync::{mpsc, Mutex},
    thread,
    time::Duration,
};
use tauri::Url;

pub struct Server {
    child: Mutex<Child>,
    input: Mutex<ChildStdin>,
}

// The WebView receives only the random identifier. Paths stay on the private pipe.
fn write_drop(input: &mut impl Write, paths: &[PathBuf]) -> io::Result<String> {
    if paths.is_empty() {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    let id = uuid::Uuid::new_v4().simple().to_string();
    let paths = serde_json::to_string(paths)?;
    writeln!(input, r#"{{"id":"{id}","paths":{paths}}}"#)?;
    input.flush()?;
    Ok(id)
}

// Do not forward Python stdout to logs. The fragment authorizes this local session.
fn launch_url(line: &str) -> Option<Url> {
    let url = Url::parse(line).ok()?;
    let token = url.fragment()?.strip_prefix("launch=")?;
    if url.scheme() == "http"
        && url.host_str() == Some("127.0.0.1")
        && url.port()? > 0
        && url.username().is_empty()
        && url.password().is_none()
        && url.path() == "/"
        && url.query().is_none()
        && token.len() == 43
        && token
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        Some(url)
    } else {
        None
    }
}

impl Server {
    pub fn start() -> Result<(Self, Url), &'static str> {
        let exe = env::current_exe().map_err(|_| "프로그램 위치를 확인하지 못했습니다.")?;
        let root = exe.parent().ok_or("설치 폴더를 찾지 못했습니다.")?;
        let mut child = Command::new(root.join("runtime/python.exe"))
            .args(["-I", "-X", "utf8", "-u", "-m", "harness.studio"])
            .current_dir(root)
            .env("HARNESS_PROJECT_ROOT", root)
            .env("AUTOML_NO_BROWSER", "1")
            .env("AUTOML_DESKTOP", "1")
            .env("AUTOML_DESKTOP_PARENT_PID", std::process::id().to_string())
            .env("PYTHONUTF8", "1")
            .creation_flags(0x08000000) // CREATE_NO_WINDOW
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|_| "분석 엔진을 실행할 수 없습니다. 프로그램을 다시 설치해 주세요.")?;
        let output = child.stdout.take().expect("piped stdout");
        let server = Server {
            input: Mutex::new(child.stdin.take().expect("piped stdin")),
            child: Mutex::new(child),
        };
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            for line in BufReader::new(output).lines().map_while(Result::ok) {
                if let Some(url) = launch_url(&line) {
                    let _ = tx.send(url);
                }
            }
        });
        let url = rx.recv_timeout(Duration::from_secs(90)).map_err(|_| {
            "분석 엔진을 준비하지 못했습니다. 설치 파일과 프로젝트 폴더의 접근 권한을 확인하세요."
        })?;
        Ok((server, url))
    }

    pub fn submit_drop(&self, paths: &[PathBuf]) -> Option<String> {
        let mut input = self.input.lock().ok()?;
        write_drop(&mut *input, paths).ok()
    }

    pub fn stop(&self) {
        if let Ok(mut child) = self.child.lock() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.stop()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drops_keep_paths_on_the_pipe_and_have_distinct_ids() {
        let paths = [
            PathBuf::from(r"C:\월별 자료\2월.csv"),
            PathBuf::from(r"D:\기타"),
        ];
        let mut pipe = Vec::new();
        let first = write_drop(&mut pipe, &paths).unwrap();
        let second = write_drop(&mut pipe, &paths).unwrap();
        assert_ne!(first, second);
        assert!(write_drop(&mut pipe, &[]).is_err());
        let input = String::from_utf8(pipe).unwrap();
        assert_eq!(input.lines().count(), 2);
        for (line, id) in input.lines().zip([first, second]) {
            assert_eq!(id.len(), 32);
            assert!(id.bytes().all(|b| b.is_ascii_hexdigit()));
            let message: serde_json::Value = serde_json::from_str(line).unwrap();
            assert_eq!(message, serde_json::json!({"id": id, "paths": paths}));
        }
    }

    #[test]
    fn only_loopback_startup_message_is_valid() {
        let token = "x".repeat(43);
        let valid = format!("http://127.0.0.1:54432/#launch={token}");
        assert!(launch_url(&valid).is_some());
        for other in [
            valid.replace("127.0.0.1", "127.0.0.1.example.org"),
            valid.replace("127.0.0.1", "user@127.0.0.1"),
            valid.replace("/#", "/other#"),
            valid.replace("/#", "/?x#"),
            valid.replace("#", "?"),
            valid.replace(&token, "x"),
        ] {
            assert!(launch_url(&other).is_none());
        }
    }
}
