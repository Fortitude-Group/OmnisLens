//! Child processes with a hard timeout: every wait in the harness goes through here.

use std::io::Read;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use crate::harness::RunError;

pub struct Output {
    pub status: Option<i32>,
    pub stdout: String,
    pub stderr: String,
}

fn drain<R: Read + Send + 'static>(mut r: R) -> std::thread::JoinHandle<String> {
    std::thread::spawn(move || {
        let mut b = Vec::new();
        let _ = r.read_to_end(&mut b);
        String::from_utf8_lossy(&b).into_owned()
    })
}

/// Run `cmd`, capture stdout and stderr, kill it and return [`RunError::Timeout`] if it is still
/// going after `timeout`. A non-zero exit is not an error here; the caller reads `status`.
pub fn run(mut cmd: Command, timeout: Duration) -> Result<Output, RunError> {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd
        .spawn()
        .map_err(|e| RunError::Failed(format!("could not start: {e}")))?;
    let out = drain(child.stdout.take().expect("piped"));
    let err = drain(child.stderr.take().expect("piped"));
    let start = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break s.code(),
            Ok(None) if start.elapsed() >= timeout => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = (out.join(), err.join());
                return Err(RunError::Timeout(timeout));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(25)),
            Err(e) => return Err(RunError::Failed(format!("wait failed: {e}"))),
        }
    };
    Ok(Output {
        status,
        stdout: out.join().unwrap_or_default(),
        stderr: err.join().unwrap_or_default(),
    })
}

/// Like [`run`] but gives `None` on any failure; for best-effort probes (machine record).
pub fn probe(program: &str, args: &[&str], timeout: Duration) -> Option<String> {
    let mut c = Command::new(program);
    c.args(args);
    let o = run(c, timeout).ok()?;
    (o.status == Some(0))
        .then(|| o.stdout.trim().to_string())
        .filter(|s| !s.is_empty())
}
