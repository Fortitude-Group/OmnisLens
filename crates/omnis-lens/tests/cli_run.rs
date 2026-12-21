//! T053: `oil run` end to end on the real binary. Piped stdin gives a streamed reply and the
//! stats line. Needs `qwen3.5:0.8b` (or `OIL_QWEN35_08B_GGUF`) and a GPU, so it skips elsewhere.

use std::time::Duration;

use assert_cmd::Command;
use omnis_lens_core::device::{AdapterChoice, open_blocking};
use omnis_lens_core::models_dir::{ModelRoots, resolve};

/// The model path, or `None` with a SKIP line.
fn model() -> Option<String> {
    if let Some(p) = std::env::var_os("OIL_QWEN35_08B_GGUF") {
        return Some(p.to_string_lossy().into_owned());
    }
    match resolve("qwen3.5:0.8b", &ModelRoots::from_env()) {
        Ok(Some(m)) => Some(m.path.to_string_lossy().into_owned()),
        _ => {
            eprintln!("SKIP: qwen3.5:0.8b not found (pull it or set OIL_QWEN35_08B_GGUF)");
            None
        }
    }
}

fn gpu_present() -> bool {
    match open_blocking(&AdapterChoice::default()) {
        Ok(g) => {
            eprintln!("GPU test on {}", g.report.name);
            true
        }
        Err(e) => {
            eprintln!("SKIP: no GPU: {e}");
            false
        }
    }
}

#[test]
fn piped_prompt_streams_a_reply_and_the_stats_line() {
    let Some(path) = model() else { return };
    if !gpu_present() {
        return;
    }
    let out = Command::cargo_bin("oil")
        .unwrap()
        .args(["run", &path, "--temp", "0", "--max-tokens", "24", "--no-think"])
        .write_stdin("What is the capital of France? Answer in one word.\n")
        .timeout(Duration::from_secs(300))
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    eprintln!("stdout:\n{stdout}\nstderr:\n{stderr}");
    assert!(out.status.success(), "exit {:?}", out.status.code());
    assert!(!stdout.contains('\x1b'), "no colour codes when piped");
    let stats = stdout
        .lines()
        .find(|l| l.starts_with("TTFT "))
        .expect("a stats line");
    let re_ok = stats.contains(" ms · ") && stats.contains(" tok/s · ") && stats.contains(" tokens");
    assert!(re_ok, "stats line format: {stats}");
    let reply: String = stdout.lines().take_while(|l| !l.starts_with("TTFT ")).collect();
    assert!(reply.contains("Paris"), "greedy reply names Paris: {reply:?}");
}

#[test]
fn greedy_runs_repeat_exactly() {
    let Some(path) = model() else { return };
    if !gpu_present() {
        return;
    }
    let run = || {
        let out = Command::cargo_bin("oil")
            .unwrap()
            .args(["run", &path, "--temp", "0", "--max-tokens", "16", "--no-think"])
            .write_stdin("Name three colours.\n")
            .timeout(Duration::from_secs(300))
            .output()
            .unwrap();
        assert!(out.status.success());
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .take_while(|l| !l.starts_with("TTFT "))
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert_eq!(run(), run());
}
