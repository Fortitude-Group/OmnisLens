//! The exit codes and messages in contracts/cli.md, checked on the real `oil` binary.
//! None of these need a GPU model or the network.

use std::fs;
use std::net::TcpListener;
use std::path::Path;

use assert_cmd::Command;
use predicates_free::contains;

/// Tiny stand-in for the `predicates` crate: a closure checking stderr text.
mod predicates_free {
    pub fn contains(needle: &'static str) -> impl Fn(&str) -> bool {
        move |s| s.contains(needle)
    }
}

fn gguf(arch: &str) -> Vec<u8> {
    let mut b = b"GGUF".to_vec();
    b.extend(3u32.to_le_bytes());
    b.extend(0u64.to_le_bytes());
    b.extend(1u64.to_le_bytes());
    let key = b"general.architecture";
    b.extend((key.len() as u64).to_le_bytes());
    b.extend(key);
    b.extend(8u32.to_le_bytes());
    b.extend((arch.len() as u64).to_le_bytes());
    b.extend(arch.as_bytes());
    b.resize(b.len().next_multiple_of(32), 0); // the data section starts aligned
    b
}

/// An `oil` whose model folders and download cache live inside `home`.
fn oil(home: &Path) -> Command {
    let mut c = Command::cargo_bin("oil").unwrap();
    c.env("USERPROFILE", home)
        .env("HOME", home)
        .env("OLLAMA_MODELS", home.join("no-ollama"))
        .env("OIL_CACHE_DIR", home.join("cache"))
        .env_remove("RUST_LOG");
    c
}

fn run(mut c: Command) -> (i32, String, String) {
    let out = c.output().unwrap();
    (
        out.status.code().unwrap(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn unsupported_architecture_exits_3_and_names_it() {
    let dir = tempfile::tempdir().unwrap();
    let f = dir.path().join("llama.gguf");
    fs::write(&f, gguf("llama")).unwrap();
    let mut c = oil(dir.path());
    c.args(["run", f.to_str().unwrap()]);
    let (code, _, err) = run(c);
    assert_eq!(code, 3, "{err}");
    assert!(contains("llama")(&err) && contains("oil models")(&err), "{err}");
}

#[test]
fn a_file_that_is_not_a_model_exits_3() {
    let dir = tempfile::tempdir().unwrap();
    let f = dir.path().join("junk.gguf");
    fs::write(&f, b"this is not a model").unwrap();
    let mut c = oil(dir.path());
    c.args(["run", f.to_str().unwrap()]);
    let (code, _, err) = run(c);
    assert_eq!(code, 3, "{err}");
    assert!(contains("junk.gguf")(&err), "{err}");
}

#[test]
fn ambiguous_model_exits_2_and_lists_the_matches() {
    let dir = tempfile::tempdir().unwrap();
    for publisher in ["alpha", "beta"] {
        let d = dir
            .path()
            .join(".lmstudio/models")
            .join(publisher)
            .join("Tiny-GGUF");
        fs::create_dir_all(&d).unwrap();
        fs::write(d.join("tiny.gguf"), gguf("llama")).unwrap();
    }
    let mut c = oil(dir.path());
    c.args(["run", "tiny-gguf"]);
    let (code, _, err) = run(c);
    assert_eq!(code, 2, "{err}");
    assert!(
        contains("alpha/Tiny-GGUF")(&err) && contains("beta/Tiny-GGUF")(&err),
        "{err}"
    );
}

#[test]
fn unknown_model_exits_2_and_offers_the_aliases() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = oil(dir.path());
    c.args(["run", "no-such-model"]);
    let (code, _, err) = run(c);
    assert_eq!(code, 2, "{err}");
    assert!(contains("qwen3.5-4b")(&err), "{err}");
}

#[test]
fn port_in_use_exits_6() {
    let dir = tempfile::tempdir().unwrap();
    let busy = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = busy.local_addr().unwrap().port().to_string();
    let mut c = oil(dir.path());
    c.args(["serve", "--port", &port]);
    let (code, _, err) = run(c);
    assert_eq!(code, 6, "{err}");
    assert!(
        contains("already in use")(&err) && contains("--port")(&err),
        "{err}"
    );
}

#[test]
fn listening_beyond_loopback_without_the_flag_exits_2() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = oil(dir.path());
    c.args(["serve", "--host", "0.0.0.0", "--port", "0"]);
    let (code, _, err) = run(c);
    assert_eq!(code, 2, "{err}");
    assert!(contains("--allow-remote")(&err), "{err}");
}

/// A backend this operating system can't have, so no adapter is found.
fn absent_backend() -> &'static str {
    if cfg!(target_os = "macos") {
        "dx12"
    } else {
        "metal"
    }
}

#[test]
fn no_usable_gpu_exits_4_with_the_way_to_fix_it() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = oil(dir.path());
    c.args(["info", "--backend", absent_backend()]);
    let (code, _, err) = run(c);
    assert_eq!(code, 4, "{err}");
    assert!(contains("driver")(&err), "{err}");
}

#[test]
fn a_gpu_number_that_does_not_exist_exits_2() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = oil(dir.path());
    c.args(["info", "--gpu", "99"]);
    let (code, _, err) = run(c);
    // 2 when there are GPUs but not 99 of them, 4 on a machine with none.
    assert!(code == 2 || code == 4, "code {code}: {err}");
}

#[test]
fn bad_flags_exit_2() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = oil(dir.path());
    c.args(["serve", "--port", "not-a-number"]);
    assert_eq!(run(c).0, 2);
}

#[test]
fn models_lists_json_and_text() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path().join(".lmstudio/models/pub/Tiny-GGUF");
    fs::create_dir_all(&d).unwrap();
    fs::write(d.join("tiny.gguf"), gguf("llama")).unwrap();

    let mut c = oil(dir.path());
    c.args(["models", "--json"]);
    let (code, out, err) = run(c);
    assert_eq!(code, 0, "{err}");
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["models"][0]["architecture"], "llama");
    assert_eq!(v["models"][0]["supported"], false);

    let mut c = oil(dir.path());
    c.arg("models");
    let (code, out, _) = run(c);
    assert_eq!(code, 0);
    assert!(
        out.contains("pub/Tiny-GGUF/tiny.gguf") && out.contains("not supported"),
        "{out}"
    );
}
