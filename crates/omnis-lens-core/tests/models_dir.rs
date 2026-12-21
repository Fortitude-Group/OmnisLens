//! Model discovery and resolution tests (T044) on temp-dir fixtures.

use std::fs;
use std::path::{Path, PathBuf};

use omnis_lens_core::Error;
use omnis_lens_core::models_dir::{ModelRoots, ModelSource, OllamaName, list_models, resolve};

const GGUF: &[u8] = b"GGUF\x03\0\0\0rest of a model";

struct Fx {
    _dir: tempfile::TempDir,
    root: PathBuf,
    roots: ModelRoots,
}

fn write(p: &Path, bytes: &[u8]) {
    fs::create_dir_all(p.parent().unwrap()).unwrap();
    fs::write(p, bytes).unwrap();
}

fn hex(c: char) -> String {
    std::iter::repeat_n(c, 64).collect()
}

/// An Ollama tree with `qwen3.5:0.8b`, `qwen3.5:4b`, `me/tiny:latest`, and an LM Studio tree.
fn fixture() -> Fx {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().to_path_buf();
    let ollama = root.join("ollama");
    for (ns, model, tag, h) in [
        ("library", "qwen3.5", "0.8b", 'a'),
        ("library", "qwen3.5", "4b", 'b'),
        ("me", "tiny", "latest", 'c'),
    ] {
        let manifest = format!(
            r#"{{"layers":[{{"mediaType":"application/vnd.ollama.image.projector","digest":"sha256:{}"}},
               {{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:{}"}}]}}"#,
            hex('f'),
            hex(h)
        );
        write(
            &ollama
                .join("manifests/registry.ollama.ai")
                .join(ns)
                .join(model)
                .join(tag),
            manifest.as_bytes(),
        );
        write(&ollama.join("blobs").join(format!("sha256-{}", hex(h))), GGUF);
    }
    write(
        &ollama.join("blobs").join(format!("sha256-{}", hex('f'))),
        b"not a model",
    );

    let lms = root.join("lmstudio");
    for f in [
        "unsloth/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf",
        "unsloth/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q8_0.gguf",
        "unsloth/Qwen3.5-4B-GGUF/mmproj-F16.gguf",
        "lmstudio-community/Qwen2.5-0.5B-Instruct-GGUF/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
    ] {
        write(&lms.join(f), GGUF);
    }
    write(&lms.join("bad/Broken-GGUF/broken.gguf"), b"GGML old format");
    let roots = ModelRoots {
        lmstudio: vec![lms, root.join("missing-lmstudio")],
        ollama: Some(ollama),
    };
    Fx {
        _dir: dir,
        root,
        roots,
    }
}

fn usage(r: omnis_lens_core::Result<impl std::fmt::Debug>) -> String {
    match r {
        Err(Error::Usage(m)) => m,
        other => panic!("expected a usage error, got {other:?}"),
    }
}

#[test]
fn a_file_path_wins() {
    let fx = fixture();
    let p = fx
        .root
        .join("lmstudio/unsloth/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q8_0.gguf");
    let m = resolve(p.to_str().unwrap(), &fx.roots).unwrap().unwrap();
    assert_eq!(m.source, ModelSource::Path);
    assert_eq!(m.path, fs::canonicalize(&p).unwrap());
    assert_eq!(m.size_bytes, GGUF.len() as u64);
}

#[test]
fn a_file_path_must_be_gguf() {
    let fx = fixture();
    let p = fx.root.join("lmstudio/bad/Broken-GGUF/broken.gguf");
    let err = resolve(p.to_str().unwrap(), &fx.roots).unwrap_err();
    assert!(
        matches!(&err, Error::BadFile { problem, .. } if problem.contains("not a GGUF")),
        "{err}"
    );
    assert_eq!(err.exit_code(), 3);
}

#[test]
fn ollama_names_resolve_to_the_model_blob() {
    let fx = fixture();
    let m = resolve("qwen3.5:4b", &fx.roots).unwrap().unwrap();
    assert_eq!(
        m.source,
        ModelSource::Ollama {
            name: "qwen3.5".into(),
            tag: "4b".into()
        }
    );
    assert_eq!(m.display, "qwen3.5:4b");
    assert!(
        m.path.ends_with(format!("sha256-{}", hex('b'))),
        "{}",
        m.path.display()
    );

    let m = resolve("me/tiny", &fx.roots).unwrap().unwrap();
    assert_eq!(m.display, "me/tiny:latest", "the tag defaults to latest");
}

#[test]
fn ollama_manifest_without_a_model_layer_is_a_bad_file() {
    let fx = fixture();
    let manifest = fx
        .roots
        .ollama
        .as_ref()
        .unwrap()
        .join("manifests/registry.ollama.ai/library/x/1");
    write(
        &manifest,
        br#"{"layers":[{"mediaType":"application/vnd.ollama.image.license","digest":"sha256:00"}]}"#,
    );
    let err = resolve("x:1", &fx.roots).unwrap_err().to_string();
    assert!(err.contains("application/vnd.ollama.image.model"), "{err}");

    write(
        &manifest,
        br#"{"layers":[{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:../../x"}]}"#,
    );
    let err = resolve("x:1", &fx.roots).unwrap_err().to_string();
    assert!(err.contains("not sha256"), "{err}");
}

#[test]
fn ollama_names_cannot_traverse_out_of_the_root() {
    for bad in [
        "../../etc/passwd",
        "..:x",
        "a/../b:c",
        "a/b/c/d:e",
        "qwen:..",
        "a\\b:c",
        "",
    ] {
        assert_eq!(OllamaName::parse(bad), None, "{bad:?}");
    }
    let n = OllamaName::parse("host.io/ns/m:t").unwrap();
    assert_eq!(
        (
            n.host.as_str(),
            n.namespace.as_str(),
            n.model.as_str(),
            n.tag.as_str()
        ),
        ("host.io", "ns", "m", "t")
    );
    let fx = fixture();
    // Not a manifest, not an LM Studio file: nothing matches, and nothing outside is read.
    assert_eq!(resolve("../../../../etc/passwd", &fx.roots).unwrap(), None);
}

#[test]
fn lmstudio_fragments_resolve_and_ambiguity_is_exit_code_2() {
    let fx = fixture();
    let m = resolve("Qwen2.5-0.5B", &fx.roots).unwrap().unwrap();
    assert_eq!(m.source, ModelSource::LmStudio);
    assert_eq!(
        m.display,
        "lmstudio-community/Qwen2.5-0.5B-Instruct-GGUF/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"
    );

    let msg = usage(resolve("unsloth/Qwen3.5-4B-GGUF", &fx.roots));
    assert!(msg.contains("matches 2 models"), "{msg}");
    assert!(
        msg.contains("Q4_K_M") && msg.contains("Q8_0") && !msg.contains("mmproj"),
        "{msg}"
    );
    assert_eq!(Error::Usage(msg).exit_code(), 2);

    let m = resolve("unsloth/qwen3.5-4b-gguf/qwen3.5-4b-q8_0.gguf", &fx.roots)
        .unwrap()
        .unwrap();
    assert!(m.display.ends_with("Q8_0.gguf"), "case-insensitive exact path");
    let m = resolve("Qwen3.5-4B-Q4_K_M.gguf", &fx.roots).unwrap().unwrap();
    assert!(m.display.ends_with("Q4_K_M.gguf"));
}

#[test]
fn ollama_is_tried_before_lmstudio() {
    let fx = fixture();
    // "me/tiny" is also a fragment of this LM Studio path; the Ollama name wins.
    write(&fx.root.join("lmstudio/me/tiny/model.gguf"), GGUF);
    let m = resolve("me/tiny", &fx.roots).unwrap().unwrap();
    assert!(matches!(m.source, ModelSource::Ollama { .. }));
}

#[test]
fn unknown_models_return_none_for_the_alias_step() {
    let fx = fixture();
    assert_eq!(resolve("qwen3.5-27b", &fx.roots).unwrap(), None);
    assert!(usage(resolve("  ", &fx.roots)).contains("empty"));
}

#[test]
fn lmstudio_match_that_is_not_gguf_is_refused() {
    let fx = fixture();
    let err = resolve("Broken-GGUF", &fx.roots).unwrap_err();
    assert!(matches!(err, Error::BadFile { .. }), "{err}");
}

#[test]
fn list_models_finds_everything_once() {
    let fx = fixture();
    let all = list_models(&fx.roots);
    let names: Vec<&str> = all.iter().map(|m| m.display.as_str()).collect();
    for want in [
        "qwen3.5:0.8b",
        "qwen3.5:4b",
        "me/tiny:latest",
        "unsloth/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf",
    ] {
        assert!(names.contains(&want), "{want} missing from {names:?}");
    }
    assert!(!names.iter().any(|n| n.contains("mmproj")), "{names:?}");
    // The same LM Studio folder listed twice is reported once.
    let mut roots = fx.roots.clone();
    roots.lmstudio.push(roots.lmstudio[0].clone());
    assert_eq!(list_models(&roots).len(), all.len());
}

#[test]
fn from_env_honours_ollama_models() {
    // Only reads the environment; does not depend on what is installed.
    let roots = ModelRoots::from_env();
    if let Some(v) = std::env::var_os("OLLAMA_MODELS") {
        assert_eq!(roots.ollama.as_deref(), Some(Path::new(&v)));
    } else if let Some(o) = &roots.ollama {
        assert!(
            o.ends_with(".ollama/models") || o.ends_with(".ollama\\models"),
            "{}",
            o.display()
        );
    }
    // The two default folders always; a third only when LM Studio's settings move its downloads.
    assert!((2..=4).contains(&roots.lmstudio.len()), "{:?}", roots.lmstudio);
    assert!(roots.lmstudio[0].ends_with("models") && roots.lmstudio[1].ends_with("models"));
}

#[test]
#[ignore = "needs the local Ollama qwen3.5:0.8b and qwen3.5:4b models"]
fn resolves_and_configures_the_real_ollama_models() {
    use omnis_lens_core::gguf::reader::GgufFile;
    use omnis_lens_core::model::config::ModelConfig;
    let roots = ModelRoots::from_env();
    for (tag, layers) in [("0.8b", 24), ("4b", 32)] {
        let Some(m) = resolve(&format!("qwen3.5:{tag}"), &roots).unwrap() else {
            eprintln!("SKIP: qwen3.5:{tag} is not pulled");
            continue;
        };
        let f = GgufFile::open(&m.path).unwrap();
        let c = ModelConfig::from_gguf(&f.header).unwrap();
        assert_eq!(c.n_layers, layers, "{tag}");
        eprintln!(
            "{} -> {} ({} MB)",
            m.display,
            m.path.display(),
            m.size_bytes >> 20
        );
    }
}

#[test]
fn lmstudio_settings_can_move_the_models_folder() {
    let got = omnis_lens_core::models_dir::lmstudio_downloads_folder(
        r#"{"downloadsFolder": "E:\\Models", "showModelFileNameInMyModels": false}"#,
    );
    assert_eq!(got, Some(PathBuf::from("E:\\Models")));
    assert_eq!(
        omnis_lens_core::models_dir::lmstudio_downloads_folder(r#"{"downloadsFolder": ""}"#),
        None
    );
    assert_eq!(
        omnis_lens_core::models_dir::lmstudio_downloads_folder(r#"{}"#),
        None
    );
    assert_eq!(
        omnis_lens_core::models_dir::lmstudio_downloads_folder("not json"),
        None
    );
}
