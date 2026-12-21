//! The `<model>` argument: paths, Ollama names, LM Studio fragments and known aliases, with a
//! download for an alias that isn't on disk yet (contracts/cli.md, "Model argument").
//!
//! Core's `models_dir::resolve` does the first three steps. This module adds the fourth: the
//! alias table and the download. The network sits behind [`Downloader`] and the question behind
//! [`Confirm`], so tests use fakes and never touch the network.

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use omnis_lens_core::models_dir::{ModelRef, ModelRoots, ModelSource, check_gguf_magic, resolve};
use sha2::{Digest, Sha256};

use crate::cmd::models::human_size;
use crate::errors::Failure;

/// Used when a command is given no model.
pub const DEFAULT_ALIAS: &str = "qwen3.5-0.8b";

/// A model `oil` knows how to fetch.
#[derive(Debug, PartialEq, Eq)]
pub struct Alias {
    pub name: &'static str,
    pub repo: &'static str,
    pub file: &'static str,
}

pub const ALIASES: [Alias; 5] = [
    Alias {
        name: "qwen3.5-0.8b",
        repo: "unsloth/Qwen3.5-0.8B-GGUF",
        file: "Qwen3.5-0.8B-Q4_K_M.gguf",
    },
    Alias {
        name: "qwen3.5-2b",
        repo: "unsloth/Qwen3.5-2B-GGUF",
        file: "Qwen3.5-2B-Q4_K_M.gguf",
    },
    Alias {
        name: "qwen3.5-4b",
        repo: "unsloth/Qwen3.5-4B-GGUF",
        file: "Qwen3.5-4B-Q4_K_M.gguf",
    },
    Alias {
        name: "qwen3.5-9b",
        repo: "unsloth/Qwen3.5-9B-GGUF",
        file: "Qwen3.5-9B-Q4_K_M.gguf",
    },
    Alias {
        name: "qwen2.5-0.5b",
        repo: "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        file: "qwen2.5-0.5b-instruct-q4_k_m.gguf",
    },
];

/// Finds an alias. `qwen3.5:0.8b` (Ollama style) and `Qwen3.5-0.8B` find the same entry.
pub fn find_alias(arg: &str) -> Option<&'static Alias> {
    let key = arg.trim().to_lowercase().replace(':', "-");
    ALIASES.iter().find(|a| a.name == key)
}

/// Where models are looked for and where downloads go.
#[derive(Debug, Clone)]
pub struct Locations {
    pub roots: ModelRoots,
    pub cache_dir: PathBuf,
}

impl Locations {
    /// The standard folders. `OIL_CACHE_DIR` moves the download folder.
    pub fn from_env() -> Self {
        Locations {
            roots: ModelRoots::from_env(),
            cache_dir: default_cache_dir(),
        }
    }
}

fn default_cache_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("OIL_CACHE_DIR") {
        return PathBuf::from(d);
    }
    let home = std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    let base = if cfg!(windows) {
        std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(|| home.join("AppData").join("Local"))
    } else if cfg!(target_os = "macos") {
        home.join("Library").join("Caches")
    } else {
        std::env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| home.join(".cache"))
    };
    base.join("omnis-lens").join("models")
}

/// What the server says about the file we are about to fetch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteInfo {
    pub size_bytes: u64,
    /// The SHA-256 of the file, when the server publishes one.
    pub sha256: Option<String>,
}

/// Bytes done, bytes in total.
pub type ProgressFn = dyn Fn(u64, u64) + Send + Sync;

/// Fetches model files. The real one talks to Hugging Face; tests use a fake.
pub trait Downloader {
    fn remote_info(&self, alias: &Alias) -> Result<RemoteInfo, Failure>;
    /// Downloads the alias's file somewhere inside `staging` and returns its path.
    fn download(&self, alias: &Alias, staging: &Path, progress: Arc<ProgressFn>) -> Result<PathBuf, Failure>;
}

/// Asks the person a yes/no question.
pub trait Confirm {
    fn confirm(&self, question: &str) -> bool;
}

/// What the person asked for and how much of the work to say out loud.
pub struct Request<'a> {
    pub arg: Option<&'a str>,
    /// `--yes`: answer the download question for them.
    pub yes: bool,
}

/// Resolves a model argument to a file on disk, downloading a known alias if needed.
pub fn resolve_model(
    req: &Request<'_>,
    loc: &Locations,
    dl: &dyn Downloader,
    ask: &dyn Confirm,
    progress: Arc<ProgressFn>,
) -> Result<ModelRef, Failure> {
    let arg = req.arg.unwrap_or(DEFAULT_ALIAS);
    if let Some(found) = resolve(arg, &loc.roots)? {
        return Ok(found);
    }
    let alias = find_alias(arg);
    // An alias may already be in Ollama under its own name (`qwen3.5-0.8b` is `qwen3.5:0.8b`).
    if let Some(a) = alias {
        if let Some((family, size)) = a.name.rsplit_once('-') {
            if let Some(found) = resolve(&format!("{family}:{size}"), &loc.roots)? {
                return Ok(found);
            }
        }
    }
    let Some(alias) = alias else {
        return Err(Failure::usage(format!(
            "No model matches {arg}. Run `oil models` to see what you have, or try one of: {}.",
            ALIASES.map(|a| a.name).join(", ")
        )));
    };
    let target = loc.cache_dir.join(alias.file);
    if target.is_file() {
        return downloaded_ref(&target, alias);
    }
    let info = dl.remote_info(alias)?;
    let question = format!(
        "{} isn't on this computer yet. Download {} ({}) from huggingface.co/{} to {}?",
        alias.name,
        alias.file,
        human_size(info.size_bytes),
        alias.repo,
        loc.cache_dir.display()
    );
    if !req.yes && !ask.confirm(&question) {
        return Err(Failure::usage(format!(
            "{} needs a download of {}, and it wasn't confirmed. Run again and answer y, or pass --yes.",
            alias.name,
            human_size(info.size_bytes)
        )));
    }
    let staging = loc.cache_dir.join(format!(".partial-{}", alias.name));
    fs::create_dir_all(&staging)?;
    let result = fetch_and_verify(alias, &info, &staging, &target, dl, progress);
    let _ = fs::remove_dir_all(&staging);
    result?;
    downloaded_ref(&target, alias)
}

fn fetch_and_verify(
    alias: &Alias,
    info: &RemoteInfo,
    staging: &Path,
    target: &Path,
    dl: &dyn Downloader,
    progress: Arc<ProgressFn>,
) -> Result<(), Failure> {
    let got = dl.download(alias, staging, progress)?;
    let len = fs::metadata(&got)?.len();
    if len != info.size_bytes {
        return Err(Failure::runtime(format!(
            "The download of {} came to {len} bytes but should be {}. Nothing was kept; run again to retry.",
            alias.file, info.size_bytes
        )));
    }
    if let Some(want) = &info.sha256 {
        let have = sha256_file(&got)?;
        if !have.eq_ignore_ascii_case(want) {
            return Err(Failure::runtime(format!(
                "The download of {} failed its checksum, so it was thrown away. Run again to retry.",
                alias.file
            )));
        }
    }
    check_gguf_magic(&got)?;
    if target.exists() {
        fs::remove_file(target)?;
    }
    // Same folder tree, same disk: the rename is atomic, so a half-finished file never sits
    // under the real name.
    fs::rename(&got, target)?;
    Ok(())
}

fn downloaded_ref(path: &Path, alias: &Alias) -> Result<ModelRef, Failure> {
    check_gguf_magic(path)?;
    let path = fs::canonicalize(path)?;
    let size_bytes = fs::metadata(&path)?.len();
    Ok(ModelRef {
        path,
        source: ModelSource::Downloaded,
        display: alias.name.to_string(),
        size_bytes,
    })
}

pub fn sha256_file(path: &Path) -> Result<String, Failure> {
    let mut f = fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::locations_with_lmstudio;
    use std::cell::Cell;

    struct Fake {
        body: Vec<u8>,
        claimed_size: Option<u64>,
        claimed_sha: Option<String>,
        downloads: Cell<u32>,
    }

    impl Fake {
        fn good() -> Self {
            let mut body = b"GGUF".to_vec();
            body.extend([7u8; 100]);
            Fake {
                claimed_sha: Some(sha_of(&body)),
                claimed_size: None,
                body,
                downloads: Cell::new(0),
            }
        }
    }

    fn sha_of(b: &[u8]) -> String {
        Sha256::digest(b).iter().map(|x| format!("{x:02x}")).collect()
    }

    impl Downloader for Fake {
        fn remote_info(&self, _: &Alias) -> Result<RemoteInfo, Failure> {
            Ok(RemoteInfo {
                size_bytes: self.claimed_size.unwrap_or(self.body.len() as u64),
                sha256: self.claimed_sha.clone(),
            })
        }
        fn download(&self, a: &Alias, staging: &Path, progress: Arc<ProgressFn>) -> Result<PathBuf, Failure> {
            self.downloads.set(self.downloads.get() + 1);
            let p = staging.join(a.file);
            fs::write(&p, &self.body)?;
            progress(self.body.len() as u64, self.body.len() as u64);
            Ok(p)
        }
    }

    struct Answer(bool, Cell<u32>);
    impl Confirm for Answer {
        fn confirm(&self, q: &str) -> bool {
            self.1.set(self.1.get() + 1);
            assert!(
                q.contains("MB") || q.contains("GB") || q.contains(" B"),
                "must state a size: {q}"
            );
            self.0
        }
    }

    fn noop() -> Arc<ProgressFn> {
        Arc::new(|_, _| {})
    }

    fn req(arg: &str, yes: bool) -> Request<'_> {
        Request { arg: Some(arg), yes }
    }

    #[test]
    fn aliases_accept_ollama_style_and_any_case() {
        assert_eq!(find_alias("qwen3.5:0.8b").unwrap().name, "qwen3.5-0.8b");
        assert_eq!(find_alias("Qwen3.5-4B").unwrap().name, "qwen3.5-4b");
        assert_eq!(
            find_alias("qwen2.5-0.5b").unwrap().file,
            "qwen2.5-0.5b-instruct-q4_k_m.gguf"
        );
        assert!(find_alias("llama3").is_none());
        assert_eq!(find_alias(DEFAULT_ALIAS).unwrap().name, DEFAULT_ALIAS);
    }

    #[test]
    fn downloads_after_a_yes_then_uses_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let loc = locations_with_lmstudio(dir.path());
        let fake = Fake::good();
        let ask = Answer(true, Cell::new(0));
        let m = resolve_model(&req("qwen3.5-0.8b", false), &loc, &fake, &ask, noop()).unwrap();
        assert_eq!(m.source, ModelSource::Downloaded);
        assert_eq!(m.size_bytes, 104);
        assert_eq!((fake.downloads.get(), ask.1.get()), (1, 1));
        // The staging folder is gone and only the finished file remains.
        let left: Vec<_> = fs::read_dir(&loc.cache_dir).unwrap().flatten().collect();
        assert_eq!(left.len(), 1);
        // A second run needs neither the network nor a question.
        resolve_model(&req("qwen3.5:0.8b", false), &loc, &fake, &ask, noop()).unwrap();
        assert_eq!((fake.downloads.get(), ask.1.get()), (1, 1));
    }

    #[test]
    fn no_model_argument_means_the_default_alias() {
        let dir = tempfile::tempdir().unwrap();
        let loc = locations_with_lmstudio(dir.path());
        let fake = Fake::good();
        let r = Request { arg: None, yes: true };
        let m = resolve_model(&r, &loc, &fake, &Answer(false, Cell::new(0)), noop()).unwrap();
        assert_eq!(m.display, DEFAULT_ALIAS);
    }

    #[test]
    fn yes_skips_the_question_and_no_downloads_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let loc = locations_with_lmstudio(dir.path());
        let fake = Fake::good();
        let ask = Answer(false, Cell::new(0));
        let err = resolve_model(&req("qwen3.5-2b", false), &loc, &fake, &ask, noop()).unwrap_err();
        assert_eq!(err.code, 2);
        assert_eq!(fake.downloads.get(), 0);
        assert!(!loc.cache_dir.join("Qwen3.5-2B-Q4_K_M.gguf").exists());
        resolve_model(&req("qwen3.5-2b", true), &loc, &fake, &ask, noop()).unwrap();
        assert_eq!(ask.1.get(), 1, "--yes must not ask again");
    }

    #[test]
    fn a_bad_checksum_or_size_keeps_nothing() {
        for tweak in 0..2 {
            let dir = tempfile::tempdir().unwrap();
            let loc = locations_with_lmstudio(dir.path());
            let mut fake = Fake::good();
            if tweak == 0 {
                fake.claimed_sha = Some("0".repeat(64));
            } else {
                fake.claimed_size = Some(5);
            }
            let err = resolve_model(
                &req("qwen3.5-4b", true),
                &loc,
                &fake,
                &Answer(true, Cell::new(0)),
                noop(),
            )
            .unwrap_err();
            assert_eq!(err.code, 1);
            assert!(err.message.contains("Qwen3.5-4B-Q4_K_M.gguf"));
            let left: Vec<_> = fs::read_dir(&loc.cache_dir).unwrap().flatten().collect();
            assert!(left.is_empty(), "left behind: {left:?}");
        }
    }

    #[test]
    fn a_path_wins_over_an_alias_and_unknown_names_say_what_to_try() {
        let dir = tempfile::tempdir().unwrap();
        let loc = locations_with_lmstudio(dir.path());
        let p = dir.path().join("mine.gguf");
        fs::write(&p, b"GGUFxxxx").unwrap();
        let fake = Fake::good();
        let ask = Answer(false, Cell::new(0));
        let m = resolve_model(&req(p.to_str().unwrap(), false), &loc, &fake, &ask, noop()).unwrap();
        assert_eq!(m.source, ModelSource::Path);
        assert_eq!(fake.downloads.get(), 0);
        let err = resolve_model(&req("llama3", false), &loc, &fake, &ask, noop()).unwrap_err();
        assert_eq!(err.code, 2);
        assert!(err.message.contains("qwen3.5-4b") && err.message.contains("oil models"));
    }
}
