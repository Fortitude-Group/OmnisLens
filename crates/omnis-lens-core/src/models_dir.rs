//! LM Studio and Ollama model discovery and model-argument resolution (T044).
//!
//! `<model>` resolves in the order of contracts/cli.md:
//! 1. a path to an existing GGUF file;
//! 2. an Ollama name (`qwen3.5:4b`, `user/name:tag`, `host/ns/name:tag`; the tag defaults to
//!    `latest`): manifest, then the layer with mediaType `application/vnd.ollama.image.model`,
//!    then `blobs/sha256-<hex>`;
//! 3. an LM Studio path fragment (`unsloth/Qwen3.5-4B-GGUF`), matched case-insensitively against
//!    the `.gguf` files under the LM Studio roots (vision `mmproj` files are skipped);
//! 4. a known alias. Aliases and downloads live with the CLI: [`resolve`] returns `Ok(None)` when
//!    steps 1-3 find nothing so the caller can try them.
//!
//! The first step that matches wins. More than one match within a step is an [`Error::Usage`]
//! (exit code 2) listing the candidates. Names are checked before they are joined onto a root,
//! so `..` and separators cannot walk out of it; symlinks are followed (that is how people move
//! model folders), and every result is canonicalised and must start with the GGUF magic.

use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};

use crate::gguf::reader::GGUF_MAGIC;
use crate::{Error, Result};

/// The Ollama layer that holds the GGUF weights.
pub const OLLAMA_MODEL_MEDIA_TYPE: &str = "application/vnd.ollama.image.model";
const OLLAMA_HOST: &str = "registry.ollama.ai";
const OLLAMA_NAMESPACE: &str = "library";
/// LM Studio nests publisher/repo/file; allow a little more.
const MAX_WALK_DEPTH: usize = 6;

/// Where a model came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelSource {
    LmStudio,
    Ollama { name: String, tag: String },
    Path,
    Downloaded,
}

/// A resolved GGUF file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelRef {
    /// Canonical path, symlinks resolved.
    pub path: PathBuf,
    pub source: ModelSource,
    /// What `oil models` shows: `qwen3.5:4b`, or the LM Studio path relative to its root.
    pub display: String,
    pub size_bytes: u64,
}

/// The model folders to search.
#[derive(Debug, Clone, Default)]
pub struct ModelRoots {
    pub lmstudio: Vec<PathBuf>,
    /// The Ollama models folder (holds `manifests/` and `blobs/`).
    pub ollama: Option<PathBuf>,
}

impl ModelRoots {
    /// The standard locations: `~/.lmstudio/models`, `~/.cache/lm-studio/models`, LM Studio's own
    /// download folder when its settings move it elsewhere, and `OLLAMA_MODELS` or
    /// `~/.ollama/models`. Missing folders are kept; searches skip them.
    pub fn from_env() -> Self {
        let home = std::env::var_os("USERPROFILE")
            .or_else(|| std::env::var_os("HOME"))
            .map(PathBuf::from);
        let ollama = std::env::var_os("OLLAMA_MODELS")
            .map(PathBuf::from)
            .or_else(|| home.as_ref().map(|h| h.join(".ollama").join("models")));
        let mut lmstudio = Vec::new();
        if let Some(h) = home {
            let app_dirs = [h.join(".lmstudio"), h.join(".cache").join("lm-studio")];
            lmstudio.extend(app_dirs.iter().map(|d| d.join("models")));
            for d in &app_dirs {
                let moved = fs::read_to_string(d.join("settings.json"))
                    .ok()
                    .and_then(|json| lmstudio_downloads_folder(&json));
                if let Some(folder) = moved.filter(|f| !lmstudio.contains(f)) {
                    lmstudio.push(folder);
                }
            }
        }
        ModelRoots { lmstudio, ollama }
    }
}

/// LM Studio's `downloadsFolder` setting from its `settings.json`: where it keeps models when the
/// user has moved them off the default folder (another drive, say).
pub fn lmstudio_downloads_folder(settings_json: &str) -> Option<PathBuf> {
    let v: serde_json::Value = serde_json::from_str(settings_json).ok()?;
    let folder = v.get("downloadsFolder")?.as_str()?.trim();
    (!folder.is_empty()).then(|| PathBuf::from(folder))
}

/// Resolves a `<model>` argument. `Ok(None)` means nothing matched (try an alias next).
pub fn resolve(arg: &str, roots: &ModelRoots) -> Result<Option<ModelRef>> {
    let arg = arg.trim();
    if arg.is_empty() {
        return Err(Error::Usage("the model argument is empty".into()));
    }
    // 1. A path to a file.
    let p = Path::new(arg);
    if p.is_file() {
        let path = fs::canonicalize(p)?;
        check_gguf_magic(&path)?;
        return Ok(Some(model_ref(path, ModelSource::Path, arg.to_string())?));
    }
    // 2. An Ollama name.
    if let (Some(root), Some(name)) = (&roots.ollama, OllamaName::parse(arg)) {
        if let Some(found) = ollama_lookup(root, &name)? {
            return Ok(Some(found));
        }
    }
    // 3. An LM Studio path fragment.
    let needle = arg.replace('\\', "/").to_lowercase();
    let mut hits: Vec<ModelRef> = list_lmstudio(roots)
        .into_iter()
        .filter(|m| m.display.to_lowercase().contains(&needle))
        .collect();
    // An exact file name or relative path beats looser substring matches.
    let exact: Vec<ModelRef> = hits
        .iter()
        .filter(|m| {
            let d = m.display.to_lowercase();
            d == needle || d.ends_with(&format!("/{needle}"))
        })
        .cloned()
        .collect();
    if exact.len() == 1 {
        hits = exact;
    }
    match hits.len() {
        0 => Ok(None),
        1 => {
            let m = hits.pop().expect("one hit");
            check_gguf_magic(&m.path)?;
            Ok(Some(m))
        }
        n => Err(Error::Usage(format!(
            "{arg} matches {n} models:\n{}\nName one of them more exactly.",
            hits.iter()
                .map(|m| format!("  {}", m.display))
                .collect::<Vec<_>>()
                .join("\n")
        ))),
    }
}

/// Every model in the roots, Ollama first, for `oil models`. Unreadable entries are skipped.
pub fn list_models(roots: &ModelRoots) -> Vec<ModelRef> {
    let mut out = Vec::new();
    if let Some(root) = &roots.ollama {
        out.extend(list_ollama(root));
    }
    out.extend(list_lmstudio(roots));
    out
}

/// Fails with [`Error::BadFile`] unless the file starts with `GGUF`.
pub fn check_gguf_magic(path: &Path) -> Result<()> {
    let bad = |problem: String| Error::BadFile {
        path: path.display().to_string(),
        problem,
    };
    let mut magic = [0u8; 4];
    let mut f = fs::File::open(path).map_err(|e| bad(format!("cannot open: {e}")))?;
    f.read_exact(&mut magic)
        .map_err(|_| bad("shorter than the 4-byte GGUF magic".into()))?;
    if magic != GGUF_MAGIC {
        return Err(bad(format!("not a GGUF file: starts with {magic:02x?}")));
    }
    Ok(())
}

/// An Ollama model name split into its manifest path parts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OllamaName {
    pub host: String,
    pub namespace: String,
    pub model: String,
    pub tag: String,
}

impl OllamaName {
    /// Parses `[host/][namespace/]model[:tag]`. Returns `None` for anything that is not a safe
    /// name (empty parts, `.`/`..`, characters outside `[A-Za-z0-9._-]`).
    pub fn parse(s: &str) -> Option<Self> {
        let (path, tag) = match s.rsplit_once(':') {
            Some((p, t)) if !t.contains('/') => (p, t),
            _ => (s, "latest"),
        };
        let parts: Vec<&str> = path.split('/').collect();
        let (host, namespace, model) = match parts.as_slice() {
            [m] => (OLLAMA_HOST, OLLAMA_NAMESPACE, *m),
            [ns, m] => (OLLAMA_HOST, *ns, *m),
            [h, ns, m] => (*h, *ns, *m),
            _ => return None,
        };
        let safe = |p: &str| {
            !p.is_empty()
                && p != "."
                && p != ".."
                && p.chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
        };
        [host, namespace, model, tag]
            .iter()
            .all(|p| safe(p))
            .then(|| OllamaName {
                host: host.to_string(),
                namespace: namespace.to_string(),
                model: model.to_string(),
                tag: tag.to_string(),
            })
    }

    /// How Ollama prints it: `qwen3.5:4b` for the default registry and namespace.
    pub fn display(&self) -> String {
        match (self.host.as_str(), self.namespace.as_str()) {
            (OLLAMA_HOST, OLLAMA_NAMESPACE) => format!("{}:{}", self.model, self.tag),
            (OLLAMA_HOST, ns) => format!("{ns}/{}:{}", self.model, self.tag),
            (h, ns) => format!("{h}/{ns}/{}:{}", self.model, self.tag),
        }
    }
}

fn ollama_lookup(root: &Path, name: &OllamaName) -> Result<Option<ModelRef>> {
    let manifest = root
        .join("manifests")
        .join(&name.host)
        .join(&name.namespace)
        .join(&name.model)
        .join(&name.tag);
    if !manifest.is_file() {
        return Ok(None);
    }
    let blob = ollama_blob(root, &manifest)?;
    check_gguf_magic(&blob)?;
    let source = ModelSource::Ollama {
        name: name
            .display()
            .rsplit_once(':')
            .map(|(n, _)| n.to_string())
            .unwrap_or_default(),
        tag: name.tag.clone(),
    };
    Ok(Some(model_ref(blob, source, name.display())?))
}

/// Reads a manifest and returns the canonical path of its GGUF blob.
fn ollama_blob(root: &Path, manifest: &Path) -> Result<PathBuf> {
    let bad = |problem: String| Error::BadFile {
        path: manifest.display().to_string(),
        problem,
    };
    let json: serde_json::Value = serde_json::from_slice(&fs::read(manifest)?)
        .map_err(|e| bad(format!("manifest is not JSON: {e}")))?;
    let digest = json["layers"]
        .as_array()
        .and_then(|ls| ls.iter().find(|l| l["mediaType"] == OLLAMA_MODEL_MEDIA_TYPE))
        .and_then(|l| l["digest"].as_str())
        .ok_or_else(|| bad(format!("no layer with mediaType {OLLAMA_MODEL_MEDIA_TYPE}")))?;
    let hex = digest
        .strip_prefix("sha256:")
        .filter(|h| h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit()))
        .ok_or_else(|| bad(format!("model digest {digest:?} is not sha256:<64 hex>")))?;
    let blobs = fs::canonicalize(root.join("blobs"))
        .map_err(|e| bad(format!("no blobs folder next to the manifest: {e}")))?;
    let blob = blobs.join(format!("sha256-{hex}"));
    let real =
        fs::canonicalize(&blob).map_err(|e| bad(format!("blob {} is missing: {e}", blob.display())))?;
    if !real.starts_with(&blobs) {
        return Err(bad(format!(
            "blob {} resolves outside the Ollama blobs folder",
            blob.display()
        )));
    }
    Ok(real)
}

fn list_ollama(root: &Path) -> Vec<ModelRef> {
    let mut out = Vec::new();
    let manifests = root.join("manifests");
    for host in dirs(&manifests) {
        for ns in dirs(&host) {
            for model in dirs(&ns) {
                for tag in files(&model) {
                    let parts = [&host, &ns, &model, &tag].map(|p| file_name(p));
                    let name = OllamaName {
                        host: parts[0].clone(),
                        namespace: parts[1].clone(),
                        model: parts[2].clone(),
                        tag: parts[3].clone(),
                    };
                    if let Ok(Some(m)) = ollama_lookup(root, &name) {
                        out.push(m);
                    }
                }
            }
        }
    }
    out
}

/// Every `.gguf` under the LM Studio roots, deduplicated by canonical path.
fn list_lmstudio(roots: &ModelRoots) -> Vec<ModelRef> {
    let mut out: Vec<ModelRef> = Vec::new();
    for root in &roots.lmstudio {
        let Ok(croot) = fs::canonicalize(root) else {
            continue;
        };
        let mut found = Vec::new();
        walk(&croot, 0, &mut found);
        found.sort();
        for p in found {
            let rel = p.strip_prefix(&croot).unwrap_or(&p);
            let display = rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy())
                .collect::<Vec<_>>()
                .join("/");
            let Ok(real) = fs::canonicalize(&p) else { continue };
            if out.iter().any(|m| m.path == real) {
                continue;
            }
            if let Ok(m) = model_ref(real, ModelSource::LmStudio, display) {
                out.push(m);
            }
        }
    }
    out
}

fn walk(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > MAX_WALK_DEPTH {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else { return };
    for e in entries.flatten() {
        let p = e.path();
        let name = file_name(&p);
        if name.starts_with('.') {
            continue;
        }
        if p.is_dir() {
            walk(&p, depth + 1, out);
        } else if name.to_lowercase().ends_with(".gguf") && !name.to_lowercase().starts_with("mmproj") {
            out.push(p);
        }
    }
}

fn dirs(p: &Path) -> Vec<PathBuf> {
    entries(p).into_iter().filter(|p| p.is_dir()).collect()
}

fn files(p: &Path) -> Vec<PathBuf> {
    entries(p).into_iter().filter(|p| p.is_file()).collect()
}

fn entries(p: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = fs::read_dir(p)
        .map(|rd| rd.flatten().map(|e| e.path()).collect())
        .unwrap_or_default();
    v.sort();
    v
}

fn file_name(p: &Path) -> String {
    p.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn model_ref(path: PathBuf, source: ModelSource, display: String) -> Result<ModelRef> {
    debug_assert!(path.components().all(|c| c != Component::ParentDir));
    let size_bytes = fs::metadata(&path)?.len();
    Ok(ModelRef {
        path,
        source,
        display,
        size_bytes,
    })
}
