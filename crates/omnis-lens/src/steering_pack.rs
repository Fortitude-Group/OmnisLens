//! Finding the ready-made steering controls that match a model (`oil serve`, `oil steer list`).
//!
//! Vectors live in `steering/<model-slug>/` (contracts/steering-vector.md). A vector matches
//! when its recorded model signature (architecture, shapes and the `token_embd` fingerprint)
//! equals the loaded model's, so a renamed or re-quantised file never picks up the wrong pack.

use std::path::{Path, PathBuf};

use omnis_lens_core::gguf::reader::GgufFile;
use omnis_lens_core::steer::{self, ModelSignature, SteeringVector};

use crate::errors::Failure;

/// The steering folder, the first of these that applies:
///
/// 1. `OIL_STEERING_DIR`, when set;
/// 2. `steering/` next to the executable, when it exists (a release unpacked with its packs);
/// 3. the source checkout's `steering/`, but only when the executable sits inside that
///    checkout's own `target/` folder (a `cargo run` or test build), see [`dev_checkout`];
/// 4. the per-user folder ([`user_dir`]), which is also where new packs go when none of the
///    others exists.
///
/// It no longer walks up from the executable looking for any `steering/` folder: on Windows
/// anyone can create `C:\steering`, and a folder above a downloaded `oil.exe` isn't the
/// user's choice either.
pub fn root() -> PathBuf {
    if let Some(d) = std::env::var_os("OIL_STEERING_DIR") {
        return d.into();
    }
    let exe = std::env::current_exe().ok();
    let beside = exe.as_deref().and_then(Path::parent).map(|d| d.join("steering"));
    if let Some(beside) = beside.filter(|d| d.is_dir()) {
        return beside;
    }
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
    if let Some(dev) = exe.as_deref().and_then(|e| dev_checkout(e, &workspace)) {
        return dev;
    }
    user_dir()
}

/// The checkout's `steering/` folder when `exe` was built inside `workspace/target`.
///
/// `workspace` is the source folder this binary was compiled from, fixed at build time, so the
/// answer doesn't depend on where the executable has been copied: a release binary built on
/// another machine never matches, and someone able to write inside the developer's own
/// `target/` folder could replace the binary anyway.
pub fn dev_checkout(exe: &Path, workspace: &Path) -> Option<PathBuf> {
    let exe = std::fs::canonicalize(exe).ok()?;
    let workspace = std::fs::canonicalize(workspace).ok()?;
    let steering = workspace.join("steering");
    (exe.starts_with(workspace.join("target")) && steering.is_dir()).then_some(steering)
}

/// The per-user steering folder: `%APPDATA%\omnis-lens\steering`,
/// `~/Library/Application Support/omnis-lens/steering`, or `$XDG_CONFIG_HOME/omnis-lens/steering`
/// (falling back to `~/.config`).
pub fn user_dir() -> PathBuf {
    let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    let home = var("USERPROFILE")
        .or_else(|| var("HOME"))
        .unwrap_or_else(|| PathBuf::from("."));
    let base = if cfg!(windows) {
        var("APPDATA").unwrap_or_else(|| home.join("AppData").join("Roaming"))
    } else if cfg!(target_os = "macos") {
        home.join("Library").join("Application Support")
    } else {
        var("XDG_CONFIG_HOME").unwrap_or_else(|| home.join(".config"))
    };
    base.join("omnis-lens").join("steering")
}

/// The signature of the model file at `path`.
pub fn signature(path: &Path) -> Result<ModelSignature, Failure> {
    Ok(steer::model_signature(&GgufFile::open(path)?)?)
}

/// One matching vector and where it was found.
pub struct Found {
    pub dir: PathBuf,
    pub vector: SteeringVector,
}

/// Every vector under `root` whose model signature equals `sig`, sorted by id. Files that
/// don't parse are skipped with a warning.
pub fn matching(root: &Path, sig: &ModelSignature) -> Vec<Found> {
    let Ok(entries) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for dir in entries.flatten().map(|e| e.path()).filter(|p| p.is_dir()) {
        for name in steer::list(&dir).unwrap_or_default() {
            match SteeringVector::load(&dir, &name) {
                Ok(v) if &v.meta.model == sig => out.push(Found {
                    dir: dir.clone(),
                    vector: v,
                }),
                Ok(_) => {}
                Err(e) => tracing::warn!(dir = %dir.display(), name, error = %e, "skipping a steering file"),
            }
        }
    }
    out.sort_by(|a, b| a.vector.meta.id.cmp(&b.vector.meta.id));
    out
}

#[cfg(test)]
mod tests {
    use omnis_lens_core::steer::{SCHEMA, SteeringMeta};

    use super::*;

    fn vector(id: &str, fp: &str) -> SteeringVector {
        SteeringVector {
            meta: SteeringMeta {
                schema: SCHEMA.into(),
                id: id.into(),
                name: id.into(),
                description: String::new(),
                layer: 1,
                range: [-2.0, 2.0],
                recommended: 1.0,
                model: ModelSignature {
                    arch: "qwen35".into(),
                    hidden: 4,
                    n_layers: 2,
                    fingerprint: fp.into(),
                },
                method: None,
                pairs_file: None,
                pairs: None,
                created_by: None,
            },
            vector: vec![0.5; 4],
        }
    }

    /// Security review T105: the checkout's packs are used only by a binary built inside that
    /// checkout's `target/`, not by one that merely sits below some `steering/` folder.
    #[test]
    fn the_checkout_folder_needs_the_exe_inside_its_target() {
        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path().join("ws");
        std::fs::create_dir_all(ws.join("steering")).unwrap();
        std::fs::create_dir_all(ws.join("target/debug")).unwrap();
        std::fs::create_dir_all(tmp.path().join("elsewhere/bin")).unwrap();
        let built = ws.join("target/debug/oil.exe");
        let copied = tmp.path().join("elsewhere/bin/oil.exe");
        let beside = ws.join("oil.exe");
        for f in [&built, &copied, &beside] {
            std::fs::write(f, b"").unwrap();
        }
        let found = dev_checkout(&built, &ws).expect("a build inside target/ finds the packs");
        assert!(found.ends_with("steering"));
        assert_eq!(dev_checkout(&copied, &ws), None);
        // Next to the checkout but not inside target/ (a planted folder above the exe).
        assert_eq!(dev_checkout(&beside, &ws), None);
        std::fs::remove_dir(ws.join("steering")).unwrap();
        assert_eq!(dev_checkout(&built, &ws), None);
    }

    #[test]
    fn the_user_folder_is_named_for_the_app() {
        assert!(user_dir().ends_with(Path::new("omnis-lens").join("steering")));
    }

    #[test]
    fn only_vectors_for_this_model_match() {
        let tmp = tempfile::tempdir().unwrap();
        vector("b", "sha256:aa")
            .save(&tmp.path().join("m1"), "b")
            .unwrap();
        vector("a", "sha256:aa")
            .save(&tmp.path().join("m1"), "a")
            .unwrap();
        vector("c", "sha256:bb")
            .save(&tmp.path().join("m2"), "c")
            .unwrap();
        let sig = vector("x", "sha256:aa").meta.model;
        let ids: Vec<_> = matching(tmp.path(), &sig)
            .into_iter()
            .map(|f| f.vector.meta.id)
            .collect();
        assert_eq!(ids, ["a", "b"]);
        assert!(matching(&tmp.path().join("missing"), &sig).is_empty());
    }
}
