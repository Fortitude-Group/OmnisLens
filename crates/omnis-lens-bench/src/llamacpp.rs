//! Pinned llama.cpp builds and the `llama-bench` runner (T078).
//!
//! A build is downloaded once into the cache, checked against a sha256 (pinned here, or the one
//! GitHub publishes for the asset), extracted, and identified by running `llama-bench --version`.
//! Each harness run is one `llama-bench -r 1 -o json` process, so engines can be interleaved run
//! by run. llama-bench does its own warm-up inside each process.

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use sha2::{Digest, Sha256};

use crate::harness::{Case, EngineInfo, EngineRunner, ModelRecord, RunError, Sample};
use crate::proc;

pub mod output;
pub mod parity;

pub use output::{BenchEntry, device_for, parse_bench_json, sample_from, samples_from};

/// The pinned build. Changing it changes every published number.
pub const BUILD: &str = "b13435";
const RELEASE_BASE: &str = "https://github.com/ggml-org/llama.cpp/releases/download";
const RELEASE_API: &str = "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    Cuda,
    Vulkan,
    Sycl,
    Metal,
    Cpu,
}

impl Backend {
    pub fn dir(self) -> &'static str {
        match self {
            Backend::Cuda => "cuda",
            Backend::Vulkan => "vulkan",
            Backend::Sycl => "sycl",
            Backend::Metal => "metal",
            Backend::Cpu => "cpu",
        }
    }
    /// The label shown in `engines[].backend`.
    pub fn label(self) -> &'static str {
        match self {
            Backend::Cuda => "cuda-12.4",
            other => other.dir(),
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "cuda" => Backend::Cuda,
            "vulkan" => Backend::Vulkan,
            "sycl" => Backend::Sycl,
            "metal" => Backend::Metal,
            "cpu" => Backend::Cpu,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Asset {
    pub name: String,
    /// Pinned sha256 (lower-case hex); `None` falls back to the digest GitHub publishes.
    pub sha256: Option<&'static str>,
}

fn asset(name: String, sha256: Option<&'static str>) -> Asset {
    Asset { name, sha256 }
}

/// The release assets for `backend` on `os`/`arch` (values of `std::env::consts`), or `None`
/// when llama.cpp publishes no such build.
pub fn assets_for(os: &str, arch: &str, backend: Backend, build: &str) -> Option<Vec<Asset>> {
    let pinned = build == BUILD;
    let pin = |h: &'static str| pinned.then_some(h);
    match (os, arch, backend) {
        ("windows", "x86_64", Backend::Cuda) => Some(vec![
            asset(
                format!("llama-{build}-bin-win-cuda-12.4-x64.zip"),
                pin("e40bfae9707afcbc0fb2568e51aa475be055bee84f2c80c09da86b1fc11c59a5"),
            ),
            asset(
                "cudart-llama-bin-win-cuda-12.4-x64.zip".into(),
                pin("8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6"),
            ),
        ]),
        ("windows", "x86_64", Backend::Vulkan) => Some(vec![asset(
            format!("llama-{build}-bin-win-vulkan-x64.zip"),
            pin("3944d9c22ea564b768eff65086dd701686912b9d4c4f88306dff6fe9c35fffc4"),
        )]),
        ("windows", "x86_64", Backend::Sycl) => Some(vec![asset(
            format!("llama-{build}-bin-win-sycl-x64.zip"),
            pin("e420155b85306d957b2b974e758a36e1776b824bff8bd32effde3a73611e8844"),
        )]),
        ("windows", "x86_64", Backend::Cpu) => {
            Some(vec![asset(format!("llama-{build}-bin-win-cpu-x64.zip"), None)])
        }
        ("macos", "aarch64", Backend::Metal) => {
            Some(vec![asset(format!("llama-{build}-bin-macos-arm64.tar.gz"), None)])
        }
        ("linux", "x86_64", Backend::Vulkan) => Some(vec![asset(
            format!("llama-{build}-bin-ubuntu-vulkan-x64.tar.gz"),
            None,
        )]),
        ("linux", "x86_64", Backend::Cpu) => {
            Some(vec![asset(format!("llama-{build}-bin-ubuntu-x64.tar.gz"), None)])
        }
        _ => None,
    }
}

/// `OIL_CACHE_DIR`, else `%LOCALAPPDATA%\omnis-lens\cache`, `$XDG_CACHE_HOME/omnis-lens` or
/// `~/.cache/omnis-lens`, `~/Library/Caches/omnis-lens`.
pub fn cache_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("OIL_CACHE_DIR").filter(|d| !d.is_empty()) {
        return d.into();
    }
    let home = || {
        PathBuf::from(
            std::env::var_os("HOME")
                .or_else(|| std::env::var_os("USERPROFILE"))
                .unwrap_or_default(),
        )
    };
    if cfg!(windows) {
        std::env::var_os("LOCALAPPDATA")
            .map(|d| PathBuf::from(d).join("omnis-lens").join("cache"))
            .unwrap_or_else(|| home().join("AppData/Local/omnis-lens/cache"))
    } else if cfg!(target_os = "macos") {
        home().join("Library/Caches/omnis-lens")
    } else {
        std::env::var_os("XDG_CACHE_HOME")
            .map(|d| PathBuf::from(d).join("omnis-lens"))
            .unwrap_or_else(|| home().join(".cache/omnis-lens"))
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn sha256_file(path: &Path) -> io::Result<String> {
    let mut f = File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex(h.finalize().as_slice()))
}

/// An installed, identified build.
#[derive(Debug, Clone)]
pub struct BuildDir {
    /// The release tag, e.g. `b13435`.
    pub build: String,
    pub dir: PathBuf,
    pub bench: PathBuf,
    pub server: Option<PathBuf>,
    /// The `version:` line `llama-bench --version` printed.
    pub version_line: String,
}

fn find_exe(dir: &Path, stem: &str) -> Option<PathBuf> {
    let name = if cfg!(windows) {
        format!("{stem}.exe")
    } else {
        stem.to_string()
    };
    let direct = dir.join(&name);
    if direct.is_file() {
        return Some(direct);
    }
    for e in fs::read_dir(dir).ok()?.flatten() {
        if e.path().is_dir() {
            if let Some(p) = find_exe(&e.path(), stem) {
                return Some(p);
            }
        }
    }
    None
}

/// Run `--version` and require the pinned build number: this is what "verified" means for a build
/// that was already extracted (or extracted by hand) in the cache.
fn identify(bench: &Path, build: &str) -> Result<String, String> {
    let mut c = Command::new(bench);
    c.arg("--version");
    let o = proc::run(c, Duration::from_secs(60)).map_err(|e| format!("{}: {e}", bench.display()))?;
    let text = format!("{}\n{}", o.stdout, o.stderr);
    let want = format!("build {}", build.trim_start_matches('b'));
    text.lines()
        .find(|l| l.starts_with("version:") && l.contains(&want))
        .map(str::to_string)
        .ok_or_else(|| {
            format!(
                "{} is not llama.cpp {build} (--version said: {})",
                bench.display(),
                text.trim()
            )
        })
}

/// The `-dev` llama-bench should use to run on `gpu` (our adapter's name), from its
/// `--list-devices` output. `None` leaves the choice to llama.cpp.
pub fn device_on(bench: &Path, gpu: &str) -> Option<String> {
    let mut c = Command::new(bench);
    c.arg("--list-devices");
    let o = proc::run(c, Duration::from_secs(60)).ok()?;
    device_for(&format!("{}\n{}", o.stdout, o.stderr), gpu)
}

/// Locate the build in `cache` and identify it, without touching the network.
pub fn find_build(cache: &Path, backend: Backend, build: &str) -> Result<BuildDir, String> {
    let dir = cache.join("llamacpp").join(build).join(backend.dir());
    let bench =
        find_exe(&dir, "llama-bench").ok_or_else(|| format!("no llama-bench under {}", dir.display()))?;
    let version_line = identify(&bench, build)?;
    Ok(BuildDir {
        build: build.to_string(),
        server: find_exe(&dir, "llama-server"),
        dir,
        bench,
        version_line,
    })
}

fn expected_sha(a: &Asset, build: &str, client: &reqwest::blocking::Client) -> Result<String, String> {
    if let Some(h) = a.sha256 {
        return Ok(h.to_string());
    }
    let v: serde_json::Value = client
        .get(format!("{RELEASE_API}/{build}"))
        .header("User-Agent", "omnis-lens-bench")
        .send()
        .and_then(|r| r.error_for_status())
        .and_then(|r| r.json())
        .map_err(|e| format!("could not read the release digest for {}: {e}", a.name))?;
    v["assets"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|x| x["name"] == a.name.as_str())
        .and_then(|x| x["digest"].as_str())
        .and_then(|d| d.strip_prefix("sha256:"))
        .map(str::to_lowercase)
        .ok_or_else(|| {
            format!(
                "no pinned or published sha256 for {}; refusing an unverified download",
                a.name
            )
        })
}

fn download(url: &str, dest: &Path, client: &reqwest::blocking::Client) -> Result<String, String> {
    let part = dest.with_extension("part");
    let mut resp = client
        .get(url)
        .send()
        .and_then(|r| r.error_for_status())
        .map_err(|e| format!("download {url}: {e}"))?;
    let mut f = File::create(&part).map_err(|e| format!("{}: {e}", part.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = resp.read(&mut buf).map_err(|e| format!("download {url}: {e}"))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
        f.write_all(&buf[..n]).map_err(|e| e.to_string())?;
    }
    drop(f);
    fs::rename(&part, dest).map_err(|e| e.to_string())?;
    Ok(hex(h.finalize().as_slice()))
}

fn extract(archive: &Path, into: &Path) -> Result<(), String> {
    fs::create_dir_all(into).map_err(|e| e.to_string())?;
    if archive.extension().is_some_and(|e| e == "zip") {
        let mut z = zip::ZipArchive::new(File::open(archive).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        for i in 0..z.len() {
            let mut entry = z.by_index(i).map_err(|e| e.to_string())?;
            // enclosed_name drops entries that would escape `into` (zip-slip).
            let Some(rel) = entry.enclosed_name() else {
                continue;
            };
            let out = into.join(rel);
            if entry.is_dir() {
                fs::create_dir_all(&out).map_err(|e| e.to_string())?;
            } else {
                if let Some(p) = out.parent() {
                    fs::create_dir_all(p).map_err(|e| e.to_string())?;
                }
                io::copy(&mut entry, &mut File::create(&out).map_err(|e| e.to_string())?)
                    .map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    } else {
        let mut c = Command::new("tar");
        c.arg("-xzf").arg(archive).arg("-C").arg(into);
        let o = proc::run(c, Duration::from_secs(300)).map_err(|e| format!("tar: {e}"))?;
        if o.status == Some(0) {
            Ok(())
        } else {
            Err(format!("tar failed: {}", o.stderr.trim()))
        }
    }
}

/// The build for `backend` from the cache, downloading and verifying it first if it is missing.
/// Every archive is checked against its sha256 before it is extracted; a mismatch deletes it.
pub fn ensure_build(cache: &Path, backend: Backend, build: &str) -> Result<BuildDir, String> {
    if let Ok(b) = find_build(cache, backend, build) {
        return Ok(b);
    }
    let list = assets_for(std::env::consts::OS, std::env::consts::ARCH, backend, build).ok_or_else(|| {
        format!(
            "llama.cpp {build} publishes no {} build for {}-{}",
            backend.dir(),
            std::env::consts::OS,
            std::env::consts::ARCH
        )
    })?;
    let client = reqwest::blocking::Client::builder()
        .connect_timeout(Duration::from_secs(30))
        .timeout(Duration::from_secs(30 * 60))
        .build()
        .map_err(|e| e.to_string())?;
    let root = cache.join("llamacpp").join(build);
    let dest = root.join(backend.dir());
    fs::create_dir_all(&root).map_err(|e| format!("{}: {e}", root.display()))?;
    for a in &list {
        let want = expected_sha(a, build, &client)?;
        let archive = root.join(&a.name);
        let have = if archive.is_file() {
            sha256_file(&archive).map_err(|e| e.to_string())?
        } else {
            download(&format!("{RELEASE_BASE}/{build}/{}", a.name), &archive, &client)?
        };
        if have != want {
            let _ = fs::remove_file(&archive);
            return Err(format!(
                "{}: sha256 {have}, expected {want}; archive deleted",
                a.name
            ));
        }
        extract(&archive, &dest)?;
    }
    find_build(cache, backend, build)
}

/// `llama-bench` as an [`EngineRunner`].
pub struct LlamaBenchRunner {
    pub build: BuildDir,
    pub backend: Backend,
    /// `-dev` value from `llama-bench --list-devices`, e.g. `Vulkan0`, `CUDA0`.
    pub device: Option<String>,
    pub model_path: PathBuf,
    pub model_sha256: String,
}

impl LlamaBenchRunner {
    fn args(&self, case: &Case, reps: u32) -> Vec<String> {
        let mut a: Vec<String> = vec![
            "-m".into(),
            self.model_path.display().to_string(),
            "-ngl".into(),
            "99".into(),
            "-fa".into(),
            "1".into(),
            "-p".into(),
            case.prompt_tokens.to_string(),
            "-n".into(),
            case.gen_tokens.to_string(),
            "-d".into(),
            case.depth.to_string(),
            "-r".into(),
            reps.to_string(),
            "-o".into(),
            "json".into(),
        ];
        if let Some(d) = &self.device {
            a.extend(["-dev".into(), d.clone()]);
        }
        a
    }
}

impl EngineRunner for LlamaBenchRunner {
    fn info(&self) -> EngineInfo {
        EngineInfo {
            name: "llama.cpp".into(),
            version: self.build.build.clone(),
            backend: self.backend.label().into(),
            flags: Some(format!(
                "-ngl 99 -fa 1{}",
                self.device
                    .as_ref()
                    .map(|d| format!(" -dev {d}"))
                    .unwrap_or_default()
            )),
            note: Some("ttft_ms derived from the prefill speed; load_ms not reported by llama-bench".into()),
            ..Default::default()
        }
    }
    fn model_sha256(&self) -> Option<String> {
        Some(self.model_sha256.clone())
    }
    fn prepare(&mut self, _model: &ModelRecord) -> Result<(), String> {
        if !self.model_path.is_file() {
            return Err(format!("model not found: {}", self.model_path.display()));
        }
        identify(&self.build.bench, &self.build.build).map(|_| ())
    }
    fn run(&mut self, case: &Case, timeout: Duration) -> Result<Sample, RunError> {
        let entries = self.bench(case, 1, timeout)?;
        sample_from(&entries, case).map_err(RunError::Failed)
    }
    fn run_repeated(
        &mut self,
        case: &Case,
        n: u32,
        timeout: Duration,
    ) -> Option<Result<Vec<Sample>, RunError>> {
        Some(
            self.bench(case, n, timeout)
                .and_then(|e| samples_from(&e, case, n).map_err(RunError::Failed)),
        )
    }
}

impl LlamaBenchRunner {
    fn bench(&self, case: &Case, reps: u32, timeout: Duration) -> Result<Vec<BenchEntry>, RunError> {
        let mut c = Command::new(&self.build.bench);
        c.args(self.args(case, reps));
        let o = proc::run(c, timeout)?;
        if o.status != Some(0) {
            let tail: Vec<&str> = o.stderr.lines().rev().take(3).collect();
            return Err(RunError::Failed(format!(
                "llama-bench exit {:?}: {}",
                o.status,
                tail.join(" | ")
            )));
        }
        parse_bench_json(&o.stdout).map_err(RunError::Failed)
    }
}

/// The exact command line a run used, for the result's provenance.
pub fn command_line(r: &LlamaBenchRunner, case: &Case) -> String {
    format!("{} {}", r.build.bench.display(), r.args(case, 1).join(" "))
}
