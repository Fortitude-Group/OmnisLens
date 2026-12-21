//! Kernel registry (T024): WGSL sources, a tiny preprocessor, pipelines and their cache.
//!
//! Every kernel is one `src/kernels/<name>.wgsl` file that opens with the annotation header from
//! specs/001-webgpu-inference-engine/contracts/kernel-annotation.md. `build.rs` lists the files,
//! so a new kernel needs no registration.
//!
//! The preprocessor understands exactly four directives, each on a line of its own:
//! `#if NAME`, `#else`, `#endif` and `#include "other.wgsl"`. Defines come from the device
//! capabilities (`SUBGROUPS`, `F16`, `COOPMAT`, `COOPMAT8`, `VEC4_LANE_STORES`) plus whatever the caller passes. That lets one
//! source carry a subgroup fast path and a shared-memory fallback, which override constants can't do because
//! `enable` directives and subgroup builtins must be absent when unsupported.

use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex};

use crate::device::Gpu;
use crate::{Error, Result};

include!(concat!(env!("OUT_DIR"), "/kernel_sources.rs"));

pub mod tune;

/// Whether decode fusion `name` (`tail`, `swiglu`, `conv`, `gnorm`) is switched off by the
/// comma-separated `OIL_NO_FUSE` variable (`all` switches every one off). For A/B measurements:
/// each fusion is timed against the unfused graph in the same build.
pub fn fusion_off(name: &str) -> bool {
    std::env::var("OIL_NO_FUSE")
        .map(|v| v.split(',').any(|f| f.trim() == name || f.trim() == "all"))
        .unwrap_or(false)
}

/// Whether shader modules are built without runtime bounds checks (`OIL_UNCHECKED_SHADERS=1`,
/// T088). Off by default: the validated (checked) path is what the tests run.
pub fn unchecked_shaders() -> bool {
    std::env::var("OIL_UNCHECKED_SHADERS").is_ok_and(|v| v.trim() == "1")
}

/// Returns the raw WGSL of a kernel file.
pub fn source(name: &str) -> Option<&'static str> {
    SOURCES.iter().find(|(n, _)| *n == name).map(|(_, s)| *s)
}

/// Expands `#if/#else/#endif/#include` for the given defines.
pub fn preprocess(name: &str, defines: &BTreeSet<String>) -> Result<String> {
    let src = source(name).ok_or_else(|| Error::Runtime(format!("no kernel named {name}")))?;
    let mut out = String::with_capacity(src.len());
    expand(name, src, defines, &mut out, 0)?;
    Ok(out)
}

fn expand(name: &str, src: &str, defines: &BTreeSet<String>, out: &mut String, depth: u32) -> Result<()> {
    if depth > 8 {
        return Err(Error::Runtime(format!("{name}: #include nested too deeply")));
    }
    // Stack of (this branch is active, any branch taken so far).
    let mut stack: Vec<(bool, bool)> = Vec::new();
    let active = |s: &Vec<(bool, bool)>| s.iter().all(|(a, _)| *a);
    for (lineno, line) in src.lines().enumerate() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("#if ") {
            // `#if A || B`: on when any of them is defined.
            let on = rest.split("||").any(|d| defines.contains(d.trim()));
            stack.push((on, on));
        } else if t == "#else" {
            let top = stack
                .last_mut()
                .ok_or_else(|| Error::Runtime(format!("{name}:{}: #else without #if", lineno + 1)))?;
            top.0 = !top.1;
            top.1 = true;
        } else if t == "#endif" {
            stack
                .pop()
                .ok_or_else(|| Error::Runtime(format!("{name}:{}: #endif without #if", lineno + 1)))?;
        } else if let Some(rest) = t.strip_prefix("#include ") {
            if active(&stack) {
                let inc = rest.trim().trim_matches('"').trim_end_matches(".wgsl");
                let s = source(inc)
                    .ok_or_else(|| Error::Runtime(format!("{name}: #include of unknown kernel {inc}")))?;
                expand(inc, s, defines, out, depth + 1)?;
            }
        } else if active(&stack) {
            out.push_str(line);
            out.push('\n');
        }
    }
    if !stack.is_empty() {
        return Err(Error::Runtime(format!("{name}: unterminated #if")));
    }
    Ok(())
}

/// One fully specified pipeline variant.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Variant {
    pub kernel: String,
    pub entry: String,
    pub defines: BTreeSet<String>,
    /// Override constants, stored as (name, value bits) so the key is hashable.
    pub constants: Vec<(String, u64)>,
}

impl Variant {
    pub fn new(kernel: &str, entry: &str) -> Self {
        Variant {
            kernel: kernel.into(),
            entry: entry.into(),
            defines: BTreeSet::new(),
            constants: vec![],
        }
    }
    pub fn define(mut self, d: &str) -> Self {
        self.defines.insert(d.into());
        self
    }
    pub fn constant(mut self, name: &str, value: f64) -> Self {
        self.constants.push((name.into(), value.to_bits()));
        self.constants.sort();
        self
    }
}

/// A compiled pipeline plus its group-0 layout, ready for bind groups.
pub struct Kernel {
    pub pipeline: wgpu::ComputePipeline,
    pub layout: wgpu::BindGroupLayout,
}

/// Compiles kernels on first use and keeps them for the life of the device.
pub struct Kernels {
    device: wgpu::Device,
    base_defines: BTreeSet<String>,
    cache: Mutex<HashMap<Variant, Arc<Kernel>>>,
    /// Driver pipeline cache, persisted to disk where the backend supports it (Vulkan).
    disk: Option<(wgpu::PipelineCache, std::path::PathBuf)>,
    /// Launch-shape choices for this device (decode GEMVs).
    pub tune: tune::Tune,
}

impl Kernels {
    pub fn new(gpu: &Gpu) -> Self {
        let mut base = BTreeSet::new();
        if gpu.caps.subgroups {
            base.insert("SUBGROUPS".to_string());
        }
        if gpu.caps.f16 {
            base.insert("F16".to_string());
        }
        if gpu.caps.coopmat {
            base.insert("COOPMAT".to_string());
        }
        if gpu.caps.coopmat8 {
            base.insert("COOPMAT8".to_string());
        }
        if vec4_lane_stores(gpu.adapter.get_info().backend) {
            base.insert("VEC4_LANE_STORES".to_string());
        }
        Kernels {
            device: gpu.device.clone(),
            base_defines: base,
            cache: Mutex::new(HashMap::new()),
            disk: open_disk_cache(gpu),
            tune: tune::Tune::for_adapter(&gpu.adapter.get_info()),
        }
    }

    /// The device the kernels are built for (emitters allocate small scratch buffers on it).
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// Writes the driver's pipeline cache to disk so the next start skips shader compilation.
    pub fn save_pipeline_cache(&self) {
        let Some((cache, path)) = &self.disk else { return };
        let Some(data) = cache.get_data() else { return };
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        // Write then rename, so a crash mid-write never leaves a corrupt cache behind.
        let tmp = path.with_extension("tmp");
        if std::fs::write(&tmp, data).is_ok() {
            let _ = std::fs::rename(&tmp, path);
        }
    }

    /// The defines every kernel gets from the device (`SUBGROUPS`, `F16`, `COOPMAT`, `COOPMAT8`,
    /// `VEC4_LANE_STORES`).
    pub fn base_defines(&self) -> &BTreeSet<String> {
        &self.base_defines
    }

    /// Adds a define every kernel built from now on gets (the weights' layout, `Q6P`).
    pub fn add_base_define(&mut self, d: &str) {
        self.base_defines.insert(d.to_string());
    }

    /// Gets or builds a pipeline. Device defines are added to the variant's own.
    pub fn get(&self, v: &Variant) -> Result<Arc<Kernel>> {
        let mut key = v.clone();
        key.defines.extend(self.base_defines.iter().cloned());
        if let Some(k) = self.cache.lock().expect("kernel cache").get(&key) {
            return Ok(k.clone());
        }
        let wgsl = preprocess(&key.kernel, &key.defines)?;
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let desc = wgpu::ShaderModuleDescriptor {
            label: Some(&key.kernel),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        };
        let module = if unchecked_shaders() {
            // SAFETY (T088): naga still validates the module; only the runtime bounds and loop
            // checks are left out. Every binding is sized by the plan for the largest index its
            // kernel computes (the kernel tests and the graph/parity tests run checked and
            // verify that), so no access leaves its binding.
            unsafe {
                self.device
                    .create_shader_module_trusted(desc, wgpu::ShaderRuntimeChecks::unchecked())
            }
        } else {
            self.device.create_shader_module(desc)
        };
        let constants: Vec<(&str, f64)> = key
            .constants
            .iter()
            .map(|(n, b)| (n.as_str(), f64::from_bits(*b)))
            .collect();
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(&key.kernel),
                layout: None,
                module: &module,
                entry_point: Some(&key.entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    zero_initialize_workgroup_memory: false,
                },
                cache: None,
            });
        if let Some(err) = pollster_block(scope.pop()) {
            return Err(Error::Runtime(format!(
                "kernel {} ({:?}) failed to build: {err}",
                key.kernel, key.defines
            )));
        }
        let layout = pipeline.get_bind_group_layout(0);
        let k = Arc::new(Kernel { pipeline, layout });
        self.cache.lock().expect("kernel cache").insert(key, k.clone());
        Ok(k)
    }
}

/// The per-user cache folder: `%LOCALAPPDATA%\omnis-lens\cache`, `~/Library/Caches/omnis-lens`
/// or `$XDG_CACHE_HOME/omnis-lens` (falling back to `~/.cache/omnis-lens`).
#[cfg(not(target_arch = "wasm32"))]
pub fn user_cache_dir() -> Option<std::path::PathBuf> {
    use std::path::PathBuf;
    let env = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    if cfg!(windows) {
        env("LOCALAPPDATA").map(|p| p.join("omnis-lens").join("cache"))
    } else if cfg!(target_os = "macos") {
        env("HOME").map(|p| p.join("Library/Caches/omnis-lens"))
    } else {
        env("XDG_CACHE_HOME")
            .map(|p| p.join("omnis-lens"))
            .or_else(|| env("HOME").map(|p| p.join(".cache/omnis-lens")))
    }
}

/// Whether threads may each store one lane of a shared `vec4` that other threads fill too.
/// Native Vulkan and DX12 keep the lanes apart. Metal doesn't: neighbouring threads' stores to
/// one threadgroup vector clobber each other (matmul_quant gave garbage on an M2), so Metal,
/// and the browser (which may sit on Metal), get scalar shared tiles instead.
fn vec4_lane_stores(backend: wgpu::Backend) -> bool {
    matches!(backend, wgpu::Backend::Vulkan | wgpu::Backend::Dx12)
}

#[cfg(not(target_arch = "wasm32"))]
fn open_disk_cache(gpu: &Gpu) -> Option<(wgpu::PipelineCache, std::path::PathBuf)> {
    if !gpu.device.features().contains(wgpu::Features::PIPELINE_CACHE) {
        return None;
    }
    let key = wgpu::util::pipeline_cache_key(&gpu.adapter.get_info())?;
    let path = user_cache_dir()?.join("pipelines").join(key);
    let data = std::fs::read(&path).ok();
    // SAFETY: the data was written by `save_pipeline_cache` for this adapter's cache key, and
    // `fallback: true` makes the driver discard it and start empty if it doesn't validate.
    let cache = unsafe {
        gpu.device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
            label: Some("omnis-lens pipelines"),
            data: data.as_deref(),
            fallback: true,
        })
    };
    Some((cache, path))
}

#[cfg(target_arch = "wasm32")]
fn open_disk_cache(_gpu: &Gpu) -> Option<(wgpu::PipelineCache, std::path::PathBuf)> {
    None
}

#[cfg(not(target_arch = "wasm32"))]
fn pollster_block<F: std::future::Future>(f: F) -> F::Output {
    pollster::block_on(f)
}

#[cfg(target_arch = "wasm32")]
fn pollster_block<F: std::future::Future>(_f: F) -> Option<wgpu::Error> {
    // On the web, validation errors surface through the device's uncaptured-error handler.
    None
}

/// A parsed kernel annotation header.
#[derive(Debug, Default, Clone, serde::Serialize)]
pub struct Annotation {
    pub kernel: String,
    pub summary: String,
    pub computes: String,
    pub workgroup: String,
    pub shared: String,
    pub features: String,
    pub eli5: Vec<String>,
    pub notes: Vec<String>,
}

/// Parses the leading `// @tag value` block of a kernel source.
pub fn annotation(src: &str) -> Annotation {
    let mut a = Annotation::default();
    for line in src.lines() {
        let Some(rest) = line.trim().strip_prefix("//") else {
            break;
        };
        let rest = rest.trim();
        let Some(rest) = rest.strip_prefix('@') else {
            continue;
        };
        let (tag, value) = rest.split_once(char::is_whitespace).unwrap_or((rest, ""));
        let value = value.trim().to_string();
        match tag {
            "kernel" => a.kernel = value,
            "summary" => a.summary = value,
            "computes" => a.computes = value,
            "workgroup" => a.workgroup = value,
            "shared" => a.shared = value,
            "features" => a.features = value,
            "eli5" => a.eli5.push(value),
            "note" => a.notes.push(value),
            _ => {}
        }
    }
    a
}
