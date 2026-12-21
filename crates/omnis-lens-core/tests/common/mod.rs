//! Shared helpers for GPU tests (T009).
//!
//! `gpu_or_skip()` opens the adapter named by `OIL_TEST_GPU` (an index or part of a name) on the
//! backend named by `OIL_TEST_BACKEND` (vulkan, metal, dx12), or the default adapter. With no GPU
//! at all it prints a SKIP line and returns `None`, and the calling test returns early. A bad
//! selection panics instead of skipping, so a typo can never turn a GPU test into a silent pass.
#![allow(dead_code)]

use omnis_lens_core::Error;
use omnis_lens_core::device::{AdapterChoice, Gpu, open_blocking, parse_backend};
use std::cell::Cell;
use std::sync::{Mutex, MutexGuard};

/// One GPU test at a time per test binary. The harness runs tests on parallel threads, and
/// several devices open at once on one adapter have hung the 3080 Ti's Vulkan driver for hours
/// (kernel_attention, kernel_attention_topk), while the same tests pass alone in seconds.
static GPU_LOCK: Mutex<()> = Mutex::new(());

thread_local! {
    // Whether this thread already has the turn, so a test that opens a second GPU (to compare
    // two sessions) doesn't wait on itself.
    static HELD: Cell<bool> = const { Cell::new(false) };
}

/// A test's turn on the GPU. Keep it alive as long as anything made from the GPU.
pub struct GpuTurn(Option<MutexGuard<'static, ()>>);

impl GpuTurn {
    fn take() -> GpuTurn {
        if HELD.with(Cell::get) {
            return GpuTurn(None);
        }
        // A panicking test poisons the lock; the next test still gets its turn.
        let guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        HELD.with(|h| h.set(true));
        GpuTurn(Some(guard))
    }
}

impl Drop for GpuTurn {
    fn drop(&mut self) {
        if self.0.is_some() {
            HELD.with(|h| h.set(false));
        }
    }
}

/// A test's GPU and its turn. Fields drop in order, so the device goes before the turn does.
pub struct TestGpu {
    gpu: Gpu,
    turn: GpuTurn,
}

impl TestGpu {
    /// The GPU by value (for `Session::load`) and the turn, to hold while the session lives.
    pub fn into_parts(self) -> (Gpu, GpuTurn) {
        (self.gpu, self.turn)
    }
}

impl std::ops::Deref for TestGpu {
    type Target = Gpu;
    fn deref(&self) -> &Gpu {
        &self.gpu
    }
}

pub fn gpu_or_skip() -> Option<TestGpu> {
    let turn = GpuTurn::take();
    open_test_gpu().map(|gpu| TestGpu { gpu, turn })
}

fn open_test_gpu() -> Option<Gpu> {
    let backend = std::env::var("OIL_TEST_BACKEND")
        .ok()
        .map(|b| parse_backend(&b).unwrap_or_else(|e| panic!("OIL_TEST_BACKEND: {e}")));
    let choice = AdapterChoice {
        gpu: std::env::var("OIL_TEST_GPU").ok(),
        backend,
    };
    match open_blocking(&choice) {
        Ok(g) => {
            eprintln!("GPU test on {} ({})", g.report.name, g.report.backend);
            Some(g)
        }
        Err(Error::NoGpu(e)) if choice.gpu.is_none() && choice.backend.is_none() => {
            eprintln!("SKIP: GPU test not run: {e}");
            None
        }
        Err(e) => panic!("GPU selection failed: {e}"),
    }
}

pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length mismatch");
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

/// Largest |a-b| / max(|b|, floor). The floor stops tiny reference values inflating the ratio.
pub fn max_rel_diff(a: &[f32], b: &[f32], floor: f32) -> f32 {
    assert_eq!(a.len(), b.len(), "length mismatch");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs() / y.abs().max(floor))
        .fold(0.0, f32::max)
}

pub fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

pub fn argmax_eq(a: &[f32], b: &[f32]) -> bool {
    argmax(a) == argmax(b)
}

/// Deterministic pseudo-random f32s in [-scale, scale] (xorshift), so failures reproduce.
pub fn rand_f32(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

/// A local model by Ollama name (`qwen3.5:0.8b`), or by `env` holding a path. `None` (with a
/// SKIP line) when it isn't on this machine.
pub fn model_or_skip(name: &str, env: &str) -> Option<std::path::PathBuf> {
    if let Some(p) = std::env::var_os(env) {
        return Some(p.into());
    }
    use omnis_lens_core::models_dir::{ModelRoots, resolve};
    match resolve(name, &ModelRoots::from_env()) {
        Ok(Some(m)) => Some(m.path),
        _ => {
            eprintln!("SKIP: model {name} not found (pull it or set {env})");
            None
        }
    }
}

/// A model file by path, or `None` with a SKIP line.
pub fn file_or_skip(path: &str, env: &str) -> Option<std::path::PathBuf> {
    let p: std::path::PathBuf = std::env::var_os(env)
        .map(Into::into)
        .unwrap_or_else(|| path.into());
    if p.exists() {
        Some(p)
    } else {
        eprintln!("SKIP: {} not found (set {env})", p.display());
        None
    }
}

/// Qwen2.5 0.5B Instruct Q8_0.
pub fn qwen25_or_skip() -> Option<std::path::PathBuf> {
    file_or_skip(
        r"D:\omnis-lens-cache\models\qwen2.5-0.5b-instruct-q8_0.gguf",
        "OIL_QWEN25_GGUF",
    )
}

/// Largest |a-b| over the largest |b| (scale-free error for hidden states with outliers).
pub fn scaled_err(a: &[f32], b: &[f32]) -> f32 {
    let m = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    max_abs_diff(a, b) / m
}
