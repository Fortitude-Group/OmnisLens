//! GPU adapter selection, granted features and limits, and the capability report (T016).
//!
//! Every optional feature from research.md D1 is requested when the adapter has it, and the
//! adapter's own limits are requested in full. Kernels read [`Gpu::caps`] to pick variants
//! (subgroups on or off, f16 on or off) instead of probing the device themselves.

use serde::Serialize;

use crate::{Error, Result};

/// Optional features OmnisLens asks for when the adapter supports them (research.md D1).
pub fn wanted_features() -> wgpu::Features {
    wgpu::Features::SUBGROUP
        | wgpu::Features::SHADER_F16
        | wgpu::Features::IMMEDIATES
        | wgpu::Features::TIMESTAMP_QUERY
        | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS
        | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES
        | wgpu::Features::PIPELINE_CACHE
}

/// How the caller wants an adapter chosen.
#[derive(Debug, Clone, Default)]
pub struct AdapterChoice {
    /// An index into [`list_adapters`] order, or a case-insensitive part of the adapter name.
    pub gpu: Option<String>,
    pub backend: Option<wgpu::Backends>,
}

/// What a kernel needs to know about the device to choose a variant.
#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
pub struct Caps {
    pub subgroups: bool,
    pub f16: bool,
    pub immediates: bool,
    pub timestamps_in_passes: bool,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    /// Cooperative matrices (tensor cores) the prefill matmul can use: 16 x 16 x 16 with f16
    /// inputs and an f32 accumulator, subgroups of exactly 32 and shader-f16 (matmul_coop.wgsl).
    /// Native Vulkan only in wgpu 31; `OIL_NO_COOPMAT=1` turns it off for A/B runs.
    pub coopmat: bool,
    /// The same with 8 x 8 x 8 matrices (matmul_coop8), for adapters that offer only that shape:
    /// Metal's simdgroup matrices on Apple7 and later (M1 on). Set only when `coopmat` isn't.
    pub coopmat8: bool,
}

/// Machine-readable description of the chosen GPU, printed by `oil info`.
#[derive(Debug, Clone, Serialize)]
pub struct CapabilityReport {
    pub index: usize,
    pub name: String,
    pub vendor: u32,
    pub device: u32,
    pub device_type: String,
    pub backend: String,
    pub driver: String,
    pub driver_info: String,
    pub caps: Caps,
    pub granted_features: Vec<String>,
    pub max_storage_buffer_binding_size: u64,
    pub max_buffer_size: u64,
    pub max_storage_buffers_per_shader_stage: u32,
    pub max_compute_workgroup_storage_size: u32,
    pub max_compute_invocations_per_workgroup: u32,
    pub max_immediate_size: u32,
}

/// A device ready for OmnisLens work.
pub struct Gpu {
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub caps: Caps,
    pub report: CapabilityReport,
}

fn instance() -> wgpu::Instance {
    wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env())
}

/// Parses a backend name as `--backend` and `OIL_TEST_BACKEND` take it.
pub fn parse_backend(name: &str) -> Result<wgpu::Backends> {
    match name.to_ascii_lowercase().as_str() {
        "vulkan" => Ok(wgpu::Backends::VULKAN),
        "metal" => Ok(wgpu::Backends::METAL),
        "dx12" => Ok(wgpu::Backends::DX12),
        other => Err(Error::Usage(format!(
            "unknown backend {other}: use vulkan, metal or dx12"
        ))),
    }
}

/// Every adapter wgpu can see, in a stable order (the order `--gpu <index>` refers to).
/// Software adapters (CPU rasterisers) are left out because they can't run models usefully.
pub async fn list_adapters(backends: Option<wgpu::Backends>) -> Vec<wgpu::Adapter> {
    let all = instance()
        .enumerate_adapters(backends.unwrap_or(wgpu::Backends::PRIMARY))
        .await;
    let mut out: Vec<_> = all
        .into_iter()
        .filter(|a| a.get_info().device_type != wgpu::DeviceType::Cpu)
        .collect();
    // Discrete first, then integrated, then by name: stable across runs on one machine.
    out.sort_by_key(|a| {
        let i = a.get_info();
        let rank = match i.device_type {
            wgpu::DeviceType::DiscreteGpu => 0,
            wgpu::DeviceType::IntegratedGpu => 1,
            _ => 2,
        };
        // Vulkan and Metal before DX12: they're what llama.cpp's GPU backends use, so the
        // default device is the one a fair comparison runs on.
        let backend = match i.backend {
            wgpu::Backend::Vulkan | wgpu::Backend::Metal => 0,
            _ => 1,
        };
        (rank, i.name.clone(), backend)
    });
    out
}

fn pick(adapters: Vec<wgpu::Adapter>, choice: &AdapterChoice) -> Result<(usize, wgpu::Adapter)> {
    if adapters.is_empty() {
        return Err(Error::NoGpu(
            "no Vulkan, Metal or DirectX 12 GPU was found. Install the latest driver from your GPU \
             maker (NVIDIA, AMD, Intel) or update macOS, then run `oil info` again."
                .into(),
        ));
    }
    let Some(want) = choice.gpu.as_deref() else {
        return Ok((0, adapters.into_iter().next().expect("non-empty")));
    };
    if let Ok(i) = want.parse::<usize>() {
        let n = adapters.len();
        return adapters
            .into_iter()
            .enumerate()
            .nth(i)
            .ok_or_else(|| Error::Usage(format!("--gpu {i}: only {n} GPU(s) found, see `oil info`")));
    }
    let needle = want.to_lowercase();
    let matches: Vec<_> = adapters
        .into_iter()
        .enumerate()
        .filter(|(_, a)| a.get_info().name.to_lowercase().contains(&needle))
        .collect();
    match matches.len() {
        0 => Err(Error::Usage(format!(
            "--gpu {want}: no GPU name contains that, see `oil info`"
        ))),
        1 => Ok(matches.into_iter().next().expect("one")),
        _ => {
            // The same GPU often appears once per backend; prefer the first (primary backend order).
            Ok(matches.into_iter().next().expect("several"))
        }
    }
}

fn feature_names(f: wgpu::Features) -> Vec<String> {
    f.iter_names().map(|(n, _)| n.to_string()).collect()
}

/// Selects an adapter and creates a device with every wanted feature it has and its full limits.
pub async fn open(choice: &AdapterChoice) -> Result<Gpu> {
    let adapters = list_adapters(choice.backend).await;
    let (index, adapter) = pick(adapters, choice)?;
    let info = adapter.get_info();
    let mut features = adapter.features() & wanted_features();
    let shape = coopmat_shape(&adapter);
    let coop = shape.is_some();
    if coop {
        features |= wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX;
    }
    let limits = adapter.limits();
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("omnis-lens"),
            required_features: features,
            required_limits: limits.clone(),
            experimental_features: experimental(coop),
            ..Default::default()
        })
        .await
        .map_err(|e| {
            Error::NoGpu(format!(
                "{} refused a device ({e}). Updating the GPU driver usually fixes this.",
                info.name
            ))
        })?;
    let granted = device.features();
    let got = device.limits();
    let caps = Caps {
        // The subgroup kernels use `subgroup_id` and `num_subgroups`, which WebGPU's `subgroups`
        // feature doesn't have (Chrome rejects the pipelines), so the browser takes the
        // shared-memory fallbacks.
        subgroups: granted.contains(wgpu::Features::SUBGROUP) && !cfg!(target_arch = "wasm32"),
        f16: granted.contains(wgpu::Features::SHADER_F16),
        immediates: granted.contains(wgpu::Features::IMMEDIATES),
        timestamps_in_passes: granted.contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES),
        min_subgroup_size: adapter_min_subgroup(&adapter),
        max_subgroup_size: adapter_max_subgroup(&adapter),
        coopmat: false,
        coopmat8: false,
    };
    let usable = granted.contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
        && caps.subgroups
        && caps.f16
        && subgroups_of_32(&caps, info.backend);
    let caps = Caps {
        coopmat: usable && shape == Some(16),
        coopmat8: usable && shape == Some(8),
        ..caps
    };
    let report = CapabilityReport {
        index,
        name: info.name.clone(),
        vendor: info.vendor,
        device: info.device,
        device_type: format!("{:?}", info.device_type),
        backend: format!("{:?}", info.backend),
        driver: info.driver.clone(),
        driver_info: info.driver_info.clone(),
        caps,
        granted_features: feature_names(granted),
        max_storage_buffer_binding_size: got.max_storage_buffer_binding_size,
        max_buffer_size: got.max_buffer_size,
        max_storage_buffers_per_shader_stage: got.max_storage_buffers_per_shader_stage,
        max_compute_workgroup_storage_size: got.max_compute_workgroup_storage_size,
        max_compute_invocations_per_workgroup: got.max_compute_invocations_per_workgroup,
        max_immediate_size: got.max_immediate_size,
    };
    tracing::info!(gpu = %report.name, backend = %report.backend, ?caps, "device opened");
    Ok(Gpu {
        adapter,
        device,
        queue,
        caps,
        report,
    })
}

/// Which cooperative-matrix kernel to ask for, by tile edge: 16 when the adapter offers wgpu's
/// experimental feature with 16 x 16 x 16 (f16 A and B, f32 C; matmul_coop), else 8 when it
/// offers 8 x 8 x 8 of the same types (matmul_coop8; Metal offers only that). None when
/// `OIL_NO_COOPMAT=1`, and always in the browser, where WebGPU has no such feature.
fn coopmat_shape(a: &wgpu::Adapter) -> Option<u32> {
    if cfg!(target_arch = "wasm32") || std::env::var("OIL_NO_COOPMAT").is_ok_and(|v| v.trim() == "1") {
        return None;
    }
    if !a
        .features()
        .contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
    {
        return None;
    }
    use wgpu::CooperativeScalarType as S;
    let props = a.cooperative_matrix_properties();
    let has = |e: u32| {
        props.iter().any(|p| {
            (p.m_size, p.n_size, p.k_size) == (e, e, e) && p.ab_type == S::F16 && p.cr_type == S::F32
        })
    };
    [16, 8].into_iter().find(|&e| has(e))
}

/// Whether subgroups are exactly 32 wide, as both coop kernels need (8 subgroups per 256-thread
/// workgroup). Metal reports a 4 to 64 range for every Apple GPU, but compute kernels on Apple
/// GPUs run 32-wide SIMD groups, and simdgroup matrices are defined over those 32 lanes; the 8 x 8
/// kernel is checked against the CPU reference on the M2 by tests/kernel_matmul_coop.rs.
fn subgroups_of_32(caps: &Caps, backend: wgpu::Backend) -> bool {
    (caps.min_subgroup_size == 32 && caps.max_subgroup_size == 32) || backend == wgpu::Backend::Metal
}

/// The experimental-features token: enabled only when cooperative matrices are requested.
fn experimental(on: bool) -> wgpu::ExperimentalFeatures {
    if on {
        // SAFETY: wgpu asks callers to accept that its experimental features may have bugs.
        // Only EXPERIMENTAL_COOPERATIVE_MATRIX is requested, its one user (matmul_coop) is
        // checked against matmul_quant and the CPU reference by tests/kernel_matmul_coop.rs,
        // and OIL_NO_COOPMAT=1 turns it off.
        unsafe { wgpu::ExperimentalFeatures::enabled() }
    } else {
        wgpu::ExperimentalFeatures::disabled()
    }
}

fn adapter_min_subgroup(a: &wgpu::Adapter) -> u32 {
    a.get_info().subgroup_min_size
}

fn adapter_max_subgroup(a: &wgpu::Adapter) -> u32 {
    a.get_info().subgroup_max_size
}

/// Blocking convenience for native callers and tests.
#[cfg(not(target_arch = "wasm32"))]
pub fn open_blocking(choice: &AdapterChoice) -> Result<Gpu> {
    pollster::block_on(open(choice))
}

/// Blocking adapter listing for `oil info`.
#[cfg(not(target_arch = "wasm32"))]
pub fn list_blocking(backends: Option<wgpu::Backends>) -> Vec<wgpu::AdapterInfo> {
    pollster::block_on(list_adapters(backends))
        .iter()
        .map(|a| a.get_info())
        .collect()
}
