//! GPU plumbing for the quant kernel tests: pipelines built from chosen defines (so the
//! no-subgroup and no-f16 fallbacks run even on hardware that has both), bind groups with explicit
//! binding numbers, and the GEMV parameter block.
#![allow(dead_code)]

use std::collections::BTreeSet;

use omnis_lens_core::device::Gpu;
use omnis_lens_core::kernels;
use omnis_lens_core::plan::buffers;

/// Which device defines a test pipeline gets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Path {
    /// Everything the device offers (SUBGROUPS, F16), as `Kernels::get` would add.
    Device,
    /// No device defines: the shared-memory, f32 fallback every WebGPU device can run.
    Fallback,
}

impl Path {
    /// Paths worth testing on this device (the fallback always; the device path when it differs).
    pub fn all(gpu: &Gpu) -> Vec<Path> {
        if gpu.caps.subgroups || gpu.caps.f16 {
            vec![Path::Device, Path::Fallback]
        } else {
            vec![Path::Fallback]
        }
    }
}

pub struct Pipe {
    pub pipeline: wgpu::ComputePipeline,
    pub layout: wgpu::BindGroupLayout,
}

/// Builds `kernel`'s `main` with `defines` plus the device defines when `path` is Device.
pub fn pipe(gpu: &Gpu, kernel: &str, defines: &[&str], path: Path, constants: &[(&str, f64)]) -> Pipe {
    let mut set: BTreeSet<String> = defines.iter().map(|s| s.to_string()).collect();
    if path == Path::Device {
        if gpu.caps.subgroups {
            set.insert("SUBGROUPS".into());
        }
        if gpu.caps.f16 {
            set.insert("F16".into());
        }
    }
    let wgsl = kernels::preprocess(kernel, &set).unwrap();
    let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(kernel),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let pipeline = gpu
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(kernel),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants,
                zero_initialize_workgroup_memory: false,
            },
            cache: None,
        });
    if let Some(e) = pollster::block_on(scope.pop()) {
        let info = pollster::block_on(module.get_compilation_info());
        let msgs: Vec<String> = info
            .messages
            .iter()
            .map(|m| format!("{:?} {}", m.location, m.message))
            .collect();
        panic!("{kernel} {set:?} failed to build: {e:?}\n{}", msgs.join("\n"));
    }
    let layout = pipeline.get_bind_group_layout(0);
    Pipe { pipeline, layout }
}

pub fn bind_group(gpu: &Gpu, p: &Pipe, entries: &[(u32, &wgpu::Buffer)]) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry> = entries
        .iter()
        .map(|(b, buf)| wgpu::BindGroupEntry {
            binding: *b,
            resource: buf.as_entire_binding(),
        })
        .collect();
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &p.layout,
        entries: &entries,
    })
}

/// Runs one dispatch and waits for it.
pub fn run(gpu: &Gpu, p: &Pipe, entries: &[(u32, &wgpu::Buffer)], wg: [u32; 3]) {
    let bg = bind_group(gpu, p, entries);
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&p.pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(wg[0], wg[1], wg[2]);
    }
    gpu.queue.submit([enc.finish()]);
}

/// The quant_gemv Params block.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GemvParams {
    pub k: u32,
    pub rows: u32,
    pub eps: f32,
    pub pad: u32,
    pub seg_end: [u32; 4],
    pub out_off: [u32; 4],
    pub w_row: [u32; 4],
}

impl GemvParams {
    /// One segment of `rows` rows starting at weight row 0, written from y[0].
    pub fn single(k: u32, rows: u32) -> Self {
        GemvParams {
            k,
            rows,
            eps: 1e-6,
            pad: 0,
            seg_end: [rows, u32::MAX, u32::MAX, u32::MAX],
            out_off: [0; 4],
            w_row: [0; 4],
        }
    }
}

/// Rows per GEMV workgroup (NR in quant_gemv.wgsl).
pub const NR: u32 = 4;

/// The 2-D workgroup grid for `rows` rows, at most `max_x` workgroups wide.
pub fn gemv_grid(rows: u32, max_x: u32) -> [u32; 3] {
    let g = rows.div_ceil(NR);
    let x = g.min(max_x);
    [x, g.div_ceil(x), 1]
}

pub fn params(gpu: &Gpu, p: &GemvParams) -> wgpu::Buffer {
    let b = buffers::Params::new(
        &gpu.device,
        "gemv params",
        std::mem::size_of::<GemvParams>() as u64,
    );
    b.write(&gpu.queue, p);
    b.buffer
}

pub fn read(gpu: &Gpu, b: &wgpu::Buffer) -> Vec<f32> {
    buffers::read_f32_blocking(&gpu.device, &gpu.queue, b)
}
