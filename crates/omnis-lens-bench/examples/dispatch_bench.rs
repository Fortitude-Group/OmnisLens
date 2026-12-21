//! M1: what does one trivial compute dispatch cost in wgpu 31.0.1? (research.md M1, tasks.md T010)
//!
//! Usage: `cargo run --release -p omnis-lens-bench --example dispatch_bench -- --gpu RTX --backend vulkan [--out file.json]`
//!
//! For every combination of
//! - one pass vs a pass per dispatch,
//! - one shared storage buffer vs a buffer per dispatch,
//! - per-dispatch params in immediates vs a uniform ring with dynamic offsets,
//! - bind groups pre-created vs created while recording (what a per-token build would do),
//!
//! and N in {100, 250, 500, 1000}, it records N dispatches into one command buffer, submits it and
//! waits. It reports the median over 50 runs (after 5 warm-up runs) of the CPU time to record, the CPU
//! time in `submit`, the GPU time between the first and last timestamp, and the wall time from the
//! start of recording to the completion of the queue, each divided by N.

use std::time::Instant;

use omnis_lens_core::device::{AdapterChoice, open_blocking, parse_backend};
use serde_json::json;
use wgpu::util::DeviceExt;

const WGSL_IMM: &str = "
struct P { a: u32, b: u32, c: u32, d: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> buf: array<u32>;
@compute @workgroup_size(32)
fn main(@builtin(local_invocation_index) i: u32) { buf[i] = buf[i] + p.a; }
";

const WGSL_UNI: &str = "
struct P { a: u32, b: u32, c: u32, d: u32 }
@group(0) @binding(0) var<storage, read_write> buf: array<u32>;
@group(0) @binding(1) var<uniform> p: P;
@compute @workgroup_size(32)
fn main(@builtin(local_invocation_index) i: u32) { buf[i] = buf[i] + p.a; }
";

#[derive(Clone, Copy)]
struct Variant {
    pass_per_dispatch: bool,
    separate_buffers: bool,
    immediates: bool,
    bg_per_token: bool,
}

impl Variant {
    fn name(self) -> String {
        format!(
            "{}|{}|{}|{}",
            if self.pass_per_dispatch {
                "pass-per-dispatch"
            } else {
                "one-pass"
            },
            if self.separate_buffers {
                "separate-bufs"
            } else {
                "shared-buf"
            },
            if self.immediates {
                "immediates"
            } else {
                "uniform-ring"
            },
            if self.bg_per_token {
                "bg-per-token"
            } else {
                "bg-precreated"
            },
        )
    }
}

struct Rig {
    device: wgpu::Device,
    queue: wgpu::Queue,
    imm: wgpu::ComputePipeline,
    uni: wgpu::ComputePipeline,
    imm_layout: wgpu::BindGroupLayout,
    uni_layout: wgpu::BindGroupLayout,
    bufs: Vec<wgpu::Buffer>,
    ring: wgpu::Buffer,
    ring_stride: u64,
    qs: Option<wgpu::QuerySet>,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
    period_ns: f64,
}

fn make_bgs(rig: &Rig, v: Variant, n: usize) -> Vec<wgpu::BindGroup> {
    (0..n)
        .map(|i| {
            let buf = if v.separate_buffers {
                &rig.bufs[i]
            } else {
                &rig.bufs[0]
            };
            if v.immediates {
                rig.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &rig.imm_layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buf.as_entire_binding(),
                    }],
                })
            } else {
                rig.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &rig.uni_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &rig.ring,
                                offset: 0,
                                size: wgpu::BufferSize::new(16),
                            }),
                        },
                    ],
                })
            }
        })
        .collect()
}

/// One timed run. Returns (cpu_record_us, cpu_submit_us, gpu_us or None, wall_us).
fn run_once(rig: &Rig, v: Variant, n: usize, pre: &[wgpu::BindGroup]) -> Sample {
    let t0 = Instant::now();
    let made;
    let bgs: &[wgpu::BindGroup] = if v.bg_per_token {
        made = make_bgs(rig, v, n);
        &made
    } else {
        pre
    };
    let pipeline = if v.immediates { &rig.imm } else { &rig.uni };
    let mut enc = rig.device.create_command_encoder(&Default::default());
    let ts = |first: bool, last: bool| {
        // A pass with no timestamp index at all is a validation error, so middle passes get none.
        rig.qs
            .as_ref()
            .filter(|_| first || last)
            .map(|qs| wgpu::ComputePassTimestampWrites {
                query_set: qs,
                beginning_of_pass_write_index: first.then_some(0),
                end_of_pass_write_index: last.then_some(1),
            })
    };
    let set = |pass: &mut wgpu::ComputePass<'_>, i: usize| {
        if v.immediates {
            pass.set_immediates(0, bytemuck::bytes_of(&[i as u32 + 1, 0u32, 0, 0]));
            pass.set_bind_group(0, &bgs[i], &[]);
        } else {
            pass.set_bind_group(0, &bgs[i], &[(i as u64 * rig.ring_stride) as u32]);
        }
        pass.dispatch_workgroups(1, 1, 1);
    };
    if v.pass_per_dispatch {
        for i in 0..n {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: ts(i == 0, i == n - 1),
            });
            pass.set_pipeline(pipeline);
            set(&mut pass, i);
        }
    } else {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: ts(true, true),
        });
        pass.set_pipeline(pipeline);
        for i in 0..n {
            set(&mut pass, i);
        }
    }
    if let Some(qs) = &rig.qs {
        enc.resolve_query_set(qs, 0..2, &rig.resolve, 0);
        enc.copy_buffer_to_buffer(&rig.resolve, 0, &rig.readback, 0, 16);
    }
    let cb = enc.finish();
    let t1 = Instant::now();
    rig.queue.submit([cb]);
    let t2 = Instant::now();
    rig.device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    let t3 = Instant::now();
    let gpu = rig.qs.as_ref().map(|_| {
        let slice = rig.readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |r| r.expect("map"));
        rig.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        let d = slice.get_mapped_range().expect("mapped range");
        let ts: &[u64] = bytemuck::cast_slice(&d);
        let ticks = ts[1].saturating_sub(ts[0]);
        drop(d);
        rig.readback.unmap();
        ticks as f64 * rig.period_ns / 1000.0
    });
    let us = |a: Instant, b: Instant| (b - a).as_secs_f64() * 1e6;
    (us(t0, t1), us(t1, t2), gpu, us(t0, t3))
}

/// One run: (record us, submit us, GPU us if timestamps, wall us).
type Sample = (f64, f64, Option<f64>, f64);

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).expect("no NaN"));
    v[v.len() / 2]
}

fn main() -> anyhow::Result<()> {
    let mut gpu_arg = None;
    let mut backend = None;
    let mut out = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--gpu" => gpu_arg = args.next(),
            "--backend" => backend = Some(parse_backend(&args.next().unwrap_or_default())?),
            "--out" => out = args.next(),
            other => anyhow::bail!("unknown argument {other}"),
        }
    }
    let gpu = open_blocking(&AdapterChoice {
        gpu: gpu_arg,
        backend,
    })?;
    eprintln!(
        "{} on {} (driver {} {}), timestamps in passes: {}, immediates: {}",
        gpu.report.name,
        gpu.report.backend,
        gpu.report.driver,
        gpu.report.driver_info,
        gpu.caps.timestamps_in_passes,
        gpu.caps.immediates
    );
    anyhow::ensure!(gpu.caps.immediates, "adapter does not grant IMMEDIATES");
    let device = gpu.device.clone();
    let queue = gpu.queue.clone();
    let max_n = 1000usize;
    let align = u64::from(device.limits().min_uniform_buffer_offset_alignment).max(16);
    let uni_entries = |dynamic: bool| {
        let mut e = vec![wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }];
        if dynamic {
            e.push(wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(16),
                },
                count: None,
            });
        }
        e
    };
    let imm_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &uni_entries(false),
    });
    let uni_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &uni_entries(true),
    });
    let mk = |src: &str, layout: &wgpu::BindGroupLayout, imm: u32| {
        let m = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(layout)],
            immediate_size: imm,
        });
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: Some(&pl),
            module: &m,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let imm = mk(WGSL_IMM, &imm_layout, 16);
    let uni = mk(WGSL_UNI, &uni_layout, 0);
    let bufs: Vec<_> = (0..max_n)
        .map(|_| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 256,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        })
        .collect();
    let ring_data = vec![1u8; (align as usize) * max_n];
    let ring = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: &ring_data,
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let timed = gpu.adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY)
        && device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
    let rig = Rig {
        qs: timed.then(|| {
            device.create_query_set(&wgpu::QuerySetDescriptor {
                label: None,
                ty: wgpu::QueryType::Timestamp,
                count: 2,
            })
        }),
        resolve: device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 16,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        }),
        readback: device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 16,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        }),
        period_ns: f64::from(queue.get_timestamp_period()),
        device,
        queue,
        imm,
        uni,
        imm_layout,
        uni_layout,
        bufs,
        ring,
        ring_stride: align,
    };
    let mut results = Vec::new();
    println!(
        "{:<62} {:>5} {:>9} {:>9} {:>9} {:>9} {:>9}   (us per dispatch, median of 50; wall-min is the best run)",
        "variant", "N", "record", "submit", "gpu", "wall", "wall-min"
    );
    for mask in 0..16u32 {
        let v = Variant {
            pass_per_dispatch: mask & 1 != 0,
            separate_buffers: mask & 2 != 0,
            immediates: mask & 4 != 0,
            bg_per_token: mask & 8 != 0,
        };
        for &n in &[100usize, 250, 500, 1000] {
            let pre = if v.bg_per_token {
                Vec::new()
            } else {
                make_bgs(&rig, v, n)
            };
            for _ in 0..5 {
                run_once(&rig, v, n, &pre);
            }
            let runs: Vec<_> = (0..50).map(|_| run_once(&rig, v, n, &pre)).collect();
            let per = |f: fn(&Sample) -> f64| median(runs.iter().map(f).collect()) / n as f64;
            let rec = per(|r| r.0);
            let sub = per(|r| r.1);
            let wall = per(|r| r.3);
            let wall_min = runs.iter().map(|r| r.3).fold(f64::MAX, f64::min) / n as f64;
            let g = rig
                .qs
                .as_ref()
                .map(|_| median(runs.iter().filter_map(|r| r.2).collect()) / n as f64);
            println!(
                "{:<62} {:>5} {:>9.3} {:>9.3} {:>9} {:>9.3} {:>9.3}",
                v.name(),
                n,
                rec,
                sub,
                g.map_or("n/a".into(), |x| format!("{x:.3}")),
                wall,
                wall_min
            );
            results.push(json!({
                "variant": v.name(), "n": n, "record_us_per_dispatch": rec,
                "submit_us_per_dispatch": sub, "gpu_us_per_dispatch": g, "wall_us_per_dispatch": wall, "wall_min_us_per_dispatch": wall_min,
            }));
        }
    }
    let doc = json!({
        "gpu": gpu.report.name, "backend": gpu.report.backend, "driver": gpu.report.driver,
        "driver_info": gpu.report.driver_info, "wgpu": "31.0.1", "timestamps": timed,
        "runs_per_cell": 50, "warmup": 5, "results": results,
    });
    if let Some(p) = out {
        std::fs::write(p, serde_json::to_string_pretty(&doc)?)?;
    }
    Ok(())
}
