//! What a dispatch boundary costs on this GPU, and what a software grid barrier costs instead
//! (round 4, lane J2; write-up in specs/002-glass-box-engine/measurements/decode-round4-persist.md).
//!
//! ```text
//! cargo run --release -p omnis-lens-core --example dispatch_cost -- [tiny] [grid] [stream] [soak]
//!     [--soak-dispatches 1000] [--grid 320]
//! ```
//!
//! - `tiny`: N one-line dispatches in one compute pass, dependent (one read-write buffer, so wgpu
//!   puts a pipeline barrier before each) or independent (a buffer each, no barrier), plus
//!   pipeline and bind-group switching. Per-dispatch cost = (T(2N) - T(N)) / N.
//! - `grid`: the same dependent chain as N dispatches against one persistent dispatch with N
//!   software grid barriers (atomic counter + bounded spin), and a co-residency probe.
//! - `stream`: a GEMV-like 6 MB + 26 MB pair per layer over 16 layers, chained, unchained,
//!   fused, and persistent with grid barriers.
//! - `soak`: a million grid barriers, every cross-workgroup read checked in the kernel.
//!
//! Every spin is bounded (`spin_max` loads); a timeout sets a flag, and once it is set every
//! later wait is skipped, so a grid that isn't co-resident finishes with an error, not a hang.

use std::time::{Duration, Instant};

use omnis_lens_core::device::{AdapterChoice, open_blocking};
use wgpu::util::DeviceExt;

const WGSL: &str = include_str!("dispatch_cost/kernels.wgsl");

const U_WORDS: usize = 8 + 64 * 4;
const U_SIZE: u64 = (U_WORDS * 4) as u64;
const U_STRIDE: u64 = 1280;
const ROW_BYTES: u64 = 4096;

struct B {
    dev: wgpu::Device,
    q: wgpu::Queue,
    qs: wgpu::QuerySet,
    res: wgpu::Buffer,
    period_ns: f64,
}

type Rec<'a> = &'a dyn Fn(&mut wgpu::ComputePass<'_>);

impl B {
    fn wait(&self) {
        self.dev
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(Duration::from_secs(30)),
            })
            .expect("GPU wait");
    }
    fn storage(&self, bytes: u64) -> wgpu::Buffer {
        self.dev.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }
    fn read_u32(&self, buf: &wgpu::Buffer, off: u64, n: u64) -> Vec<u32> {
        let st = self.dev.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: n * 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.dev.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(buf, off, &st, 0, n * 4);
        self.q.submit([enc.finish()]);
        st.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("map"));
        self.wait();
        let v: Vec<u32> = bytemuck::cast_slice(&st.slice(..).get_mapped_range().expect("mapped")).to_vec();
        st.unmap();
        v
    }
    /// GPU time of one pass, from pass timestamps, in µs.
    fn gpu_once(&self, clear: &[&wgpu::Buffer], rec: Rec) -> f64 {
        let mut enc = self.dev.create_command_encoder(&Default::default());
        for c in clear {
            enc.clear_buffer(c, 0, None);
        }
        {
            let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                    query_set: &self.qs,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                }),
            });
            rec(&mut p);
        }
        enc.resolve_query_set(&self.qs, 0..2, &self.res, 0);
        self.q.submit([enc.finish()]);
        let t: Vec<u64> = bytemuck::cast_slice(&self.read_u32(&self.res, 0, 4)).to_vec();
        (t[1].wrapping_sub(t[0])) as f64 * self.period_ns / 1000.0
    }
    /// Wall time per pass of `reps` passes recorded first and submitted together, in µs.
    fn wall_once(&self, reps: u32, clear: &[&wgpu::Buffer], rec: Rec) -> f64 {
        let cbs: Vec<_> = (0..reps)
            .map(|_| {
                let mut enc = self.dev.create_command_encoder(&Default::default());
                for c in clear {
                    enc.clear_buffer(c, 0, None);
                }
                rec(&mut enc.begin_compute_pass(&Default::default()));
                enc.finish()
            })
            .collect();
        self.wait();
        let t = Instant::now();
        self.q.submit(cbs);
        self.wait();
        t.elapsed().as_secs_f64() * 1e6 / reps as f64
    }
    /// (GPU µs, wall µs), the least of several runs (another process on the GPU only adds time).
    fn time_clear(&self, clear: &[&wgpu::Buffer], rec: Rec) -> (f64, f64) {
        self.gpu_once(clear, rec);
        let g = least((0..7).map(|_| self.gpu_once(clear, rec)).collect());
        let w = least((0..3).map(|_| self.wall_once(10, clear, rec)).collect());
        (g, w)
    }
    fn bg(&self, p: &wgpu::ComputePipeline, e: &[(u32, wgpu::BindingResource)]) -> wgpu::BindGroup {
        let entries: Vec<_> = e
            .iter()
            .map(|(b, r)| wgpu::BindGroupEntry {
                binding: *b,
                resource: r.clone(),
            })
            .collect();
        self.dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &p.get_bind_group_layout(0),
            entries: &entries,
        })
    }
    fn uniforms(&self, slices: &[Vec<u32>]) -> wgpu::Buffer {
        let mut bytes = vec![0u8; slices.len() * U_STRIDE as usize];
        for (i, s) in slices.iter().enumerate() {
            let o = i * U_STRIDE as usize;
            bytes[o..o + s.len() * 4].copy_from_slice(bytemuck::cast_slice(s));
        }
        self.dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: &bytes,
            usage: wgpu::BufferUsages::UNIFORM,
        })
    }
}

fn ubind(buf: &wgpu::Buffer, i: usize) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::Buffer(wgpu::BufferBinding {
        buffer: buf,
        offset: i as u64 * U_STRIDE,
        size: wgpu::BufferSize::new(U_SIZE),
    })
}

/// Uniform words: header (ph0, nphase, spin_max, ngroups, n, e) then phase descriptors.
fn uni(h: [u32; 6], ph: &[[u32; 4]]) -> Vec<u32> {
    let mut v = vec![0u32; U_WORDS];
    v[..6].copy_from_slice(&h);
    for (i, p) in ph.iter().enumerate() {
        v[8 + 4 * i..12 + 4 * i].copy_from_slice(p);
    }
    v
}

fn least(v: Vec<f64>) -> f64 {
    v.into_iter().fold(f64::INFINITY, f64::min)
}

struct Pipes {
    tiny: wgpu::ComputePipeline,
    tiny2: wgpu::ComputePipeline,
    stream: wgpu::ComputePipeline,
    stream_pro: wgpu::ComputePipeline,
    produce: wgpu::ComputePipeline,
    /// persist_stream, @coherent: (name, pipeline) by barrier MODE and PRE.
    persist: Vec<(&'static str, wgpu::ComputePipeline)>,
    /// verify without @coherent, MODE 1.
    verify: wgpu::ComputePipeline,
    /// verify with @coherent, by MODE 1..=4.
    verify_coh: Vec<wgpu::ComputePipeline>,
    /// verify without @coherent, MODE 4, FRESH regions.
    verify_fresh: wgpu::ComputePipeline,
}

fn pipes(dev: &wgpu::Device) -> Pipes {
    let module = |src: String| {
        let scope = dev.push_error_scope(wgpu::ErrorFilter::Validation);
        let m = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        for msg in pollster::block_on(m.get_compilation_info()).messages {
            eprintln!("{:?}: {}", msg.message_type, msg.message);
        }
        if let Some(e) = pollster::block_on(scope.pop()) {
            panic!("shader: {e}");
        }
        m
    };
    let plain = module(WGSL.to_string());
    // A second, identical module: a pipeline switch the driver can't elide.
    let twin = module(WGSL.replace("tiny[g.x] + 1u", "tiny[g.x] + 2u"));
    let coh = module(WGSL.replace("/*COH*/", "@coherent "));
    let pipe_pre = |m: &wgpu::ShaderModule, e: &str, mode: u32, pre: bool| {
        dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(e),
            layout: None,
            module: m,
            entry_point: Some(e),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &[
                    ("MODE", (mode % 10) as f64),
                    ("PRE", f64::from(u8::from(pre))),
                    ("FRESH", f64::from(u8::from(mode >= 10))),
                ],
                zero_initialize_workgroup_memory: false,
            },
            cache: None,
        })
    };
    let pipe = |m: &wgpu::ShaderModule, e: &str, mode: u32| pipe_pre(m, e, mode, false);
    Pipes {
        tiny: pipe(&plain, "tiny_main", 1),
        tiny2: pipe(&twin, "tiny_main", 1),
        stream: pipe(&plain, "stream", 1),
        stream_pro: pipe(&plain, "stream_pro", 1),
        produce: pipe(&plain, "produce", 1),
        persist: [
            ("barrier 1", 1, false),
            ("barrier 2", 2, false),
            ("barrier 4", 4, false),
            ("barrier 2 + prefetch", 2, true),
            ("barrier 4 + prefetch", 4, true),
        ]
        .into_iter()
        .map(|(n, m, pre)| (n, pipe_pre(&coh, "persist_stream", m, pre)))
        .collect(),
        verify: pipe(&plain, "verify", 1),
        verify_fresh: pipe(&plain, "verify", 14),
        verify_coh: (1..=4).map(|m| pipe(&coh, "verify", m)).collect(),
    }
}

#[path = "dispatch_cost/runs.rs"]
mod runs;
#[path = "dispatch_cost/stream.rs"]
mod stream;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |n: &str| args.iter().position(|a| a == n).and_then(|i| args.get(i + 1));
    let want = |n: &str| args.is_empty() || args.iter().any(|a| a == n);
    let gpu = open_blocking(&AdapterChoice::default()).expect("GPU");
    println!(
        "{} ({:?}, {})",
        gpu.report.name, gpu.report.backend, gpu.report.driver_info
    );
    // Our own device: the crate's doesn't ask for MEMORY_DECORATION_COHERENT (`@coherent`).
    let feats = wgpu::Features::TIMESTAMP_QUERY
        | wgpu::Features::SUBGROUP
        | wgpu::Features::MEMORY_DECORATION_COHERENT;
    let (dev, queue) = pollster::block_on(gpu.adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("dispatch_cost"),
        required_features: gpu.adapter.features() & feats,
        required_limits: gpu.adapter.limits(),
        ..Default::default()
    }))
    .expect("device");
    drop(gpu);
    let qs = dev.create_query_set(&wgpu::QuerySetDescriptor {
        label: None,
        ty: wgpu::QueryType::Timestamp,
        count: 2,
    });
    let res = dev.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let b = B {
        period_ns: queue.get_timestamp_period() as f64,
        dev,
        q: queue,
        qs,
        res,
    };
    let p = pipes(&b.dev);
    let grid: u32 = flag("--grid").and_then(|v| v.parse().ok()).unwrap_or(0);
    runs::warm(&b, &p, 1500);
    if want("tiny") {
        runs::tiny(&b, &p);
    }
    let resident = if want("grid") || want("stream") || want("soak") {
        runs::probe(&b, &p)
    } else {
        0
    };
    let g = if grid > 0 { grid } else { resident };
    if want("grid") {
        runs::grid(&b, &p, g);
    }
    if want("stream") {
        stream::stream(&b, &p, g);
    }
    if want("soak") {
        let d = flag("--soak-dispatches")
            .and_then(|v| v.parse().ok())
            .unwrap_or(1000);
        runs::soak(&b, &p, g, d);
    }
}
