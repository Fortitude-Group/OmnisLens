//! Gated DeltaNet kernel (T034) against a CPU reference: decode, prefill-by-recurrence, the tiled
//! value-head mapping, state carried across calls, the TRACE outputs and the shared-memory
//! fallback. `gdn_decode_timing` (ignored) prints the per-layer decode time for the 4B shapes.

mod common;

use std::collections::BTreeSet;
use std::time::Instant;

use omnis_lens_core::device::Gpu;
use omnis_lens_core::kernels::{self, Kernel, Kernels, Variant};
use omnis_lens_core::plan::buffers;

const D: usize = 128; // dk = dv for every Qwen3.5 size (cfg_*.json)

#[derive(Clone, Copy)]
struct Shape {
    hv: usize,
    hk: usize,
}

impl Shape {
    fn qkv_row(&self) -> usize {
        2 * self.hk * D + self.hv * D
    }
    fn state_len(&self) -> usize {
        self.hv * D * D
    }
}

/// Inputs for T tokens. b and a share one buffer laid out like GGUF's merged
/// `ssm_beta_alpha_cat` output: [beta(Hv) | alpha(Hv)] per token.
struct Inputs {
    qkv: Vec<f32>,
    ba: Vec<f32>,
    ssm_a: Vec<f32>,
    ssm_dt: Vec<f32>,
}

fn inputs(s: Shape, t: usize, seed: u64) -> Inputs {
    let ssm_a = common::rand_f32(s.hv, seed + 3, 1.0)
        .iter()
        .map(|x| -(x * 1.5).exp()) // GGUF stores -exp(A_log)
        .collect();
    Inputs {
        qkv: common::rand_f32(t * s.qkv_row(), seed, 1.0),
        ba: common::rand_f32(t * 2 * s.hv, seed + 1, 3.0),
        ssm_a,
        ssm_dt: common::rand_f32(s.hv, seed + 4, 1.0),
    }
}

fn softplus(x: f64) -> f64 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// The delta rule in f64, straight from the maths. `key_head` maps a value head to its key head.
/// Returns (out [T][Hv*D], trace [T][Hv][5]); `state` is S[h][i_k][j_v] and is updated in place.
fn reference(
    s: Shape,
    inp: &Inputs,
    t_count: usize,
    state: &mut [f32],
    key_head: impl Fn(usize) -> usize,
) -> (Vec<f32>, Vec<f32>) {
    let row = s.qkv_row();
    let mut out = vec![0f32; t_count * s.hv * D];
    let mut trace = vec![0f32; t_count * s.hv * 5];
    let l2 = |x: &[f32]| {
        let n = (x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() + 1e-6).sqrt();
        x.iter().map(|v| *v as f64 / n).collect::<Vec<f64>>()
    };
    for t in 0..t_count {
        let r = &inp.qkv[t * row..(t + 1) * row];
        for h in 0..s.hv {
            let kh = key_head(h);
            let q = l2(&r[kh * D..(kh + 1) * D]);
            let k = l2(&r[s.hk * D + kh * D..s.hk * D + (kh + 1) * D]);
            let v = &r[2 * s.hk * D + h * D..2 * s.hk * D + (h + 1) * D];
            let beta = 1.0 / (1.0 + (-(inp.ba[t * 2 * s.hv + h] as f64)).exp());
            let alpha = inp.ba[t * 2 * s.hv + s.hv + h] as f64;
            let g = inp.ssm_a[h] as f64 * softplus(alpha + inp.ssm_dt[h] as f64);
            let decay = g.exp();
            let st = &mut state[h * D * D..(h + 1) * D * D];
            let (mut sur2, mut u2, mut s2) = (0.0, 0.0, 0.0);
            for j in 0..D {
                let kv: f64 = (0..D).map(|i| decay * st[i * D + j] as f64 * k[i]).sum();
                let sur = v[j] as f64 - kv;
                let u = beta * sur;
                sur2 += sur * sur;
                u2 += u * u;
                let mut o = 0.0;
                for i in 0..D {
                    let nv = decay * st[i * D + j] as f64 + k[i] * u;
                    st[i * D + j] = nv as f32;
                    o += nv * q[i];
                    s2 += nv * nv;
                }
                out[t * s.hv * D + h * D + j] = (o / (D as f64).sqrt()) as f32;
            }
            let ti = (t * s.hv + h) * 5;
            trace[ti..ti + 5].copy_from_slice(&[
                decay as f32,
                beta as f32,
                sur2.sqrt() as f32,
                u2.sqrt() as f32,
                s2.sqrt() as f32,
            ]);
        }
    }
    (out, trace)
}

/// Builds a pipeline with exactly these defines (so the shared-memory fallback can be tested on a
/// GPU that has subgroups).
fn pipeline_with(gpu: &Gpu, defines: &[&str]) -> Kernel {
    let set: BTreeSet<String> = defines.iter().map(|d| d.to_string()).collect();
    let wgsl = kernels::preprocess("gated_delta_net", &set).unwrap();
    let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gdn"),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    if let Some(e) = pollster::block_on(scope.pop()) {
        for m in pollster::block_on(module.get_compilation_info()).messages {
            eprintln!("{:?}: {}", m.location, m.message);
        }
        panic!("{defines:?}: {e}");
    }
    let pipeline = gpu
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gdn"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
    let layout = pipeline.get_bind_group_layout(0);
    Kernel { pipeline, layout }
}

struct Run {
    out: Vec<f32>,
    trace: Vec<f32>,
}

/// GPU buffers for one layer, so several calls can share the state.
struct Layer {
    s: Shape,
    state: wgpu::Buffer,
    ssm_a: wgpu::Buffer,
    ssm_dt: wgpu::Buffer,
}

impl Layer {
    fn new(gpu: &Gpu, s: Shape, inp: &Inputs, state0: &[f32]) -> Self {
        Layer {
            s,
            state: buffers::upload_f32(&gpu.device, "state", state0),
            ssm_a: buffers::upload_f32(&gpu.device, "ssm_a", &inp.ssm_a),
            ssm_dt: buffers::upload_f32(&gpu.device, "ssm_dt", &inp.ssm_dt),
        }
    }

    /// Runs tokens [t0, t0+n) of `inp` in one dispatch.
    fn run(&self, gpu: &Gpu, k: &Kernel, inp: &Inputs, t0: usize, n: usize, trace: bool) -> Run {
        self.run_tiles(gpu, k, inp, t0, n, trace, 4)
    }

    /// [`Layer::run`] over `tiles` column tiles per head (the `decode` entry uses 8 or 16).
    #[allow(clippy::too_many_arguments)]
    fn run_tiles(
        &self,
        gpu: &Gpu,
        k: &Kernel,
        inp: &Inputs,
        t0: usize,
        n: usize,
        trace: bool,
        tiles: u32,
    ) -> Run {
        let s = self.s;
        let (row, ba_row) = (s.qkv_row(), 2 * s.hv);
        let qkv = buffers::upload_f32(&gpu.device, "qkv", &inp.qkv[t0 * row..(t0 + n) * row]);
        let ba = buffers::upload_f32(&gpu.device, "ba", &inp.ba[t0 * ba_row..(t0 + n) * ba_row]);
        let out = buffers::storage(&gpu.device, "out", (n * s.hv * D * 4) as u64);
        let tr = buffers::storage(&gpu.device, "trace", (n * s.hv * 16 * 4) as u64);
        #[rustfmt::skip]
        let p: [u32; 16] = [
            n as u32, s.hv as u32, s.hk as u32, row as u32, 0, (s.hk * D) as u32,
            (2 * s.hk * D) as u32, ba_row as u32, 0, ba_row as u32, s.hv as u32,
            (s.hv * D) as u32, 1e-6f32.to_bits(), (1.0 / (D as f32).sqrt()).to_bits(), 0, 0,
        ];
        let params = buffers::Params::new(&gpu.device, "p", 64);
        params.write(&gpu.queue, &p);
        #[rustfmt::skip]
        let mut bufs = vec![
            &params.buffer, &qkv, &ba, &ba, &self.ssm_a, &self.ssm_dt, &self.state, &out,
        ];
        if trace {
            bufs.push(&tr);
        }
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        buffers::dispatch_once(&gpu.device, &mut enc, k, &bufs, [s.hv as u32, tiles, 1]);
        gpu.queue.submit([enc.finish()]);
        Run {
            out: buffers::read_f32_blocking(&gpu.device, &gpu.queue, &out),
            trace: if trace {
                finish_trace(&buffers::read_f32_blocking(&gpu.device, &gpu.queue, &tr))
            } else {
                vec![]
            },
        }
    }

    fn state(&self, gpu: &Gpu) -> Vec<f32> {
        buffers::read_f32_blocking(&gpu.device, &gpu.queue, &self.state)
    }
}

/// Turns the kernel's 16-float records (per-tile sums of squares) into the 5 trace values.
fn finish_trace(raw: &[f32]) -> Vec<f32> {
    raw.chunks(16)
        .flat_map(|r| {
            let sum = |at: usize| r[at..at + 4].iter().sum::<f32>().sqrt();
            assert_eq!(&r[14..16], &[0.0, 0.0]);
            [r[0], r[1], sum(2), sum(6), sum(10)]
        })
        .collect()
}

fn kernel(gpu: &Gpu, trace: bool) -> std::sync::Arc<Kernel> {
    let v = Variant::new("gated_delta_net", "main");
    let v = if trace { v.define("TRACE") } else { v };
    Kernels::new(gpu).get(&v).unwrap()
}

fn assert_close(what: &str, got: &[f32], want: &[f32], tol: f32) {
    let err = common::max_rel_diff(got, want, 1e-2);
    assert!(err < tol, "{what}: max rel err {err} >= {tol}");
}

fn state0(s: Shape, seed: u64) -> Vec<f32> {
    common::rand_f32(s.state_len(), seed, 0.1)
}

#[test]
fn decode_matches_cpu_reference() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let s = Shape { hv: 16, hk: 16 };
    let inp = inputs(s, 1, 11);
    let mut st = state0(s, 12);
    let layer = Layer::new(&gpu, s, &inp, &st);
    let got = layer.run(&gpu, &kernel(&gpu, false), &inp, 0, 1, false);
    let (want, _) = reference(s, &inp, 1, &mut st, |h| h % s.hk);
    assert_close("out", &got.out, &want, 1e-3);
    assert_close("state", &layer.state(&gpu), &st, 1e-3);
}

/// The one-token `decode`, `decode_lb` and `decode_v4` entries on the 0.8B (16/16) and 4B (32/16) shapes, over three calls so
/// the state it writes is read by the next.
#[test]
fn decode_entry_matches_cpu_reference() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let mut entries = vec!["decode"];
    if gpu.caps.subgroups {
        entries.push("decode_lb");
    }
    if gpu.caps.min_subgroup_size == 32 && gpu.caps.max_subgroup_size == 32 {
        entries.push("decode_v4"); // 32-wide shuffles
    }
    for (entry, s) in entries
        .iter()
        .flat_map(|e| [(*e, Shape { hv: 16, hk: 16 }), (*e, Shape { hv: 32, hk: 16 })])
    {
        let k = Kernels::new(&gpu)
            .get(&Variant::new("gated_delta_net", entry))
            .unwrap();
        let inp = inputs(s, 3, 13);
        let mut st = state0(s, 14);
        let layer = Layer::new(&gpu, s, &inp, &st);
        let mut got = Vec::new();
        for t in 0..3 {
            got.extend(layer.run_tiles(&gpu, &k, &inp, t, 1, false, 8).out);
        }
        let (want, _) = reference(s, &inp, 3, &mut st, |h| h % s.hk);
        assert_close(&format!("{entry} hv {} out", s.hv), &got, &want, 1e-3);
        assert_close(
            &format!("{entry} hv {} state", s.hv),
            &layer.state(&gpu),
            &st,
            1e-3,
        );
    }
}

/// Hv = 32, Hk = 16 (the 4B/9B shape). GGUF tiles the value heads, so value head h reads key head
/// h mod Hk. The repeat_interleave mapping h / (Hv/Hk) must give a clearly different answer.
#[test]
fn value_heads_are_tiled_not_interleaved() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let s = Shape { hv: 32, hk: 16 };
    let inp = inputs(s, 2, 21);
    let st = state0(s, 22);
    let layer = Layer::new(&gpu, s, &inp, &st);
    let got = layer.run(&gpu, &kernel(&gpu, false), &inp, 0, 2, false);
    let (tiled, _) = reference(s, &inp, 2, &mut st.clone(), |h| h % s.hk);
    let ratio = s.hv / s.hk;
    let (interleaved, _) = reference(s, &inp, 2, &mut st.clone(), |h| h / ratio);
    assert_close("tiled", &got.out, &tiled, 1e-3);
    let off = common::max_rel_diff(&got.out, &interleaved, 1e-2);
    assert!(
        off > 0.1,
        "kernel output matches the interleaved mapping (err {off})"
    );
}

#[test]
fn prefill_equals_token_by_token_decode() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let s = Shape { hv: 32, hk: 16 };
    let n = 9;
    let inp = inputs(s, n, 31);
    let st = state0(s, 32);
    let k = kernel(&gpu, false);
    let pre = Layer::new(&gpu, s, &inp, &st);
    let all = pre.run(&gpu, &k, &inp, 0, n, false);
    let dec = Layer::new(&gpu, s, &inp, &st);
    let mut steps = Vec::new();
    for t in 0..n {
        steps.extend(dec.run(&gpu, &k, &inp, t, 1, false).out);
    }
    // Same kernel, same arithmetic order: the two paths agree to the last bit.
    assert_eq!(all.out, steps, "prefill vs decode outputs");
    assert_eq!(pre.state(&gpu), dec.state(&gpu), "prefill vs decode state");
    let (want, _) = reference(s, &inp, n, &mut st.clone(), |h| h % s.hk);
    assert_close("vs cpu", &all.out, &want, 2e-3);
}

#[test]
fn state_carries_across_calls() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let s = Shape { hv: 16, hk: 16 };
    let inp = inputs(s, 7, 41);
    let mut st = vec![0f32; s.state_len()]; // a fresh conversation
    let layer = Layer::new(&gpu, s, &inp, &st);
    let k = kernel(&gpu, false);
    let mut got = layer.run(&gpu, &k, &inp, 0, 4, false).out;
    got.extend(layer.run(&gpu, &k, &inp, 4, 3, false).out);
    let (want, _) = reference(s, &inp, 7, &mut st, |h| h % s.hk);
    assert_close("out", &got, &want, 2e-3);
    assert_close("state", &layer.state(&gpu), &st, 2e-3);
}

#[test]
fn trace_variant_reports_decay_beta_surprise_write_and_state_norm() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let s = Shape { hv: 32, hk: 16 };
    let n = 3;
    let inp = inputs(s, n, 51);
    let st = state0(s, 52);
    let traced = Layer::new(&gpu, s, &inp, &st);
    let got = traced.run(&gpu, &kernel(&gpu, true), &inp, 0, n, true);
    let (want, want_trace) = reference(s, &inp, n, &mut st.clone(), |h| h % s.hk);
    assert_close("out", &got.out, &want, 2e-3);
    assert_close("trace", &got.trace, &want_trace, 2e-3);
    // Tracing must not change the answer beyond reduction order.
    let plain = Layer::new(&gpu, s, &inp, &st).run(&gpu, &kernel(&gpu, false), &inp, 0, n, false);
    assert_close("traced vs plain", &got.out, &plain.out, 1e-4);
}

#[test]
fn shared_memory_fallback_matches_subgroup_path() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let s = Shape { hv: 32, hk: 16 };
    let n = 4;
    let inp = inputs(s, n, 61);
    let st = state0(s, 62);
    let (want, want_trace) = reference(s, &inp, n, &mut st.clone(), |h| h % s.hk);
    let mut variants: Vec<Vec<&str>> = vec![vec![], vec!["TRACE"]];
    if gpu.caps.subgroups {
        variants.push(vec!["SUBGROUPS"]);
        variants.push(vec!["SUBGROUPS", "TRACE"]);
    }
    for defs in variants {
        let trace = defs.contains(&"TRACE");
        let k = pipeline_with(&gpu, &defs);
        let got = Layer::new(&gpu, s, &inp, &st).run(&gpu, &k, &inp, 0, n, trace);
        assert_close(&format!("{defs:?} out"), &got.out, &want, 2e-3);
        if trace {
            assert_close(&format!("{defs:?} trace"), &got.trace, &want_trace, 2e-3);
        }
    }
}

/// Per-layer decode time of a decode entry over 24 layers' states (48 MB on the 4B shape, so the
/// state isn't L2-resident, as in a real token). `OIL_GDN_ENTRY` picks the entry (default
/// `decode_lb`), 8 column tiles. A kernel that only reads and writes the same states took
/// 5.3 / 7.4 µs a layer (0.8B / 4B shapes) on the 3080 Ti: decode-round2-depth.md.
/// `cargo test --release -p omnis-lens-core --test kernel_gated_delta_net -- --ignored --nocapture`
#[test]
#[ignore]
fn gdn_decode_timing() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let entry = std::env::var("OIL_GDN_ENTRY").unwrap_or_else(|_| "decode_lb".into());
    let k = Kernels::new(&gpu)
        .get(&Variant::new("gated_delta_net", &entry))
        .unwrap();
    for s in [Shape { hv: 16, hk: 16 }, Shape { hv: 32, hk: 16 }] {
        let inp = inputs(s, 1, 71);
        let qkv = buffers::upload_f32(&gpu.device, "qkv", &inp.qkv);
        let ba = buffers::upload_f32(&gpu.device, "ba", &inp.ba);
        let out = buffers::storage(&gpu.device, "out", (s.hv * D * 4) as u64);
        let (hv, hk, row) = (s.hv as u32, s.hk as u32, s.qkv_row() as u32);
        let eps = 1e-6f32.to_bits();
        let scale = (1.0f32 / 128f32.sqrt()).to_bits();
        let mut p = [0u32; 16];
        p[..8].copy_from_slice(&[1, hv, hk, row, 0, hk * 128, 2 * hk * 128, 2 * hv]);
        p[8..].copy_from_slice(&[0, 2 * hv, hv, hv * 128, eps, scale, 0, 0]);
        let params = buffers::Params::new(&gpu.device, "p", 64);
        params.write(&gpu.queue, &p);
        let layers: Vec<Layer> = (0..24)
            .map(|l| Layer::new(&gpu, s, &inp, &state0(s, 72 + l)))
            .collect();
        let bgs: Vec<wgpu::BindGroup> = layers
            .iter()
            .map(|l| {
                let bufs = [
                    &params.buffer,
                    &qkv,
                    &ba,
                    &ba,
                    &l.ssm_a,
                    &l.ssm_dt,
                    &l.state,
                    &out,
                ];
                let e: Vec<_> = (0..8)
                    .map(|i| wgpu::BindGroupEntry {
                        binding: i as u32,
                        resource: bufs[i].as_entire_binding(),
                    })
                    .collect();
                gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &k.layout,
                    entries: &e,
                })
            })
            .collect();
        let reps = 20;
        let mut best = f64::MAX;
        for _ in 0..4 {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&k.pipeline);
                for _ in 0..reps {
                    for bg in &bgs {
                        pass.set_bind_group(0, bg, &[]);
                        pass.dispatch_workgroups(hv, 8, 1);
                    }
                }
            }
            let t0 = Instant::now();
            gpu.queue.submit([enc.finish()]);
            omnis_lens_core::plan::buffers::wait_bounded(&gpu.device).unwrap();
            best = best.min(t0.elapsed().as_secs_f64() / (reps * bgs.len()) as f64);
        }
        eprintln!(
            "gated_delta_net {entry}, hv {hv}: {:.2} us/layer ({})",
            best * 1e6,
            gpu.report.name
        );
    }
}
