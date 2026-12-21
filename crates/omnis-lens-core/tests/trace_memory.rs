//! The linear-memory trace (T058): gated_delta_net.wgsl under TRACE plus attention_topk's
//! `gate_mean_only` on the z gate, packed by `trace::memory::pack` into six f16 per value head,
//! against an f64 reference of the delta rule over several decode tokens (state carried).

mod common;

use half::f16;
use omnis_lens_core::device::Gpu;
use omnis_lens_core::kernels::{Kernel, Kernels, Variant};
use omnis_lens_core::plan::buffers;
use omnis_lens_core::trace::memory::{self, MemorySignals};

const D: usize = 128;

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus(x: f64) -> f64 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

struct Layer {
    hv: usize,
    hk: usize,
    ssm_a: Vec<f32>,
    ssm_dt: Vec<f32>,
    state: Vec<f32>,
}

impl Layer {
    fn row(&self) -> usize {
        2 * self.hk * D + self.hv * D
    }

    /// One token of the delta rule in f64; returns the six signals per head (out gate from z).
    fn step(&mut self, qkv: &[f32], ba: &[f32], z: &[f32]) -> Vec<MemorySignals> {
        let l2 = |x: &[f32]| {
            let n = (x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() + 1e-6).sqrt();
            x.iter().map(|v| *v as f64 / n).collect::<Vec<f64>>()
        };
        let (hv, hk) = (self.hv, self.hk);
        (0..hv)
            .map(|h| {
                let kh = h % hk;
                let k = l2(&qkv[hk * D + kh * D..hk * D + (kh + 1) * D]);
                let v = &qkv[2 * hk * D + h * D..2 * hk * D + (h + 1) * D];
                let beta = sigmoid(ba[h] as f64);
                let g = self.ssm_a[h] as f64 * softplus(ba[hv + h] as f64 + self.ssm_dt[h] as f64);
                let decay = g.exp();
                let st = &mut self.state[h * D * D..(h + 1) * D * D];
                let (mut sur2, mut u2, mut s2) = (0.0, 0.0, 0.0);
                for j in 0..D {
                    let kv: f64 = (0..D).map(|i| decay * st[i * D + j] as f64 * k[i]).sum();
                    let sur = v[j] as f64 - kv;
                    let u = beta * sur;
                    sur2 += sur * sur;
                    u2 += u * u;
                    for i in 0..D {
                        let nv = decay * st[i * D + j] as f64 + k[i] * u;
                        st[i * D + j] = nv as f32;
                        s2 += nv * nv;
                    }
                }
                let og = z[h * D..(h + 1) * D]
                    .iter()
                    .map(|x| sigmoid(*x as f64))
                    .sum::<f64>()
                    / D as f64;
                MemorySignals {
                    decay: decay as f32,
                    write: beta as f32,
                    surprise: sur2.sqrt() as f32,
                    write_norm: u2.sqrt() as f32,
                    state_norm: s2.sqrt() as f32,
                    out_gate: og as f32,
                }
            })
            .collect()
    }
}

fn bind(gpu: &Gpu, k: &Kernel, entries: &[(u32, &wgpu::Buffer)]) -> wgpu::BindGroup {
    let e: Vec<_> = entries
        .iter()
        .map(|(i, b)| wgpu::BindGroupEntry {
            binding: *i,
            resource: b.as_entire_binding(),
        })
        .collect();
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &k.layout,
        entries: &e,
    })
}

fn check(hv: usize, hk: usize, tokens: usize) {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let dev = &gpu.device;
    let ks = Kernels::new(&gpu);
    let gdn = ks
        .get(&Variant::new("gated_delta_net", "main").define("TRACE"))
        .unwrap();
    let zg = ks.get(&Variant::new("attention_topk", "gate_mean_only")).unwrap();
    let mut layer = Layer {
        hv,
        hk,
        ssm_a: common::rand_f32(hv, 3, 1.0)
            .iter()
            .map(|x| -(x * 1.5).exp())
            .collect(),
        ssm_dt: common::rand_f32(hv, 4, 1.0),
        state: common::rand_f32(hv * D * D, 5, 0.1),
    };
    let row = layer.row();
    let state = buffers::upload_f32(dev, "state", &layer.state);
    let ssm_a = buffers::upload_f32(dev, "a", &layer.ssm_a);
    let ssm_dt = buffers::upload_f32(dev, "dt", &layer.ssm_dt);
    let p: [u32; 16] = [
        1,
        hv as u32,
        hk as u32,
        row as u32,
        0,
        (hk * D) as u32,
        (2 * hk * D) as u32,
        2 * hv as u32,
        0,
        2 * hv as u32,
        hv as u32,
        (hv * D) as u32,
        1e-6f32.to_bits(),
        (1.0 / (D as f32).sqrt()).to_bits(),
        0,
        0,
    ];
    let params = buffers::Params::new(dev, "p", 64);
    params.write(&gpu.queue, &p);
    let zp: [u32; 8] = [0, 0, 0, D as u32, 0, D as u32, 1, 0];
    let zparams = buffers::Params::new(dev, "zp", 32);
    zparams.write(&gpu.queue, &zp);
    let out = buffers::storage(dev, "out", (hv * D * 4) as u64);
    let tr = buffers::storage(dev, "trace", (hv * 16 * 4) as u64);
    let gm = buffers::storage(dev, "gm", (hv * 4) as u64);
    let mut worst = 0f32;
    for t in 0..tokens {
        let qkv = common::rand_f32(row, 100 + t as u64, 1.0);
        let ba = common::rand_f32(2 * hv, 200 + t as u64, 3.0);
        let z = common::rand_f32(hv * D, 300 + t as u64, 4.0);
        let want = layer.step(&qkv, &ba, &z);
        let qb = buffers::upload_f32(dev, "qkv", &qkv);
        let bb = buffers::upload_f32(dev, "ba", &ba);
        let zb = buffers::upload_f32(dev, "z", &z);
        let g_bg = bind(
            &gpu,
            &gdn,
            &[
                (0, &params.buffer),
                (1, &qb),
                (2, &bb),
                (3, &bb),
                (4, &ssm_a),
                (5, &ssm_dt),
                (6, &state),
                (7, &out),
                (8, &tr),
            ],
        );
        let z_bg = bind(&gpu, &zg, &[(0, &zparams.buffer), (2, &zb), (4, &gm)]);
        let mut enc = dev.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&gdn.pipeline);
            pass.set_bind_group(0, &g_bg, &[]);
            pass.dispatch_workgroups(hv as u32, 4, 1);
            pass.set_pipeline(&zg.pipeline);
            pass.set_bind_group(0, &z_bg, &[]);
            pass.dispatch_workgroups(hv as u32, 1, 1);
        }
        gpu.queue.submit([enc.finish()]);
        let rec = buffers::read_f32_blocking(dev, &gpu.queue, &tr);
        let gates = buffers::read_f32_blocking(dev, &gpu.queue, &gm);
        let packed: Vec<f16> = memory::pack(&rec, &gates).unwrap();
        assert_eq!(packed.len(), hv * memory::SIGNALS);
        for (h, (g, w)) in memory::unpack(&packed).iter().zip(&want).enumerate() {
            for (i, (a, b)) in g.to_array().iter().zip(w.to_array()).enumerate() {
                // f16 keeps ~3 decimal digits; the GPU sums in f32.
                let err = (a - b).abs() / b.abs().max(1e-2);
                worst = worst.max(err);
                assert!(err < 2e-3, "token {t} head {h} signal {i}: {a} vs {b}");
            }
        }
    }
    eprintln!("memory trace hv{hv} hk{hk}: {tokens} tokens, worst rel err {worst:.2e}");
}

#[test]
fn memory_signals_match_reference_0_8b_heads() {
    check(16, 16, 4);
}

#[test]
fn memory_signals_match_reference_tiled_heads() {
    check(32, 16, 3);
}
