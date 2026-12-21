//! GPU sampler (T036): greedy == CPU argmax over the 248 320-token vocab, exact top-k against the
//! CPU sampler, seeded determinism, penalties via the GPU token-count buffer, and the sampled
//! distribution over 10^5 draws against the exact probabilities.

mod common;

use std::time::Instant;

use omnis_lens_core::device::Gpu;
use omnis_lens_core::kernels::{Kernel, Kernels, Variant};
use omnis_lens_core::plan::buffers;
use omnis_lens_core::sampler::{self, SamplerParams, SamplingConfig};

const VOCAB: u32 = 248_320;

struct Sampler {
    params: buffers::Params,
    logits: wgpu::Buffer,
    counts: wgpu::Buffer,
    state: wgpu::Buffer,
    out_id: wgpu::Buffer,
    topk: wgpu::Buffer,
    select: (std::sync::Arc<Kernel>, wgpu::BindGroup),
    finish: (std::sync::Arc<Kernel>, wgpu::BindGroup),
    n_wg: u32,
}

fn bind(gpu: &Gpu, k: &Kernel, bufs: &[&wgpu::Buffer]) -> wgpu::BindGroup {
    let entries: Vec<_> = bufs
        .iter()
        .enumerate()
        .map(|(i, b)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: b.as_entire_binding(),
        })
        .collect();
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &k.layout,
        entries: &entries,
    })
}

impl Sampler {
    fn new(gpu: &Gpu, logits: &[f32], p: &SamplerParams) -> Self {
        let ks = Kernels::new(gpu);
        let sel = ks.get(&Variant::new("sampler", "topk_select")).unwrap();
        let fin = ks.get(&Variant::new("sampler", "finish")).unwrap();
        let dev = &gpu.device;
        let params = buffers::Params::new(dev, "sp", 48);
        params.write(&gpu.queue, p);
        let vocab = logits.len() as u32;
        let logits = buffers::upload_f32(dev, "logits", logits);
        let counts = buffers::storage(dev, "counts", vocab as u64 * 4);
        let cand = buffers::storage(dev, "cand", sampler::candidate_bytes(vocab));
        let state = buffers::storage(dev, "state", 16);
        let out_id = buffers::storage(dev, "id", 16);
        let topk = buffers::storage(dev, "topk", 64 * 8);
        let sb = bind(gpu, &sel, &[&params.buffer, &logits, &counts, &cand]);
        let fb = bind(
            gpu,
            &fin,
            &[&params.buffer, &logits, &counts, &cand, &state, &out_id, &topk],
        );
        Sampler {
            params,
            logits,
            counts,
            state,
            out_id,
            topk,
            select: (sel, sb),
            finish: (fin, fb),
            n_wg: sampler::n_workgroups(vocab),
        }
    }

    fn encode(&self, gpu: &Gpu, steps: usize) -> wgpu::CommandBuffer {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for _ in 0..steps {
                pass.set_pipeline(&self.select.0.pipeline);
                pass.set_bind_group(0, &self.select.1, &[]);
                pass.dispatch_workgroups(self.n_wg, 1, 1);
                pass.set_pipeline(&self.finish.0.pipeline);
                pass.set_bind_group(0, &self.finish.1, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
        }
        enc.finish()
    }

    fn step(&self, gpu: &Gpu) -> u32 {
        gpu.queue.submit([self.encode(gpu, 1)]);
        buffers::read_u32_blocking(&gpu.device, &gpu.queue, &self.out_id)[0]
    }

    fn reset(&self, gpu: &Gpu) {
        let vocab = (self.counts.size() / 4) as usize;
        gpu.queue
            .write_buffer(&self.counts, 0, bytemuck::cast_slice(&vec![0u32; vocab]));
        gpu.queue
            .write_buffer(&self.state, 0, bytemuck::cast_slice(&[0u32; 4]));
    }
}

/// Logits shaped like a model's: mostly small, a few strong candidates.
fn model_like_logits(n: usize, seed: u64) -> Vec<f32> {
    let mut l = common::rand_f32(n, seed, 4.0);
    for (i, b) in common::rand_f32(40, seed + 1, 1.0).iter().enumerate() {
        let id = (i * 6151 + 17) % n;
        l[id] = 9.0 + 3.0 * b;
    }
    l
}

#[test]
fn greedy_matches_cpu_argmax_with_ties_to_lowest_id() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let mut logits = common::rand_f32(VOCAB as usize, 21, 10.0);
    let p = SamplerParams::new(VOCAB, &SamplingConfig::default());
    let s = Sampler::new(&gpu, &logits, &p);
    assert_eq!(s.step(&gpu) as usize, common::argmax(&logits));
    // Plant a tie across two workgroup slices: the lower id must win.
    logits[200_000] = 50.0;
    logits[3_000] = 50.0;
    let s = Sampler::new(&gpu, &logits, &p);
    assert_eq!(s.step(&gpu), 3_000);
    let ids = buffers::read_u32_blocking(&gpu.device, &gpu.queue, &s.counts);
    assert_eq!(ids[3_000], 1, "the token-count buffer is bumped");
    // Timing: select + finish per token.
    let reps = 200;
    gpu.queue.submit([s.encode(&gpu, 5)]);
    omnis_lens_core::plan::buffers::wait_bounded(&gpu.device).unwrap();
    let cb = s.encode(&gpu, reps);
    let t = Instant::now();
    gpu.queue.submit([cb]);
    omnis_lens_core::plan::buffers::wait_bounded(&gpu.device).unwrap();
    eprintln!(
        "sampler greedy, vocab {VOCAB}: {:.1} us per token (2 dispatches, {} + 1 workgroups)",
        t.elapsed().as_secs_f64() * 1e6 / reps as f64,
        s.n_wg
    );
}

#[test]
fn top_k_and_seeded_draws_match_the_cpu_sampler() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let logits = model_like_logits(VOCAB as usize, 31);
    let c = SamplingConfig {
        temperature: 0.8,
        top_k: 40,
        top_p: 0.95,
        presence_penalty: 0.4,
        frequency_penalty: 0.3,
        seed: 0x1234_5678_9ABC,
    };
    let p = SamplerParams::new(VOCAB, &c);
    let s = Sampler::new(&gpu, &logits, &p);
    let mut counts = vec![0u32; VOCAB as usize];
    let mut first = Vec::new();
    for step in 0..24 {
        let want = sampler::sample_cpu(&logits, &counts, &p, step);
        let got = s.step(&gpu);
        let topk = buffers::read_u32_blocking(&gpu.device, &gpu.queue, &s.topk);
        for (i, (id, prob)) in want.topk.iter().enumerate() {
            assert_eq!(topk[2 * i], *id, "step {step}: top-k rank {i}");
            let gp = f32::from_bits(topk[2 * i + 1]);
            assert!((gp - prob).abs() < 1e-5, "step {step}: prob {gp} vs {prob}");
        }
        assert_eq!(got, want.id, "step {step}: GPU and CPU samplers disagree");
        counts[got as usize] += 1;
        first.push(got);
    }
    // Same seed again from a reset state: identical sequence.
    s.reset(&gpu);
    let again: Vec<u32> = (0..24).map(|_| s.step(&gpu)).collect();
    assert_eq!(first, again, "seeded sampling must be deterministic");
    // A different seed gives a different sequence.
    let p2 = SamplerParams::new(VOCAB, &SamplingConfig { seed: 99, ..c });
    s.reset(&gpu);
    s.params.write(&gpu.queue, &p2);
    let other: Vec<u32> = (0..24).map(|_| s.step(&gpu)).collect();
    assert_ne!(first, other);
    let _ = &s.logits;
}

/// 10^5 draws on a 50-token vocab against the exact probabilities. The bound: chi-square below
/// 120 for 49 degrees of freedom (p < 1e-7 under the null) and every frequency within 0.007
/// (more than 4 sigma, since sigma <= sqrt(0.25 / 10^5) = 0.0016).
fn check_distribution(c: SamplingConfig) {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let n = 50usize;
    let logits = common::rand_f32(n, 41, 2.5);
    let p = SamplerParams::new(n as u32, &c);
    let s = Sampler::new(&gpu, &logits, &p);
    let draws = 100_000usize;
    // Small submits, so a slow GPU never trips the OS watchdog.
    for _ in 0..draws / 500 {
        gpu.queue.submit([s.encode(&gpu, 500)]);
        omnis_lens_core::plan::buffers::wait_bounded(&gpu.device).unwrap();
    }
    let hist = buffers::read_u32_blocking(&gpu.device, &gpu.queue, &s.counts);
    let probs = sampler::probabilities_cpu(&logits, &vec![0; n], &p);
    let mut expect = vec![0f64; n];
    for (id, q) in &probs {
        expect[*id as usize] = *q;
    }
    let total: u32 = hist[..n].iter().sum();
    assert_eq!(total as usize, draws);
    let (mut chi2, mut max_diff) = (0f64, 0f64);
    for i in 0..n {
        let f = hist[i] as f64 / draws as f64;
        max_diff = max_diff.max((f - expect[i]).abs());
        if expect[i] > 0.0 {
            chi2 += (hist[i] as f64 - expect[i] * draws as f64).powi(2) / (expect[i] * draws as f64);
        } else {
            assert_eq!(hist[i], 0, "token {i} is outside top-k/top-p but was drawn");
        }
    }
    // The CPU sampler, driven by the same Philox stream, must produce the same histogram shape.
    let mut cpu = vec![0u32; n];
    for step in 0..draws as u32 {
        cpu[sampler::sample_cpu(&logits, &vec![0; n], &p, step).id as usize] += 1;
    }
    let cpu_diff = hist[..n]
        .iter()
        .zip(&cpu)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap();
    eprintln!(
        "distribution {c:?}: {} tokens kept, chi2 {chi2:.1}, max freq diff {max_diff:.4}, max GPU-CPU count diff {cpu_diff}",
        probs.len()
    );
    assert!(chi2 < 120.0, "chi-square {chi2}");
    assert!(max_diff < 0.007, "max frequency difference {max_diff}");
    assert!(cpu_diff <= 2, "GPU and CPU histograms differ by {cpu_diff}");
}

#[test]
fn distribution_matches_softmax_over_1e5_draws() {
    check_distribution(SamplingConfig {
        temperature: 1.0,
        top_k: 64,
        top_p: 1.0,
        seed: 7,
        ..Default::default()
    });
}

#[test]
fn distribution_with_top_k_and_top_p() {
    check_distribution(SamplingConfig {
        temperature: 0.7,
        top_k: 12,
        top_p: 0.8,
        seed: 8,
        ..Default::default()
    });
}
