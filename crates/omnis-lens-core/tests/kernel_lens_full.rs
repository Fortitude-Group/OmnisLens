//! The on-demand full lens (T056): lens_full.wgsl's top-k with softmax probabilities, and
//! FullLens (final norm + full LM-head GEMV + top-k for one stored residual), against a CPU
//! reference. Covers vocab sizes around the 4096-logit slice, vocab < k, ties (lower id first),
//! every LM-head storage type and an LM head split over several weight slices.
//! `lens_full_timing` (ignored) prints provisional times.

mod common;
mod quantref;

use std::time::Instant;

use omnis_lens_core::device::Gpu;
use omnis_lens_core::gguf::quant::GgmlType;
use omnis_lens_core::kernels::Kernels;
use omnis_lens_core::plan::buffers::{self, GpuTensor};
use omnis_lens_core::trace::lens::{FullLens, NO_ID, TopK, parse_topk};
use quantref::{QType, dequant_all, gemv_ref, random_weights, rmsnorm_ref};

/// CPU top-k: (id, softmax prob), by logit desc then id asc.
fn topk_ref(logits: &[f32], k: usize) -> Vec<(u32, f64)> {
    let m = logits.iter().cloned().fold(f32::MIN, f32::max) as f64;
    let total: f64 = logits.iter().map(|x| (*x as f64 - m).exp()).sum();
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    idx.iter()
        .take(k)
        .map(|&i| (i as u32, (logits[i] as f64 - m).exp() / total))
        .collect()
}

fn run_topk(gpu: &Gpu, logits: &[f32], k: u32) -> Vec<(u32, f32)> {
    let ks = Kernels::new(gpu);
    let lb = buffers::upload_f32(&gpu.device, "logits", logits);
    let t = TopK::new(&gpu.device, &ks, &lb, logits.len() as u32, k).unwrap();
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        for d in t.dispatches() {
            d.encode(&mut pass);
        }
    }
    gpu.queue.submit([enc.finish()]);
    let raw = buffers::read_bytes_blocking(&gpu.device, &gpu.queue, &t.out);
    assert_eq!(raw.len(), k as usize * 8);
    let tail: Vec<u32> = raw
        .chunks(8)
        .map(|c| u32::from_le_bytes(c[..4].try_into().unwrap()))
        .collect();
    let got = parse_topk(&raw);
    assert!(
        tail[got.len()..].iter().all(|&id| id == NO_ID),
        "empty slots must be NO_ID"
    );
    got
}

fn assert_topk(got: &[(u32, f32)], want: &[(u32, f64)], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g.0, w.0, "{what}: id at rank {i}");
        let rel = (g.1 as f64 - w.1).abs() / w.1.max(1e-30);
        assert!(rel < 1e-4, "{what}: prob at rank {i}: {} vs {}", g.1, w.1);
    }
}

#[test]
fn topk_matches_reference_over_vocab_sizes() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    for (n, k) in [
        (1usize, 16u32),
        (10, 16),
        (16, 16),
        (4095, 16),
        (4096, 16),
        (4097, 16),
        (9000, 32),
        (151_936, 16),
        (248_320, 16),
    ] {
        let logits = common::rand_f32(n, n as u64, 12.0);
        let got = run_topk(&gpu, &logits, k);
        assert_topk(&got, &topk_ref(&logits, k as usize), &format!("n={n} k={k}"));
    }
}

#[test]
fn topk_ties_go_to_the_lower_id_across_slices() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let flat = vec![0.5f32; 10_000];
    assert_topk(&run_topk(&gpu, &flat, 16), &topk_ref(&flat, 16), "all equal");
    // Equal maxima spread over three slices: 9000, 100, 5000, 4100 (+ 8191, 8192).
    let mut l = common::rand_f32(12_000, 5, 1.0);
    for i in [9000, 100, 5000, 4100, 8191, 8192, 11_999] {
        l[i] = 7.0;
    }
    let got = run_topk(&gpu, &l, 16);
    assert_eq!(
        got.iter().take(7).map(|g| g.0).collect::<Vec<_>>(),
        vec![100, 4100, 5000, 8191, 8192, 9000, 11_999]
    );
    assert_topk(&got, &topk_ref(&l, 16), "spread ties");
}

/// An LM head of `vocab` rows uploaded as `slices` weight slices.
fn head(gpu: &Gpu, t: QType, w: &[u8], vocab: usize, hidden: usize, slices: usize) -> GpuTensor {
    let rb = t.row_bytes(hidden);
    let per = vocab.div_ceil(slices);
    let bufs = (0..slices)
        .map(|s| {
            let (a, b) = (s * per, ((s + 1) * per).min(vocab));
            buffers::storage_init(&gpu.device, "head", &w[a * rb..b * rb])
        })
        .collect();
    GpuTensor {
        name: "output.weight".into(),
        slices: bufs,
        rows_per_slice: per as u64,
        row_bytes: rb as u64,
        rows: vocab as u64,
    }
}

fn ggml(t: QType) -> GgmlType {
    match t {
        QType::Q4K => GgmlType::Q4_K,
        QType::Q5K => GgmlType::Q5_K,
        QType::Q6K => GgmlType::Q6_K,
        QType::Q80 => GgmlType::Q8_0,
        QType::F32 => GgmlType::F32,
        QType::F16 => GgmlType::F16,
        QType::BF16 => GgmlType::BF16,
    }
}

/// The i-th pick's true logit must equal the i-th best true logit (GEMV rounding may swap
/// near-ties, never pick a worse id), and probabilities must match.
fn check_lens(gpu: &Gpu, t: QType, vocab: usize, hidden: usize, slices: usize) {
    let ks = Kernels::new(gpu);
    let w = random_weights(t, vocab, hidden, (vocab + hidden) as u64);
    let x = common::rand_f32(hidden, 3, 4.0);
    let nw: Vec<f32> = common::rand_f32(hidden, 4, 0.5).iter().map(|v| 1.0 + v).collect();
    let want_logits = gemv_ref(&dequant_all(t, &w, hidden), &rmsnorm_ref(&x, &nw, 1e-6));
    let h = head(gpu, t, &w, vocab, hidden, slices);
    let norm = buffers::upload_f32(&gpu.device, "nw", &nw);
    let lens = FullLens::new(&gpu.device, &ks, &h, ggml(t), &norm, hidden as u32, 1e-6, 16).unwrap();
    let got = lens.run_blocking(&gpu.device, &gpu.queue, &x).unwrap();
    let want = topk_ref(&want_logits, 16);
    let scale = want_logits[want[0].0 as usize].abs().max(1e-3);
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        let gl = want_logits[g.0 as usize];
        let wl = want_logits[w.0 as usize];
        assert!(
            (gl - wl).abs() <= 2e-4 * scale,
            "{t:?} rank {i}: picked {} (logit {gl}), best is {} ({wl})",
            g.0,
            w.0
        );
        assert!(
            (g.1 as f64 - w.1).abs() <= 1e-3 * w.1 + 1e-7,
            "{t:?} rank {i}: prob {} vs {}",
            g.1,
            w.1
        );
    }
    eprintln!(
        "{t:?} vocab {vocab} hidden {hidden} slices {slices}: top id {} ok",
        got[0].0
    );
}

#[test]
fn full_lens_every_head_type() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    for t in [
        QType::Q4K,
        QType::Q5K,
        QType::Q6K,
        QType::Q80,
        QType::F32,
        QType::F16,
        QType::BF16,
    ] {
        check_lens(&gpu, t, 6000, 512, 1);
    }
}

#[test]
fn full_lens_head_in_several_slices() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    check_lens(&gpu, QType::Q6K, 20_001, 1024, 3);
    check_lens(&gpu, QType::Q80, 9000, 256, 4);
}

#[test]
#[ignore = "timing: run with --ignored --nocapture"]
fn lens_full_timing() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let ks = Kernels::new(&gpu);
    // Top-16 over the Qwen3.5 vocab: the per-token cost of the live lens's final top-k.
    let logits = common::rand_f32(248_320, 1, 10.0);
    let lb = buffers::upload_f32(&gpu.device, "logits", &logits);
    let t = TopK::new(&gpu.device, &ks, &lb, 248_320, 16).unwrap();
    let reps = 200;
    let mut best = f64::MAX;
    for _ in 0..5 {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for _ in 0..reps {
                for d in t.dispatches() {
                    d.encode(&mut pass);
                }
            }
        }
        let t0 = Instant::now();
        gpu.queue.submit([enc.finish()]);
        buffers::wait_bounded(&gpu.device).unwrap();
        best = best.min(t0.elapsed().as_secs_f64() / reps as f64);
    }
    eprintln!(
        "PROVISIONAL top-16 of 248320 on {}: {:.1} us (wall clock)",
        gpu.report.name,
        best * 1e6
    );
    // The whole on-demand lens at 0.8B shapes (hidden 1024, Q6_K head), including the readback.
    let (vocab, hidden) = (248_320, 1024);
    let w = random_weights(QType::Q6K, vocab, hidden, 7);
    let h = head(&gpu, QType::Q6K, &w, vocab, hidden, 1);
    let norm = buffers::upload_f32(&gpu.device, "nw", &vec![1.0; hidden]);
    let lens = FullLens::new(
        &gpu.device,
        &ks,
        &h,
        GgmlType::Q6_K,
        &norm,
        hidden as u32,
        1e-6,
        16,
    )
    .unwrap();
    let x = common::rand_f32(hidden, 2, 1.0);
    let mut best = f64::MAX;
    for _ in 0..10 {
        let t0 = Instant::now();
        lens.run_blocking(&gpu.device, &gpu.queue, &x).unwrap();
        best = best.min(t0.elapsed().as_secs_f64());
    }
    eprintln!(
        "PROVISIONAL full lens (0.8B shapes, Q6_K) on {}: {:.2} ms round trip",
        gpu.report.name,
        best * 1e3
    );
}
