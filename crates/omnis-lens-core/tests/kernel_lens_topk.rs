//! The live logit lens (T055): lens_topk.wgsl projects every layer's final-normed residual onto
//! the LM-head rows of the final top-16 ids, for every head storage type and a head split over
//! weight slices, against a CPU reference. `trace_gpu_end_to_end` drives the whole TraceGpu
//! (capture, attention top-k, memory, final top-16, lens, readback) on a synthetic model.

mod common;
mod quantref;

use bytemuck::{Pod, Zeroable};
use half::f16;
use omnis_lens_core::device::Gpu;
use omnis_lens_core::gguf::quant::GgmlType;
use omnis_lens_core::kernels::{Kernels, Variant};
use omnis_lens_core::model::config::LayerKind;
use omnis_lens_core::plan::buffers::{self, GpuTensor};
use omnis_lens_core::trace::gpu::{GateSource, LayerSource, ModelBindings, Stage, TraceGpu};
use omnis_lens_core::trace::{TraceShape, memory};
use quantref::{QType, dequant_all, random_weights, rmsnorm_ref};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    hidden: u32,
    n_ids: u32,
    id_stride: u32,
    row_base: u32,
    rows: u32,
    layer_stride: u32,
    eps: f32,
    _p: u32,
}

fn dot64(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum()
}

/// Weight rows in `slices` buffers of `per` rows.
fn sliced(gpu: &Gpu, t: QType, w: &[u8], vocab: usize, hidden: usize, slices: usize) -> GpuTensor {
    let rb = t.row_bytes(hidden);
    let per = vocab.div_ceil(slices);
    GpuTensor {
        name: "token_embd.weight".into(),
        slices: (0..slices)
            .map(|s| {
                buffers::storage_init(
                    &gpu.device,
                    "w",
                    &w[s * per * rb..((s + 1) * per).min(vocab) * rb],
                )
            })
            .collect(),
        rows_per_slice: per as u64,
        row_bytes: rb as u64,
        rows: vocab as u64,
    }
}

fn check(gpu: &Gpu, t: QType, hidden: usize, n_layers: usize, slices: usize) {
    let vocab = 3001;
    let w = random_weights(t, vocab, hidden, hidden as u64 + 1);
    let rows = dequant_all(t, &w, hidden);
    // Residual scales grow with depth, as in a real model.
    let resid: Vec<f32> = (0..n_layers)
        .flat_map(|l| common::rand_f32(hidden, 50 + l as u64, 0.5 + 3.0 * l as f32))
        .collect();
    let nw: Vec<f32> = common::rand_f32(hidden, 9, 0.5).iter().map(|v| 1.0 + v).collect();
    let ids: Vec<u32> = vec![
        0, 3000, 1500, 1499, 1501, 7, 2999, 1000, 1, 2, 2048, 512, 777, 1234, 2500, 42,
    ];
    let pairs: Vec<u32> = ids.iter().flat_map(|&i| [i, 0]).collect();
    let dev = &gpu.device;
    let k = Kernels::new(gpu)
        .get(&Variant::new("lens_topk", "main").define(t.define()))
        .unwrap();
    let head = sliced(gpu, t, &w, vocab, hidden, slices);
    let rb = buffers::upload_f32(dev, "resid", &resid);
    let nb = buffers::upload_f32(dev, "nw", &nw);
    let ib = buffers::upload_u32(dev, "ids", &pairs);
    let ob = buffers::upload_f32(dev, "out", &vec![f32::NAN; n_layers * 16]);
    let mut enc = dev.create_command_encoder(&Default::default());
    let mut keep = Vec::new();
    for (s, slice) in head.slices.iter().enumerate() {
        let base = s as u64 * head.rows_per_slice;
        let p = Params {
            hidden: hidden as u32,
            n_ids: 16,
            id_stride: 2,
            row_base: base as u32,
            rows: head.rows_per_slice.min(head.rows - base) as u32,
            layer_stride: hidden as u32,
            eps: 1e-6,
            _p: 0,
        };
        let pb = buffers::Params::new(dev, "p", 32);
        pb.write(&gpu.queue, &p);
        buffers::dispatch_once(
            dev,
            &mut enc,
            &k,
            &[&pb.buffer, &rb, &nb, &ib, slice, &ob],
            [16, n_layers as u32, 1],
        );
        keep.push(pb);
    }
    gpu.queue.submit([enc.finish()]);
    let got = buffers::read_f32_blocking(dev, &gpu.queue, &ob);
    let mut worst = 0f64;
    for l in 0..n_layers {
        let xn = rmsnorm_ref(&resid[l * hidden..(l + 1) * hidden], &nw, 1e-6);
        let want: Vec<f64> = ids.iter().map(|&i| dot64(&xn, &rows[i as usize])).collect();
        let scale = want.iter().fold(0f64, |m, v| m.max(v.abs())).max(1e-6);
        for (i, wv) in want.iter().enumerate() {
            let g = got[l * 16 + i] as f64;
            let err = (g - wv).abs() / scale;
            worst = worst.max(err);
            assert!(err < 1e-4, "{t:?} layer {l} id {}: {g} vs {wv}", ids[i]);
        }
    }
    eprintln!("{t:?} hidden {hidden} slices {slices}: worst rel err {worst:.2e}");
}

/// Every trace and steering kernel parses and validates, with and without the device defines,
/// with the compiler's messages on failure.
#[test]
fn trace_kernels_build() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let kernels = [
        ("lens_full", vec![]),
        ("lens_capture", vec![]),
        ("attention_topk", vec![]),
        ("steer_add", vec![]),
        ("lens_topk", vec!["Q4K"]),
        ("lens_topk", vec!["Q5K"]),
        ("lens_topk", vec!["Q6K"]),
        ("lens_topk", vec!["Q80"]),
        ("lens_topk", vec!["WF32"]),
        ("lens_topk", vec!["WF16"]),
        ("lens_topk", vec!["WBF16"]),
    ];
    for (name, defs) in kernels {
        for device_defines in [false, true] {
            let mut set: std::collections::BTreeSet<String> = defs.iter().map(|d| d.to_string()).collect();
            if device_defines && gpu.caps.subgroups {
                set.insert("SUBGROUPS".into());
            }
            let wgsl = omnis_lens_core::kernels::preprocess(name, &set).unwrap();
            let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
            if let Some(e) = pollster::block_on(scope.pop()) {
                let info = pollster::block_on(module.get_compilation_info());
                let msgs: Vec<String> = info
                    .messages
                    .iter()
                    .map(|m| format!("{:?} {}", m.location, m.message))
                    .collect();
                panic!("{name} {set:?}: {e}\n{}", msgs.join("\n"));
            }
        }
    }
}

#[test]
fn lens_topk_every_head_type() {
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
        check(&gpu, t, 1024, 6, 1);
    }
}

#[test]
fn lens_topk_sliced_head_and_odd_hidden() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    check(&gpu, QType::Q6K, 2560, 4, 3);
    check(&gpu, QType::Q80, 896, 3, 2);
}

/// Runs one stage of the trace in its own submit.
fn stage(gpu: &Gpu, tg: &TraceGpu, s: Stage) {
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        tg.encode_stage(&mut pass, s);
    }
    gpu.queue.submit([enc.finish()]);
}

#[test]
fn trace_gpu_end_to_end() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let dev = &gpu.device;
    let (hidden, vocab, n_head, hd, n_v, d_v, max_ctx) =
        (256usize, 5000usize, 4usize, 64usize, 2usize, 128usize, 512usize);
    let kinds = vec![
        LayerKind::Linear,
        LayerKind::Linear,
        LayerKind::Full,
        LayerKind::Linear,
    ];
    let shape = TraceShape {
        n_layers: 4,
        layer_kind: kinds.clone(),
        hidden: hidden as u32,
        n_head: n_head as u32,
        n_v_heads: n_v as u32,
        d_v: d_v as u32,
        max_ctx: max_ctx as u32,
        vocab: vocab as u32,
        rms_eps: 1e-6,
    };
    let t = QType::Q80;
    let w = random_weights(t, vocab, hidden, 77);
    let rows = dequant_all(t, &w, hidden);
    let head = sliced(&gpu, t, &w, vocab, hidden, 2);
    let nw: Vec<f32> = common::rand_f32(hidden, 8, 0.3).iter().map(|v| 1.0 + v).collect();
    let norm = buffers::upload_f32(dev, "nw", &nw);
    let logits_v = common::rand_f32(vocab, 6, 9.0);
    let logits = buffers::upload_f32(dev, "logits", &logits_v);
    // The residual stream sits 8 floats into its buffer, as an offset check.
    let residual = buffers::storage(dev, "residual", (hidden as u64 + 8) * 4);
    let qg = common::rand_f32(n_head * 2 * hd, 12, 3.0);
    let gate = buffers::upload_f32(dev, "qg", &qg);
    let z_v = common::rand_f32(n_v * d_v, 13, 3.0);
    // z sits 40 floats into a projection-like buffer behind other values, as the decode plan
    // reads it in place.
    let z_off = 40usize;
    let mut proj = common::rand_f32(z_off, 14, 50.0);
    proj.extend(&z_v);
    let z = buffers::upload_f32(dev, "proj", &proj);
    let layers = kinds
        .iter()
        .map(|k| match k {
            LayerKind::Full => LayerSource::Full {
                gate: Some(GateSource {
                    buffer: &gate,
                    offset: hd as u32,
                    head_stride: 2 * hd as u32,
                    width: hd as u32,
                }),
            },
            LayerKind::Linear => LayerSource::Linear {
                z: &z,
                z_off: z_off as u32,
            },
        })
        .collect();
    let m = ModelBindings {
        residual: &residual,
        residual_offset: 8,
        logits: &logits,
        output_norm: &norm,
        lm_head: &head,
        lm_head_type: GgmlType::Q8_0,
        layers,
    };
    let ks = Kernels::new(&gpu);
    let mut tg = TraceGpu::new(dev, &ks, &shape, &m, 2).unwrap();

    let ctx = 300usize;
    tg.begin_token(&gpu.queue, ctx as u32);
    let mut resid_all = Vec::new();
    let mut gdn_recs = Vec::new();
    let mut scores = Vec::new();
    for l in 0..4u32 {
        match kinds[l as usize] {
            LayerKind::Linear => {
                let rec: Vec<f32> = common::rand_f32(n_v * 16, 30 + l as u64, 1.0)
                    .iter()
                    .map(|v| v.abs())
                    .collect();
                let g = tg.gdn_trace(l).unwrap();
                gpu.queue
                    .write_buffer(&g.buf, g.offset, bytemuck::cast_slice(&rec));
                gdn_recs.push((l, rec));
                stage(&gpu, &tg, Stage::AfterMixer(l));
            }
            LayerKind::Full => {
                let mut s = vec![0f32; n_head * max_ctx];
                for h in 0..n_head {
                    let r: Vec<f32> = common::rand_f32(ctx, 40 + h as u64, 1.0)
                        .iter()
                        .map(|v| v.abs())
                        .collect();
                    s[h * max_ctx..h * max_ctx + ctx].copy_from_slice(&r);
                }
                gpu.queue
                    .write_buffer(tg.attention_scores(), 0, bytemuck::cast_slice(&s));
                scores = s;
                stage(&gpu, &tg, Stage::AfterAttention(l));
            }
        }
        let r = common::rand_f32(hidden, 60 + l as u64, 1.0 + l as f32);
        gpu.queue.write_buffer(&residual, 32, bytemuck::cast_slice(&r));
        stage(&gpu, &tg, Stage::AfterLayer(l));
        resid_all.extend(r);
    }
    stage(&gpu, &tg, Stage::Final);
    let mut enc = dev.create_command_encoder(&Default::default());
    let slot = tg.encode_readback(&mut enc).unwrap();
    gpu.queue.submit([enc.finish()]);
    tg.request(slot);
    buffers::wait_bounded(dev).unwrap();
    let sec = tg.try_take(slot).expect("mapped").unwrap();

    assert_eq!(sec.residuals, resid_all);
    // Final top-16 by logit.
    let mut order: Vec<usize> = (0..vocab).collect();
    order.sort_by(|&a, &b| logits_v[b].total_cmp(&logits_v[a]).then(a.cmp(&b)));
    let ids: Vec<u32> = order[..16].iter().map(|&i| i as u32).collect();
    assert_eq!(sec.final_topk.iter().map(|x| x.0).collect::<Vec<_>>(), ids);
    assert_eq!(sec.lens.ids, ids);
    for l in 0..4 {
        let xn = rmsnorm_ref(&resid_all[l * hidden..(l + 1) * hidden], &nw, 1e-6);
        for (i, &id) in ids.iter().enumerate() {
            let want = dot64(&xn, &rows[id as usize]) as f32;
            let got = sec.lens.logits[l * 16 + i].to_f32();
            assert!(
                (got - want).abs() <= 2e-3 * want.abs().max(1.0),
                "lens l{l} id {id}: {got} vs {want}"
            );
        }
    }
    // Attention on layer 2.
    assert_eq!(sec.attention.len(), 1);
    let a = &sec.attention[0];
    assert_eq!(a.layer, 2);
    for h in 0..n_head {
        let row = &scores[h * max_ctx..h * max_ctx + ctx];
        let mut o: Vec<usize> = (0..ctx).collect();
        o.sort_by(|&x, &y| row[y].total_cmp(&row[x]).then(x.cmp(&y)));
        for (i, &p) in o[..32].iter().enumerate() {
            assert_eq!(
                a.topk[h * 32 + i],
                (p as u32, f16::from_f32(row[p])),
                "head {h} rank {i}"
            );
        }
        let g: f64 = qg[h * 2 * hd + hd..(h + 1) * 2 * hd]
            .iter()
            .map(|x| 1.0 / (1.0 + (-(*x as f64)).exp()))
            .sum::<f64>()
            / hd as f64;
        let got = a.gate.as_ref().unwrap()[h].to_f32();
        assert!((got as f64 - g).abs() < 1e-3, "gate head {h}: {got} vs {g}");
    }
    // Memory on layers 0, 1, 3.
    assert_eq!(
        sec.memory.iter().map(|m| m.layer).collect::<Vec<_>>(),
        vec![0, 1, 3]
    );
    for (m, (l, rec)) in sec.memory.iter().zip(&gdn_recs) {
        assert_eq!(m.layer, *l);
        let gates: Vec<f32> = (0..n_v)
            .map(|h| {
                (z_v[h * d_v..(h + 1) * d_v]
                    .iter()
                    .map(|x| 1.0 / (1.0 + (-(*x as f64)).exp()))
                    .sum::<f64>()
                    / d_v as f64) as f32
            })
            .collect();
        let want = memory::unpack(&memory::pack(rec, &gates).unwrap());
        let got = memory::unpack(&m.signals);
        for (g, w) in got.iter().zip(&want) {
            for (a, b) in g.to_array().iter().zip(w.to_array()) {
                assert!(
                    (a - b).abs() <= 1e-3 * b.abs().max(1.0),
                    "memory l{l}: {a} vs {b}"
                );
            }
        }
    }
    let (trace, res) = sec.into_trace(1, 0, ids[0], 1.5, "x".into());
    assert_eq!(res.len(), 4 * hidden);
    assert_eq!(trace.lens.unwrap().logits.len(), 4 * 16);
    eprintln!("trace readback {} bytes per token", tg.readback_bytes());
}
