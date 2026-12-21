//! steer_add (T059): `strength * v` added to the residual stream at the control's layer, and
//! strength 0 recording no dispatch at all, so the residual stays bit-identical (FR-016).

mod common;

use omnis_lens_core::kernels::Kernels;
use omnis_lens_core::plan::buffers;
use omnis_lens_core::steer::{
    ModelSignature, SCHEMA, SteerGpu, SteeringControl, SteeringMeta, SteeringVector,
};

const HIDDEN: usize = 1000; // not a multiple of 256: the last workgroup is partial

fn control(id: &str, layer: u32, seed: u64) -> SteeringControl {
    SteeringControl::new(SteeringVector {
        meta: SteeringMeta {
            schema: SCHEMA.into(),
            id: id.into(),
            name: id.into(),
            description: String::new(),
            layer,
            range: [-4.0, 4.0],
            recommended: 2.0,
            model: ModelSignature {
                arch: "qwen35".into(),
                hidden: HIDDEN as u32,
                n_layers: 8,
                fingerprint: "sha256:test".into(),
            },
            method: None,
            pairs_file: None,
            pairs: None,
            created_by: None,
        },
        vector: common::rand_f32(HIDDEN, seed, 1.0),
    })
}

#[test]
fn adds_strength_times_vector_at_its_layer_only() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let dev = &gpu.device;
    let ks = Kernels::new(&gpu);
    let off = 16usize;
    let x0 = common::rand_f32(HIDDEN + off + 8, 1, 3.0);
    let x = buffers::upload_f32(dev, "x", &x0);
    let mut controls = vec![control("a", 3, 10), control("b", 5, 11), control("c", 3, 12)];
    let mut sg = SteerGpu::new(dev, &ks, &controls, &x, HIDDEN as u32, off as u32).unwrap();
    controls[0].set_strength(2.5);
    controls[1].set_strength(-1.5);
    controls[2].set_strength(0.0);
    sg.update(&gpu.queue, &controls);
    assert!(sg.active_at(3) && sg.active_at(5) && !sg.active_at(4));
    let mut enc = dev.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        sg.encode_layer(&mut pass, 3);
    }
    gpu.queue.submit([enc.finish()]);
    let got = buffers::read_f32_blocking(dev, &gpu.queue, &x);
    let v = &controls[0].vector.vector;
    for i in 0..x0.len() {
        if (off..off + HIDDEN).contains(&i) {
            // The GPU may fuse the multiply-add, so allow one rounding.
            let want = x0[i] + 2.5 * v[i - off];
            assert!(
                (got[i] - want).abs() <= 1e-6 * want.abs().max(1.0),
                "element {i}: {} vs {want}",
                got[i]
            );
        } else {
            assert_eq!(
                got[i].to_bits(),
                x0[i].to_bits(),
                "element {i} outside the layer's slot changed"
            );
        }
    }
}

#[test]
fn strength_zero_records_nothing_and_leaves_the_residual_bit_identical() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let dev = &gpu.device;
    let ks = Kernels::new(&gpu);
    let x0 = common::rand_f32(HIDDEN, 2, 3.0);
    let x = buffers::upload_f32(dev, "x", &x0);
    let mut controls = vec![control("a", 2, 20)];
    let mut sg = SteerGpu::new(dev, &ks, &controls, &x, HIDDEN as u32, 0).unwrap();
    // On, then back to zero: the second update must turn the dispatch off again.
    controls[0].set_strength(3.0);
    sg.update(&gpu.queue, &controls);
    assert!(sg.active_at(2));
    controls[0].set_strength(0.0);
    sg.update(&gpu.queue, &controls);
    assert!(!sg.active_at(2));
    let mut enc = dev.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        sg.encode_layer(&mut pass, 2);
    }
    gpu.queue.submit([enc.finish()]);
    let got = buffers::read_f32_blocking(dev, &gpu.queue, &x);
    assert!(got.iter().zip(&x0).all(|(a, b)| a.to_bits() == b.to_bits()));
}

#[test]
fn vector_of_the_wrong_size_is_refused() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let ks = Kernels::new(&gpu);
    let x = buffers::storage(&gpu.device, "x", 4096);
    let c = control("a", 1, 3);
    assert!(SteerGpu::new(&gpu.device, &ks, &[c], &x, 999, 0).is_err());
}

/// Greedy ids for a fixed prompt from a session loaded with `steering`, at `strength`.
fn greedy_ids(path: &std::path::Path, steering: Vec<SteeringVector>, strength: f32) -> Option<Vec<u32>> {
    use omnis_lens_core::session::{Cancel, Event, GenerateRequest, Session, SessionOptions};
    let gpu = common::gpu_or_skip()?;
    let opts = SessionOptions {
        max_ctx: Some(256),
        steering,
        ..Default::default()
    };
    let (gpu, _turn) = gpu.into_parts();
    let mut s = Session::load(gpu, path, &opts).unwrap();
    if strength != 0.0 {
        assert_eq!(s.set_steering("probe", strength), Some(strength));
    }
    let prompt = s
        .tokenizer
        .encode("Write a short note to a colleague about the meeting.", false)
        .unwrap();
    let mut ids = Vec::new();
    s.generate(
        &GenerateRequest::greedy(prompt, 48),
        &Cancel::new(),
        &mut |Event::Token { id, .. }| ids.push(id),
    )
    .unwrap();
    Some(ids)
}

#[test]
fn greedy_output_at_strength_zero_matches_unsteered() {
    use omnis_lens_core::gguf::reader::GgufFile;
    use omnis_lens_core::steer::model_signature;
    let Some(path) = common::model_or_skip("qwen3.5:0.8b", "OIL_QWEN35_08B_GGUF") else {
        return;
    };
    let sig = model_signature(&GgufFile::open(&path).unwrap()).unwrap();
    let hidden = sig.hidden as usize;
    let v: Vec<f32> = common::rand_f32(hidden, 7, 1.0);
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    let mut c = control("probe", 10, 0);
    c.vector.meta.model = sig;
    c.vector.meta.range = [-64.0, 64.0];
    c.vector.vector = v.iter().map(|x| x / norm * 8.0).collect();
    let vec = c.vector;

    let Some(plain) = greedy_ids(&path, Vec::new(), 0.0) else {
        return;
    };
    let zero = greedy_ids(&path, vec![vec.clone()], 0.0).unwrap();
    assert_eq!(plain, zero, "strength 0 is exactly the unsteered model (FR-016)");
    let steered = greedy_ids(&path, vec![vec], 32.0).unwrap();
    assert_ne!(
        plain, steered,
        "a large strength changes the output, so the add is wired in"
    );
}

#[test]
fn a_vector_for_another_model_is_refused_at_load() {
    use omnis_lens_core::session::{Session, SessionOptions};
    let Some(path) = common::model_or_skip("qwen3.5:0.8b", "OIL_QWEN35_08B_GGUF") else {
        return;
    };
    let Some(gpu) = common::gpu_or_skip() else { return };
    let opts = SessionOptions {
        max_ctx: Some(64),
        steering: vec![control("probe", 1, 0).vector],
        ..Default::default()
    };
    let (gpu, _turn) = gpu.into_parts();
    let err = Session::load(gpu, &path, &opts).err().expect("refused");
    assert!(err.to_string().contains("different model"), "{err}");
}
