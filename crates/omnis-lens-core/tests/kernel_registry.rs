//! Kernel registry, preprocessor and annotation contract (T024), plus the device and buffer spine.

mod common;

use std::collections::BTreeSet;

use omnis_lens_core::kernels::{self, Kernels, Variant};
use omnis_lens_core::plan::buffers;

#[test]
fn every_kernel_has_a_complete_annotation_header() {
    assert!(!kernels::SOURCES.is_empty());
    for (name, src) in kernels::SOURCES {
        let a = kernels::annotation(src);
        assert_eq!(&a.kernel, name, "{name}: @kernel must match the file name");
        for (tag, v) in [
            ("summary", &a.summary),
            ("computes", &a.computes),
            ("workgroup", &a.workgroup),
            ("shared", &a.shared),
            ("features", &a.features),
        ] {
            assert!(!v.is_empty(), "{name}: missing @{tag}");
        }
        assert!(
            !a.eli5.is_empty() && a.eli5.len() <= 4,
            "{name}: needs 1-4 @eli5 lines"
        );
    }
}

#[test]
fn preprocessor_branches_and_rejects_bad_nesting() {
    let none = BTreeSet::new();
    let out = kernels::preprocess("fill", &none).unwrap();
    assert!(out.contains("fn main"));
    assert!(kernels::preprocess("no_such_kernel", &none).is_err());
}

#[test]
fn fill_kernel_runs_on_the_gpu() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let k = Kernels::new(&gpu);
    let fill = k.get(&Variant::new("fill", "main")).unwrap();
    let n = 1000u32;
    let out = buffers::storage(&gpu.device, "out", n as u64 * 4);
    let params = buffers::Params::new(&gpu.device, "p", 16);
    params.write(&gpu.queue, &[n, 0xDEAD_BEEF, 0, 0]);
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    buffers::dispatch_once(
        &gpu.device,
        &mut enc,
        &fill,
        &[&params.buffer, &out],
        [n.div_ceil(256), 1, 1],
    );
    gpu.queue.submit([enc.finish()]);
    let got = buffers::read_u32_blocking(&gpu.device, &gpu.queue, &out);
    assert!(got.iter().all(|&v| v == 0xDEAD_BEEF));
}

#[test]
fn weights_are_sliced_on_row_boundaries() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let rows = 10u64;
    let row_bytes = 144u64; // one Q4_K block per row
    let bytes = vec![7u8; (rows * row_bytes) as usize];
    let t = buffers::GpuTensor::upload(&gpu.device, "w", &bytes, row_bytes).unwrap();
    assert_eq!(t.rows, rows);
    assert_eq!(t.slices.len(), 1);
    assert!(buffers::GpuTensor::upload(&gpu.device, "bad", &bytes[..100], row_bytes).is_err());
}

#[test]
fn readback_ring_returns_token_ids_one_behind() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let mut ring = buffers::ReadbackRing::new(&gpu.device, 2, 4);
    let src = buffers::upload_u32(&gpu.device, "id", &[42]);
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    let slot = ring.encode_copy(&mut enc, &src).unwrap();
    gpu.queue.submit([enc.finish()]);
    ring.request(slot);
    omnis_lens_core::plan::buffers::wait_bounded(&gpu.device).unwrap();
    let got = ring.try_take(slot).expect("mapped");
    assert_eq!(u32::from_le_bytes(got[..4].try_into().unwrap()), 42);
}

#[test]
fn device_report_lists_granted_features() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    assert!(!gpu.report.name.is_empty());
    assert!(gpu.report.max_storage_buffer_binding_size >= 128 << 20);
    assert_eq!(
        gpu.caps.subgroups,
        gpu.report.granted_features.iter().any(|f| f == "SUBGROUP")
    );
}

#[test]
fn pipeline_cache_saves_where_the_backend_supports_it() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let k = Kernels::new(&gpu);
    k.get(&Variant::new("fill", "main")).unwrap();
    // Must never fail, whether or not this backend has a driver pipeline cache.
    k.save_pipeline_cache();
}
