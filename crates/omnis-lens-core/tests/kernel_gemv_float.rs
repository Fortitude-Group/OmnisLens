//! gemv_float (T028): decode GEMV over F32, F16 and BF16 rows against the CPU reference.

mod common;
mod quantref;

use quantref::QType;

#[test]
fn gemv_float_f32_matches_reference() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    quantref::gemv::sweep(&gpu, "gemv_float", QType::F32);
}

#[test]
fn gemv_float_f16_matches_reference() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    quantref::gemv::sweep(&gpu, "gemv_float", QType::F16);
}

#[test]
fn gemv_float_bf16_matches_reference() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    quantref::gemv::sweep(&gpu, "gemv_float", QType::BF16);
}
