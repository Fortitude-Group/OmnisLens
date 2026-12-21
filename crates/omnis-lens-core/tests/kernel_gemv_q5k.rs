//! gemv_q5k (T026): decode GEMV over raw Q5_K blocks against the CPU reference, plus an
//! ignored-by-default bandwidth check (`cargo test --test kernel_gemv_q5k -- --ignored --nocapture`).

mod common;
mod quantref;

use quantref::QType;

#[test]
fn gemv_q5k_matches_reference_on_edge_shapes() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    quantref::gemv::sweep(&gpu, "gemv_q5k", QType::Q5K);
}

#[test]
fn gemv_q5k_lm_head_shapes() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    quantref::gemv::lm_head(&gpu, "gemv_q5k", QType::Q5K);
}

#[test]
#[ignore = "bandwidth benchmark: run with --ignored --nocapture"]
fn gemv_q5k_bandwidth() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    quantref::bench::gemv_bandwidth(&gpu, "gemv_q5k", QType::Q5K);
}
