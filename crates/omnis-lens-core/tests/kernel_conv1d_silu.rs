//! Causal depthwise conv1d + SiLU (T033) against a CPU reference: decode, sequential and parallel
//! prefill, and the rolling conv state.

mod common;

use omnis_lens_core::device::Gpu;
use omnis_lens_core::kernels::{Kernels, Variant};
use omnis_lens_core::plan::buffers;

/// 4B shape: q and k are 16 heads x 128, v is 32 heads x 128.
const C: usize = 2 * 16 * 128 + 32 * 128;

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

/// w is [C][4] (GGUF `ssm_conv1d`, oldest tap first); state is [3][C], oldest first.
fn reference(x: &[f32], x_stride: usize, t_count: usize, w: &[f32], state: &mut [f32]) -> Vec<f32> {
    let mut out = vec![0f32; t_count * C];
    for c in 0..C {
        let mut win = [state[c], state[C + c], state[2 * C + c]];
        for t in 0..t_count {
            let xt = x[t * x_stride + c];
            let acc: f64 = (0..3).map(|j| w[c * 4 + j] as f64 * win[j] as f64).sum::<f64>()
                + w[c * 4 + 3] as f64 * xt as f64;
            out[t * C + c] = silu(acc) as f32;
            win = [win[1], win[2], xt];
        }
        for j in 0..3 {
            state[j * C + c] = win[j];
        }
    }
    out
}

struct Conv {
    w: wgpu::Buffer,
    state: wgpu::Buffer,
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Decode,
    Prefill,
}

impl Conv {
    fn new(gpu: &Gpu, w: &[f32], state: &[f32]) -> Self {
        Conv {
            w: buffers::upload_f32(&gpu.device, "w", w),
            state: buffers::upload_f32(&gpu.device, "state", state),
        }
    }

    /// Runs T tokens whose channels sit at x[t*x_stride .. +C] (as in a fused qkvz row).
    fn run(&self, gpu: &Gpu, mode: Mode, x: &[f32], x_stride: usize, t_count: usize) -> Vec<f32> {
        let k = Kernels::new(gpu);
        let xb = buffers::upload_f32(&gpu.device, "x", x);
        let out = buffers::storage(&gpu.device, "out", (t_count * C * 4) as u64);
        let params = buffers::Params::new(&gpu.device, "p", 32);
        params.write(
            &gpu.queue,
            &[C as u32, t_count as u32, x_stride as u32, 0, C as u32, 0, 0, 0],
        );
        let bufs = [&params.buffer, &xb, &self.w, &self.state, &out];
        let groups = (C as u32).div_ceil(64);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        match mode {
            Mode::Decode => {
                let p = k.get(&Variant::new("conv1d_silu", "decode")).unwrap();
                buffers::dispatch_once(&gpu.device, &mut enc, &p, &bufs, [groups, 1, 1]);
            }
            Mode::Prefill => {
                let p = k.get(&Variant::new("conv1d_silu", "prefill")).unwrap();
                buffers::dispatch_once(&gpu.device, &mut enc, &p, &bufs, [groups, t_count as u32, 1]);
                let p = k.get(&Variant::new("conv1d_silu", "prefill_state")).unwrap();
                buffers::dispatch_once(&gpu.device, &mut enc, &p, &bufs, [groups, 1, 1]);
            }
        }
        gpu.queue.submit([enc.finish()]);
        buffers::read_f32_blocking(&gpu.device, &gpu.queue, &out)
    }

    fn state(&self, gpu: &Gpu) -> Vec<f32> {
        buffers::read_f32_blocking(&gpu.device, &gpu.queue, &self.state)
    }
}

fn close(what: &str, got: &[f32], want: &[f32]) {
    let err = common::max_abs_diff(got, want);
    assert!(err < 1e-5, "{what}: max abs err {err}");
}

#[test]
fn decode_one_token_matches_cpu() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let w = common::rand_f32(C * 4, 1, 0.5);
    let mut st = common::rand_f32(3 * C, 2, 1.0);
    let x = common::rand_f32(C, 3, 1.0);
    let conv = Conv::new(&gpu, &w, &st);
    let got = conv.run(&gpu, Mode::Decode, &x, C, 1);
    let want = reference(&x, C, 1, &w, &mut st);
    close("out", &got, &want);
    close("state", &conv.state(&gpu), &st);
}

/// The kernel's input can be the q|k|v part of a wider fused row (qkv then z).
#[test]
fn reads_a_strided_fused_row() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let stride = C + 32 * 128; // qkv | z
    let t_count = 3;
    let w = common::rand_f32(C * 4, 4, 0.5);
    let mut st = common::rand_f32(3 * C, 5, 1.0);
    let x = common::rand_f32(t_count * stride, 6, 1.0);
    let conv = Conv::new(&gpu, &w, &st);
    let got = conv.run(&gpu, Mode::Prefill, &x, stride, t_count);
    let want = reference(&x, stride, t_count, &w, &mut st);
    close("out", &got, &want);
    close("state", &conv.state(&gpu), &st);
}

/// Prefill over T tokens (both the parallel and the sequential entry point) equals T decode steps,
/// for T below and above the window of 3.
#[test]
fn prefill_equals_t_decode_steps() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let w = common::rand_f32(C * 4, 7, 0.5);
    let st0 = common::rand_f32(3 * C, 8, 1.0);
    for t_count in [1usize, 2, 3, 5, 17] {
        let x = common::rand_f32(t_count * C, 9 + t_count as u64, 1.0);
        let steps = Conv::new(&gpu, &w, &st0);
        let mut step_out = Vec::new();
        for t in 0..t_count {
            step_out.extend(steps.run(&gpu, Mode::Decode, &x[t * C..(t + 1) * C], C, 1));
        }
        for mode in [Mode::Prefill, Mode::Decode] {
            let all = Conv::new(&gpu, &w, &st0);
            let got = all.run(&gpu, mode, &x, C, t_count);
            assert_eq!(got, step_out, "T={t_count}: outputs differ from decode steps");
            assert_eq!(all.state(&gpu), steps.state(&gpu), "T={t_count}: state differs");
        }
        let mut st = st0.clone();
        close("vs cpu", &step_out, &reference(&x, C, t_count, &w, &mut st));
        close("state vs cpu", &steps.state(&gpu), &st);
    }
}
