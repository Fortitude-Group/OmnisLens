//! Decode GEMV launch shapes (T086): threads per workgroup and the Q6_K row split, picked from
//! the dispatch's shape and one device trait. Measured on the RTX 3080 Ti and the UHD 750 (see
//! `specs/002-glass-box-engine/measurements/gemv-tuning.md`). Both changes from the default shape
//! (more threads for few-row GEMVs, the Q6_K row split) help the discrete card and hurt or don't
//! help the integrated one, so they key on the device type; there is no per-model table and no
//! autotune. Apple GPUs (the Metal backend) get one shape of their own, measured on the M2 (see
//! `measurements/metal-m2.md`).
//!
//! Overrides for A/B runs: `OIL_GEMV_WG_Q4K`, `OIL_GEMV_WG_Q6K`, `OIL_GEMV_WG_Q80` (32 to 256, a
//! multiple of 32) and `OIL_GEMV_RS_Q6K` (1, 2 or 4).

use crate::gguf::quant::GgmlType;

/// What the launch shapes depend on beyond the dispatch itself.
#[derive(Clone, Copy, Debug)]
pub struct Tune {
    /// A discrete GPU: few-row GEMVs get more threads per row (64 a workgroup leaves most of a
    /// big GPU idle; the UHD 750 is already full and more threads cost) and Q6_K may split rows.
    pub discrete: bool,
    /// An Apple GPU (Metal; wgpu reports no vendor id there). Many-row Q8_0 GEMVs run one
    /// 32-wide SIMD group a workgroup, which skips the cross-subgroup reduction.
    pub apple: bool,
    /// Decode GEMVs read their input as int8 blocks (quantize_x, XQ8) with integer dot products.
    /// Measured on the RTX 3080 Ti (`measurements/decode-int8-gemv.md`); `OIL_XQ8=0|1` overrides.
    pub xq8: bool,
}

impl Tune {
    /// Shapes by device type alone (never the Apple ones).
    pub fn for_device(kind: wgpu::DeviceType) -> Self {
        let discrete = kind == wgpu::DeviceType::DiscreteGpu;
        Tune {
            discrete,
            apple: false,
            xq8: knob("OIL_XQ8").map_or(discrete, |v| v != 0),
        }
    }

    /// Shapes for this adapter: by device type, and Apple's on the Metal backend.
    pub fn for_adapter(info: &wgpu::AdapterInfo) -> Self {
        Tune {
            apple: info.backend == wgpu::Backend::Metal,
            ..Self::for_device(info.device_type)
        }
    }
}

/// A tuning override from the environment, parsed as u32 (for A/B runs; unset in normal use).
fn knob(name: &str) -> Option<u32> {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok())
}

/// Row split for a Q6_K GEMV (RS in quant_gemv.wgsl): on a discrete GPU, the RS in {1, 2, 4}
/// whose thread groups of `wg / RS` best fill the row's K / 16 tasks; ties go to the smaller
/// split, which shares each x load over more rows. At K = 2560 (the LM head) that is RS = 2.
/// Q4_K never splits: every split measured slower, because its x loads, not idle threads, set
/// its pace. The UHD 750's LM head was slower split, so integrated GPUs don't split either.
pub fn row_split(t: GgmlType, k: u32, wg: u32, tune: &Tune) -> u32 {
    if t != GgmlType::Q6_K {
        return 1;
    }
    if let Some(rs) = knob("OIL_GEMV_RS_Q6K").filter(|r| [1, 2, 4].contains(r)) {
        return rs;
    }
    if !tune.discrete {
        return 1;
    }
    let tasks = k / 16;
    let fill = |rs: u32| {
        let tg = wg / rs;
        tasks as f64 / (tasks.div_ceil(tg) * tg) as f64
    };
    let mut best = 1;
    for rs in [2, 4] {
        if fill(rs) > fill(best) + 1e-9 {
            best = rs;
        }
    }
    best
}

/// Rows per workgroup of a decode GEMV (NR in quant_gemv.wgsl): 1 (NR1), 2 (NR2), 4 or 8 (NR8).
/// XQ8 GEMVs on a discrete GPU take fewer rows than the f32 path's 4: with x in int8 a thread's
/// registers, not its x loads, set how many run at once (3080 Ti, measurements/decode-int8-gemv.md):
/// Q4_K 2 rows (`ffn_gate_up` -6 %, `qkv` -16 %), 1 for few-row non-SwiGLU ones (`ssm_out`,
/// `attn_output`); Q6_K 2 rows except the LM head, which keeps 4 for its row split.
/// `OIL_GEMV_NR_Q4K` / `OIL_GEMV_NR_Q6K` (1, 2, 4, 8) override.
pub fn gemv_rows(t: GgmlType, rows: u32, swiglu: bool, xq8: bool, tune: &Tune) -> u32 {
    let var = match t {
        GgmlType::Q4_K if xq8 => "OIL_GEMV_NR_Q4K",
        GgmlType::Q6_K if xq8 => "OIL_GEMV_NR_Q6K",
        _ => return 4,
    };
    if let Some(n) = knob(var).filter(|n| [1, 2, 4, 8].contains(n)) {
        return n;
    }
    if !tune.discrete || tune.apple {
        return 4;
    }
    match t {
        GgmlType::Q4_K if !swiglu && rows <= 4096 => 1,
        GgmlType::Q4_K => 2,
        _ if rows < 65536 => 2,
        _ => 4,
    }
}

/// Whether an XQ8 Q6_K GEMV uses 8-weight tasks (Q6W8 in gemv_q6k.wgsl): on a discrete GPU for
/// the LM head only (rows >= 65536: 698 -> 656 us on the 3080 Ti; `ffn_down` and the attention
/// V rows were 1-12 % slower). `OIL_Q6K_WIDE=0|1` overrides.
pub fn q6k_wide(rows: u32, tune: &Tune) -> bool {
    knob("OIL_Q6K_WIDE").map_or(tune.discrete && !tune.apple && rows >= 65536, |v| v != 0)
}

/// Whether an XQ8 Q6_K GEMV over K >= 8192 (the 4B's `ffn_down`, K = 9216) takes 8-weight tasks,
/// 4 rows and 96 threads (three full passes over 288 tasks) on a discrete GPU: 543-557 -> 532-538
/// us a token on the 3080 Ti (decode-round3-gemv-bw.md); at 64 or 128 threads, or with 4-weight
/// tasks, it was slower than the 2-row default. `OIL_Q6K_LONG=0|1` overrides.
pub fn q6k_long_k(k: u32, tune: &Tune) -> bool {
    knob("OIL_Q6K_LONG").map_or(tune.discrete && !tune.apple && k >= 8192, |v| v != 0)
}

/// Threads per workgroup for a decode GEMV of `groups` workgroups. On a discrete GPU, few-row
/// GEMVs (the 0.8B's 1024-row `ffn_down`, `ssm_out` and `attn_output`: 256 workgroups) leave most
/// of it idle at 64 threads, so they get more threads per row: about 64K threads in all, 64 to
/// 256 a workgroup. Many-row GEMVs keep 64, which won every comparison there, and so do
/// integrated GPUs and the types this wasn't measured on (Q5_K, float). On Apple GPUs, Q8_0
/// GEMVs of 512 workgroups or more take 32 threads (one SIMD group): 4 % faster decode on the
/// M2. Fewer-row ones keep 64 there, since `ssm_out` (256 workgroups) was 20 % slower at 32.
///
/// XQ8 Q4_K GEMVs (int8 x) with many rows instead take 64, 96 or 128 threads, whichever fills
/// its passes over a row's K / 32 tasks best (`xq8_q4k_threads`): 96 at K = 2560, where 64
/// left a second, 16-thread pass on every workgroup (13 % faster `ffn_gate_up` on the 3080 Ti).
pub fn gemv_threads(t: GgmlType, groups: u32, k: u32, xq8: bool, tune: &Tune) -> u32 {
    let var = match t {
        GgmlType::Q4_K => "OIL_GEMV_WG_Q4K",
        GgmlType::Q6_K => "OIL_GEMV_WG_Q6K",
        GgmlType::Q8_0 => "OIL_GEMV_WG_Q80",
        _ => return 64,
    };
    if let Some(w) = knob(var).filter(|w| w % 32 == 0 && (32..=256).contains(w)) {
        return w;
    }
    if tune.apple {
        return if t == GgmlType::Q8_0 && groups >= 512 {
            32
        } else {
            64
        };
    }
    let tasks = k / 32;
    match groups {
        _ if !tune.discrete => 64,
        1024.. if xq8 && t == GgmlType::Q4_K => xq8_q4k_threads(tasks),
        0..512 => 256,
        512..1024 => 128,
        _ => 64,
    }
}

/// Threads for a many-row XQ8 Q4_K GEMV of `tasks` tasks a row: of 64, 96 and 128, the one
/// whose passes are fullest, ties to more threads (fewer passes). K = 2560 (80 tasks) takes
/// 96, K = 4096 (128) takes 128 and K = 9216 (288) takes 96: three full passes, where 64 left
/// a half-empty fifth (`ffn_down` 386 -> 378 us a token on the 3080 Ti, decode-round3-gemv-bw.md).
fn xq8_q4k_threads(tasks: u32) -> u32 {
    let fill = |w: u32| tasks as f64 / (tasks.div_ceil(w) * w) as f64;
    let mut best = 64;
    for w in [96, 128] {
        if fill(w) >= fill(best) - 1e-9 {
            best = w;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q6k_splits_only_where_it_fills_the_workgroup() {
        let d = Tune::for_device(wgpu::DeviceType::DiscreteGpu);
        // The LM head (K = 2560): 160 tasks fill 32 threads, not 64.
        assert_eq!(row_split(GgmlType::Q6_K, 2560, 64, &d), 2);
        // FFN down (K = 9216): 576 tasks already fill 64.
        assert_eq!(row_split(GgmlType::Q6_K, 9216, 64, &d), 1);
        assert_eq!(row_split(GgmlType::Q4_K, 2560, 64, &d), 1);
        assert_eq!(row_split(GgmlType::Q8_0, 2560, 64, &d), 1);
        let i = Tune::for_device(wgpu::DeviceType::IntegratedGpu);
        assert_eq!(row_split(GgmlType::Q6_K, 2560, 64, &i), 1);
    }

    #[test]
    fn few_row_gemvs_get_more_threads_on_discrete_gpus() {
        let d = Tune::for_device(wgpu::DeviceType::DiscreteGpu);
        assert_eq!(gemv_threads(GgmlType::Q8_0, 256, 2560, false, &d), 256);
        assert_eq!(gemv_threads(GgmlType::Q4_K, 640, 2560, false, &d), 128);
        assert_eq!(gemv_threads(GgmlType::Q4_K, 4608, 2560, false, &d), 64);
        assert_eq!(gemv_threads(GgmlType::F16, 16, 2560, false, &d), 64);
        // XQ8 Q4_K at K = 2560: 80 tasks in one pass of 96 threads; K = 9216 keeps 64.
        assert_eq!(gemv_threads(GgmlType::Q4_K, 4608, 2560, true, &d), 96);
        assert_eq!(gemv_threads(GgmlType::Q4_K, 4608, 9216, true, &d), 96);
        assert_eq!(gemv_threads(GgmlType::Q4_K, 2560, 4096, true, &d), 128);
        assert_eq!(gemv_threads(GgmlType::Q6_K, 4608, 2560, true, &d), 64);
    }

    #[test]
    fn xq8_gemvs_take_fewer_rows_on_discrete_gpus() {
        let d = Tune::for_device(wgpu::DeviceType::DiscreteGpu);
        assert_eq!(gemv_rows(GgmlType::Q4_K, 18432, true, true, &d), 2);
        assert_eq!(gemv_rows(GgmlType::Q4_K, 12352, false, true, &d), 2);
        assert_eq!(gemv_rows(GgmlType::Q4_K, 2560, false, true, &d), 1);
        assert_eq!(gemv_rows(GgmlType::Q4_K, 2560, true, true, &d), 2);
        assert_eq!(gemv_rows(GgmlType::Q6_K, 2560, false, true, &d), 2);
        assert_eq!(gemv_rows(GgmlType::Q6_K, 248320, false, true, &d), 4);
        assert_eq!(gemv_rows(GgmlType::Q4_K, 2560, false, false, &d), 4);
        let i = Tune::for_device(wgpu::DeviceType::IntegratedGpu);
        assert_eq!(gemv_rows(GgmlType::Q4_K, 2560, false, true, &i), 4);
        let i = Tune::for_device(wgpu::DeviceType::IntegratedGpu);
        assert_eq!(gemv_threads(GgmlType::Q8_0, 256, 2560, false, &i), 64);
    }

    #[test]
    fn apple_gives_many_row_q8_0_gemvs_one_simd_group() {
        let a = Tune {
            apple: true,
            ..Tune::for_device(wgpu::DeviceType::IntegratedGpu)
        };
        // The 0.8B's ffn gate+up (7168 rows) and LM head take 32; ssm_out (1024 rows) keeps 64.
        assert_eq!(gemv_threads(GgmlType::Q8_0, 1792, 1024, false, &a), 32);
        assert_eq!(gemv_threads(GgmlType::Q8_0, 256, 1024, false, &a), 64);
        assert_eq!(gemv_threads(GgmlType::Q4_K, 1792, 1024, false, &a), 64);
        assert_eq!(row_split(GgmlType::Q6_K, 2560, 64, &a), 1);
    }
}
