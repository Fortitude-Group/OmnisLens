//! GPU sampling parameters, the Philox RNG and a CPU reference sampler (T036).
//!
//! The GPU side is `kernels/sampler.wgsl`: a `topk_select` dispatch over `ceil(vocab / 2048)`
//! workgroups, then a one-workgroup `finish`. Both read [`SamplerParams`] as their uniform.
//! [`sample_cpu`] follows the same steps in the same order, so tests can check the GPU
//! against it, and it doubles as the sampler for CPU-only tooling.

use bytemuck::{Pod, Zeroable};

/// Logits each `topk_select` workgroup scans.
pub const SLICE: u32 = 2048;
/// Largest top-k the GPU sampler supports (and the size of its top-k output list).
pub const MAX_TOP_K: u32 = 64;

/// User-facing sampling settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingConfig {
    /// 0 means greedy (argmax).
    pub temperature: f32,
    /// 1..=64; 0 or anything larger means 64.
    pub top_k: u32,
    /// Nucleus cut-off in (0, 1]; 1 keeps all top-k candidates.
    pub top_p: f32,
    /// Subtracted once from every token already generated (OpenAI semantics).
    pub presence_penalty: f32,
    /// Subtracted per previous occurrence.
    pub frequency_penalty: f32,
    pub seed: u64,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        SamplingConfig {
            temperature: 0.0,
            top_k: 64,
            top_p: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 0,
        }
    }
}

/// The `sampler.wgsl` uniform (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct SamplerParams {
    pub vocab: u32,
    pub top_k: u32,
    pub n_wg: u32,
    pub greedy: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub presence: f32,
    pub frequency: f32,
    pub seed_lo: u32,
    pub seed_hi: u32,
    pub _pad: [u32; 2],
}

impl SamplerParams {
    pub fn new(vocab: u32, c: &SamplingConfig) -> Self {
        let greedy = c.temperature <= 0.0;
        SamplerParams {
            vocab,
            top_k: c.top_k,
            n_wg: n_workgroups(vocab),
            greedy: greedy as u32,
            temperature: if greedy { 1.0 } else { c.temperature },
            top_p: c.top_p.clamp(0.0, 1.0),
            presence: c.presence_penalty,
            frequency: c.frequency_penalty,
            seed_lo: c.seed as u32,
            seed_hi: (c.seed >> 32) as u32,
            _pad: [0; 2],
        }
    }

    /// The k actually used: 1 when greedy, else top_k clamped to 1..=64.
    pub fn k(&self) -> u32 {
        if self.greedy != 0 {
            1
        } else if self.top_k == 0 || self.top_k > MAX_TOP_K {
            MAX_TOP_K
        } else {
            self.top_k
        }
    }
}

/// Workgroups of the `topk_select` pass, and the size of its candidate buffer in `k`-entry blocks.
pub fn n_workgroups(vocab: u32) -> u32 {
    vocab.div_ceil(SLICE)
}

/// Bytes of the candidate buffer (`n_wg * 64` (key, id) pairs covers every k).
pub fn candidate_bytes(vocab: u32) -> u64 {
    n_workgroups(vocab) as u64 * MAX_TOP_K as u64 * 8
}

fn mulhilo(a: u32, b: u32) -> (u32, u32) {
    let p = a as u64 * b as u64;
    ((p >> 32) as u32, p as u32)
}

/// Philox 4x32 with 10 rounds (Salmon et al. 2011), as in Random123.
pub fn philox4x32_10(ctr: [u32; 4], key: [u32; 2]) -> [u32; 4] {
    let mut c = ctr;
    let mut k = key;
    for r in 0..10 {
        if r > 0 {
            k[0] = k[0].wrapping_add(0x9E37_79B9);
            k[1] = k[1].wrapping_add(0xBB67_AE85);
        }
        let (hi0, lo0) = mulhilo(0xD251_1F53, c[0]);
        let (hi1, lo1) = mulhilo(0xCD9E_8D57, c[2]);
        c = [hi1 ^ c[1] ^ k[0], lo1, hi0 ^ c[3] ^ k[1], lo0];
    }
    c
}

/// The uniform in [0, 1) the GPU draws at `step`.
pub fn uniform_at(p: &SamplerParams, step: u32) -> f32 {
    let r = philox4x32_10([step, 0, 0, 0], [p.seed_lo, p.seed_hi]);
    (r[0] >> 8) as f32 * (1.0 / 16_777_216.0)
}

/// Result of one sampling step.
#[derive(Clone, Debug, PartialEq)]
pub struct Sampled {
    pub id: u32,
    /// The k candidates, best first, with their probability within the top-k.
    pub topk: Vec<(u32, f32)>,
}

/// CPU reference of `sampler.wgsl` for one step (does not update `counts`).
pub fn sample_cpu(logits: &[f32], counts: &[u32], p: &SamplerParams, step: u32) -> Sampled {
    let k = p.k() as usize;
    let mut vals: Vec<(f32, u32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &l)| {
            let c = counts.get(i).copied().unwrap_or(0) as f32;
            let mut v = l - p.frequency * c;
            if c > 0.0 {
                v -= p.presence;
            }
            if p.greedy == 0 {
                v /= p.temperature;
            }
            (v, i as u32)
        })
        .collect();
    // Descending value, ties to the lower id: the order the GPU's radix select keeps.
    vals.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    vals.truncate(k);
    let v0 = vals[0].0;
    let w: Vec<f32> = vals.iter().map(|&(v, _)| (v - v0).exp()).collect();
    let total: f32 = w.iter().sum();
    let mut id = vals[0].1;
    if p.greedy == 0 {
        let mut keep = w.len();
        let mut cum = 0.0f32;
        for (i, x) in w.iter().enumerate() {
            cum += x;
            if cum >= p.top_p * total {
                keep = i + 1;
                break;
            }
        }
        let kept: f32 = w[..keep].iter().sum();
        let target = uniform_at(p, step) * kept;
        id = vals[keep - 1].1;
        let mut acc = 0.0f32;
        for i in 0..keep {
            acc += w[i];
            if acc > target {
                id = vals[i].1;
                break;
            }
        }
    }
    Sampled {
        id,
        topk: vals.iter().zip(&w).map(|(&(_, i), &x)| (i, x / total)).collect(),
    }
}

/// Exact probabilities the sampler draws from (for distribution tests): top-k, then top-p.
pub fn probabilities_cpu(logits: &[f32], counts: &[u32], p: &SamplerParams) -> Vec<(u32, f64)> {
    let s = sample_cpu(logits, counts, p, 0);
    let mut keep = s.topk.len();
    let mut cum = 0.0f32;
    for (i, &(_, x)) in s.topk.iter().enumerate() {
        cum += x;
        if cum >= p.top_p {
            keep = i + 1;
            break;
        }
    }
    let kept: f64 = s.topk[..keep].iter().map(|&(_, x)| x as f64).sum();
    s.topk[..keep]
        .iter()
        .map(|&(i, x)| (i, x as f64 / kept))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn philox_matches_random123_known_answers() {
        assert_eq!(
            philox4x32_10([0; 4], [0; 2]),
            [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8]
        );
        assert_eq!(
            philox4x32_10([u32::MAX; 4], [u32::MAX; 2]),
            [0x408f_276d, 0x41c8_3b0e, 0xa20b_c7c6, 0x6d54_51fd]
        );
    }

    #[test]
    fn params_are_48_bytes_and_greedy_means_k1() {
        assert_eq!(std::mem::size_of::<SamplerParams>(), 48);
        let p = SamplerParams::new(248_320, &SamplingConfig::default());
        assert_eq!((p.k(), p.n_wg), (1, 122));
        let c = SamplingConfig {
            temperature: 0.7,
            top_k: 0,
            ..Default::default()
        };
        assert_eq!(SamplerParams::new(10, &c).k(), 64);
    }

    #[test]
    fn cpu_greedy_is_argmax_with_lowest_id_on_ties() {
        let p = SamplerParams::new(5, &SamplingConfig::default());
        let s = sample_cpu(&[1.0, 3.0, 3.0, -1.0, 0.0], &[0; 5], &p, 0);
        assert_eq!(s.id, 1);
    }

    #[test]
    fn penalties_push_used_tokens_down() {
        let c = SamplingConfig {
            presence_penalty: 1.5,
            frequency_penalty: 0.5,
            ..Default::default()
        };
        let p = SamplerParams::new(3, &c);
        // Token 0: 3 - 1.5 - 0.5*2 = 0.5 < token 1 (1.0).
        assert_eq!(sample_cpu(&[3.0, 1.0, 0.0], &[2, 0, 0], &p, 0).id, 1);
    }
}
