//! The arithmetic the reference is built from, one plain function per op.
//!
//! Everything is f32 in and out. Reductions that feed a normalisation (RMS, L2, softmax sums)
//! accumulate in f64, as ggml's CPU ops do with `ggml_float`, so the reference is never the less
//! precise side of a comparison. Matrix-vector products accumulate in f32 across eight lanes.

/// A dense f32 matrix, row-major, `rows` outputs by `cols` inputs.
///
/// A GGUF weight of shape `[ne0 = in, ne1 = out]` is stored with `ne0` contiguous, so its bytes
/// dequantise straight into this layout: row `r` is the weights of output `r`.
#[derive(Debug, Clone)]
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Mat {
    pub fn new(rows: usize, cols: usize, data: Vec<f32>) -> Self {
        assert_eq!(rows * cols, data.len(), "matrix data does not fill {rows}x{cols}");
        Mat { rows, cols, data }
    }

    pub fn row(&self, r: usize) -> &[f32] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }

    /// Splits off rows `[start, start + n)` as a new matrix (for merged projections).
    pub fn slice_rows(&self, start: usize, n: usize) -> Mat {
        Mat::new(
            n,
            self.cols,
            self.data[start * self.cols..(start + n) * self.cols].to_vec(),
        )
    }

    /// `y = W x`, rows spread over the CPU's threads.
    pub fn matvec(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.cols, "matvec input length");
        let mut y = vec![0.0f32; self.rows];
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        // Small products are not worth a thread each.
        let per = self.rows.div_ceil(threads).max(64);
        if per >= self.rows || self.rows * self.cols < 1 << 16 {
            for (r, o) in y.iter_mut().enumerate() {
                *o = dot(self.row(r), x);
            }
            return y;
        }
        std::thread::scope(|s| {
            for (chunk, out) in y.chunks_mut(per).enumerate() {
                s.spawn(move || {
                    let r0 = chunk * per;
                    for (i, o) in out.iter_mut().enumerate() {
                        *o = dot(self.row(r0 + i), x);
                    }
                });
            }
        });
        y
    }
}

/// Dot product with eight independent f32 accumulators (vectorises; summed pairwise at the end).
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0.0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for l in 0..8 {
            acc[l] += x[l] * y[l];
        }
    }
    let mut tail = 0.0f32;
    for (x, y) in ra.iter().zip(rb) {
        tail += x * y;
    }
    ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7])) + tail
}

/// Adds `b` into `a`.
pub fn add_into(a: &mut [f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter_mut().zip(b) {
        *x += y;
    }
}

/// RMSNorm: `x / sqrt(mean(x^2) + eps) * w` (ggml `rms_norm` then `mul`). The GGUF weights of
/// zero-centred norms already carry the +1, so `w` is used as stored.
pub fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), w.len(), "rmsnorm weight length");
    let ss: f64 = x.iter().map(|&v| v as f64 * v as f64).sum();
    let scale = (1.0 / (ss / x.len() as f64 + eps as f64).sqrt()) as f32;
    x.iter().zip(w).map(|(&v, &g)| v * scale * g).collect()
}

/// RMSNorm applied to each `width`-wide head of `x` in place, with one shared weight.
pub fn rmsnorm_heads(x: &mut [f32], width: usize, w: &[f32], eps: f32) {
    for head in x.chunks_exact_mut(width) {
        let normed = rmsnorm(head, w, eps);
        head.copy_from_slice(&normed);
    }
}

/// L2 normalisation as ggml's `l2_norm`: `x / max(||x||, eps)`.
pub fn l2norm(x: &mut [f32], eps: f32) {
    let ss: f64 = x.iter().map(|&v| v as f64 * v as f64).sum();
    let scale = (1.0 / ss.sqrt().max(eps as f64)) as f32;
    for v in x.iter_mut() {
        *v *= scale;
    }
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `ln(1 + e^x)`, linear above 20 as ggml's `softplus` (and PyTorch's default threshold).
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// NeoX-style RoPE on the first `n_rot` dims of every `head_dim`-wide head, in place.
///
/// Dim `i < n_rot/2` pairs with `i + n_rot/2` and turns by `pos * theta^(-2i / n_rot)`; dims from
/// `n_rot` on pass through. With `n_rot == head_dim` this is plain NeoX RoPE (qwen2); Qwen3.5 uses
/// `n_rot = 64` of 256. Its MRoPE sections only pick which position component drives each pair,
/// and for text all components equal the token position, so it reduces to this.
pub fn rope_neox(x: &mut [f32], head_dim: usize, n_rot: usize, pos: usize, theta: f32) {
    assert!(n_rot <= head_dim && n_rot.is_multiple_of(2));
    let half = n_rot / 2;
    let pos = pos as f64;
    for head in x.chunks_exact_mut(head_dim) {
        for i in 0..half {
            let freq = (theta as f64).powf(-2.0 * i as f64 / n_rot as f64);
            let (sin, cos) = (pos * freq).sin_cos();
            let (sin, cos) = (sin as f32, cos as f32);
            let (x0, x1) = (head[i], head[i + half]);
            head[i] = x0 * cos - x1 * sin;
            head[i + half] = x0 * sin + x1 * cos;
        }
    }
}

/// Causal softmax attention of one query over the cached keys and values.
///
/// `q` is `n_head * head_dim`; each cache entry is `n_head_kv * head_dim` (values `head_dim_v`).
/// Query head `h` reads KV head `h / (n_head / n_head_kv)` (consecutive grouping, as ggml's
/// broadcast). Returns `n_head * head_dim_v`.
pub struct AttnShape {
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub head_dim_v: usize,
    pub scale: f32,
}

pub fn attention(q: &[f32], keys: &[Vec<f32>], values: &[Vec<f32>], s: &AttnShape) -> Vec<f32> {
    let group = s.n_head / s.n_head_kv;
    let (hd, hv) = (s.head_dim, s.head_dim_v);
    let mut out = vec![0.0f32; s.n_head * hv];
    for h in 0..s.n_head {
        let kvh = h / group;
        let qh = &q[h * hd..(h + 1) * hd];
        let scores: Vec<f32> = keys
            .iter()
            .map(|k| dot(qh, &k[kvh * hd..(kvh + 1) * hd]) * s.scale)
            .collect();
        let probs = softmax(&scores);
        let oh = &mut out[h * hv..(h + 1) * hv];
        for (p, v) in probs.iter().zip(values) {
            for (o, &vv) in oh.iter_mut().zip(&v[kvh * hv..(kvh + 1) * hv]) {
                *o += p * vv;
            }
        }
    }
    out
}

pub fn softmax(x: &[f32]) -> Vec<f32> {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f64> = x.iter().map(|&v| ((v - max) as f64).exp()).collect();
    let sum: f64 = e.iter().sum();
    e.iter().map(|&v| (v / sum) as f32).collect()
}

/// Log-softmax (for comparing with llama.cpp's reported log-probabilities).
pub fn log_softmax(x: &[f32]) -> Vec<f32> {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = x.iter().map(|&v| ((v - max) as f64).exp()).sum();
    let lse = max as f64 + sum.ln();
    x.iter().map(|&v| (v as f64 - lse) as f32).collect()
}

/// One step of the depthwise causal conv1d (ggml `ssm_conv`) followed by SiLU.
///
/// `state` holds the previous `k - 1` inputs, oldest first, each `channels` wide; `w` is the
/// GGUF `ssm_conv1d` `[ne0 = k, ne1 = channels]`, so channel `c`'s taps are `w[c*k .. c*k + k]`
/// and tap `k - 1` multiplies the current input. The state is shifted to take `x`.
pub fn conv1d_silu_step(state: &mut [f32], x: &[f32], w: &[f32], k: usize) -> Vec<f32> {
    let ch = x.len();
    assert_eq!(state.len(), (k - 1) * ch, "conv state size");
    assert_eq!(w.len(), k * ch, "conv weight size");
    let mut out = vec![0.0f32; ch];
    for (c, o) in out.iter_mut().enumerate() {
        let taps = &w[c * k..(c + 1) * k];
        let mut acc = taps[k - 1] * x[c];
        for (j, &t) in taps[..k - 1].iter().enumerate() {
            acc += t * state[j * ch + c];
        }
        *o = silu(acc);
    }
    if k > 1 {
        state.copy_within(ch.., 0);
        state[(k - 2) * ch..].copy_from_slice(x);
    }
    out
}

/// One token of the gated delta rule for one value head, in place on its state.
///
/// `s` is the head's `d_v x d_k` state stored as llama.cpp does: row `j` (one per value
/// channel) holds `S[:, j]` over the key dims, `s[j * d_k + i] = S[i][j]` in the paper's
/// `S in R^{d_k x d_v}`. With `g = exp(gate)`:
/// `S' = g S`, `u = beta (v - S'^T k)`, `S = S' + k u^T`, `o = scale * S^T q`.
/// `q` and `k` arrive L2-normalised; `scale` is `1/sqrt(d_k)`.
pub fn gated_delta_step(
    s: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    gate: f32,
    beta: f32,
    scale: f32,
) -> Vec<f32> {
    let (dk, dv) = (k.len(), v.len());
    assert_eq!(s.len(), dk * dv, "delta-net state size");
    assert_eq!(q.len(), dk);
    let g = gate.exp();
    let mut o = vec![0.0f32; dv];
    for (j, row) in s.chunks_exact_mut(dk).enumerate() {
        let kv = dot(row, k);
        let delta = (v[j] - g * kv) * beta;
        for (si, &ki) in row.iter_mut().zip(k) {
            *si = g * *si + ki * delta;
        }
        o[j] = dot(row, q) * scale;
    }
    o
}

/// SwiGLU feed-forward: `down(silu(gate x) * up x)`.
pub fn swiglu(x: &[f32], gate: &Mat, up: &Mat, down: &Mat) -> Vec<f32> {
    let g = gate.matvec(x);
    let u = up.matvec(x);
    let h: Vec<f32> = g.iter().zip(&u).map(|(&a, &b)| silu(a) * b).collect();
    down.matvec(&h)
}

/// Index of the largest value (first one on ties).
pub fn argmax(x: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in x.iter().enumerate() {
        if v > x[best] {
            best = i;
        }
    }
    best
}

/// Indices of the `n` largest values, largest first.
pub fn top_n(x: &[f32], n: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..x.len()).collect();
    idx.sort_by(|&a, &b| x[b].total_cmp(&x[a]).then(a.cmp(&b)));
    idx.truncate(n);
    idx
}
