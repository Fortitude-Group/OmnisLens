// @kernel     gated_delta_net_chunked
// @summary    Chunked (WY/UT) Gated DeltaNet for prefill: same result as gated_delta_net, 64 tokens per sequential step.
// @computes   per chunk of C=64 tokens: U = T (V - diag(gamma) K S0), O = diag(gamma) Q S0 + (M . Q K^T) U, S = gamma_C S0 + K'^T U
// @workgroup  256 x 1 x 1        // prep: one (chunk, head); scan: one (head, 32-column tile)
// @shared     prep 25.3 KB (Q tile / A + inverse 16 KB, K tile / staging 8.3 KB, per-token 1 KB); scan 29 KB (S 16 KB, U 8 KB, staging 4 KB)
// @features   none
// @eli5       The one-token kernel updates each head's 128 x 128 memory once per token, so a 512-token
// @eli5       prompt is 512 steps in a row. This one works out, for 64 tokens at a time, how they
// @eli5       interact with each other (small 64 x 64 matrices that can all be done at once), so the
// @eli5       memory only needs updating once per 64 tokens.
// @note       Notation (per value head h, key head h mod Hk, as gated_delta_net): k^, q^ are the L2-normed
// @note       k and q (q also times 1/sqrt(dk)); a_t = e^g_t; G_i = sum_{j<=i} g_j inside the chunk,
// @note       gamma_i = e^G_i. The state recursion S_t = a_t (I - b_t k_t k_t^T) S_{t-1} + b_t k_t v_t^T
// @note       unrolls to S_i = gamma_i S0 + sum_{j<=i} (gamma_i / gamma_j) k_j u_j^T with
// @note       (I + A) U = diag(b) (V - diag(gamma) K S0), A_ij = b_i e^(G_i - G_j) k_i.k_j for j < i.
// @note       prep (dispatch [chunks, Hv, 1], no state needed, all chunks at once) writes per (chunk, head):
// @note       W = X diag(b gamma) K^, Uv = X diag(b) V with X = (I + A)^-1, P_ij = e^(G_i - G_j) q_i.k_j
// @note       (j <= i), and G, |q|^-1 scale, |k|^-1. scan (dispatch [Hv, 4, 1]) walks the chunks in order
// @note       with the 128 x 32 state tile in shared memory: U = Uv - W S0, O, then the state update.
// @note       Padding tokens of the last chunk have k = v = 0, b = 0 and g = 0, so they change nothing.
// @note       Bindings as gated_delta_net (0 P, 1 qkv, 2 b, 3 a, 4 ssm_a, 5 ssm_dt, 6 state rw, 7 out rw)
// @note       plus 8 scratch rw: SCR = 20672 f32 per (chunk, head).

const DK : u32 = 128u;
const DV : u32 = 128u;
const C : u32 = 64u;
const COLS : u32 = 32u;
const SCR : u32 = 20672u;
const O_U : u32 = 8192u;
const O_P : u32 = 16384u;
const O_G : u32 = 20480u;
const O_IQ : u32 = 20544u;
const O_IK : u32 = 20608u;
const TP : u32 = 33u; // tile pitch
const RB : u32 = 8u;  // scan: state rows per staged block

struct Params {
  n_tokens : u32,
  hv : u32,
  hk : u32,
  qkv_stride : u32,
  q_off : u32,
  k_off : u32,
  v_off : u32,
  b_stride : u32,
  b_off : u32,
  a_stride : u32,
  a_off : u32,
  out_stride : u32,
  eps : f32,
  scale : f32,
  _pad0 : u32,
  _pad1 : u32,
};

@group(0) @binding(0) var<uniform> P : Params;
@group(0) @binding(1) var<storage, read> qkv : array<f32>;
@group(0) @binding(2) var<storage, read> b_in : array<f32>;
@group(0) @binding(3) var<storage, read> a_in : array<f32>;
@group(0) @binding(4) var<storage, read> ssm_a : array<f32>;
@group(0) @binding(5) var<storage, read> ssm_dt : array<f32>;
@group(0) @binding(6) var<storage, read_write> state : array<f32>;
@group(0) @binding(7) var<storage, read_write> out : array<f32>;
@group(0) @binding(8) var<storage, read_write> scr : array<f32>;

// Each entry point uses only its own arrays (both stay under the UHD 750's 32 KB).
// prep: the Q tile, then A strictly below the diagonal and X = (I + A)^-1 transposed on and
// above it (X[i][j], i >= j, at sh_tri[j * C + i]); the K tile, then staged K / V blocks.
var<workgroup> sh_tri : array<f32, 4096>;
var<workgroup> sh_st : array<f32, 2112>;
// scan: the 128 x 32 state tile, U (64 x 32) and staged W and Q, or K, blocks.
var<workgroup> sh_s : array<f32, 4096>;
var<workgroup> sh_u : array<f32, 2048>;
var<workgroup> sh_t : array<f32, 1024>;
var<workgroup> sh_g : array<f32, C>;
var<workgroup> sh_iq : array<f32, C>;
var<workgroup> sh_ik : array<f32, C>;
var<workgroup> sh_beta : array<f32, C>;

fn softplus(x : f32) -> f32 {
  if (x > 20.0) {
    return x;
  }
  return log(1.0 + exp(x));
}

fn q_at(tok : u32, kh : u32, d : u32) -> f32 {
  return qkv[tok * P.qkv_stride + P.q_off + kh * DK + d];
}

fn k_at(tok : u32, kh : u32, d : u32) -> f32 {
  return qkv[tok * P.qkv_stride + P.k_off + kh * DK + d];
}

fn v_at(tok : u32, h : u32, d : u32) -> f32 {
  return qkv[tok * P.qkv_stride + P.v_off + h * DV + d];
}

@compute @workgroup_size(256)
fn prep(@builtin(workgroup_id) wid : vec3<u32>, @builtin(local_invocation_index) lid : u32) {
  let c = wid.x;
  let h = wid.y;
  let kh = h % P.hk;
  let t0 = c * C;
  let base = (c * P.hv + h) * SCR;

  // Per-token gates; padding tokens get b = 0 and g = 0.
  if (lid < C) {
    let tok = t0 + lid;
    var beta = 0.0;
    var g = 0.0;
    if (tok < P.n_tokens) {
      beta = 1.0 / (1.0 + exp(-b_in[tok * P.b_stride + P.b_off + h]));
      g = ssm_a[h] * softplus(a_in[tok * P.a_stride + P.a_off + h] + ssm_dt[h]);
    }
    sh_beta[lid] = beta;
    sh_g[lid] = g;
  }
  workgroupBarrier();
  if (lid == 0u) {
    var run = 0.0;
    for (var i = 0u; i < C; i++) {
      run += sh_g[i];
      sh_g[i] = run;
    }
  }

  // Gram matrices K K^T and Q K^T (raw, normalised afterwards), 4 x 4 entries per thread. The
  // diagonal threads also sum q.q, so the norms come out of the same pass (K K^T has |k|^2).
  let ti = lid / 16u;
  let tj = lid % 16u;
  var kk4 : array<vec4<f32>, 4>;
  var qk4 : array<vec4<f32>, 4>;
  var qq4 : vec4<f32>;
  for (var d0 = 0u; d0 < DK; d0 += COLS) {
    for (var s = 0u; s < 8u; s++) {
      let e = lid + 256u * s;
      let r = e / COLS;
      let d = e % COLS;
      let tok = t0 + r;
      var kv = 0.0;
      var qv = 0.0;
      if (tok < P.n_tokens) {
        kv = k_at(tok, kh, d0 + d);
        qv = q_at(tok, kh, d0 + d);
      }
      sh_st[r * TP + d] = kv;
      sh_tri[r * TP + d] = qv;
    }
    workgroupBarrier();
    for (var d = 0u; d < COLS; d++) {
      var kj : vec4<f32>;
      for (var b = 0u; b < 4u; b++) {
        kj[b] = sh_st[(tj + 16u * b) * TP + d];
      }
      for (var a = 0u; a < 4u; a++) {
        let i = ti + 16u * a;
        let qv = sh_tri[i * TP + d];
        kk4[a] += sh_st[i * TP + d] * kj;
        qk4[a] += qv * kj;
        qq4[a] += qv * qv;
      }
    }
    workgroupBarrier();
  }
  if (ti == tj) {
    for (var a = 0u; a < 4u; a++) {
      let i = ti + 16u * a;
      var iq = 0.0;
      var ik = 0.0;
      if (t0 + i < P.n_tokens) {
        iq = inverseSqrt(qq4[a] + P.eps) * P.scale;
        ik = inverseSqrt(kk4[a][a] + P.eps);
      }
      sh_iq[i] = iq;
      sh_ik[i] = ik;
    }
  }
  workgroupBarrier();
  for (var a = 0u; a < 4u; a++) {
    let i = ti + 16u * a;
    for (var b = 0u; b < 4u; b++) {
      let j = tj + 16u * b;
      var av = 0.0;
      var pv = 0.0;
      if (j <= i) {
        let dec = exp(sh_g[i] - sh_g[j]);
        pv = dec * qk4[a][b] * sh_iq[i] * sh_ik[j];
        if (j < i) {
          av = sh_beta[i] * dec * kk4[a][b] * sh_ik[i] * sh_ik[j];
        }
      }
      if (j < i) {
        sh_tri[i * C + j] = av;
      }
      scr[base + O_P + i * C + j] = pv;
    }
  }
  workgroupBarrier();

  // X = (I + A)^-1 by forward substitution; column j depends only on itself, one thread each.
  if (lid < C) {
    let j = lid;
    for (var i = j; i < C; i++) {
      var x = select(0.0, 1.0, i == j);
      for (var m = j; m < i; m++) {
        x -= sh_tri[i * C + m] * sh_tri[j * C + m];
      }
      sh_tri[j * C + i] = x;
    }
  }
  workgroupBarrier();

  // W = X diag(b gamma |k|^-1) K and Uv = X diag(b) V, in eight 64 x 32 passes (W and Uv, four
  // column quarters each) with the scaled K or V block staged in sh_st.
  for (var ps = 0u; ps < 8u; ps++) {
    let is_w = ps < 4u;
    let c0 = (ps % 4u) * 32u;
    for (var e = lid; e < C * 32u; e += 256u) {
      let m = e / 32u;
      let d = c0 + e % 32u;
      let tok = t0 + m;
      var v = 0.0;
      if (tok < P.n_tokens) {
        if (is_w) {
          v = k_at(tok, kh, d) * sh_beta[m] * exp(sh_g[m]) * sh_ik[m];
        } else {
          v = v_at(tok, h, d) * sh_beta[m];
        }
      }
      sh_st[e] = v;
    }
    workgroupBarrier();
    var acc : array<vec2<f32>, 4>;
    for (var m = 0u; m < C; m++) {
      let kv = vec2<f32>(sh_st[m * 32u + tj], sh_st[m * 32u + tj + 16u]);
      for (var a = 0u; a < 4u; a++) {
        let i = ti + 16u * a;
        acc[a] += select(0.0, sh_tri[m * C + i], m <= i) * kv;
      }
    }
    let off = select(O_U, 0u, is_w);
    for (var a = 0u; a < 4u; a++) {
      for (var b = 0u; b < 2u; b++) {
        scr[base + off + (ti + 16u * a) * DK + c0 + tj + 16u * b] = acc[a][b];
      }
    }
    workgroupBarrier();
  }
  if (lid < C) {
    scr[base + O_G + lid] = sh_g[lid];
    scr[base + O_IQ + lid] = sh_iq[lid];
    scr[base + O_IK + lid] = sh_ik[lid];
  }
}

@compute @workgroup_size(256)
fn scan(@builtin(workgroup_id) wid : vec3<u32>, @builtin(local_invocation_index) lid : u32) {
  let h = wid.x;
  let kh = h % P.hk;
  let col = lid % COLS;
  let grp = lid / COLS;          // 8 groups
  let j = wid.y * COLS + col;    // state column = value dim
  let s_base = h * DK * DV + j;
  for (var r = grp * 16u; r < grp * 16u + 16u; r++) {
    sh_s[r * COLS + col] = state[s_base + r * DV];
  }
  let n_chunks = (P.n_tokens + C - 1u) / C;
  let i0 = grp * 8u;             // this thread's 8 chunk rows (tokens)
  for (var c = 0u; c < n_chunks; c++) {
    let base = (c * P.hv + h) * SCR;
    let t0 = c * C;
    if (lid < C) {
      sh_g[lid] = scr[base + O_G + lid];
      sh_iq[lid] = scr[base + O_IQ + lid];
      sh_ik[lid] = scr[base + O_IK + lid];
    }
    // W S0 and Q S0 over 32-row blocks of S, with the W and Q blocks staged in sh_t.
    var ws : array<f32, 8>;
    var qs : array<f32, 8>;
    for (var r0 = 0u; r0 < DK; r0 += RB) {
      for (var e = lid; e < C * RB; e += 256u) {
        let i = e / RB;
        let rr = e % RB;
        sh_t[e] = scr[base + i * DK + r0 + rr];
        var qv = 0.0;
        if (t0 + i < P.n_tokens) {
          qv = q_at(t0 + i, kh, r0 + rr);
        }
        sh_t[C * RB + e] = qv;
      }
      workgroupBarrier();
      for (var rr = 0u; rr < RB; rr++) {
        let sv = sh_s[(r0 + rr) * COLS + col];
        for (var a = 0u; a < 8u; a++) {
          ws[a] += sh_t[(i0 + a) * RB + rr] * sv;
          qs[a] += sh_t[C * RB + (i0 + a) * RB + rr] * sv;
        }
      }
      workgroupBarrier();
    }
    // U = Uv - W S0.
    for (var a = 0u; a < 8u; a++) {
      let i = i0 + a;
      sh_u[i * COLS + col] = scr[base + O_U + i * DV + j] - ws[a];
    }
    workgroupBarrier();
    // O = diag(gamma |q|^-1 scale) Q S0 + P U.
    for (var a = 0u; a < 8u; a++) {
      let i = i0 + a;
      let tok = t0 + i;
      if (tok < P.n_tokens) {
        var o = qs[a] * exp(sh_g[i]) * sh_iq[i];
        for (var m = 0u; m <= i; m++) {
          o += scr[base + O_P + i * C + m] * sh_u[m * COLS + col];
        }
        out[tok * P.out_stride + h * DV + j] = o;
      }
    }
    workgroupBarrier();
    // S = gamma_C S0 + sum_m e^(G_C - G_m) |k_m|^-1 k_m U_m, RB state rows at a time with the
    // scaled K block staged in sh_t; each group takes one of the RB rows.
    let gc = sh_g[C - 1u];
    let dec_c = exp(gc);
    for (var r0 = 0u; r0 < DK; r0 += RB) {
      for (var e = lid; e < C * RB; e += 256u) {
        let m = e / RB;
        let rr = e % RB;
        var kv = 0.0;
        if (t0 + m < P.n_tokens) {
          kv = k_at(t0 + m, kh, r0 + rr) * exp(gc - sh_g[m]) * sh_ik[m];
        }
        sh_t[e] = kv;
      }
      workgroupBarrier();
      for (var b = 0u; b < 1u; b++) {
        let rr = grp + b;
        var sv = sh_s[(r0 + rr) * COLS + col] * dec_c;
        for (var m = 0u; m < C; m++) {
          sv += sh_t[m * RB + rr] * sh_u[m * COLS + col];
        }
        sh_s[(r0 + rr) * COLS + col] = sv;
      }
      workgroupBarrier();
    }
  }
  for (var r = grp * 16u; r < grp * 16u + 16u; r++) {
    state[s_base + r * DV] = sh_s[r * COLS + col];
  }
}
