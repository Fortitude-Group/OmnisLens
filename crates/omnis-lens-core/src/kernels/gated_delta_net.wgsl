// @kernel     gated_delta_net
// @summary    Recurrent Gated DeltaNet for Qwen3.5 linear attention: fused q/k L2 norm, gate and beta, f32 state update and output.
// @computes   S' = e^g S; u = b(v - S'^T k); S = S' + k u^T; o = S^T q / sqrt(dk), per value head h, key head h mod Hk
// @workgroup  256 x 1 x 1        // 32 state columns x 8 row groups of 16 rows; product = 256
// @shared     2560 bytes (q, k, partials 2048 + 512 subgroup sums); 6144 bytes without subgroups
// @features   none (subgroups, when present, for the q/k norm reductions; not under TRACE)
// @eli5       Each value head keeps a 128 x 128 memory. Every token it forgets a little (the decay),
// @eli5       checks how wrong the memory's guess for this token's key was (the surprise), and writes
// @eli5       the correction back in. Then it reads the memory with the query to produce its output.
// @note       Ported from the structure of llama.cpp's WebGPU gated_delta_net.wgsl (MIT, (c) the ggml
// @note       authors): workgroup per head, one state column per thread, tokens walked in order.
// @note       Changes: state is S[h][i_k][j_v] (row-major, lanes read consecutive columns, coalesced),
// @note       columns split over 4 workgroups per head for occupancy, rows over 8 thread groups.
// @note       The state is read and written in place in global memory (L2-resident across the T
// @note       tokens of one call): a per-thread register copy spilled on Intel and ran 2x slower.
// @note       GGUF value heads are TILED: key head = h mod Hk (llama.cpp's converter reorders HF's
// @note       grouped heads), never h / (Hv/Hk).
// @note       ssm_a in GGUF is already -exp(A_log), so g = ssm_a * softplus(alpha + ssm_dt) <= 0.
// @note       Dispatch [Hv, 4, 1] (4 column tiles per head); T tokens per call, so prefill is one dispatch.
// @note       TRACE writes 16 f32 per (t, h) at trace[(t*Hv + h)*16]: [0] e^g, [1] beta, then per
// @note       column tile c: [2+c] sum surprise^2, [6+c] sum u^2, [10+c] sum S^2; [14..15] = 0.
// @note       The reader takes sqrt of each 4-tile sum: |v - S'^T k|, |u|, |S|_F (no cross-WG sync).

// SUBGROUPS is ignored under TRACE: with subgroup ops plus the trace reduction, Intel's compiler
// made the kernel ~3x slower than the shared-memory path, while NVIDIA ran both the same.
// No `enable subgroups;`: naga (wgpu 31) rejects it, and the builtins work once the device has
// the SUBGROUP feature.

const DK : u32 = 128u;
const DV : u32 = 128u;
const WG : u32 = 256u;
const COLS : u32 = 32u;
const RG : u32 = WG / COLS;   // row groups
const RPT : u32 = DK / RG;    // state rows per thread
const NT : u32 = DV / COLS;   // column tiles (workgroups) per head

struct Params {
  n_tokens : u32,
  hv : u32,          // value heads
  hk : u32,          // key heads (Hv % Hk == 0)
  qkv_stride : u32,  // elements between tokens in qkv (the conv1d_silu output)
  q_off : u32,       // element offset of q (key head 0) inside a qkv row: 0
  k_off : u32,       // ... of k: Hk*dk
  v_off : u32,       // ... of v: 2*Hk*dk
  b_stride : u32,    // elements between tokens in b
  b_off : u32,       // offset of value head 0 in a b row
  a_stride : u32,    // elements between tokens in a
  a_off : u32,       // offset of value head 0 in an a row
  out_stride : u32,  // elements between tokens in out (Hv*dv when packed)
  eps : f32,         // L2-norm epsilon (1e-6)
  scale : f32,       // 1/sqrt(dk)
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
#if TRACE
@group(0) @binding(8) var<storage, read_write> trace : array<f32>;
#endif

var<workgroup> sh_q : array<f32, DK>;
var<workgroup> sh_k : array<f32, DK>;
var<workgroup> sh_part : array<f32, WG>;
var<workgroup> sh_r4 : array<vec4<f32>, WG>;
#if SUBGROUPS
#if TRACE
#else
var<workgroup> sh_sg : array<vec4<f32>, 32>;
#endif
#endif

// Shared-memory tree sum over the workgroup, returned to every thread. Uniform control flow only.
fn wg_sum4_tree(v : vec4<f32>, tid : u32) -> vec4<f32> {
  sh_r4[tid] = v;
  workgroupBarrier();
  for (var stride = WG / 2u; stride > 0u; stride = stride / 2u) {
    if (tid < stride) {
      sh_r4[tid] += sh_r4[tid + stride];
    }
    workgroupBarrier();
  }
  let total = sh_r4[0];
  workgroupBarrier();
  return total;
}

#if SUBGROUPS
#if TRACE
fn wg_sum4(v : vec4<f32>, tid : u32, lane : u32, sg_id : u32, n_sg : u32) -> vec4<f32> {
  return wg_sum4_tree(v, tid);
}
#else
fn wg_sum4(v : vec4<f32>, tid : u32, lane : u32, sg_id : u32, n_sg : u32) -> vec4<f32> {
  let s = subgroupAdd(v);
  if (lane == 0u) {
    sh_sg[sg_id] = s;
  }
  workgroupBarrier();
  var total = vec4<f32>(0.0);
  for (var i = 0u; i < n_sg; i++) {
    total += sh_sg[i];
  }
  workgroupBarrier();
  return total;
}
#endif
#else
fn wg_sum4(v : vec4<f32>, tid : u32, lane : u32, sg_id : u32, n_sg : u32) -> vec4<f32> {
  return wg_sum4_tree(v, tid);
}
#endif

fn softplus(x : f32) -> f32 {
  // As ggml_softplus: linear above 20 so exp() cannot overflow.
  if (x > 20.0) {
    return x;
  }
  return log(1.0 + exp(x));
}

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wid : vec3<u32>,
  @builtin(local_invocation_index) tid : u32,
#if SUBGROUPS
#if TRACE
#else
  @builtin(subgroup_invocation_id) lane_in : u32,
  @builtin(subgroup_id) sg_id_in : u32,
  @builtin(num_subgroups) n_sg_in : u32,
#endif
#endif
) {
  if (wid.y >= NT) {
    return;
  }
#if SUBGROUPS
#if TRACE
  let lane = 0u;
  let sg_id = 0u;
  let n_sg = 1u;
#else
  let lane = lane_in;
  let sg_id = sg_id_in;
  let n_sg = n_sg_in;
#endif
#else
  let lane = 0u;
  let sg_id = 0u;
  let n_sg = 1u;
#endif
  let h = wid.x;
  let kh = h % P.hk; // tiled GGUF value heads
  let col = tid % COLS;
  let rg = tid / COLS;
  let j = wid.y * COLS + col;  // state column = value dim
  let r0 = rg * RPT;           // first state row (key dim) this thread holds

  let s_base = h * DK * DV + r0 * DV + j;

  let a_coef = ssm_a[h];
  let dt_bias = ssm_dt[h];

  for (var t = 0u; t < P.n_tokens; t++) {
    let row = t * P.qkv_stride;
    var qq = 0.0;
    var kk = 0.0;
    if (tid < DK) {
      let qv = qkv[row + P.q_off + kh * DK + tid];
      let kv = qkv[row + P.k_off + kh * DK + tid];
      sh_q[tid] = qv;
      sh_k[tid] = kv;
      qq = qv * qv;
      kk = kv * kv;
    }
    // The reduction's barriers also publish sh_q / sh_k.
    let norms = wg_sum4(vec4<f32>(qq, kk, 0.0, 0.0), tid, lane, sg_id, n_sg);
    let inv_q = inverseSqrt(norms.x + P.eps) * P.scale;
    let inv_k = inverseSqrt(norms.y + P.eps);

    let beta = 1.0 / (1.0 + exp(-b_in[t * P.b_stride + P.b_off + h]));
    let g = a_coef * softplus(a_in[t * P.a_stride + P.a_off + h] + dt_bias);
    let decay = exp(g);
    let v_j = qkv[row + P.v_off + h * DV + j];

    // kv_j = (S^T k)_j over this thread's rows, then across the row groups.
    var part = 0.0;
    for (var r = 0u; r < RPT; r++) {
      part += state[s_base + r * DV] * sh_k[r0 + r];
    }
    sh_part[tid] = part;
    workgroupBarrier();
    var kv_j = 0.0;
    for (var g2 = 0u; g2 < RG; g2++) {
      kv_j += sh_part[g2 * COLS + col];
    }
    workgroupBarrier();
    kv_j *= inv_k;

    let surprise = v_j - decay * kv_j;
    let u = beta * surprise;
    let d = u * inv_k; // folds k's normalisation into the rank-1 write

    var o_part = 0.0;
    var ss = 0.0;
    for (var r = 0u; r < RPT; r++) {
      let si = s_base + r * DV;
      let nv = decay * state[si] + sh_k[r0 + r] * d;
      state[si] = nv;
      o_part += nv * sh_q[r0 + r];
#if TRACE
      ss += nv * nv;
#endif
    }
    sh_part[tid] = o_part;
    workgroupBarrier();
    if (rg == 0u) {
      var o = 0.0;
      for (var g2 = 0u; g2 < RG; g2++) {
        o += sh_part[g2 * COLS + col];
      }
      out[t * P.out_stride + h * DV + j] = o * inv_q;
    }
#if TRACE
    var first = 0.0;
    if (rg == 0u) {
      first = 1.0;
    }
    let tr = wg_sum4_tree(vec4<f32>(first * surprise * surprise, first * u * u, ss, 0.0), tid);
    if (tid == 0u) {
      let ti = (t * P.hv + h) * 16u;
      if (wid.y == 0u) {
        trace[ti] = decay;
        trace[ti + 1u] = beta;
        trace[ti + 14u] = 0.0;
        trace[ti + 15u] = 0.0;
      }
      trace[ti + 2u + wid.y] = tr.x;
      trace[ti + 6u + wid.y] = tr.y;
      trace[ti + 10u + wid.y] = tr.z;
    }
#else
    workgroupBarrier();
#endif
  }
}

// ---- Entry `decode`: one token, every global load issued up front ----
// Dispatch [Hv, DV / DCOLS, 1]. Same arithmetic as `main` at T = 1, regrouped: each thread
// holds DRPT state rows of one column in registers, read before the q/k norm reduction so the
// state, q, k, v, beta and alpha loads overlap in one memory round trip, and DV / DCOLS = 8
// column tiles per head give the small models' 16 value heads enough workgroups to fill the
// card. The fallback for devices without subgroups (the browser); not traced (the trace swaps
// in `main` under TRACE).
const DCOLS : u32 = 16u;  // 8 or 32 columns a workgroup, or 128 threads, were slower (decode-rest.md)
const DWG : u32 = WG;
const DRG : u32 = DWG / DCOLS;  // row groups
const DRPT : u32 = DK / DRG;    // state rows per thread

@compute @workgroup_size(DWG)
fn decode(
  @builtin(workgroup_id) wid : vec3<u32>,
  @builtin(local_invocation_index) tid : u32,
#if SUBGROUPS
#if TRACE
#else
  @builtin(subgroup_invocation_id) lane_in : u32,
  @builtin(subgroup_id) sg_id_in : u32,
  @builtin(num_subgroups) n_sg_in : u32,
#endif
#endif
) {
#if SUBGROUPS
#if TRACE
  let lane = 0u;
  let sg_id = 0u;
  let n_sg = 1u;
#else
  let lane = lane_in;
  let sg_id = sg_id_in;
  let n_sg = n_sg_in;
#endif
#else
  let lane = 0u;
  let sg_id = 0u;
  let n_sg = 1u;
#endif
  let h = wid.x;
  let kh = h % P.hk;
  let col = tid % DCOLS;
  let rg = tid / DCOLS;
  let j = wid.y * DCOLS + col;
  let r0 = rg * DRPT;
  let s_base = h * DK * DV + r0 * DV + j;

  var s : array<f32, DRPT>;
  for (var r = 0u; r < DRPT; r++) {
    s[r] = state[s_base + r * DV];
  }
  var qq = 0.0;
  var kk = 0.0;
  if (tid < DK) {
    let qv = qkv[P.q_off + kh * DK + tid];
    let kv = qkv[P.k_off + kh * DK + tid];
    sh_q[tid] = qv;
    sh_k[tid] = kv;
    qq = qv * qv;
    kk = kv * kv;
  }
  let v_j = qkv[P.v_off + h * DV + j];
  let b_raw = b_in[P.b_off + h];
  let a_raw = a_in[P.a_off + h];
  let a_coef = ssm_a[h];
  let dt_bias = ssm_dt[h];

  let norms = wg_sum4(vec4<f32>(qq, kk, 0.0, 0.0), tid, lane, sg_id, n_sg);
  let inv_q = inverseSqrt(norms.x + P.eps) * P.scale;
  let inv_k = inverseSqrt(norms.y + P.eps);
  let beta = 1.0 / (1.0 + exp(-b_raw));
  let decay = exp(a_coef * softplus(a_raw + dt_bias));

  var part = 0.0;
  for (var r = 0u; r < DRPT; r++) {
    part += s[r] * sh_k[r0 + r];
  }
  sh_part[tid] = part;
  workgroupBarrier();
  var kv_j = 0.0;
  for (var g2 = 0u; g2 < DRG; g2++) {
    kv_j += sh_part[g2 * DCOLS + col];
  }
  workgroupBarrier();
  let d = beta * (v_j - decay * kv_j * inv_k) * inv_k;

  var o_part = 0.0;
  for (var r = 0u; r < DRPT; r++) {
    let nv = decay * s[r] + sh_k[r0 + r] * d;
    state[s_base + r * DV] = nv;
    o_part += nv * sh_q[r0 + r];
  }
  sh_part[tid] = o_part;
  workgroupBarrier();
  if (rg == 0u) {
    var o = 0.0;
    for (var g2 = 0u; g2 < DRG; g2++) {
      o += sh_part[g2 * DCOLS + col];
    }
    out[h * DV + j] = o * inv_q;
  }
}

// ---- Entry `decode_lb`: `decode` with two barriers instead of five (subgroups, untraced) ----
// Dispatch [Hv, DV / DCOLS, 1]. Every subgroup sums the q and k squares itself (subgroupAdd), and
// each thread reads its own 8 rows of q and k from global memory (L1 hits), so nothing goes
// through shared memory before the two cross-row-group sums, which use separate arrays.
#if SUBGROUPS
#if TRACE
#else
var<workgroup> sh_kv : array<f32, DWG>;
var<workgroup> sh_o : array<f32, DWG>;

@compute @workgroup_size(DWG)
fn decode_lb(
  @builtin(workgroup_id) wid : vec3<u32>,
  @builtin(local_invocation_index) tid : u32,
  @builtin(subgroup_invocation_id) lane : u32,
  @builtin(subgroup_size) sgsz : u32,
) {
  let h = wid.x;
  let kh = h % P.hk;
  let col = tid % DCOLS;
  let rg = tid / DCOLS;
  let j = wid.y * DCOLS + col;
  let r0 = rg * DRPT;
  let s_base = h * DK * DV + r0 * DV + j;
  let qo = P.q_off + kh * DK;
  let ko = P.k_off + kh * DK;

  var s : array<f32, DRPT>;
  var qr : array<f32, DRPT>;
  var kr : array<f32, DRPT>;
  for (var r = 0u; r < DRPT; r++) {
    s[r] = state[s_base + r * DV];
    qr[r] = qkv[qo + r0 + r];
    kr[r] = qkv[ko + r0 + r];
  }
  var qq = 0.0;
  var kk = 0.0;
  for (var i = lane; i < DK; i += sgsz) {
    let qv = qkv[qo + i];
    let kv = qkv[ko + i];
    qq += qv * qv;
    kk += kv * kv;
  }
  let v_j = qkv[P.v_off + h * DV + j];
  let b_raw = b_in[P.b_off + h];
  let a_raw = a_in[P.a_off + h];
  let a_coef = ssm_a[h];
  let dt_bias = ssm_dt[h];
  qq = subgroupAdd(qq);
  kk = subgroupAdd(kk);
  let inv_q = inverseSqrt(qq + P.eps) * P.scale;
  let inv_k = inverseSqrt(kk + P.eps);
  let beta = 1.0 / (1.0 + exp(-b_raw));
  let decay = exp(a_coef * softplus(a_raw + dt_bias));

  var part = 0.0;
  for (var r = 0u; r < DRPT; r++) {
    part += s[r] * kr[r];
  }
  sh_kv[tid] = part;
  workgroupBarrier();
  var kv_j = 0.0;
  for (var g2 = 0u; g2 < DRG; g2++) {
    kv_j += sh_kv[g2 * DCOLS + col];
  }
  let d = beta * (v_j - decay * kv_j * inv_k) * inv_k;

  var o_part = 0.0;
  for (var r = 0u; r < DRPT; r++) {
    let nv = decay * s[r] + kr[r] * d;
    state[s_base + r * DV] = nv;
    o_part += nv * qr[r];
  }
  sh_o[tid] = o_part;
  workgroupBarrier();
  if (rg == 0u) {
    var o = 0.0;
    for (var g2 = 0u; g2 < DRG; g2++) {
      o += sh_o[g2 * DCOLS + col];
    }
    out[h * DV + j] = o * inv_q;
  }
}
#endif
#endif

#include "gated_delta_net_v4.wgsl"
