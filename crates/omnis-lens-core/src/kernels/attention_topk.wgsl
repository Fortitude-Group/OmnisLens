// @kernel     attention_topk
// @summary    Attention trace: the 32 most-attended positions per head (pos, weight), plus the mean output gate per head.
// @computes   topk[h, i] = (pos_i, bits(w[h, pos_i])) for the 32 largest w[h, j], j < ctx_len; gate_mean[h] = mean_d sigmoid(gate[h, d])
// @workgroup  256 x 1 x 1        // one workgroup per head; product = 256
// @shared     3340 bytes         // lens_select 2316 + 256 f32 gate reduction
// @features   none
// @eli5       For every attention head, lists the 32 earlier words it looked at hardest and how
// @eli5       hard, and how far its output gate was open (a closed gate means the head is off).
// @note       Entry `main`: dispatch (Hq, 1, 1) after attention_decode's combine under TRACE, reading
// @note       its softmax weights trace[h * max_ctx + j]. Ties go to the earlier position. Slots past
// @note       ctx_len hold (0xFFFFFFFF, 0). With has_gate it also writes gate_mean (Qwen3.5 full layers).
// @note       Weights are written as f32 bits; the host rounds to f16 for the frame, because
// @note       pack2x16float's rounding differs by backend (FXC on DX12 truncates).
// @note       Entry `gate_mean_only`: dispatch (H, 1, 1), the gate mean alone. The linear-memory trace uses it
// @note       on the Gated DeltaNet z gate (gate_off = where z starts, gate_head_stride = hd = d_v).
// @note       With CAPTURE both entries also copy the layer's residual, so the traced decode list needs one
// @note       dispatch per layer, not two: dispatch (heads + ceil(cap_n / 256), 1, 1); workgroups from
// @note       cap_wg0 on copy res[cap_src + i] to cap_out[cap_dst + i] (lens_capture's job), i < cap_n.

struct Params {
  ctx_len          : u32,
  max_ctx          : u32,
  k                : u32, // entries per head, <= 32
  hd               : u32, // gate elements per head
  gate_off         : u32, // element offset of head 0's gate
  gate_head_stride : u32, // elements between heads' gates (2*hd for Qwen3.5 [q | gate] pairs)
  has_gate         : u32,
  _p               : u32,
#if CAPTURE
  cap_n            : u32, // residual floats to copy
  cap_src          : u32,
  cap_dst          : u32,
  cap_wg0          : u32, // first copying workgroup (= heads)
#endif
};

@group(0) @binding(0) var<uniform> P : Params;
@group(0) @binding(1) var<storage, read>       trace     : array<f32>;       // [Hq, max_ctx]
@group(0) @binding(2) var<storage, read>       gate      : array<f32>;       // pre-sigmoid
@group(0) @binding(3) var<storage, read_write> topk      : array<vec2<u32>>; // [Hq, k] (pos, f32 bits)
@group(0) @binding(4) var<storage, read_write> gate_mean : array<f32>;       // [Hq]
#if CAPTURE
@group(0) @binding(5) var<storage, read>       res     : array<f32>;
@group(0) @binding(6) var<storage, read_write> cap_out : array<f32>;

// Called by the workgroups from cap_wg0 on (a workgroup-uniform branch), which then return.
fn copy_residual(wg : u32, t : u32) {
  let i = (wg - P.cap_wg0) * LS_WG + t;
  if (i < P.cap_n) { cap_out[P.cap_dst + i] = res[P.cap_src + i]; }
}
#endif

#include "lens_select.wgsl"

const NONE : u32 = 0xFFFFFFFFu;

var<private> row : u32;
var<workgroup> gred : array<f32, 256>;

fn ls_fetch(i : u32) -> u32 {
  return ls_orderable(trace[row + i]);
}

fn mean_gate(h : u32, t : u32) -> f32 {
  var s = 0.0;
  let b = P.gate_off + h * P.gate_head_stride;
  for (var d = t; d < P.hd; d += LS_WG) { s += 1.0 / (1.0 + exp(-gate[b + d])); }
  gred[t] = s;
  workgroupBarrier();
  for (var st = LS_WG / 2u; st > 0u; st = st >> 1u) {
    if (t < st) { gred[t] = gred[t] + gred[t + st]; }
    workgroupBarrier();
  }
  return gred[0] / f32(P.hd);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid : vec3<u32>, @builtin(local_invocation_index) t : u32) {
#if CAPTURE
  if (wid.x >= P.cap_wg0) {
    copy_residual(wid.x, t);
    return;
  }
#endif
  let h = wid.x;
  row = h * P.max_ctx;
  let k = ls_select(P.ctx_len, P.k, t);
  if (t < P.k) {
    var e = vec2<u32>(NONE, 0u);
    if (t < k) { e = vec2<u32>(ls_idx[t], bitcast<u32>(ls_value(ls_key[t]))); }
    topk[h * P.k + t] = e;
  }
  if (P.has_gate != 0u) {
    let g = mean_gate(h, t);
    if (t == 0u) { gate_mean[h] = g; }
  }
}

@compute @workgroup_size(256)
fn gate_mean_only(@builtin(workgroup_id) wid : vec3<u32>, @builtin(local_invocation_index) t : u32) {
#if CAPTURE
  if (wid.x >= P.cap_wg0) {
    copy_residual(wid.x, t);
    return;
  }
#endif
  let g = mean_gate(wid.x, t);
  if (t == 0u) { gate_mean[wid.x] = g; }
}
