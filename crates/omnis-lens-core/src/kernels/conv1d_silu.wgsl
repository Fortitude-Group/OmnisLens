// @kernel     conv1d_silu
// @summary    Depthwise causal conv1d (kernel 4) plus SiLU over the q|k|v channels of a linear-attention layer, with the rolling conv state.
// @computes   out[t,c] = silu(sum_j w[c,j] * in(t-3+j, c)), in(<0) taken from state; state <- last 3 inputs per channel
// @workgroup  64 x 1 x 1        // product = 64 <= invocation floor; one thread per channel (x per token in prefill)
// @shared     0 bytes
// @features   none
// @eli5       Before the linear-attention memory sees a token, each of its channels gets blended with
// @eli5       the same channel from the previous three tokens. The last three tokens are kept on the
// @eli5       GPU so the next token can carry on where this one stopped.
// @note       Entry points: `decode` walks T tokens in order per channel (T = 1 at decode) and updates
// @note       the state itself. `prefill` computes every (channel, token) at once and leaves the state
// @note       alone; dispatch `prefill_state` after it, in the same or a later pass.
// @note       w is GGUF `ssm_conv1d` as stored: ne = {4, C}, four f32 taps per channel, oldest first.
// @note       state is tap-major [3][C] (state[j*C + c], j = 0 oldest), so every load is coalesced.

struct Params {
  channels : u32,   // C = 2*Hk*dk + Hv*dv
  n_tokens : u32,   // T
  x_stride : u32,   // elements between tokens in x (lets x be the qkv part of a fused qkvz row)
  x_off : u32,      // element offset of channel 0 inside each x row
  out_stride : u32, // elements between tokens in out
  _pad0 : u32,
  _pad1 : u32,
  _pad2 : u32,
};

@group(0) @binding(0) var<uniform> P : Params;
@group(0) @binding(1) var<storage, read> x : array<f32>;
@group(0) @binding(2) var<storage, read> w : array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> state : array<f32>;
@group(0) @binding(4) var<storage, read_write> out : array<f32>;

fn silu(v : f32) -> f32 {
  return v / (1.0 + exp(-v));
}

fn x_at(t : u32, c : u32) -> f32 {
  return x[t * P.x_stride + P.x_off + c];
}

// Sequential over tokens: decode (T = 1) and prefill-by-recurrence.
@compute @workgroup_size(64)
fn decode(@builtin(global_invocation_id) gid : vec3<u32>) {
  let c = gid.x;
  let C = P.channels;
  if (c >= C) {
    return;
  }
  let wc = w[c];
  var s0 = state[c];
  var s1 = state[C + c];
  var s2 = state[2u * C + c];
  for (var t = 0u; t < P.n_tokens; t++) {
    let xt = x_at(t, c);
    let acc = wc.x * s0 + wc.y * s1 + wc.z * s2 + wc.w * xt;
    out[t * P.out_stride + c] = silu(acc);
    s0 = s1;
    s1 = s2;
    s2 = xt;
  }
  state[c] = s0;
  state[C + c] = s1;
  state[2u * C + c] = s2;
}

// One thread per (channel, token): dispatch [ceil(C/64), T, 1]. Reads the state, never writes it.
@compute @workgroup_size(64)
fn prefill(@builtin(global_invocation_id) gid : vec3<u32>) {
  let c = gid.x;
  let t = gid.y;
  let C = P.channels;
  if (c >= C || t >= P.n_tokens) {
    return;
  }
  let wc = w[c];
  var win : array<f32, 3>;
  for (var j = 0u; j < 3u; j++) {
    // Input index t - 3 + j; negative indices come from the state (j' = t + j).
    let back = t + j;
    if (back < 3u) {
      win[j] = state[back * C + c];
    } else {
      win[j] = x_at(back - 3u, c);
    }
  }
  let acc = wc.x * win[0] + wc.y * win[1] + wc.z * win[2] + wc.w * x_at(t, c);
  out[t * P.out_stride + c] = silu(acc);
}

// After `prefill`: state <- the last 3 entries of [state, x[0..T]]. Dispatch [ceil(C/64), 1, 1].
@compute @workgroup_size(64)
fn prefill_state(@builtin(global_invocation_id) gid : vec3<u32>) {
  let c = gid.x;
  let C = P.channels;
  if (c >= C) {
    return;
  }
  if (C == 0xffffffffu) {
    // Never runs: keeps w and out in this entry point's auto layout so one bind group fits all three.
    out[0] = w[0].x;
  }
  let T = P.n_tokens;
  var old : array<f32, 3>;
  for (var j = 0u; j < 3u; j++) {
    old[j] = state[j * C + c];
  }
  for (var j = 0u; j < 3u; j++) {
    // Combined index T + j over [old(3), x(T)].
    let i = T + j;
    var v : f32;
    if (i < 3u) {
      v = old[i];
    } else {
      v = x_at(i - 3u, c);
    }
    state[j * C + c] = v;
  }
}
