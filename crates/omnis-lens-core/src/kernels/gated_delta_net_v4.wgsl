// @kernel     gated_delta_net_v4
// @summary    Include-only `decode_v4` entry of gated_delta_net: the one-token recurrence with 16-byte state loads and stores.
// @computes   as gated_delta_net at T = 1: S = e^g S + k (b (v - e^g S^T k))^T; o = S^T q / sqrt(dk)
// @workgroup  n/a (include only; decode_v4 runs 128 x 1 x 1: 4 column quads x 32 row groups of 4 rows)
// @shared     512 bytes (two arrays of one vec4 partial sum per column quad per subgroup)
// @features   subgroups of exactly 32, laid out by local index (ops_mixer gates it on that)
// @eli5       The same memory update as decode_lb, but each thread moves four neighbouring
// @eli5       columns at once, so the 2 MB of state goes through in a quarter of the load and
// @eli5       store instructions, and the row sums go through subgroup shuffles.
// @note       Needs gated_delta_net's Params (P), bindings, DK/DV and softplus. Dispatch [Hv, DV / 16, 1].
// @note       Lane layout: column quad cq = tid % 4 fastest, then row group, so three shuffle-xor
// @note       steps (4, 8, 16) sum a subgroup's 8 row groups and the 4 subgroups meet in shared
// @note       memory (two barriers, as decode_lb). Not bit-exact with decode_lb (tree order); a
// @note       bit-exact version (8 rows a thread, ordered shared-memory sums) gave back the whole
// @note       gain. Other shapes lost too: measurements/decode-round4-gdn.md.

#if SUBGROUPS
#if TRACE
#else
const V4R : u32 = 4u;                 // state rows a thread
const V4Q : u32 = 4u;                 // column quads a workgroup (16 columns)
const V4WG : u32 = V4Q * (DK / V4R);  // 128 threads
const V4SG : u32 = V4WG / 32u;        // subgroups
@group(0) @binding(6) var<storage, read_write> state4 : array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> out4 : array<vec4<f32>>;
var<workgroup> sh_kv4 : array<vec4<f32>, V4SG * V4Q>;
var<workgroup> sh_o4 : array<vec4<f32>, V4SG * V4Q>;

// Sums v over the 8 row groups of a subgroup; lanes with the same column quad get the total.
fn rows_sum4(v : vec4<f32>) -> vec4<f32> {
  var a = v + subgroupShuffleXor(v, 4u);
  a = a + subgroupShuffleXor(a, 8u);
  return a + subgroupShuffleXor(a, 16u);
}

@compute @workgroup_size(V4WG)
fn decode_v4(
  @builtin(workgroup_id) wid : vec3<u32>,
  @builtin(local_invocation_index) tid : u32,
  @builtin(subgroup_invocation_id) lane : u32,
) {
  let h = wid.x;
  let kh = h % P.hk;
  let cq = tid % V4Q;
  let rg = tid / V4Q;
  let sg = tid / 32u;
  let j0 = wid.y * (4u * V4Q) + cq * 4u;
  let r0 = rg * V4R;
  let s_base = (h * DK * DV + r0 * DV + j0) / 4u;
  let qo = P.q_off + kh * DK;
  let ko = P.k_off + kh * DK;

  var s : array<vec4<f32>, V4R>;
  var qr : array<f32, V4R>;
  var kr : array<f32, V4R>;
  for (var r = 0u; r < V4R; r++) {
    s[r] = state4[s_base + r * (DV / 4u)];
    qr[r] = qkv[qo + r0 + r];
    kr[r] = qkv[ko + r0 + r];
  }
  var qq = 0.0;
  var kk = 0.0;
  for (var i = lane; i < DK; i += 32u) {
    let qv = qkv[qo + i];
    let kv = qkv[ko + i];
    qq += qv * qv;
    kk += kv * kv;
  }
  let vb = P.v_off + h * DV + j0;
  let v4 = vec4<f32>(qkv[vb], qkv[vb + 1u], qkv[vb + 2u], qkv[vb + 3u]);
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

  var part = vec4<f32>(0.0);
  for (var r = 0u; r < V4R; r++) {
    part += s[r] * kr[r];
  }
  part = rows_sum4(part);
  if (lane < V4Q) {
    sh_kv4[sg * V4Q + cq] = part;
  }
  workgroupBarrier();
  var kv = vec4<f32>(0.0);
  for (var g2 = 0u; g2 < V4SG; g2++) {
    kv += sh_kv4[g2 * V4Q + cq];
  }
  let d = beta * (v4 - decay * kv * inv_k) * inv_k;

  var o_part = vec4<f32>(0.0);
  for (var r = 0u; r < V4R; r++) {
    let nv = decay * s[r] + kr[r] * d;
    state4[s_base + r * (DV / 4u)] = nv;
    o_part += nv * qr[r];
  }
  o_part = rows_sum4(o_part);
  if (lane < V4Q) {
    sh_o4[sg * V4Q + cq] = o_part;
  }
  workgroupBarrier();
  if (tid < V4Q) {
    var o = vec4<f32>(0.0);
    for (var g2 = 0u; g2 < V4SG; g2++) {
      o += sh_o4[g2 * V4Q + cq];
    }
    out4[(h * DV + j0) / 4u] = o * inv_q;
  }
}
#endif
#endif
