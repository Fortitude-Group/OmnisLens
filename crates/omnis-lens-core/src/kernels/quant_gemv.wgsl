// @kernel     quant_gemv
// @summary    Include-only GEMV skeleton: params, row segments, the workgroup reduction, the fused epilogues and the store.
// @computes   y[out_off[s] + r] (=|+=) rms_scale * sum over the workgroup of each thread's partial dot; SWIGLU / CONV epilogues
// @workgroup  WG x 1 x 1          // WG is the including kernel's override (default 64), a multiple of 32, <= 256
// @shared     1280 bytes (subgroups: (NR+1) x 64 f32) or 5120 bytes (fallback: (NR+1) x 256 f32), +16 with SWIGLU
// @features   subgroups (fast path when SUBGROUPS is defined), none otherwise
// @eli5       Every weight kernel ends the same way: many threads each hold part of a sum and
// @eli5       have to add them up. This is that shared adding-up step, plus deciding where
// @eli5       each answer goes, and the small extra steps that can ride along for free.
// @note       Segments: a dispatch covers up to 4 row ranges ("segments"). Global row g is in
// @note       segment s = count of seg_end entries <= g; it reads weight row w_row[s] + (g - start)
// @note       from weight binding s (MULTI) or binding 3, and writes y[out_off[s] + (g - start)].
// @note       Unused seg_end entries must be 0xFFFFFFFF. This lets QKV/z/alpha/beta share a dispatch.
// @note       SWIGLU (decode FFN): segments are [gate (F rows), up (F rows)]; workgroup w does gate
// @note       rows 2w, 2w+1 and up rows 2w, 2w+1 and writes y[out_off.x + i] = silu(gate_i) * up_i.
// @note       CONV (linear-attention input): rows below P.aux are conv channels; each is replaced by
// @note       silu(conv1d) over its rolling state, as conv1d_silu `decode` does (bindings 8 taps
// @note       vec4<f32>[C], 9 state f32[3][C]). The thread that stores a row owns that channel.

struct Params {
  k : u32,              // columns (the dot-product length)
  rows : u32,           // total rows over all segments (= last used seg_end)
  eps : f32,            // RMSNorm epsilon, read with FUSED_NORM and GNORM_IN
  aux : u32,            // CONV: conv channels; GNORM_IN: head size; else unused
  seg_end : vec4<u32>,  // cumulative end row of each segment, 0xFFFFFFFF when unused
  out_off : vec4<u32>,  // y element offset of each segment's first row
  w_row : vec4<u32>,    // first row inside the segment's weight binding
};

@group(0) @binding(0) var<uniform> P : Params;
@group(0) @binding(2) var<storage, read_write> Y : array<f32>;
#if CONV
@group(0) @binding(8) var<storage, read> CW : array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> CS : array<f32>;
#endif

override WG : u32 = 64u;
// Rows per workgroup: every thread works on all NR rows, so each x load serves NR rows. NR8
// doubles it, NR2 halves it (the host's tune::gemv_rows picks them).
#if NR8
const NR : u32 = 8u;
#else
#if NR2
const NR : u32 = 2u;
#else
#if NR1
const NR : u32 = 1u;
#else
const NR : u32 = 4u;
#endif
#endif
#endif
const MAXSG : u32 = 64u;
// Row split (RS2, RS4): the workgroup splits into RS groups of WG / RS threads, each sweeping K for
// NR / RS rows. Kernels that use it pick it when K's task count fills WG / RS threads better
// than WG (Q4_K at K = 2560: 80 tasks fill 16 threads exactly, but leave 64 threads 62 % busy).
#if RS4
const RS : u32 = 4u;
#else
#if RS2
const RS : u32 = 2u;
#else
const RS : u32 = 1u;
#endif
#endif
const NRS : u32 = NR / RS;

// (NR + 1) partial sums per subgroup, or per thread for the fallback tree.
#if SUBGROUPS
var<workgroup> red : array<f32, (NR + 1u) * MAXSG>;
#else
var<workgroup> red : array<f32, (NR + 1u) * 256u>;
#endif
#if SWIGLU
var<workgroup> qg_sw : array<f32, NR>;
#endif

fn qg_seg(row : u32) -> u32 {
  return u32(row >= P.seg_end.x) + u32(row >= P.seg_end.y) + u32(row >= P.seg_end.z);
}

fn qg_seg_start(seg : u32) -> u32 {
  var s = 0u;
  if (seg == 1u) { s = P.seg_end.x; }
  if (seg == 2u) { s = P.seg_end.y; }
  if (seg == 3u) { s = P.seg_end.z; }
  return s;
}

// First row (SWIGLU: first output) of this workgroup; dispatch is 2-D past 65535 workgroups.
fn qg_row0(wid : vec3<u32>, nwg : vec3<u32>) -> u32 {
#if SWIGLU
  return (wid.x + wid.y * nwg.x) * (NR / 2u);
#else
  return (wid.x + wid.y * nwg.x) * NR;
#endif
}

// Whether the workgroup starting at row0 has any work (workgroup-uniform).
fn qg_live(row0 : u32) -> bool {
#if SWIGLU
  return row0 < P.seg_end.x;
#else
  return row0 < P.rows;
#endif
}

// Global row of the workgroup's r-th row.
fn qg_row(row0 : u32, r : u32) -> u32 {
#if SWIGLU
  return select(row0 + r, P.seg_end.x + row0 + r - NR / 2u, r >= NR / 2u);
#else
  return row0 + r;
#endif
}

// (segment, row inside that segment's weight binding) for global row g (clamped to the last row).
fn qg_wrow(g : u32) -> vec2<u32> {
  let row = min(g, P.rows - 1u);
  let seg = qg_seg(row);
  return vec2<u32>(seg, P.w_row[seg] + row - qg_seg_start(seg));
}

#if YPRE
// ACCUM's old y for this thread's row (lid < NR), read at the start (qg_prefetch) by the thread
// qg_out later stores that row from, so the read-modify-write at the end adds no dependent
// global load to every workgroup. Only for rows no other workgroup of the dispatch writes.
var<private> qg_yold : f32;

fn qg_prefetch(row0 : u32, lid : u32) {
  let row = row0 + lid;
  if (lid < NR && row < P.rows) {
    let seg = qg_seg(row);
    qg_yold = Y[P.out_off[seg] + row - qg_seg_start(seg)];
  }
}
#endif

fn qg_store(row : u32, v_in : f32) {
  if (row < P.rows) {
    var v = v_in;
#if CONV
    if (row < P.aux) {
      let c = row;
      let C = P.aux;
      let wc = CW[c];
      let s1 = CS[C + c];
      let s2 = CS[2u * C + c];
      let acc = wc.x * CS[c] + wc.y * s1 + wc.z * s2 + wc.w * v;
      CS[c] = s1;
      CS[C + c] = s2;
      CS[2u * C + c] = v;
      v = acc / (1.0 + exp(-acc));
    }
#endif
    let seg = qg_seg(row);
    let o = P.out_off[seg] + row - qg_seg_start(seg);
#if ACCUM
#if YPRE
    Y[o] = qg_yold + v;
#else
    Y[o] = Y[o] + v;
#endif
#else
    Y[o] = v;
#endif
  }
}

// Thread lid < NR holds row lid's total t: store it, or (SWIGLU) pair gate and up rows.
fn qg_out(row0 : u32, lid : u32, t : f32) {
#if SWIGLU
  if (lid < NR) {
    qg_sw[lid] = t;
  }
  workgroupBarrier();
  let i = row0 + lid;
  if (lid < NR / 2u && i < P.seg_end.x) {
    let g = qg_sw[lid];
    Y[P.out_off.x + i] = g / (1.0 + exp(-g)) * qg_sw[lid + NR / 2u];
  }
#else
  if (lid < NR) {
    qg_store(row0 + lid, t);
  }
#endif
}

// Spreads row group grp's NRS sums over the NR rows (zero elsewhere) for qg_finish.
fn qg_place(a : array<f32, NRS>, grp : u32) -> array<f32, NR> {
  var acc : array<f32, NR>;
  for (var r = 0u; r < NR; r++) {
    for (var rr = 0u; rr < NRS; rr++) {
      if (r == grp * NRS + rr) {
        acc[r] = a[rr];
      }
    }
  }
  return acc;
}

// Reduces acc (and the sum of squares for FUSED_NORM) over the workgroup and stores NR rows.
fn qg_finish(acc : array<f32, NR>, ss : f32, row0 : u32, lid : u32, sl : u32, sgid : u32, nsg : u32) {
  var t = 0.0;
#if SUBGROUPS
  for (var r = 0u; r < NR; r++) {
    let s = subgroupAdd(acc[r]);
    if (sl == 0u) {
      red[r * MAXSG + sgid] = s;
    }
  }
#if FUSED_NORM
  let s2 = subgroupAdd(ss);
  if (sl == 0u) {
    red[NR * MAXSG + sgid] = s2;
  }
#endif
  workgroupBarrier();
  if (lid < NR) {
    var q = 0.0;
    for (var s = 0u; s < nsg; s++) {
      t += red[lid * MAXSG + s];
#if FUSED_NORM
      q += red[NR * MAXSG + s];
#endif
    }
#if FUSED_NORM
    t *= inverseSqrt(q / f32(P.k) + P.eps);
#endif
  }
#else
  for (var r = 0u; r < NR; r++) {
    red[r * 256u + lid] = acc[r];
  }
  red[NR * 256u + lid] = ss;
  workgroupBarrier();
  // WG need not be a power of two: fold the part above the largest power of two first.
  let p2 = 1u << (31u - countLeadingZeros(WG));
  if (lid < WG - p2) {
    for (var r = 0u; r <= NR; r++) {
      red[r * 256u + lid] += red[r * 256u + lid + p2];
    }
  }
  workgroupBarrier();
  for (var s = p2 / 2u; s > 0u; s >>= 1u) {
    if (lid < s) {
      for (var r = 0u; r <= NR; r++) {
        red[r * 256u + lid] += red[r * 256u + lid + s];
      }
    }
    workgroupBarrier();
  }
  if (lid < NR) {
    t = red[lid * 256u];
#if FUSED_NORM
    t *= inverseSqrt(red[NR * 256u] / f32(P.k) + P.eps);
#endif
  }
#endif
  qg_out(row0, lid, t);
}
