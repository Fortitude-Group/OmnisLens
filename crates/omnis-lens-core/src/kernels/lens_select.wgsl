// @kernel     lens_select
// @summary    Include-only: exact workgroup top-k (k <= 32) by byte-wise radix select, ties to the lower index.
// @computes   ls_key/ls_idx[0..min(k,n)] = the k largest ls_fetch(i), i < n, sorted by (key desc, i asc)
// @workgroup  256 x 1 x 1        // the includer's entry must use @workgroup_size(256)
// @shared     2316 bytes         // 256-bin histogram, 256 tie counts, 32 candidates, pick, counter
// @features   none
// @eli5       Finds the handful of biggest numbers in a long list without sorting the whole list:
// @eli5       it narrows down the cut-off one byte at a time, then collects everything above it.
// @note       The includer defines `fn ls_fetch(i : u32) -> u32` returning an orderable key (use
// @note       ls_orderable for f32) and calls ls_select from workgroup-uniform control flow.
// @note       Seven passes over n: four histogram passes, one for keys above the cut-off and two
// @note       (count, gather) over contiguous per-thread ranges so tied keys go to the lowest
// @note       indexes deterministically. Bin picks and tie offsets are parallel scans (a serial
// @note       256-step loop on one thread cost ~0.8 ms per dispatch on the Intel UHD 750).

const LS_WG : u32 = 256u;
const LS_K : u32 = 32u;

var<workgroup> ls_hist : array<atomic<u32>, 256>;
var<workgroup> ls_cnt : array<u32, 256>;
var<workgroup> ls_key : array<u32, LS_K>;
var<workgroup> ls_idx : array<u32, LS_K>;
var<workgroup> ls_pick : vec2<u32>; // (key prefix so far, keys still needed at the cut-off)
var<workgroup> ls_ngt : atomic<u32>;

// f32 to a u32 whose unsigned order is the float order.
fn ls_orderable(f : f32) -> u32 {
  let u = bitcast<u32>(f);
  if ((u & 0x80000000u) != 0u) { return ~u; }
  return u | 0x80000000u;
}

fn ls_value(k : u32) -> f32 {
  if ((k & 0x80000000u) != 0u) { return bitcast<f32>(k & 0x7FFFFFFFu); }
  return bitcast<f32>(~k);
}

// Returns min(k_req, 32, n), the number of entries left sorted in ls_key / ls_idx.
fn ls_select(n : u32, k_req : u32, t : u32) -> u32 {
  let k = min(min(k_req, LS_K), n);
  if (k == 0u) { return 0u; }
  if (t == 0u) {
    atomicStore(&ls_ngt, 0u);
    ls_pick = vec2<u32>(0u, k);
  }
  var prefix = 0u;
  var mask = 0u;
  for (var round = 0u; round < 4u; round++) {
    let shift = 24u - 8u * round;
    atomicStore(&ls_hist[t], 0u);
    workgroupBarrier();
    for (var i = t; i < n; i += LS_WG) {
      let key = ls_fetch(i);
      if ((key & mask) == prefix) { atomicAdd(&ls_hist[(key >> shift) & 0xFFu], 1u); }
    }
    // Suffix sums of the histogram, in parallel; the one bin where they cross `need` is picked.
    let need = ls_pick.y;
    workgroupBarrier();
    ls_cnt[t] = atomicLoad(&ls_hist[t]);
    workgroupBarrier();
    for (var s = 1u; s < LS_WG; s = s << 1u) {
      var v = ls_cnt[t];
      if (t + s < LS_WG) { v += ls_cnt[t + s]; }
      workgroupBarrier();
      ls_cnt[t] = v;
      workgroupBarrier();
    }
    var above = 0u;
    if (t + 1u < LS_WG) { above = ls_cnt[t + 1u]; }
    if (ls_cnt[t] >= need && above < need) {
      ls_pick = vec2<u32>(prefix | (t << shift), need - above);
    }
    workgroupBarrier();
    prefix = ls_pick.x;
    mask = mask | (0xFFu << shift);
  }
  let th = prefix;
  let need = ls_pick.y; // keys equal to th to take (>= 1)
  let ngt = k - need;

  for (var i = t; i < n; i += LS_WG) {
    let key = ls_fetch(i);
    if (key > th) {
      let s = atomicAdd(&ls_ngt, 1u);
      ls_key[s] = key;
      ls_idx[s] = i;
    }
  }
  // Ties: each thread scans a contiguous range so a prefix sum orders them by index.
  let per = (n + LS_WG - 1u) / LS_WG;
  let lo = min(t * per, n);
  let hi = min(lo + per, n);
  var c = 0u;
  for (var i = lo; i < hi; i++) {
    if (ls_fetch(i) == th) { c++; }
  }
  // Exclusive prefix sum of the per-thread tie counts (inclusive Hillis-Steele, minus own).
  ls_cnt[t] = c;
  workgroupBarrier();
  for (var s = 1u; s < LS_WG; s = s << 1u) {
    var v = ls_cnt[t];
    if (t >= s) { v += ls_cnt[t - s]; }
    workgroupBarrier();
    ls_cnt[t] = v;
    workgroupBarrier();
  }
  var off = ls_cnt[t] - c;
  for (var i = lo; i < hi && off < need; i++) {
    if (ls_fetch(i) == th) {
      ls_key[ngt + off] = th;
      ls_idx[ngt + off] = i;
      off++;
    }
  }
  workgroupBarrier();

  // Rank sort of the k survivors.
  var mk = 0u;
  var mi = 0u;
  var rank = 0u;
  if (t < k) {
    mk = ls_key[t];
    mi = ls_idx[t];
    for (var j = 0u; j < k; j++) {
      let a = ls_key[j];
      if (a > mk || (a == mk && ls_idx[j] < mi)) { rank++; }
    }
  }
  workgroupBarrier();
  if (t < k) {
    ls_key[rank] = mk;
    ls_idx[rank] = mi;
  }
  workgroupBarrier();
  return k;
}
