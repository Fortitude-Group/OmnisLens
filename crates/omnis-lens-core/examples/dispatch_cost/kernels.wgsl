// Kernels for examples/dispatch_cost.rs (not part of the engine's kernel registry).
const WG: u32 = 64u;
const ROWV: u32 = 256u;
struct U { ph0: u32, nphase: u32, spin_max: u32, ngroups: u32, n: u32, e: u32, p0: u32, p1: u32,
           ph: array<vec4<u32>, 64> }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
/*COH*/@group(0) @binding(2) var<storage, read_write> out: array<u32>;
@group(0) @binding(3) var<storage, read_write> bar: array<atomic<u32>, 544>;
@group(0) @binding(4) var<storage, read_write> tiny: array<u32>;
@group(0) @binding(5) var<storage, read> xv: array<vec4<u32>>;
var<workgroup> red: array<u32, 64>;

@compute @workgroup_size(64)
fn tiny_main(@builtin(global_invocation_id) g: vec3<u32>) {
    tiny[g.x] = tiny[g.x] + 1u;
}

// bar: 0 arrivals, 1 exits, 2 timeout flag, 3 longest spin, 4 stale reads, 5 release
// generation, 32 + 32 j sub-counter j (MODE 3, a 128-byte line each). Counters only grow within a dispatch; the last group out
// zeroes them. MODE 1: every group polls the arrival counter. MODE 2: the last arriver (known
// from atomicAdd's return) bumps a release word the others poll. MODE 3: MODE 2 with arrivals
// first counted on SUBS sub-counters, so no one address takes every group's add. MODE 4: MODE 3
// with the release written to SUBS words (48 + 32 j), each polled by its sub-counter's groups.
override MODE: u32 = 1u;
const SUBS: u32 = 16u;

fn spin_on(slot: u32, goal: u32) -> u32 {
    var n = 0u;
    loop {
        if atomicLoad(&bar[slot]) >= goal { break; }
        n = n + 1u;
        if n >= u.spin_max { atomicMax(&bar[2], 1u); break; }
        if (n & 63u) == 0u && atomicLoad(&bar[2]) != 0u { break; }
    }
    return n;
}

fn grid_sync(k: u32, lid: u32, gid: u32) {
    storageBarrier();
    if lid == 0u {
        var n = 0u;
        if MODE == 1u {
            atomicAdd(&bar[0], 1u);
            n = spin_on(0u, (k + 1u) * u.ngroups);
        } else if MODE == 2u {
            let old = atomicAdd(&bar[0], 1u);
            if old + 1u == (k + 1u) * u.ngroups { atomicStore(&bar[5], k + 1u); }
            n = spin_on(5u, k + 1u);
        } else if MODE == 4u {
            let j = gid % SUBS;
            let size = u.ngroups / SUBS + select(0u, 1u, j < u.ngroups % SUBS);
            let old = atomicAdd(&bar[32u + 32u * j], 1u);
            if old + 1u == (k + 1u) * size {
                let top = atomicAdd(&bar[0], 1u);
                if top + 1u == (k + 1u) * min(SUBS, u.ngroups) {
                    for (var r = 0u; r < SUBS; r = r + 1u) { atomicStore(&bar[48u + 32u * r], k + 1u); }
                }
            }
            n = spin_on(48u + 32u * j, k + 1u);
        } else {
            let j = gid % SUBS;
            let size = u.ngroups / SUBS + select(0u, 1u, j < u.ngroups % SUBS);
            let old = atomicAdd(&bar[32u + 32u * j], 1u);
            if old + 1u == (k + 1u) * size {
                let top = atomicAdd(&bar[0], 1u);
                if top + 1u == (k + 1u) * min(SUBS, u.ngroups) { atomicStore(&bar[5], k + 1u); }
            }
            n = spin_on(5u, k + 1u);
        }
        atomicMax(&bar[3], n);
    }
    storageBarrier();
}

fn grid_exit(lid: u32) {
    if lid == 0u {
        let e = atomicAdd(&bar[1], 1u);
        if e + 1u == u.ngroups {
            atomicStore(&bar[0], 0u);
            atomicStore(&bar[5], 0u);
            for (var j = 0u; j < SUBS; j = j + 1u) {
                atomicStore(&bar[32u + 32u * j], 0u);
                atomicStore(&bar[48u + 32u * j], 0u);
            }
            atomicStore(&bar[1], 0u);
        }
    }
}

fn row_sum(base: u32, lid: u32) -> u32 {
    let a = w[base + lid];
    let b = w[base + lid + 64u];
    let c = w[base + lid + 128u];
    let d = w[base + lid + 192u];
    let x = (a ^ b) + (c ^ d);
    red[lid] = x.x + x.y + x.z + x.w;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
        if lid < s { red[lid] = red[lid] + red[lid + s]; }
        workgroupBarrier();
    }
    let r = red[0];
    workgroupBarrier();
    return r;
}

@compute @workgroup_size(64)
fn stream(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
          @builtin(local_invocation_index) lid: u32) {
    let d = u.ph[0];
    let row = wid.x + wid.y * nw.x;
    let s = row_sum(d.x + row * ROWV, lid);
    if lid == 0u { out[d.z + row] = s; }
}

// A quantize_x-sized producer (3 x 256 threads over 640 vec4) between two streaming dispatches.
@compute @workgroup_size(256)
fn produce(@builtin(global_invocation_id) g: vec3<u32>) {
    if g.x < 640u { out[g.x] = out[g.x] + 1u; }
}

// The same streaming row with that producer's work folded in: every workgroup first reads the
// whole 10 KB vector itself (as a GEMV that quantises its own input would).
@compute @workgroup_size(64)
fn stream_pro(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
              @builtin(local_invocation_index) lid: u32) {
    var a = vec4<u32>(0u);
    for (var i = lid; i < 640u; i = i + 64u) { a = a ^ xv[i]; }
    let d = u.ph[0];
    let row = wid.x + wid.y * nw.x;
    let s = row_sum(d.x + row * ROWV, lid) + (a.x ^ a.y ^ a.z ^ a.w);
    if lid == 0u { out[d.z + row] = s; }
}

// PRE: the loads for a workgroup's next row are issued before the current row is reduced, and
// at a phase end that next row is its first row of the next phase, loaded before the grid
// barrier (the weights don't depend on the previous phase), so the barrier hides the ramp.
override PRE: bool = false;

fn ld4(base: u32, lid: u32) -> array<vec4<u32>, 4> {
    return array<vec4<u32>, 4>(w[base + lid], w[base + lid + 64u], w[base + lid + 128u], w[base + lid + 192u]);
}

fn reduce4(v: array<vec4<u32>, 4>, lid: u32) -> u32 {
    let x = (v[0] ^ v[1]) + (v[2] ^ v[3]);
    red[lid] = x.x + x.y + x.z + x.w;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
        if lid < s { red[lid] = red[lid] + red[lid + s]; }
        workgroupBarrier();
    }
    let r = red[0];
    workgroupBarrier();
    return r;
}

@compute @workgroup_size(64)
fn persist_stream(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let g = u.ngroups;
    var cur = ld4(u.ph[0].x + min(wid.x, u.ph[0].y - 1u) * ROWV, lid);
    for (var k = 0u; k < u.nphase; k = k + 1u) {
        let d = u.ph[k];
        for (var row = wid.x; row < d.y; row = row + g) {
            if !PRE {
                cur = ld4(d.x + row * ROWV, lid);
            }
            var nxt = cur;
            if PRE {
                var nb = d.x + (row + g) * ROWV;
                if row + g >= d.y {
                    let e = u.ph[min(k + 1u, u.nphase - 1u)];
                    nb = e.x + min(wid.x, e.y - 1u) * ROWV;
                }
                nxt = ld4(nb, lid);
            }
            let s = reduce4(cur, lid);
            if lid == 0u { out[d.z + row] = s; }
            cur = nxt;
        }
        if k + 1u < u.nphase { grid_sync(k, lid, wid.x); }
    }
    grid_exit(lid);
}

// x_{ph+1}[i] = x_ph[hash(i, ph)] + 1 over ping-pong halves of `out`: every read must see ph.
// FRESH: phase k reads region k and writes region k + 1 instead, so no line is read twice in a
// dispatch (`out` holds nphase + 1 regions).
override FRESH: bool = false;
@compute @workgroup_size(64)
fn verify(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let n = u.n;
    for (var k = 0u; k < u.nphase; k = k + 1u) {
        let ph = u.ph0 + k;
        var src = (ph & 1u) * n;
        var dst = n - src;
        if FRESH {
            src = k * n;
            dst = src + n;
        }
        for (var e = 0u; e < u.e; e = e + 1u) {
            let i = (wid.x * WG + lid) * u.e + e;
            let j = (i * 2654435761u + ph * 40503u) % n;
            let v = out[src + j];
            if v != ph { atomicAdd(&bar[4], 1u); }
            out[dst + i] = v + 1u;
        }
        if k + 1u < u.nphase { grid_sync(k, lid, wid.x); }
    }
    grid_exit(lid);
}
