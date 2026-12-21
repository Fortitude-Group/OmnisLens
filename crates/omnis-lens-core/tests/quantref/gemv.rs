//! Shared GEMV checks: every gemv_* kernel has the same bindings and Params (quant_gemv.wgsl),
//! so one driver runs a case against the CPU reference for any of them.
#![allow(dead_code)]

use omnis_lens_core::device::Gpu;
use omnis_lens_core::plan::buffers;

use super::harness::{self, GemvParams, Path};
use super::{QType, Rng, dequant_all, gemv_ref, random_weights, rel_err, rmsnorm_ref};

/// One GEMV test case.
#[derive(Clone, Debug)]
pub struct Case {
    pub k: usize,
    /// (rows, junk rows before them in the weight binding) per segment, 1 to 4 segments.
    pub segs: Vec<(usize, usize)>,
    /// Bind each segment to its own weight binding (MULTI) instead of one shared buffer.
    pub multi: bool,
    pub fused_norm: bool,
    pub accum: bool,
    pub path: Path,
    /// Widest grid x before spilling into y (65535 in production; small to test the 2-D grid).
    pub max_x: u32,
    pub seed: u64,
    /// Extra defines (the row split RS2 / RS4) and the workgroup size override (None = 64).
    pub extra: Vec<&'static str>,
    pub wg: Option<u32>,
}

impl Case {
    pub fn new(k: usize, rows: usize, path: Path) -> Self {
        Case {
            k,
            segs: vec![(rows, 0)],
            multi: false,
            fused_norm: false,
            accum: false,
            path,
            max_x: 65535,
            seed: (k * 31 + rows) as u64,
            extra: vec![],
            wg: None,
        }
    }
}

/// Runs `case` on `kernel` with weights of type `t` and asserts it matches the CPU reference.
/// Returns the measured error so callers can print it.
pub fn check(gpu: &Gpu, kernel: &str, t: QType, c: &Case) -> f32 {
    let k = c.k;
    let mut rng = Rng::new(c.seed ^ 0xABCD);
    let x: Vec<f32> = (0..k).map(|_| rng.unit()).collect();
    let nw: Vec<f32> = (0..k).map(|_| 1.0 + 0.5 * rng.unit()).collect();
    let xr = if c.fused_norm {
        rmsnorm_ref(&x, &nw, 1e-6)
    } else {
        x.clone()
    };
    let gap = 5usize;

    // Weight bytes per segment, junk rows first.
    let rb = t.row_bytes(k);
    let mut seg_bytes = Vec::new();
    let mut want_rows = Vec::new();
    for (s, &(rows, junk)) in c.segs.iter().enumerate() {
        let w = random_weights(t, junk + rows, k, c.seed + 101 * s as u64);
        want_rows.push(gemv_ref(&dequant_all(t, &w[junk * rb..], k), &xr));
        seg_bytes.push(w);
    }
    let total: usize = c.segs.iter().map(|s| s.0).sum();
    let mut p = GemvParams::single(k as u32, total as u32);
    let (mut end, mut out, mut wrow) = (0usize, 0usize, 0usize);
    for (s, &(rows, junk)) in c.segs.iter().enumerate() {
        end += rows;
        p.seg_end[s] = end as u32;
        p.out_off[s] = out as u32;
        p.w_row[s] = if c.multi { junk } else { wrow + junk } as u32;
        out += rows + gap;
        wrow += junk + rows;
    }
    let y_len = out;
    let y0: Vec<f32> = if c.accum {
        (0..y_len).map(|_| rng.unit()).collect()
    } else {
        vec![0.0; y_len]
    };

    // gemv_float picks its weight type by define; the quant kernels have one type each.
    let mut defines = vec![];
    if matches!(t, QType::F32 | QType::F16 | QType::BF16) {
        defines.push(t.define());
    }
    if c.multi {
        defines.push("MULTI");
    }
    if c.fused_norm {
        defines.push("FUSED_NORM");
    }
    if c.accum {
        defines.push("ACCUM");
    }
    defines.extend(c.extra.iter().copied());
    let wg: Vec<(&str, f64)> = c.wg.map(|w| ("WG", w as f64)).into_iter().collect();
    let pipe = harness::pipe(gpu, kernel, &defines, c.path, &wg);
    let dev = &gpu.device;
    let pbuf = harness::params(gpu, &p);
    let xbuf = buffers::upload_f32(dev, "x", &x);
    let ybuf = buffers::upload_f32(dev, "y", &y0);
    let nbuf = buffers::upload_f32(dev, "nw", &nw);
    let wbufs: Vec<wgpu::Buffer> = if c.multi {
        seg_bytes
            .iter()
            .map(|b| buffers::storage_init(dev, "w", b))
            .collect()
    } else {
        vec![buffers::storage_init(dev, "w", &seg_bytes.concat())]
    };
    let mut entries: Vec<(u32, &wgpu::Buffer)> = vec![(0, &pbuf), (1, &xbuf), (2, &ybuf), (3, &wbufs[0])];
    if c.multi {
        for i in 1..4 {
            entries.push((3 + i as u32, &wbufs[i.min(wbufs.len() - 1)]));
        }
    }
    if c.fused_norm {
        entries.push((7, &nbuf));
    }
    harness::run(gpu, &pipe, &entries, harness::gemv_grid(total as u32, c.max_x));
    let got = harness::read(gpu, &ybuf);

    let mut worst = 0f32;
    let mut o = 0usize;
    for want in &want_rows {
        let want: Vec<f32> = if c.accum {
            want.iter().zip(&y0[o..]).map(|(a, b)| a + b).collect()
        } else {
            want.clone()
        };
        let g = &got[o..o + want.len()];
        let e = rel_err(g, &want);
        worst = worst.max(e);
        assert!(e <= 1e-4, "{kernel} {t:?} {c:?}: relative error {e}");
        assert_eq!(
            super::argmax(g),
            super::argmax(&want),
            "{kernel} {t:?} {c:?}: argmax differs"
        );
        // The gap after each segment must be untouched.
        for i in 0..gap {
            assert_eq!(
                got[o + want.len() + i],
                y0[o + want.len() + i],
                "{kernel}: wrote outside segment"
            );
        }
        o += want.len() + gap;
    }
    worst
}

/// The smallest legal K step for a type: one block, or 2 for F16/BF16 rows (word-aligned rows).
pub fn unit(t: QType) -> usize {
    match t {
        QType::F16 | QType::BF16 => 2,
        _ => t.block_len(),
    }
}

/// The standard edge-shape sweep for a GEMV kernel, on the device path and the fallback.
pub fn sweep(gpu: &Gpu, kernel: &str, t: QType) {
    let u = unit(t);
    let float = matches!(t, QType::F32 | QType::F16 | QType::BF16);
    for path in Path::all(gpu) {
        // N = 1; one block; K that leaves part of a workgroup idle; row counts off the NR grid.
        for (k, rows) in [(u, 1), (u, 7), (3 * u, 5), (u * 10, 33), (u * 37, 9)] {
            check(gpu, kernel, t, &Case::new(k, rows, path));
        }
        // Fused norm, accumulate, segments in one buffer and in separate bindings.
        let mut c = Case::new(u * 10, 61, path);
        c.fused_norm = true;
        check(gpu, kernel, t, &c);
        c.accum = true;
        check(gpu, kernel, t, &c);
        let mut c = Case::new(u * 10, 0, path);
        c.segs = vec![(13, 2), (6, 0), (1, 3), (22, 1)];
        check(gpu, kernel, t, &c);
        c.multi = true;
        c.fused_norm = true;
        check(gpu, kernel, t, &c);
        // A grid forced into 2-D, as the LM head (248320 rows) gets past 65535 workgroups.
        let mut c = Case::new(u * 2, 1001, path);
        c.max_x = 16;
        check(gpu, kernel, t, &c);
        // The 9B model's largest K (ffn 12288 into hidden 4096) on both paths.
        // Float weights are only the small tensors (alpha, beta, norms), so fewer rows there.
        let rows = if float { 256 } else { 4096 };
        let e = check(gpu, kernel, t, &Case::new(12288 / u * u, rows, path));
        eprintln!("{kernel} {path:?} K=12288 N={rows}: rel err {e:.2e}");
    }
    if float {
        return;
    }
    // The 4B model's FFN shapes and the 9B model's widest N (the CPU reference is the slow part).
    for (k, rows) in [(2560, 9216), (9216, 2560), (4096, 12288)] {
        let k = k / u * u;
        let e = check(gpu, kernel, t, &Case::new(k, rows, Path::Device));
        eprintln!("{kernel} Device K={k} N={rows}: rel err {e:.2e}");
    }
}

/// The 9B LM head: all 248320 vocab rows (K cut to one block row to keep the CPU side quick),
/// then a 2048-row slice at the real hidden size 4096 read from deep inside a larger binding.
pub fn lm_head(gpu: &Gpu, kernel: &str, t: QType) {
    let path = Path::Device;
    let c = Case::new(t.block_len().max(256), 248_320, path);
    check(gpu, kernel, t, &c);
    let mut c = Case::new(4096, 0, path);
    c.segs = vec![(2048, 3000)];
    check(gpu, kernel, t, &c);
}

/// The tuned shapes (wave D): the row split and non-default workgroup sizes, including ones that
/// aren't a power of two, on the device path and the fallback, with and without the fused norm.
pub fn tuned(gpu: &Gpu, kernel: &str, t: QType, splits: &[&'static str], wgs: &[u32]) {
    let u = unit(t);
    for path in Path::all(gpu) {
        for &wg in wgs {
            for &rs in splits {
                for (k, rows, norm) in [(u * 10, 33, true), (2560 / u * u, 61, false), (u * 3, 9, true)] {
                    let mut c = Case::new(k, rows, path);
                    c.fused_norm = norm;
                    c.extra = if rs.is_empty() { vec![] } else { vec![rs] };
                    c.wg = Some(wg);
                    check(gpu, kernel, t, &c);
                }
                let mut c = Case::new(u * 10, 0, path);
                c.segs = vec![(13, 2), (6, 0), (1, 3), (22, 1)];
                c.multi = true;
                c.accum = true;
                c.extra = if rs.is_empty() { vec![] } else { vec![rs] };
                c.wg = Some(wg);
                check(gpu, kernel, t, &c);
            }
        }
    }
}
