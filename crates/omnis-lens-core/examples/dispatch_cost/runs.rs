//! The measurements behind `dispatch_cost` (see the example's header).

use super::{B, Pipes, ROW_BYTES, ubind, uni};

pub const SPIN: u32 = 1 << 18;

/// Records the first `n` units of a case into a pass.
type RecN<'a> = &'a dyn Fn(&mut wgpu::ComputePass<'_>, u32);

/// (GPU, wall) per unit of `t(2n) - t(n)` over `n` units.
fn per(b: &B, n: u32, clear: &[&wgpu::Buffer], rec: &dyn Fn(&mut wgpu::ComputePass<'_>, u32)) -> (f64, f64) {
    let one = |k: u32| {
        let r = |p: &mut wgpu::ComputePass<'_>| rec(p, k);
        b.time_clear(clear, &r)
    };
    let (g1, w1) = one(n);
    let (g2, w2) = one(2 * n);
    ((g2 - g1) / n as f64, (w2 - w1) / n as f64)
}

/// Keeps the GPU streaming for `ms` so its clocks are up before anything is timed.
pub fn warm(b: &B, p: &Pipes, ms: u64) {
    let rows = 16384u32;
    let w = b.storage(rows as u64 * ROW_BYTES);
    let out = b.storage(rows as u64 * 4);
    let ub = b.uniforms(&[uni([0, 1, SPIN, 1, 0, 0], &[[0, rows, 0, 0]])]);
    let bg = b.bg(
        &p.stream,
        &[
            (0, ubind(&ub, 0)),
            (1, w.as_entire_binding()),
            (2, out.as_entire_binding()),
        ],
    );
    let t = std::time::Instant::now();
    while t.elapsed().as_millis() < ms as u128 {
        let mut enc = b.dev.create_command_encoder(&Default::default());
        {
            let mut ps = enc.begin_compute_pass(&Default::default());
            ps.set_pipeline(&p.stream);
            ps.set_bind_group(0, &bg, &[]);
            for _ in 0..20 {
                ps.dispatch_workgroups(rows, 1, 1);
            }
        }
        b.q.submit([enc.finish()]);
        b.wait();
    }
}

pub fn tiny(b: &B, p: &Pipes) {
    let n = 200u32;
    let words = 640 * 64u64;
    let shared = b.storage(words * 4);
    let own: Vec<_> = (0..2 * n).map(|_| b.storage(words * 4)).collect();
    let bg_s = b.bg(&p.tiny, &[(4, shared.as_entire_binding())]);
    let bg_s2 = b.bg(&p.tiny2, &[(4, shared.as_entire_binding())]);
    let bg_many: Vec<_> = (0..2 * n)
        .map(|_| b.bg(&p.tiny, &[(4, shared.as_entire_binding())]))
        .collect();
    let bg_own: Vec<_> = own
        .iter()
        .map(|o| b.bg(&p.tiny, &[(4, o.as_entire_binding())]))
        .collect();
    println!("\n## tiny dispatches, one pass\n");
    println!("| groups | case | GPU µs/dispatch | wall µs/dispatch |\n|---:|---|---:|---:|");
    for g in [1u32, 80, 640] {
        let chain = |ps: &mut wgpu::ComputePass<'_>, k: u32| {
            for _ in 0..k {
                ps.set_pipeline(&p.tiny);
                ps.set_bind_group(0, &bg_s, &[]);
                ps.dispatch_workgroups(g, 1, 1);
            }
        };
        let chain_set_once = |ps: &mut wgpu::ComputePass<'_>, k: u32| {
            ps.set_pipeline(&p.tiny);
            ps.set_bind_group(0, &bg_s, &[]);
            for _ in 0..k {
                ps.dispatch_workgroups(g, 1, 1);
            }
        };
        let chain_pipes = |ps: &mut wgpu::ComputePass<'_>, k: u32| {
            for i in 0..k {
                let (pl, bg) = if i % 2 == 0 {
                    (&p.tiny, &bg_s)
                } else {
                    (&p.tiny2, &bg_s2)
                };
                ps.set_pipeline(pl);
                ps.set_bind_group(0, bg, &[]);
                ps.dispatch_workgroups(g, 1, 1);
            }
        };
        let chain_bgs = |ps: &mut wgpu::ComputePass<'_>, k: u32| {
            for i in 0..k {
                ps.set_pipeline(&p.tiny);
                ps.set_bind_group(0, &bg_many[i as usize], &[]);
                ps.dispatch_workgroups(g, 1, 1);
            }
        };
        let indep = |ps: &mut wgpu::ComputePass<'_>, k: u32| {
            for i in 0..k {
                ps.set_pipeline(&p.tiny);
                ps.set_bind_group(0, &bg_own[i as usize], &[]);
                ps.dispatch_workgroups(g, 1, 1);
            }
        };
        let cases: [(&str, RecN); 5] = [
            ("dependent (one RW buffer: barrier each)", &chain),
            ("dependent, pipeline + bind group set once", &chain_set_once),
            ("dependent, alternating two pipelines", &chain_pipes),
            ("dependent, a bind group each (same buffer)", &chain_bgs),
            ("independent (a buffer each: no barrier)", &indep),
        ];
        for (name, rec) in cases {
            let (gu, wa) = per(b, n, &[], rec);
            println!("| {g} | {name} | {gu:.2} | {wa:.2} |");
        }
    }
}

struct Verify {
    ub: wgpu::Buffer,
    out: wgpu::Buffer,
    bar: wgpu::Buffer,
    bgs: Vec<wgpu::BindGroup>,
    n: u32,
}

/// Uniform slices `(ph0, nphase)` for the verify kernel over `g` groups of `e` elements a thread.
fn verify_setup(b: &B, pipe: &wgpu::ComputePipeline, g: u32, e: u32, slices: &[(u32, u32)]) -> Verify {
    let n = g * 64 * e;
    let s: Vec<_> = slices
        .iter()
        .map(|&(a, k)| uni([a, k, SPIN, g, n, e], &[]))
        .collect();
    let ub = b.uniforms(&s);
    let out = b.storage(2 * n as u64 * 4);
    let bar = b.storage(544 * 4);
    let bgs = (0..slices.len())
        .map(|i| {
            b.bg(
                pipe,
                &[
                    (0, ubind(&ub, i)),
                    (2, out.as_entire_binding()),
                    (3, bar.as_entire_binding()),
                ],
            )
        })
        .collect();
    Verify { ub, out, bar, bgs, n }
}

impl Verify {
    fn run(&self, b: &B, pipe: &wgpu::ComputePipeline, g: u32, slices: std::ops::Range<usize>) {
        let r = |ps: &mut wgpu::ComputePass<'_>| {
            ps.set_pipeline(pipe);
            for i in slices.clone() {
                ps.set_bind_group(0, &self.bgs[i], &[]);
                ps.dispatch_workgroups(g, 1, 1);
            }
        };
        let mut enc = b.dev.create_command_encoder(&Default::default());
        r(&mut enc.begin_compute_pass(&Default::default()));
        b.q.submit([enc.finish()]);
        b.wait();
    }
    /// (timeout flag, longest spin, stale reads).
    fn flags(&self, b: &B) -> (u32, u32, u32) {
        let v = b.read_u32(&self.bar, 0, 32);
        (v[2], v[3], v[4])
    }
    fn reset(&self, b: &B) {
        let mut enc = b.dev.create_command_encoder(&Default::default());
        enc.clear_buffer(&self.out, 0, None);
        enc.clear_buffer(&self.bar, 0, None);
        b.q.submit([enc.finish()]);
        b.wait();
        let _ = &self.ub;
    }
}

/// The largest grid (in steps of 40 groups) whose groups all meet at one grid barrier.
pub fn probe(b: &B, p: &Pipes) -> u32 {
    println!("\n## co-residency probe (verify kernel, 64 threads, one grid barrier)\n");
    let mut best = 0;
    for g in (40..=3200).step_by(40) {
        let v = verify_setup(b, &p.verify_coh[1], g, 1, &[(0, 2)]);
        v.reset(b);
        v.run(b, &p.verify_coh[1], g, 0..1);
        let (to, spin, stale) = v.flags(b);
        if to != 0 || stale != 0 {
            println!("grid {g}: timeout {to}, longest spin {spin}, stale reads {stale}: not co-resident");
            break;
        }
        best = g;
    }
    println!("largest co-resident grid: {best} groups");
    best
}

/// One persistent verify dispatch of k + 1 phases (k grid barriers), k = n or 2n.
fn pers<'a>(
    vv: &'a Verify,
    pl: &'a wgpu::ComputePipeline,
    n: u32,
    g: u32,
) -> impl Fn(&mut wgpu::ComputePass<'_>, u32) + 'a {
    move |ps, k| {
        ps.set_pipeline(pl);
        let i = if k == n { 2 * n } else { 2 * n + 1 } as usize;
        ps.set_bind_group(0, &vv.bgs[i], &[]);
        ps.dispatch_workgroups(g, 1, 1);
    }
}

/// Grid barrier 4 without @coherent where no line is read twice in the dispatch (FRESH): does a
/// plain load of another group's earlier store, never read before, see it?
fn fresh(b: &B, p: &Pipes, g: u32, phases: u32) {
    let n = g * 64;
    let ub = b.uniforms(&[uni([0, phases, SPIN, g, n, 1], &[])]);
    let out = b.storage((phases as u64 + 1) * n as u64 * 4);
    let bar = b.storage(544 * 4);
    let bg = b.bg(
        &p.verify_fresh,
        &[
            (0, ubind(&ub, 0)),
            (2, out.as_entire_binding()),
            (3, bar.as_entire_binding()),
        ],
    );
    let mut enc = b.dev.create_command_encoder(&Default::default());
    enc.clear_buffer(&out, 0, None);
    enc.clear_buffer(&bar, 0, None);
    {
        let mut ps = enc.begin_compute_pass(&Default::default());
        ps.set_pipeline(&p.verify_fresh);
        ps.set_bind_group(0, &bg, &[]);
        ps.dispatch_workgroups(g, 1, 1);
    }
    b.q.submit([enc.finish()]);
    b.wait();
    let f = b.read_u32(&bar, 0, 8);
    let x = b.read_u32(&out, phases as u64 * n as u64 * 4, n as u64);
    let bad = x.iter().filter(|&&e| e != phases).count();
    println!(
        "  fresh regions, no @coherent, grid {g}, {phases} phases: timeout {}, stale reads {}, wrong finals {bad}",
        f[2], f[4]
    );
}

pub fn grid(b: &B, p: &Pipes, resident: u32) {
    for g in [80, 320, resident] {
        for _ in 0..3 {
            fresh(b, p, g, 400);
        }
    }
    warm(b, p, 1000);
    let n = 200u32;
    println!(
        "\n## dependent chain: N dispatches vs N grid barriers in one dispatch (e = 1), µs GPU / wall\n"
    );
    println!(
        "| groups | multi-dispatch | barrier 1, no @coherent | barrier 1 | barrier 2 | barrier 3 | barrier 4 |"
    );
    println!("|---:|---:|---:|---:|---:|---:|---:|");
    let mut grids = vec![80u32, 160, 320, 640, 1280];
    grids.retain(|&g| g <= resident);
    if !grids.contains(&resident) {
        grids.push(resident);
    }
    let mut slices: Vec<(u32, u32)> = (0..2 * n).map(|k| (k, 1)).collect();
    slices.push((0, n + 1));
    slices.push((0, 2 * n + 1));
    for g in grids {
        let mut cands = vec![(&p.verify, "barrier 1, no @coherent")];
        for (m, pl) in p.verify_coh.iter().enumerate() {
            cands.push((pl, ["barrier 1", "barrier 2", "barrier 3", "barrier 4"][m]));
        }
        let vs: Vec<_> = cands
            .iter()
            .map(|(pl, _)| verify_setup(b, pl, g, 1, &slices))
            .collect();
        let v = &vs[0];
        let multi = |ps: &mut wgpu::ComputePass<'_>, k: u32| {
            ps.set_pipeline(&p.verify);
            for i in 0..k as usize {
                ps.set_bind_group(0, &v.bgs[i], &[]);
                ps.dispatch_workgroups(g, 1, 1);
            }
        };
        let (mg, mw) = per(b, n, &[&v.out, &v.bar], &multi);
        let mut row = format!("| {g} | {mg:.2} / {mw:.2} |");
        let mut checks = Vec::new();
        for ((pl, name), vv) in cands.iter().zip(&vs) {
            let (pg, pw) = per(b, n, &[&vv.out, &vv.bar], &pers(vv, pl, n, g));
            row += &format!(" {pg:.2} / {pw:.2} |");
            vv.reset(b);
            vv.run(b, pl, g, 2 * n as usize + 1..2 * n as usize + 2);
            let (to, spin, stale) = vv.flags(b);
            // 2n + 1 phases: the last (even) one writes the upper half.
            let x = b.read_u32(&vv.out, vv.n as u64 * 4, vv.n as u64);
            let bad = x.iter().filter(|&&e| e != 2 * n + 1).count();
            checks.push(format!(
                "  check {name}: timeout {to}, longest spin {spin}, stale reads {stale}, wrong finals {bad}"
            ));
        }
        println!("{row}");
        for c in checks {
            println!("{c}");
        }
    }
}

pub fn soak(b: &B, p: &Pipes, g: u32, dispatches: u32) {
    const K: u32 = 1000;
    println!("\n## soak: {dispatches} dispatches x {K} phases on grid {g}\n");
    for m in [0usize, 3] {
        let pl = &p.verify_coh[m];
        let name = format!("@coherent barrier {}", m + 1);
        for e in [1u32, 16] {
            let slices: Vec<_> = (0..dispatches).map(|d| (d * K, K)).collect();
            let v = verify_setup(b, pl, g, e, &slices);
            v.reset(b);
            let t = std::time::Instant::now();
            for c in (0..dispatches as usize).step_by(50) {
                v.run(b, pl, g, c..(c + 50).min(dispatches as usize));
            }
            let secs = t.elapsed().as_secs_f64();
            let (to, spin, stale) = v.flags(b);
            let total = dispatches * K;
            let half = (total & 1) as u64 * v.n as u64;
            let x = b.read_u32(&v.out, half * 4, v.n as u64);
            let bad = x.iter().filter(|&&q| q != total).count();
            println!(
                "{name}, e = {e}: {} grid barriers in {secs:.1} s ({:.2} µs each incl. work): timeout {to}, \
                 longest spin {spin}, stale reads {stale}, wrong finals {bad} of {}",
                dispatches as u64 * (K as u64 - 1),
                secs * 1e6 / (dispatches as f64 * K as f64),
                v.n
            );
        }
    }
}
