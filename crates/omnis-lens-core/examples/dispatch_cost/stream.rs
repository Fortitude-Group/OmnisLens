//! `dispatch_cost stream`: a GEMV-like 6 MB + 26 MB pair per layer over 16 layers, as chained
//! dispatches, unchained, fused, with a tiny producer between, and persistent with grid barriers.

use super::runs::{SPIN, warm};
use super::{B, Pipes, ROW_BYTES, Rec, ubind, uni};

pub fn stream(b: &B, p: &Pipes, resident: u32) {
    const L: u32 = 16;
    const RA: u32 = 1536; // 6 MB of 4 KB rows
    const RB: u32 = 6656; // 26 MB
    const RL: u32 = RA + RB;
    let rows = L * RL;
    let wbytes = rows as u64 * ROW_BYTES;
    let w = b.storage(wbytes);
    let chunk = 32u64 << 20;
    let mut s = 0x9e37_79b9u32;
    let mut data = vec![0u32; (chunk / 4) as usize];
    for off in (0..wbytes).step_by(chunk as usize) {
        for x in data.iter_mut() {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            *x = s;
        }
        b.q.write_buffer(&w, off, bytemuck::cast_slice(&data));
    }
    b.wait();
    let out = b.storage(rows as u64 * 4);
    let outs: Vec<_> = (0..2 * L).map(|_| b.storage(RB as u64 * 4)).collect();
    let bar = b.storage(544 * 4);
    let v4 = |r: u32| r * (ROW_BYTES / 16) as u32;
    let g = resident;
    // Slices: 0..32 chained phases, 32..48 fused layers, 48 all, 49 persistent 32 phases,
    // 50 persistent 16 fused phases, 51 persistent one phase.
    let mut sl = Vec::new();
    let mut phases = Vec::new();
    for l in 0..L {
        phases.push([v4(l * RL), RA, l * RL, 0]);
        phases.push([v4(l * RL + RA), RB, l * RL + RA, 0]);
    }
    for ph in &phases {
        sl.push(uni([0, 1, SPIN, g, 0, 0], &[*ph]));
    }
    let fused: Vec<[u32; 4]> = (0..L).map(|l| [v4(l * RL), RL, l * RL, 0]).collect();
    for f in &fused {
        sl.push(uni([0, 1, SPIN, g, 0, 0], &[*f]));
    }
    sl.push(uni([0, 1, SPIN, g, 0, 0], &[[0, rows, 0, 0]]));
    sl.push(uni([0, 2 * L, SPIN, g, 0, 0], &phases));
    sl.push(uni([0, L, SPIN, g, 0, 0], &fused));
    sl.push(uni([0, 1, SPIN, g, 0, 0], &[[0, rows, 0, 0]]));
    let ub = b.uniforms(&sl);
    let sbg = |i: usize, o: &wgpu::Buffer| {
        b.bg(
            &p.stream,
            &[
                (0, ubind(&ub, i)),
                (1, w.as_entire_binding()),
                (2, o.as_entire_binding()),
            ],
        )
    };
    let pbg = |pl: &wgpu::ComputePipeline, i: usize| {
        b.bg(
            pl,
            &[
                (0, ubind(&ub, i)),
                (1, w.as_entire_binding()),
                (2, out.as_entire_binding()),
                (3, bar.as_entire_binding()),
            ],
        )
    };
    let chained: Vec<_> = (0..32).map(|i| sbg(i, &out)).collect();
    // Unchained: each dispatch writes its own buffer (out_base rebased to 0 by a fresh slice).
    let mut unsl = Vec::new();
    for ph in &phases {
        unsl.push(uni([0, 1, SPIN, g, 0, 0], &[[ph[0], ph[1], 0, 0]]));
    }
    let uub = b.uniforms(&unsl);
    let unchained: Vec<_> = (0..32)
        .map(|i| {
            b.bg(
                &p.stream,
                &[
                    (0, ubind(&uub, i)),
                    (1, w.as_entire_binding()),
                    (2, outs[i].as_entire_binding()),
                ],
            )
        })
        .collect();
    let fusedbg: Vec<_> = (32..48).map(|i| sbg(i, &out)).collect();
    let allbg = sbg(48, &out);
    let run = |name: &str, dispatches: u32, rec: Rec| {
        let (gu, wa) = b.time_clear(&[&bar], rec);
        let gbs = wbytes as f64 / (gu * 1e3);
        println!("| {name} | {dispatches} | {gu:.1} | {wa:.1} | {gbs:.0} |");
        gu
    };
    warm(b, p, 1000);
    println!("\n## GEMV-like streaming, 16 layers x (6 MB + 26 MB) = 512 MB, grid {g}\n");
    println!("| case | dispatches | GPU µs | wall µs | GB/s (GPU) |\n|---|---:|---:|---:|---:|");
    let tc = run("chained (one out buffer: barrier each)", 32, &|ps| {
        ps.set_pipeline(&p.stream);
        for (i, bg) in chained.iter().enumerate() {
            ps.set_bind_group(0, bg, &[]);
            ps.dispatch_workgroups(phases[i][1], 1, 1);
        }
    });
    run("unchained (an out buffer each: no barrier)", 32, &|ps| {
        ps.set_pipeline(&p.stream);
        for (i, bg) in unchained.iter().enumerate() {
            ps.set_bind_group(0, bg, &[]);
            ps.dispatch_workgroups(phases[i][1], 1, 1);
        }
    });
    let tf = run("fused per layer (32 MB a dispatch)", 16, &|ps| {
        ps.set_pipeline(&p.stream);
        for bg in &fusedbg {
            ps.set_bind_group(0, bg, &[]);
            ps.dispatch_workgroups(RL, 1, 1);
        }
    });
    let ta = run("one dispatch, all 512 MB", 1, &|ps| {
        ps.set_pipeline(&p.stream);
        ps.set_bind_group(0, &allbg, &[]);
        ps.dispatch_workgroups(RL, L, 1);
    });
    // A tiny dependent producer before every streaming dispatch, against folding its work in.
    let xv = b.storage(640 * 16);
    let prod = b.bg(&p.produce, &[(2, out.as_entire_binding())]);
    let probg: Vec<_> = (0..32)
        .map(|i| {
            b.bg(
                &p.stream_pro,
                &[
                    (0, ubind(&ub, i)),
                    (1, w.as_entire_binding()),
                    (2, out.as_entire_binding()),
                    (5, xv.as_entire_binding()),
                ],
            )
        })
        .collect();
    let tt = run("chained, a 3-group producer before each", 64, &|ps| {
        for (i, bg) in chained.iter().enumerate() {
            ps.set_pipeline(&p.produce);
            ps.set_bind_group(0, &prod, &[]);
            ps.dispatch_workgroups(3, 1, 1);
            ps.set_pipeline(&p.stream);
            ps.set_bind_group(0, bg, &[]);
            ps.dispatch_workgroups(phases[i][1], 1, 1);
        }
    });
    let tpro = run(
        "chained, producer folded in (each group reads 10 KB)",
        32,
        &|ps| {
            ps.set_pipeline(&p.stream_pro);
            for (i, bg) in probg.iter().enumerate() {
                ps.set_bind_group(0, bg, &[]);
                ps.dispatch_workgroups(phases[i][1], 1, 1);
            }
        },
    );
    println!(
        "\na tiny dependent dispatch costs (with producer - chained) / 32 = {:.2} µs; folding it into \
         every group costs (folded - chained) / 32 = {:.2} µs",
        (tt - tc) / 32.0,
        (tpro - tc) / 32.0
    );
    println!(
        "\nper dispatch boundary (chained - one dispatch) / 31: {:.2} µs; per layer-fused boundary \
         (fused - one) / 15: {:.2} µs\n",
        (tc - ta) / 31.0,
        (tf - ta) / 15.0
    );
    for (pname, pl) in &p.persist {
        let mut ts = [0.0; 3];
        for (i, (name, k)) in [
            ("32 phases (31 grid barriers)", 31),
            ("16 phases (15 grid barriers)", 15),
            ("one phase", 0),
        ]
        .iter()
        .enumerate()
        {
            let bg = pbg(pl, 49 + i);
            ts[i] = run(&format!("persistent, {pname}, {name}"), 1, &|ps| {
                ps.set_pipeline(pl);
                ps.set_bind_group(0, &bg, &[]);
                ps.dispatch_workgroups(g, 1, 1);
            });
            let fl = b.read_u32(&bar, 0, 32);
            println!(
                "|   flags: timeout {}, longest spin {} ({k} barriers) | | | | |",
                fl[2], fl[3]
            );
        }
        println!(
            "| per grid barrier, {pname}: (32 phases - one phase) / 31 = {:.2} µs; (16 - one) / 15 = {:.2} µs | | | | |",
            (ts[0] - ts[2]) / 31.0,
            (ts[1] - ts[2]) / 15.0
        );
    }
}
