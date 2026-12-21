//! Honesty fixtures for the report renderer (contracts/benchmark-result.md rules 3 to 7).
use omnis_lens_bench::harness::*;
use omnis_lens_bench::machine::Machine;
use omnis_lens_bench::report::{claims, explainer, html, markdown};

fn eng(name: &str, backend: &str) -> EngineInfo {
    EngineInfo {
        name: name.into(),
        version: "1".into(),
        backend: backend.into(),
        ..Default::default()
    }
}

fn row(engine: usize, measure: Measure, depth: u32, mean: f64, sd: f64) -> ResultRow {
    ResultRow {
        engine,
        measure,
        depth,
        mean,
        sd,
        min: mean - sd,
        max: mean + sd,
        samples: vec![mean; 10],
    }
}

/// Engine 0 is ours, engine 1 llama.cpp. `ours_decode` / `rival_decode` set who wins decode at depth 0.
fn fixture(ours_decode: f64, rival_decode: f64) -> BenchResult {
    let mut machine = Machine::unknown();
    machine.gpu = "NVIDIA GeForce RTX 3080 Ti".into();
    machine.vram_mb = 12288;
    let mut results = vec![];
    for (e, dec, pre) in [(0, ours_decode, 3000.0), (1, rival_decode, 4000.0)] {
        for d in [0, 512] {
            results.push(row(e, Measure::DecodeTokS, d, dec, 1.0));
            results.push(row(e, Measure::PrefillTokS, d, pre, 10.0));
        }
    }
    BenchResult {
        schema: SCHEMA.into(),
        run_id: "2026-12-20T14-03-11Z-3080ti".into(),
        command_line: "oil bench --model m.gguf --runs 10 <&>".into(),
        machine,
        model: ModelRecord {
            file: "Qwen3.5-4B-Q4_K_M.gguf".into(),
            sha256: "ab".into(),
            bytes: 7,
            arch: "qwen35".into(),
        },
        protocol: Protocol {
            depths: vec![0, 512],
            ..Protocol::published()
        },
        engines: vec![eng("omnis-lens", "vulkan"), eng("llama.cpp", "cuda-12.4")],
        results,
        failures: vec![RunFailure {
            engine: 1,
            depth: 512,
            run: 3,
            kind: "timeout".into(),
            detail: "timed out after 1200s".into(),
        }],
        not_measured: vec![NotMeasured {
            engine: "llama.cpp sycl".into(),
            reason: "binary failed to start: DLL missing".into(),
        }],
        parity: None,
        baseline_ref: None,
    }
}

#[test]
fn a_rival_win_is_rendered_and_claimed_as_a_loss() {
    let r = fixture(80.0, 100.0);
    let md = markdown(&r, "results/x.json");
    assert!(
        md.contains("**100.0 \u{b1} 1.0 (n=10)**"),
        "winner is bold:\n{md}"
    );
    assert!(
        md.contains("80.00 \u{b1} 1.00 (n=10)"),
        "our losing cell is shown:\n{md}"
    );
    let c = claims(&r);
    assert!(
        c.iter()
            .any(|s| s.contains("decoded 20.0% slower than llama.cpp")),
        "{c:?}"
    );
    assert!(
        !c.iter().any(|s| s.contains("decoded") && s.contains("% faster")),
        "{c:?}"
    );
    assert!(html(&r, "x.json").contains("class=\"best\""));
}

#[test]
fn faster_is_generated_only_when_bands_do_not_overlap() {
    let win = claims(&fixture(120.0, 100.0));
    let s = win.iter().find(|s| s.contains("decoded")).unwrap();
    assert!(s.contains("20.0% faster than llama.cpp"), "{s}");
    assert!(
        s.contains("NVIDIA GeForce RTX 3080 Ti") && s.contains("Qwen3.5-4B-Q4_K_M.gguf"),
        "names gpu, model, rival: {s}"
    );
    let tie = claims(&fixture(100.5, 100.0));
    let t = tie.iter().find(|s| s.contains("decoded")).unwrap();
    assert!(
        t.contains("no clearly different speed") && !t.contains("faster"),
        "{t}"
    );
    // The word never appears outside generated claims.
    let md = markdown(&fixture(100.5, 100.0), "x.json");
    assert!(!md.to_lowercase().contains("faster"), "{md}");
}

#[test]
fn every_engine_measure_depth_cell_is_present_and_no_blank_reads_as_zero() {
    let r = fixture(120.0, 100.0);
    let md = markdown(&r, "x.json");
    for m in Measure::ALL {
        assert!(md.contains(explainer(m)), "what/why line for {}", m.key());
        assert!(md.contains(&format!("## {}", m.key())));
    }
    // 4 measures x 2 engines = 8 rows, each with 2 depth cells.
    let rows = md
        .lines()
        .filter(|l| l.starts_with("| omnis-lens 1") || l.starts_with("| llama.cpp 1"))
        .count();
    assert_eq!(rows, 8);
    assert!(md.contains("not reported by this engine"));
    assert!(!md.contains("0.0 \u{b1} 0.0"), "no zero stands in for missing");
}

#[test]
fn not_measured_and_timeouts_are_visible() {
    let r = fixture(120.0, 100.0);
    let md = markdown(&r, "x.json");
    assert!(md.contains("llama.cpp sycl: binary failed to start: DLL missing"));
    assert!(md.contains("timeout (timed out after 1200s)"));
    let mut dead = fixture(120.0, 100.0);
    dead.results.retain(|x| x.engine == 0);
    dead.not_measured.push(NotMeasured {
        engine: dead.engines[1].label(),
        reason: "binary failed to start".into(),
    });
    assert!(markdown(&dead, "x.json").contains("not measured: binary failed to start"));
}

#[test]
fn provenance_is_always_on_the_page_and_html_is_self_contained() {
    let r = fixture(120.0, 100.0);
    for page in [markdown(&r, "results/x.json"), html(&r, "results/x.json")] {
        for needle in [
            "results/x.json",
            "NVIDIA GeForce RTX 3080 Ti",
            "12288",
            "sha256 ab",
            "n=10",
            "none removed",
            "10 measured runs",
        ] {
            assert!(page.contains(needle), "missing {needle}");
        }
    }
    let h = html(&r, "results/x.json");
    assert!(
        h.contains("oil bench --model m.gguf --runs 10 &lt;&amp;&gt;"),
        "command line escaped"
    );
    assert!(
        !h.contains("<script") && !h.contains("src=") && !h.contains("http://") && !h.contains("https://")
    );
    let md = markdown(&r, "x.json");
    assert!(md.contains("oil bench --model m.gguf --runs 10 <&>"));
}
