//! Harness protocol tests (rules 1, 2, 8; one engine at a time; statistics).
use omnis_lens_bench::harness::*;
use omnis_lens_bench::machine::Machine;
use std::time::Duration;

struct Fake {
    info: EngineInfo,
    sha: Option<String>,
    base: f64,
    n: u32,
    fail_prepare: bool,
    timeout_every: u32,
    order: std::rc::Rc<std::cell::RefCell<Vec<String>>>,
}
impl EngineRunner for Fake {
    fn info(&self) -> EngineInfo {
        self.info.clone()
    }
    fn model_sha256(&self) -> Option<String> {
        self.sha.clone()
    }
    fn prepare(&mut self, _: &ModelRecord) -> Result<(), String> {
        if self.fail_prepare {
            Err("binary failed to start".into())
        } else {
            Ok(())
        }
    }
    fn run(&mut self, _: &Case, t: Duration) -> Result<Sample, RunError> {
        self.n += 1;
        self.order.borrow_mut().push(self.info.name.clone());
        if self.timeout_every > 0 && self.n.is_multiple_of(self.timeout_every) {
            return Err(RunError::Timeout(t));
        }
        Ok(Sample {
            decode_tok_s: Some(self.base + self.n as f64),
            ..Default::default()
        })
    }
}

fn fake(
    name: &str,
    sha: Option<&str>,
    base: f64,
    order: &std::rc::Rc<std::cell::RefCell<Vec<String>>>,
) -> Fake {
    Fake {
        info: EngineInfo {
            name: name.into(),
            version: "1".into(),
            backend: "x".into(),
            note: sha.is_none().then(|| "different quantisation".into()),
            ..Default::default()
        },
        sha: sha.map(Into::into),
        base,
        n: 0,
        fail_prepare: false,
        timeout_every: 0,
        order: order.clone(),
    }
}
fn model() -> ModelRecord {
    ModelRecord {
        file: "m.gguf".into(),
        sha256: "aa".into(),
        bytes: 1,
        arch: "qwen35".into(),
    }
}
fn input<'a>(runners: &'a mut [Box<dyn EngineRunner>], p: Protocol) -> MatrixInput<'a> {
    MatrixInput {
        run_id: "t".into(),
        command_line: "oil bench".into(),
        machine: Machine::unknown(),
        model: model(),
        protocol: p,
        baseline_ref: None,
        runners,
    }
}
fn small() -> Protocol {
    Protocol {
        warmup: 1,
        runs: 5,
        depths: vec![0, 512],
        cooldown_s: 0,
        ..Protocol::published()
    }
}

#[test]
fn rule2_refuses_few_runs() {
    let o = Default::default();
    let mut r: Vec<Box<dyn EngineRunner>> = vec![Box::new(fake("a", Some("aa"), 1.0, &o))];
    let p = Protocol { runs: 4, ..small() };
    assert!(matches!(
        run_matrix(input(&mut r, p), &|_| {}),
        Err(HarnessError::Rule2 { .. })
    ));
    let p = Protocol { warmup: 0, ..small() };
    assert!(matches!(
        run_matrix(input(&mut r, p), &|_| {}),
        Err(HarnessError::Rule2 { .. })
    ));
}

#[test]
fn rule1_refuses_different_model_and_unflagged_exception() {
    let o = Default::default();
    let mut r: Vec<Box<dyn EngineRunner>> = vec![Box::new(fake("a", Some("bb"), 1.0, &o))];
    assert!(matches!(
        run_matrix(input(&mut r, small()), &|_| {}),
        Err(HarnessError::Rule1 { .. })
    ));
    let mut f = fake("tjs", None, 1.0, &o);
    f.info.note = None;
    let mut r: Vec<Box<dyn EngineRunner>> = vec![Box::new(f)];
    assert!(matches!(
        run_matrix(input(&mut r, small()), &|_| {}),
        Err(HarnessError::UnflaggedException(_))
    ));
}

#[test]
fn measures_one_engine_at_a_time_and_computes_stats() {
    let o: std::rc::Rc<std::cell::RefCell<Vec<String>>> = Default::default();
    let mut r: Vec<Box<dyn EngineRunner>> = vec![
        Box::new(fake("a", Some("aa"), 0.0, &o)),
        Box::new(fake("b", Some("aa"), 100.0, &o)),
    ];
    let res = run_matrix(input(&mut r, small()), &|_| {}).unwrap();
    // Every run of engine a (2 depths x (1 warm-up + 5 runs)) comes before any run of b, so
    // a resident engine can never slow the one being measured.
    let log = o.borrow().clone();
    assert!(log[..12].iter().all(|e| e == "a") && log[12..].iter().all(|e| e == "b"));
    let row = res
        .results
        .iter()
        .find(|x| x.engine == 0 && x.depth == 0)
        .unwrap();
    // run counter 2..=6 after one warm-up: samples 2,3,4,5,6
    assert_eq!(row.samples, vec![2.0, 3.0, 4.0, 5.0, 6.0]);
    assert!((row.mean - 4.0).abs() < 1e-12 && (row.sd - 1.5811388300841898).abs() < 1e-9);
    assert!(res.protocol.outlier_policy.contains("none removed"));
    let json = serde_json::to_string(&res).unwrap();
    let back: BenchResult = serde_json::from_str(&json).unwrap();
    assert_eq!(back, res);
}

#[test]
fn each_engine_and_depth_starts_after_a_cooldown_then_runs_back_to_back() {
    let o: std::rc::Rc<std::cell::RefCell<Vec<String>>> = Default::default();
    let mut r: Vec<Box<dyn EngineRunner>> = vec![
        Box::new(fake("a", Some("aa"), 0.0, &o)),
        Box::new(fake("b", Some("aa"), 100.0, &o)),
    ];
    run_matrix(input(&mut r, small()), &|_| o.borrow_mut().push("pause".into())).unwrap();
    let log = o.borrow();
    // 2 engines x 2 depths, each group 1 warm-up + 5 runs with no pause inside it (a pause
    // between timed runs let the clocks fall to idle), and one pause between groups.
    let group = |e: &str| vec![e.to_string(); 6];
    let mut want = Vec::new();
    for (k, e) in ["a", "a", "b", "b"].iter().enumerate() {
        if k > 0 {
            want.push("pause".to_string());
        }
        want.extend(group(e));
    }
    assert_eq!(*log, want);
}

#[test]
fn timeouts_are_recorded_not_dropped_and_thin_cells_go_to_not_measured() {
    let o = Default::default();
    let mut bad = fake("b", Some("aa"), 0.0, &o);
    bad.timeout_every = 2; // half the runs time out: fewer than 5 good samples
    let mut dead = fake("c", Some("aa"), 0.0, &o);
    dead.fail_prepare = true;
    let mut r: Vec<Box<dyn EngineRunner>> = vec![
        Box::new(fake("a", Some("aa"), 0.0, &o)),
        Box::new(bad),
        Box::new(dead),
    ];
    let res = run_matrix(input(&mut r, small()), &|_| {}).unwrap();
    assert!(res.failures.iter().any(|f| f.engine == 1 && f.kind == "timeout"));
    assert!(res.results.iter().all(|x| x.engine != 1));
    assert!(res.not_measured.iter().any(|n| n.engine.starts_with("b ")));
    assert!(
        res.not_measured
            .iter()
            .any(|n| n.engine.starts_with("c ") && n.reason.contains("failed to start"))
    );
}

#[test]
fn stats_single_and_empty() {
    assert_eq!(stats(&[]), None);
    assert_eq!(stats(&[3.0]), Some((3.0, 0.0, 3.0, 3.0)));
}

/// A runner whose own tool repeats in one process (llama-bench `-r n`).
struct Batch {
    calls: std::rc::Rc<std::cell::RefCell<Vec<String>>>,
}
impl EngineRunner for Batch {
    fn info(&self) -> EngineInfo {
        EngineInfo {
            name: "batch".into(),
            version: "1".into(),
            backend: "x".into(),
            ..Default::default()
        }
    }
    fn model_sha256(&self) -> Option<String> {
        Some("aa".into())
    }
    fn prepare(&mut self, _: &ModelRecord) -> Result<(), String> {
        self.calls.borrow_mut().push("prepare".into());
        Ok(())
    }
    fn run(&mut self, _: &Case, _: Duration) -> Result<Sample, RunError> {
        self.calls.borrow_mut().push("run".into());
        Ok(Sample {
            decode_tok_s: Some(1.0),
            ..Default::default()
        })
    }
    fn run_repeated(&mut self, _: &Case, n: u32, _: Duration) -> Option<Result<Vec<Sample>, RunError>> {
        self.calls.borrow_mut().push(format!("repeat {n}"));
        Some(Ok((0..n)
            .map(|k| Sample {
                decode_tok_s: Some(10.0 + f64::from(k)),
                ..Default::default()
            })
            .collect()))
    }
    fn finish(&mut self) {
        self.calls.borrow_mut().push("finish".into());
    }
}

#[test]
fn a_repeating_runner_times_all_runs_in_one_call_after_its_warm_up() {
    let calls: std::rc::Rc<std::cell::RefCell<Vec<String>>> = Default::default();
    let o = Default::default();
    let mut r: Vec<Box<dyn EngineRunner>> = vec![
        Box::new(Batch { calls: calls.clone() }),
        Box::new(fake("a", Some("aa"), 0.0, &o)),
    ];
    let res = run_matrix(input(&mut r, small()), &|_| {}).unwrap();
    // Warm-ups still go through run; the timed runs are one repeat call per depth, and the
    // engine is unloaded before the next one is loaded.
    assert_eq!(
        *calls.borrow(),
        ["prepare", "run", "repeat 5", "run", "repeat 5", "finish"]
    );
    let row = res
        .results
        .iter()
        .find(|x| x.engine == 0 && x.depth == 0)
        .unwrap();
    assert_eq!(row.samples, vec![10.0, 11.0, 12.0, 13.0, 14.0]);
}
