//! `oil bench`: the reproducible benchmark (T082, Story 4, contracts/benchmark-result.md).
//!
//! Runs OmnisLens (trace off, on, or both) and the engines named by `--against` over the same
//! GGUF, interleaved run by run, and writes the result JSON plus Markdown and HTML reports. The
//! exact command line is recorded in the result.

use std::path::{Path, PathBuf};
use std::time::SystemTime;

use omnis_lens_bench::harness::{
    BenchResult, EngineRunner, MatrixInput, ModelRecord, NotMeasured, Protocol, run_matrix,
};
use omnis_lens_bench::llamacpp::{self, LlamaBenchRunner};
use omnis_lens_bench::ours::{OursRunner, sha256_file};
use omnis_lens_bench::transformersjs::{Config, TransformersJsRunner};
use omnis_lens_bench::{machine, report};
use omnis_lens_core::device::{AdapterChoice, open_blocking};
use omnis_lens_core::gguf::reader::GgufFile;
use omnis_lens_core::models_dir::ModelRef;

use super::bench_runner::TracedRunner;
use crate::BenchOpts;
use crate::errors::Failure;

/// Which OmnisLens runs to measure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TraceMode {
    Off,
    On,
    Both,
    /// The traced plan loaded but nobody subscribed: `oil serve` with no visualiser open.
    Idle,
    /// Off, idle and on, for SC-005.
    All,
}

impl TraceMode {
    pub fn parse(s: &str) -> Result<Self, Failure> {
        match s {
            "off" => Ok(TraceMode::Off),
            "on" => Ok(TraceMode::On),
            "both" => Ok(TraceMode::Both),
            "idle" => Ok(TraceMode::Idle),
            "all" => Ok(TraceMode::All),
            other => Err(Failure::usage(format!(
                "--trace takes on, off, both, idle or all, not {other:?}"
            ))),
        }
    }
}

/// One `--against` entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Rival {
    LlamaCpp(llamacpp::Backend),
    /// The ONNX repo to run, if given (`transformersjs:<repo>`).
    TransformersJs(Option<String>),
}

pub fn parse_against(items: &[String]) -> Result<Vec<Rival>, Failure> {
    items
        .iter()
        .filter(|s| !s.trim().is_empty())
        .map(|s| {
            let s = s.trim();
            let (name, arg) = s.split_once(':').map_or((s, None), |(a, b)| (a, Some(b)));
            match name {
                "llamacpp" | "llama.cpp" => {
                    let b = arg.unwrap_or(if cfg!(target_os = "macos") { "metal" } else { "vulkan" });
                    llamacpp::Backend::parse(b).map(Rival::LlamaCpp).ok_or_else(|| {
                        Failure::usage(format!("unknown llama.cpp backend {b:?}: use cuda, vulkan, sycl or metal"))
                    })
                }
                "transformersjs" => Ok(Rival::TransformersJs(arg.map(str::to_owned))),
                other => Err(Failure::usage(format!(
                    "unknown engine {other:?} in --against: use llamacpp[:cuda|vulkan|sycl|metal] or transformersjs"
                ))),
            }
        })
        .collect()
}

/// The command line as typed, quoted where needed, for the result's provenance.
pub fn command_line(args: &[String]) -> String {
    args.iter()
        .map(|a| {
            if a.is_empty() || a.contains([' ', '"', '\'']) {
                format!("\"{}\"", a.replace('"', "\\\""))
            } else {
                a.clone()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// The published protocol with the flags applied.
pub fn protocol(o: &BenchOpts) -> Protocol {
    let mut p = Protocol::published();
    p.runs = o.runs;
    p.warmup = o.warmup;
    p.depths = o.depths.clone();
    p
}

fn repo_file(rel: &str) -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        for dir in exe.ancestors().skip(1) {
            let p = dir.join(rel);
            if p.exists() {
                return p;
            }
        }
    }
    PathBuf::from(rel)
}

/// The ONNX build transformers.js runs for a Qwen3.5 size. The GGUF's `general.size_label` is
/// the counted size (Ollama's files say `752M` and `4.2B`), so it is rounded to the nearest size
/// onnx-community publishes: asking for `Qwen3.5-752M-ONNX-OPT` gets a 401 from Hugging Face.
fn onnx_repo(size_label: Option<&str>) -> String {
    const SIZES: [(f64, &str); 4] = [(0.8, "0.8B"), (2.0, "2B"), (4.0, "4B"), (9.0, "9B")];
    let billions = size_label.and_then(|l| {
        let l = l.trim().to_ascii_uppercase();
        let (num, scale) = match l.chars().last()? {
            'B' => (&l[..l.len() - 1], 1.0),
            'M' => (&l[..l.len() - 1], 1e-3),
            _ => return None,
        };
        num.parse::<f64>().ok().map(|n| n * scale)
    });
    let size = billions
        .map(|b| {
            SIZES
                .iter()
                .min_by(|x, y| (x.0 - b).abs().total_cmp(&(y.0 - b).abs()))
                .expect("non-empty")
                .1
        })
        .unwrap_or("4B");
    format!("onnx-community/Qwen3.5-{size}-ONNX-OPT")
}

/// The model's name in the report: the GGUF file name, or the Ollama name (`qwen3.5:0.8b`) when
/// the file is an Ollama blob called `sha256-<hash>`, which says nothing to a reader.
fn record_name(path: &Path, display: &str) -> String {
    match path.file_name().map(|f| f.to_string_lossy().into_owned()) {
        Some(f) if !f.starts_with("sha256-") => f,
        _ => display.to_string(),
    }
}

fn model_record(m: &ModelRef) -> Result<(ModelRecord, Option<String>), Failure> {
    let file = GgufFile::open(&m.path)?;
    let arch = file.header.architecture().unwrap_or("unknown").to_string();
    let size = file.header.get_str("general.size_label").map(str::to_owned);
    drop(file);
    let rec = ModelRecord {
        file: record_name(&m.path, &m.display),
        sha256: sha256_file(&m.path)?,
        bytes: m.size_bytes,
        arch,
    };
    Ok((rec, size))
}

/// Runs the matrix for one model.
fn bench_model(
    choice: &AdapterChoice,
    o: &BenchOpts,
    model: &ModelRef,
    rivals: &[Rival],
    mode: TraceMode,
    cmdline: &str,
) -> Result<BenchResult, Failure> {
    let (rec, size) = model_record(model)?;
    let proto = protocol(o);
    let deepest = proto.depths.iter().copied().max().unwrap_or(0);
    let max_ctx = deepest + proto.prompt_tokens + proto.gen_tokens + 16;
    let gpu_name = open_blocking(choice)?.report.name.clone();
    let mut runners: Vec<Box<dyn EngineRunner>> = Vec::new();
    let (off, idle, on) = match mode {
        TraceMode::Off => (true, false, false),
        TraceMode::On => (false, false, true),
        TraceMode::Both => (true, false, true),
        TraceMode::Idle => (false, true, false),
        TraceMode::All => (true, true, true),
    };
    if off {
        runners.push(Box::new(OursRunner::new(&model.path, choice.clone(), max_ctx)));
    }
    if idle {
        runners.push(Box::new(TracedRunner::new(
            &model.path,
            choice.clone(),
            max_ctx,
            false,
        )));
    }
    if on {
        runners.push(Box::new(TracedRunner::new(
            &model.path,
            choice.clone(),
            max_ctx,
            true,
        )));
    }
    let mut skipped = Vec::new();
    for r in rivals {
        match r {
            // Downloads the build on first use, checked against its pinned or published sha256.
            Rival::LlamaCpp(b) => match llamacpp::ensure_build(&llamacpp::cache_dir(), *b, &o.llamacpp_build)
            {
                Ok(build) => runners.push(Box::new(LlamaBenchRunner {
                    // Pinned to our GPU: on a machine with two, llama.cpp might pick the other.
                    device: llamacpp::device_on(&build.bench, &gpu_name),
                    build,
                    backend: *b,
                    model_path: model.path.clone(),
                    model_sha256: rec.sha256.clone(),
                })),
                Err(e) => skipped.push(NotMeasured {
                    engine: format!("llama.cpp {} {}", o.llamacpp_build, b.label()),
                    reason: e,
                }),
            },
            Rival::TransformersJs(repo) => runners.push(Box::new(TransformersJsRunner::new(Config {
                program: "node".into(),
                script: repo_file("bench/transformersjs/run.mjs"),
                model: repo.clone().unwrap_or_else(|| onnx_repo(size.as_deref())),
                dtype: "q4f16".into(),
                gpu: "high".into(),
                load_timeout: std::time::Duration::from_secs(15 * 60),
                env: Vec::new(),
            }))),
        }
    }
    let run_id = format!(
        "oil-bench-{}",
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0)
    );
    eprintln!(
        "Benchmarking {} on {gpu_name}: {} engines, {} warm-up and {} timed runs at depths {:?}",
        model.display,
        runners.len(),
        proto.warmup,
        proto.runs,
        proto.depths
    );
    let mut res = run_matrix(
        MatrixInput {
            run_id,
            command_line: cmdline.to_string(),
            machine: machine::detect_for(Some(&gpu_name)),
            model: rec,
            protocol: proto,
            baseline_ref: None,
            runners: &mut runners,
        },
        &std::thread::sleep,
    )
    .map_err(|e| Failure::runtime(format!("The benchmark didn't complete: {e}")))?;
    res.not_measured.extend(skipped);
    Ok(res)
}

/// Writes `<out>.json` plus `.md` and `.html` beside it.
fn write_reports(res: &BenchResult, out: &Path) -> Result<(), Failure> {
    if let Some(dir) = out.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(out, serde_json::to_string_pretty(res)? + "\n")?;
    let href = out
        .file_name()
        .map(|f| f.to_string_lossy().into_owned())
        .unwrap_or_default();
    std::fs::write(out.with_extension("md"), report::markdown(res, &href))?;
    std::fs::write(out.with_extension("html"), report::html(res, &href))?;
    eprintln!("Wrote {} (and .md, .html beside it).", out.display());
    Ok(())
}

pub fn run(choice: &AdapterChoice, o: &BenchOpts, json: bool) -> Result<(), Failure> {
    if o.profile {
        return Err(Failure::runtime(
            "Per-kernel profiling (--profile) isn't available in this build yet.",
        ));
    }
    let mode = TraceMode::parse(&o.trace)?;
    let rivals = parse_against(&o.against)?;
    let cmdline = command_line(&std::env::args().collect::<Vec<_>>());
    let names: Vec<Option<&str>> = if o.models.is_empty() {
        vec![None]
    } else {
        o.models.iter().map(|m| Some(m.as_str())).collect()
    };
    let several = names.len() > 1;
    for name in names {
        let model = super::prepare_model(name, false)?;
        let res = bench_model(choice, o, &model, &rivals, mode, &cmdline)?;
        if let Some(out) = &o.out {
            let out = if several {
                let slug: String = model
                    .display
                    .chars()
                    .map(|c| {
                        if c.is_ascii_alphanumeric() || c == '.' {
                            c
                        } else {
                            '-'
                        }
                    })
                    .collect();
                out.with_file_name(format!(
                    "{}-{slug}.json",
                    out.file_stem()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_default()
                ))
            } else {
                out.clone()
            };
            write_reports(&res, &out)?;
        }
        if json {
            println!("{}", serde_json::to_string_pretty(&res)?);
        } else {
            println!("{}", report::markdown(&res, ""));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn against_list_parses_and_rejects_unknowns() {
        let v = parse_against(&["llamacpp:cuda".into(), "transformersjs".into()]).unwrap();
        assert_eq!(
            v,
            [
                Rival::LlamaCpp(llamacpp::Backend::Cuda),
                Rival::TransformersJs(None)
            ]
        );
        assert_eq!(parse_against(&["llamacpp:tpu".into()]).unwrap_err().code, 2);
        assert_eq!(parse_against(&["ollama".into()]).unwrap_err().code, 2);
    }

    #[test]
    fn trace_modes_and_command_line() {
        assert_eq!(TraceMode::parse("both").unwrap(), TraceMode::Both);
        assert_eq!(TraceMode::parse("idle").unwrap(), TraceMode::Idle);
        assert_eq!(TraceMode::parse("all").unwrap(), TraceMode::All);
        assert_eq!(TraceMode::parse("sometimes").unwrap_err().code, 2);
        let c = command_line(&["oil".into(), "bench".into(), "C:\\My Models\\a.gguf".into()]);
        assert_eq!(c, "oil bench \"C:\\My Models\\a.gguf\"");
    }

    #[test]
    fn flags_shape_the_protocol() {
        let o = BenchOpts {
            models: vec![],
            against: vec![],
            llamacpp_build: "b13435".into(),
            runs: 7,
            warmup: 2,
            depths: vec![0, 128],
            trace: "off".into(),
            profile: false,
            out: None,
        };
        let p = protocol(&o);
        assert_eq!((p.runs, p.warmup, p.depths.clone()), (7, 2, vec![0, 128]));
        assert_eq!(p.prompt_tokens, 512);
        assert_eq!(onnx_repo(Some("0.8B")), "onnx-community/Qwen3.5-0.8B-ONNX-OPT");
        assert_eq!(onnx_repo(Some("752M")), "onnx-community/Qwen3.5-0.8B-ONNX-OPT");
        assert_eq!(onnx_repo(Some("4.2B")), "onnx-community/Qwen3.5-4B-ONNX-OPT");
        assert_eq!(onnx_repo(Some("odd")), "onnx-community/Qwen3.5-4B-ONNX-OPT");
        assert_eq!(
            record_name(Path::new("m/Qwen3.5-4B-Q4_K_M.gguf"), "x"),
            "Qwen3.5-4B-Q4_K_M.gguf"
        );
        assert_eq!(
            record_name(Path::new("blobs/sha256-889ea3b9"), "qwen3.5:0.8b"),
            "qwen3.5:0.8b"
        );
    }
}
