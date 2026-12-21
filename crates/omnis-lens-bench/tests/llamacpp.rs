//! llama.cpp runner: JSON parsing, asset table, build identification, one tiny live smoke run.
use omnis_lens_bench::harness::{Case, EngineRunner};
use omnis_lens_bench::llamacpp::*;

const FIXTURE: &str = include_str!("fixtures/llamacpp-bench.json");

#[test]
fn parses_llama_bench_json_and_picks_the_rows_for_the_case() {
    let rows = parse_bench_json(FIXTURE).unwrap();
    assert_eq!(rows.len(), 4);
    let case = Case {
        depth: 512,
        prompt_tokens: 512,
        gen_tokens: 128,
    };
    let s = sample_from(&rows, &case).unwrap();
    assert_eq!(s.prefill_tok_s, Some(500.0));
    assert_eq!(s.decode_tok_s, Some(80.0));
    assert!((s.ttft_ms.unwrap() - 1024.0).abs() < 1e-9);
    assert_eq!(s.load_ms, None, "unknown stays None, never zero");
    let d0 = sample_from(&rows, &Case { depth: 0, ..case }).unwrap();
    assert_eq!(d0.decode_tok_s, Some(100.0));
}

#[test]
fn missing_rows_and_garbage_are_errors() {
    assert!(parse_bench_json("no json here").is_err());
    let rows = parse_bench_json(FIXTURE).unwrap();
    let case = Case {
        depth: 2048,
        prompt_tokens: 512,
        gen_tokens: 128,
    };
    assert!(sample_from(&rows, &case).is_err());
}

#[test]
fn asset_table_is_pinned_per_os_and_backend() {
    let cuda = assets_for("windows", "x86_64", Backend::Cuda, BUILD).unwrap();
    assert_eq!(cuda.len(), 2);
    assert!(cuda[0].name.contains("b13435") && cuda[0].sha256.is_some());
    assert!(cuda[1].name.starts_with("cudart"));
    let mac = assets_for("macos", "aarch64", Backend::Metal, BUILD).unwrap();
    assert!(mac[0].name.ends_with("macos-arm64.tar.gz") && mac[0].sha256.is_none());
    assert!(assets_for("linux", "x86_64", Backend::Vulkan, BUILD).is_some());
    assert!(assets_for("macos", "aarch64", Backend::Cuda, BUILD).is_none());
    // A different build is not covered by the pinned hashes.
    let other = assets_for("windows", "x86_64", Backend::Vulkan, "b12966").unwrap();
    assert!(other[0].sha256.is_none());
}

fn cached(backend: Backend) -> Option<BuildDir> {
    find_build(&cache_dir(), backend, BUILD).ok()
}

/// Needs OIL_CACHE_DIR (or the default cache) to hold the extracted vulkan build.
#[test]
#[ignore = "needs a cached llama.cpp build"]
fn cached_build_is_identified_and_pinned_hashes_match_cached_archives() {
    let b = cached(Backend::Vulkan).expect("vulkan build in cache");
    assert!(b.version_line.contains("build 13435"), "{}", b.version_line);
    for a in assets_for("windows", "x86_64", Backend::Vulkan, BUILD).unwrap() {
        let zip = cache_dir().join("llamacpp").join(BUILD).join(&a.name);
        if zip.is_file() {
            assert_eq!(sha256_file(&zip).unwrap(), a.sha256.unwrap());
        }
    }
}

/// pp32 / tg8, one run, one small model: a smoke test of the process plumbing, not a benchmark.
#[test]
#[ignore = "needs a cached llama.cpp build and OIL_SMOKE_MODEL; uses the GPU briefly"]
fn live_smoke_run() {
    let build = cached(Backend::Vulkan).expect("vulkan build in cache");
    let model: std::path::PathBuf = std::env::var("OIL_SMOKE_MODEL").expect("OIL_SMOKE_MODEL").into();
    let sha = sha256_file(&model).unwrap();
    let mut r = LlamaBenchRunner {
        build,
        backend: Backend::Vulkan,
        device: std::env::var("OIL_SMOKE_DEVICE").ok(),
        model_path: model,
        model_sha256: sha,
    };
    let s = r
        .run(
            &Case {
                depth: 0,
                prompt_tokens: 32,
                gen_tokens: 8,
            },
            std::time::Duration::from_secs(300),
        )
        .unwrap();
    println!("PROVISIONAL smoke (-p 32 -n 8 -r 1): {s:?}");
    assert!(s.decode_tok_s.unwrap() > 0.0);
}

#[test]
fn a_repeated_run_gives_one_sample_per_repetition_and_checks_the_count() {
    let rows = parse_bench_json(FIXTURE).unwrap();
    let case = Case {
        depth: 512,
        prompt_tokens: 512,
        gen_tokens: 128,
    };
    let xs = samples_from(&rows, &case, 1).unwrap();
    assert_eq!(xs.len(), 1);
    assert_eq!(xs[0].prefill_tok_s, Some(500.0));
    assert_eq!(xs[0].decode_tok_s, Some(80.0));
    assert!((xs[0].ttft_ms.unwrap() - 1024.0).abs() < 1e-9);
    // Fewer samples than repetitions asked for is an error, never a short row.
    assert!(samples_from(&rows, &case, 2).is_err());
}

const LIST_DEVICES: &str = "load_backend: loaded Vulkan backend from C:\\x\\ggml-vulkan.dll
Available devices:
  Vulkan0: NVIDIA GeForce RTX 3080 Ti (12084 MiB, 11316 MiB free)
  Vulkan1: Intel(R) UHD Graphics 750 (32667 MiB, 31899 MiB free)
";

#[test]
fn llama_bench_is_pinned_to_the_gpu_we_run_on() {
    assert_eq!(
        device_for(LIST_DEVICES, "Intel(R) UHD Graphics 750").as_deref(),
        Some("Vulkan1")
    );
    assert_eq!(
        device_for(LIST_DEVICES, "NVIDIA GeForce RTX 3080 Ti").as_deref(),
        Some("Vulkan0")
    );
    // The log line's "from C:\..." must not count as a device.
    assert_eq!(device_for(LIST_DEVICES, "C"), None);
    assert_eq!(device_for(LIST_DEVICES, "AMD Radeon"), None);
}

#[test]
fn two_identical_gpus_leave_the_choice_to_llama_cpp() {
    let two = "  CUDA0: NVIDIA GeForce RTX 3090 (24 GiB)\n  CUDA1: NVIDIA GeForce RTX 3090 (24 GiB)\n";
    assert_eq!(device_for(two, "NVIDIA GeForce RTX 3090"), None);
}
