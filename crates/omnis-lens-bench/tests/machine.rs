//! Machine record parsers on captured tool output, plus a live detect() on whatever runs the test.
use omnis_lens_bench::machine::*;

#[test]
fn nvidia_smi_csv() {
    let g = parse_nvidia_smi_csv("NVIDIA GeForce RTX 3080 Ti, 12288, 610.47, 210, 2100\n");
    assert_eq!(g.len(), 1);
    assert_eq!(
        (g[0].name.as_str(), g[0].vram_mb, g[0].driver.as_str()),
        ("NVIDIA GeForce RTX 3080 Ti", 12288, "610.47")
    );
    assert_eq!(
        (g[0].sm_clock_mhz, g[0].sm_clock_max_mhz),
        (Some(210), Some(2100))
    );
    assert!(parse_nvidia_smi_csv("NVIDIA-SMI has failed because it couldn't communicate").is_empty());
    assert_eq!(
        parse_cuda_version("| NVIDIA-SMI 610.47  Driver Version: 610.47  CUDA Version: 13.1 |").as_deref(),
        Some("13.1")
    );
}

#[test]
fn os_cpu_memory_parsers() {
    assert_eq!(
        parse_vulkan_version("Vulkan Instance Version: 1.4.341\n\nInstance Extensions").as_deref(),
        Some("1.4.341")
    );
    assert_eq!(
        parse_os_release("NAME=\"Ubuntu\"\nPRETTY_NAME=\"Ubuntu 24.04.1 LTS\"\n").as_deref(),
        Some("Ubuntu 24.04.1 LTS")
    );
    assert_eq!(
        parse_cpuinfo("processor\t: 0\nmodel name\t: AMD Ryzen 9 7950X\n").as_deref(),
        Some("AMD Ryzen 9 7950X")
    );
    assert_eq!(
        parse_meminfo_bytes("MemTotal:       65793348 kB\nMemFree: 1 kB"),
        Some(65793348 * 1024)
    );
    assert_eq!(
        parse_pmset_source("Now drawing from 'AC Power'\n -InternalBattery-0").as_deref(),
        Some("AC Power")
    );
    assert_eq!(
        parse_powercfg("Power Scheme GUID: 8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c  (High performance)")
            .as_deref(),
        Some("High performance")
    );
}

#[test]
fn gpu_selection_prefers_the_hint_then_a_discrete_card() {
    let g = |n: &str| omnis_lens_bench::machine::Gpu {
        name: n.into(),
        ..Default::default()
    };
    let all = vec![g("Intel(R) UHD Graphics 750"), g("NVIDIA GeForce RTX 3080 Ti")];
    assert_eq!(
        pick_gpu(all.clone(), None).unwrap().name,
        "NVIDIA GeForce RTX 3080 Ti"
    );
    assert_eq!(
        pick_gpu(all, Some("uhd")).unwrap().name,
        "Intel(R) UHD Graphics 750"
    );
    assert!(pick_gpu(vec![], None).is_none());
}

#[test]
fn the_integrated_gpu_beside_an_nvidia_card_is_described_as_itself() {
    let g = |n: &str, mb: u64| omnis_lens_bench::machine::Gpu {
        name: n.into(),
        vram_mb: mb,
        ..Default::default()
    };
    // nvidia-smi lists only the NVIDIA card; WMI lists both, with VRAM capped at 4 GB.
    let all = merge_gpus(
        vec![g("NVIDIA GeForce RTX 3080 Ti", 12288)],
        vec![
            g("Intel(R) UHD Graphics 750", 1024),
            g("NVIDIA GeForce RTX 3080 Ti", 4095),
        ],
    );
    assert_eq!(all.len(), 2);
    let uhd = pick_gpu(all.clone(), Some("Intel(R) UHD Graphics 750")).unwrap();
    assert_eq!(uhd.name, "Intel(R) UHD Graphics 750");
    let nv = pick_gpu(all, Some("NVIDIA GeForce RTX 3080 Ti")).unwrap();
    assert_eq!(nv.vram_mb, 12288);
}

#[test]
fn a_hint_nothing_matches_names_the_hinted_adapter_not_another_card() {
    let g = omnis_lens_bench::machine::Gpu {
        name: "NVIDIA GeForce RTX 3080 Ti".into(),
        ..Default::default()
    };
    let p = pick_gpu(vec![g], Some("Intel(R) Arc A770")).unwrap();
    assert_eq!(p.name, "Intel(R) Arc A770");
    assert_eq!(p.driver, "unknown");
}

#[test]
fn live_detect_fills_the_basics() {
    let m = detect();
    println!("{m:#?}");
    assert_ne!(m.os, "unknown");
    assert_ne!(m.cpu, "unknown");
    assert!(m.ram_gb > 0);
}
