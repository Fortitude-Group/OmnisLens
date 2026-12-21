//! Machine record (T080): GPU, VRAM, driver, backend API, OS, CPU, RAM, power, clocks.
//!
//! Everything is read by shelling out to standard OS tools (each with a timeout) and parsing their
//! text. Whatever cannot be read says "unknown" or 0 with a reason, never a guess. The parsers are
//! plain functions over text so they are tested on every platform with captured samples.

use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::proc::probe;

const T: Duration = Duration::from_secs(20);
const UNKNOWN: &str = "unknown";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Machine {
    pub gpu: String,
    pub vram_mb: u64,
    pub driver: String,
    pub backend_api: String,
    pub os: String,
    pub cpu: String,
    pub ram_gb: u64,
    pub power: String,
    pub clocks: String,
}

impl Machine {
    /// Every field says "unknown" rather than a number that reads as a measurement.
    pub fn unknown() -> Self {
        let u = || UNKNOWN.to_string();
        Machine {
            gpu: u(),
            vram_mb: 0,
            driver: u(),
            backend_api: u(),
            os: u(),
            cpu: u(),
            ram_gb: 0,
            power: u(),
            clocks: u(),
        }
    }
}

/// One GPU as the OS reports it.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Gpu {
    pub name: String,
    pub vram_mb: u64,
    pub driver: String,
    pub sm_clock_mhz: Option<u32>,
    pub sm_clock_max_mhz: Option<u32>,
    pub cuda: Option<String>,
}

/// `nvidia-smi --query-gpu=name,memory.total,driver_version,clocks.sm,clocks.max.sm --format=csv,noheader,nounits`
pub fn parse_nvidia_smi_csv(text: &str) -> Vec<Gpu> {
    text.lines()
        .filter_map(|l| {
            let f: Vec<&str> = l.split(',').map(str::trim).collect();
            if f.len() < 3 || f[0].is_empty() {
                return None;
            }
            Some(Gpu {
                name: f[0].to_string(),
                vram_mb: f[1].parse().unwrap_or(0),
                driver: f[2].to_string(),
                sm_clock_mhz: f.get(3).and_then(|s| s.parse().ok()),
                sm_clock_max_mhz: f.get(4).and_then(|s| s.parse().ok()),
                cuda: None,
            })
        })
        .collect()
}

/// `CUDA Version: 12.4` (or `CUDA UMD Version: 13.3` on newer drivers) from the `nvidia-smi` banner.
pub fn parse_cuda_version(text: &str) -> Option<String> {
    let rest = &text[text.find("CUDA ")?..];
    let i = rest.find("Version:")?;
    rest[i + 8..].split_whitespace().next().map(str::to_string)
}

/// `Vulkan Instance Version: 1.4.341` from `vulkaninfo --summary`.
pub fn parse_vulkan_version(text: &str) -> Option<String> {
    text.lines().find_map(|l| {
        let (k, v) = l.split_once(':')?;
        k.trim()
            .eq_ignore_ascii_case("Vulkan Instance Version")
            .then(|| v.trim().to_string())
    })
}

/// `PRETTY_NAME="Ubuntu 24.04.1 LTS"` from /etc/os-release.
pub fn parse_os_release(text: &str) -> Option<String> {
    text.lines()
        .find_map(|l| l.strip_prefix("PRETTY_NAME="))
        .map(|v| v.trim().trim_matches('"').to_string())
}

/// `model name : AMD Ryzen ...` from /proc/cpuinfo.
pub fn parse_cpuinfo(text: &str) -> Option<String> {
    text.lines().find_map(|l| {
        let (k, v) = l.split_once(':')?;
        (k.trim() == "model name").then(|| v.trim().to_string())
    })
}

/// `MemTotal:  65793348 kB` from /proc/meminfo, in bytes.
pub fn parse_meminfo_bytes(text: &str) -> Option<u64> {
    let l = text.lines().find(|l| l.starts_with("MemTotal:"))?;
    let kb: u64 = l.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}

/// `Now drawing from 'AC Power'` from `pmset -g batt`.
pub fn parse_pmset_source(text: &str) -> Option<String> {
    let l = text.lines().find(|l| l.contains("Now drawing from"))?;
    let a = l.find('\'')?;
    let b = l.rfind('\'')?;
    (b > a).then(|| l[a + 1..b].to_string())
}

/// `Power Scheme GUID: 8c5e7fda-...  (High performance)` from `powercfg /getactivescheme`.
pub fn parse_powercfg(text: &str) -> Option<String> {
    let a = text.find('(')?;
    let b = text.rfind(')')?;
    (b > a).then(|| text[a + 1..b].to_string())
}

fn gb(bytes: u64) -> u64 {
    (bytes as f64 / (1u64 << 30) as f64).round() as u64
}

// Used by the Windows and Linux probes only.
#[cfg(not(target_os = "macos"))]
fn nvidia_gpus() -> Vec<Gpu> {
    let csv = probe(
        "nvidia-smi",
        &[
            "--query-gpu=name,memory.total,driver_version,clocks.sm,clocks.max.sm",
            "--format=csv,noheader,nounits",
        ],
        T,
    );
    let cuda = probe("nvidia-smi", &[], T).and_then(|t| parse_cuda_version(&t));
    csv.map(|t| parse_nvidia_smi_csv(&t))
        .unwrap_or_default()
        .into_iter()
        .map(|g| Gpu {
            cuda: cuda.clone(),
            ..g
        })
        .collect()
}

// Used by the Windows and Linux probes only.
#[cfg(not(target_os = "macos"))]
fn backend_api(gpu: &Gpu) -> String {
    let mut parts = Vec::new();
    if let Some(v) = probe("vulkaninfo", &["--summary"], T).and_then(|t| parse_vulkan_version(&t)) {
        parts.push(format!("Vulkan {v}"));
    }
    if let Some(c) = &gpu.cuda {
        parts.push(format!("CUDA {c} (driver)"));
    }
    if parts.is_empty() {
        "unknown (vulkaninfo not available)".into()
    } else {
        parts.join(", ")
    }
}

// Used by the Windows and Linux probes only.
#[cfg(not(target_os = "macos"))]
fn clocks(gpu: &Gpu) -> String {
    match (gpu.sm_clock_mhz, gpu.sm_clock_max_mhz) {
        (Some(c), Some(m)) => {
            format!("sm {c} MHz at detection (max {m} MHz); lock state not queried")
        }
        _ => "not queried (no vendor tool)".into(),
    }
}

/// Every GPU the probes saw: the vendor tool's cards first (nvidia-smi knows the real VRAM, WMI
/// caps it at 4 GB), then any card from the generic list the vendor tool doesn't cover, such as the
/// integrated GPU beside a discrete NVIDIA card.
pub fn merge_gpus(vendor: Vec<Gpu>, generic: Vec<Gpu>) -> Vec<Gpu> {
    let mut all = vendor;
    for g in generic {
        let n = g.name.to_lowercase();
        if !n.is_empty() && !all.iter().any(|v| v.name.to_lowercase() == n) {
            all.push(g);
        }
    }
    all
}

/// Pick the GPU to describe: the one whose name contains `hint`, else the first NVIDIA or AMD
/// card, else the first listed. With a hint that matches nothing, the record names the hinted
/// adapter with its details unknown: a benchmark must never be labelled with a card it didn't
/// run on.
pub fn pick_gpu(gpus: Vec<Gpu>, hint: Option<&str>) -> Option<Gpu> {
    if let Some(h) = hint {
        let hl = h.to_lowercase();
        return Some(
            gpus.iter()
                .find(|g| g.name.to_lowercase().contains(&hl))
                .cloned()
                .unwrap_or_else(|| Gpu {
                    name: h.to_string(),
                    driver: UNKNOWN.into(),
                    ..Default::default()
                }),
        );
    }
    gpus.iter()
        .find(|g| {
            let n = g.name.to_lowercase();
            n.contains("nvidia") || n.contains("amd") || n.contains("radeon")
        })
        .cloned()
        .or_else(|| gpus.into_iter().next())
}

#[cfg(windows)]
fn windows(hint: Option<&str>) -> Machine {
    const SCRIPT: &str = "$o=Get-CimInstance Win32_OperatingSystem;$c=Get-CimInstance Win32_Processor|Select-Object -First 1;$s=Get-CimInstance Win32_ComputerSystem;$g=@(Get-CimInstance Win32_VideoController|ForEach-Object{@{name=$_.Name;ram=$_.AdapterRAM;drv=$_.DriverVersion}});$b=@(Get-CimInstance Win32_Battery|ForEach-Object{$_.BatteryStatus});[pscustomobject]@{os=$o.Caption;ver=$o.Version;cpu=$c.Name;ram=$s.TotalPhysicalMemory;gpus=$g;bat=$b}|ConvertTo-Json -Depth 4 -Compress";
    let mut m = Machine::unknown();
    let v: serde_json::Value = probe(
        "powershell",
        &["-NoProfile", "-NonInteractive", "-Command", SCRIPT],
        Duration::from_secs(45),
    )
    .and_then(|t| serde_json::from_str(&t).ok())
    .unwrap_or_default();
    let s = |k: &str| v[k].as_str().map(|x| x.trim().to_string());
    if let (Some(os), Some(ver)) = (s("os"), s("ver")) {
        m.os = format!("{os} {ver}");
    }
    m.cpu = s("cpu").unwrap_or(m.cpu);
    m.ram_gb = v["ram"].as_u64().map(gb).unwrap_or(0);
    // WMI's AdapterRAM is a 32-bit field and caps at 4 GB, so nvidia-smi is preferred.
    let wmi = v["gpus"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|g| Gpu {
            name: g["name"].as_str().unwrap_or("").to_string(),
            vram_mb: g["ram"].as_u64().unwrap_or(0) / (1 << 20),
            driver: g["drv"].as_str().unwrap_or(UNKNOWN).to_string(),
            ..Default::default()
        })
        .collect();
    let gpus = merge_gpus(nvidia_gpus(), wmi);
    apply_gpu(&mut m, pick_gpu(gpus, hint));
    let scheme = probe("powercfg", &["/getactivescheme"], T).and_then(|t| parse_powercfg(&t));
    let source = match v["bat"].as_array() {
        Some(b) if b.is_empty() => "AC (no battery)".to_string(),
        // BatteryStatus 1 = discharging; anything else (charging, full, on AC) is mains.
        Some(b) if b.iter().any(|x| x.as_u64() == Some(1)) => "BATTERY".to_string(),
        Some(_) => "AC".to_string(),
        None => "power source unknown".to_string(),
    };
    m.power = format!(
        "{source}, {}",
        scheme.unwrap_or_else(|| "power plan unknown".into())
    );
    m
}

// Used by the Windows and Linux probes only.
#[cfg(not(target_os = "macos"))]
fn apply_gpu(m: &mut Machine, g: Option<Gpu>) {
    if let Some(g) = g {
        m.backend_api = backend_api(&g);
        m.clocks = clocks(&g);
        m.gpu = g.name;
        m.vram_mb = g.vram_mb;
        m.driver = g.driver;
    }
}

#[cfg(target_os = "macos")]
fn macos(_hint: Option<&str>) -> Machine {
    let mut m = Machine::unknown();
    let sw = probe("sw_vers", &["-productVersion"], T);
    m.os = sw.map(|v| format!("macOS {v}")).unwrap_or(m.os);
    m.cpu = probe("sysctl", &["-n", "machdep.cpu.brand_string"], T).unwrap_or(m.cpu);
    let mem = probe("sysctl", &["-n", "hw.memsize"], T).and_then(|t| t.parse::<u64>().ok());
    m.ram_gb = mem.map(gb).unwrap_or(0);
    // Apple silicon: the GPU is the SoC and shares unified memory, so vram_mb is the RAM.
    m.gpu = probe(
        "system_profiler",
        &["SPDisplaysDataType"],
        Duration::from_secs(45),
    )
    .and_then(|t| {
        t.lines().find_map(|l| {
            l.trim()
                .strip_prefix("Chipset Model:")
                .map(|v| v.trim().to_string())
        })
    })
    .unwrap_or_else(|| m.cpu.clone());
    m.vram_mb = mem.map(|b| b / (1 << 20)).unwrap_or(0);
    m.driver = "built into macOS".into();
    m.backend_api = "Metal".into();
    let src = probe("pmset", &["-g", "batt"], T).and_then(|t| parse_pmset_source(&t));
    m.power = src.unwrap_or_else(|| "power source unknown".into());
    m.clocks = "not queried (not exposed without root)".into();
    m
}

#[cfg(all(unix, not(target_os = "macos")))]
fn linux(hint: Option<&str>) -> Machine {
    let read = |p: &str| std::fs::read_to_string(p).ok();
    let mut m = Machine::unknown();
    let name = read("/etc/os-release").and_then(|t| parse_os_release(&t));
    let kernel = probe("uname", &["-r"], T);
    m.os = match (name, kernel) {
        (Some(n), Some(k)) => format!("{n} (kernel {k})"),
        (Some(n), None) => n,
        (None, Some(k)) => format!("Linux kernel {k}"),
        _ => m.os,
    };
    m.cpu = read("/proc/cpuinfo")
        .and_then(|t| parse_cpuinfo(&t))
        .unwrap_or(m.cpu);
    m.ram_gb = read("/proc/meminfo")
        .and_then(|t| parse_meminfo_bytes(&t))
        .map(gb)
        .unwrap_or(0);
    let mut gpus = nvidia_gpus();
    if gpus.is_empty() {
        // No vendor tool: name from lspci, memory and driver unknown.
        gpus = probe("lspci", &[], T)
            .map(|t| {
                t.lines()
                    .filter(|l| l.contains("VGA compatible") || l.contains("3D controller"))
                    .filter_map(|l| l.split_once(": ").map(|x| x.1.to_string()))
                    .map(|name| Gpu {
                        name,
                        driver: UNKNOWN.into(),
                        ..Default::default()
                    })
                    .collect()
            })
            .unwrap_or_default();
    }
    apply_gpu(&mut m, pick_gpu(gpus, hint));
    let mains = std::fs::read_dir("/sys/class/power_supply")
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| std::fs::read_to_string(e.path().join("online")).ok())
        .map(|s| s.trim() == "1")
        .collect::<Vec<_>>();
    let gov = read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").map(|g| g.trim().to_string());
    m.power = format!(
        "{}, governor {}",
        if mains.is_empty() {
            "AC (no supply info)"
        } else if mains.contains(&true) {
            "AC"
        } else {
            "BATTERY"
        },
        gov.unwrap_or_else(|| UNKNOWN.into())
    );
    m
}

/// Read the machine record for the card whose name contains `gpu_hint` (the first NVIDIA or AMD
/// card, else the first listed, when `None`).
pub fn detect_for(gpu_hint: Option<&str>) -> Machine {
    #[cfg(windows)]
    {
        windows(gpu_hint)
    }
    #[cfg(target_os = "macos")]
    {
        macos(gpu_hint)
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        linux(gpu_hint)
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = gpu_hint;
        Machine::unknown()
    }
}

/// [detect_for] with no hint.
pub fn detect() -> Machine {
    detect_for(None)
}
