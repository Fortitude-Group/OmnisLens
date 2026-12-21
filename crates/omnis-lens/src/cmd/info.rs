//! `oil info`: the GPUs OmnisLens can see and what the chosen one can do.

use omnis_lens_core::device::{AdapterChoice, CapabilityReport, list_blocking, open_blocking};
use serde_json::{Value, json};

use crate::errors::Failure;

/// What we show about each adapter, kept plain so rendering is testable without a GPU.
#[derive(Debug, Clone)]
pub struct AdapterLine {
    pub index: usize,
    pub name: String,
    pub device_type: String,
    pub backend: String,
}

fn mb(bytes: u64) -> String {
    format!("{} MB", bytes / (1024 * 1024))
}

fn yes_no(b: bool) -> &'static str {
    if b { "yes" } else { "no" }
}

pub fn render_text(adapters: &[AdapterLine], r: &CapabilityReport) -> String {
    let mut s = String::from("GPUs found\n");
    for a in adapters {
        let mark = if a.index == r.index && a.name == r.name {
            "*"
        } else {
            " "
        };
        s.push_str(&format!(
            " {mark} {}: {} ({}, {})\n",
            a.index, a.name, a.device_type, a.backend
        ));
    }
    s.push_str(&format!("\nUsing GPU {}: {}\n", r.index, r.name));
    let rows: [(&str, String); 17] = [
        ("Type", r.device_type.clone()),
        ("Backend", r.backend.clone()),
        (
            "Driver",
            format!("{} {}", r.driver, r.driver_info).trim().to_string(),
        ),
        ("Subgroups", yes_no(r.caps.subgroups).into()),
        (
            "Subgroup size",
            format!("{} to {}", r.caps.min_subgroup_size, r.caps.max_subgroup_size),
        ),
        ("16-bit floats", yes_no(r.caps.f16).into()),
        (
            "Matrix units (prefill)",
            yes_no(r.caps.coopmat || r.caps.coopmat8).into(),
        ),
        ("Push constants", yes_no(r.caps.immediates).into()),
        ("Timers inside passes", yes_no(r.caps.timestamps_in_passes).into()),
        ("Biggest buffer", mb(r.max_buffer_size)),
        ("Biggest storage binding", mb(r.max_storage_buffer_binding_size)),
        (
            "Storage buffers per stage",
            r.max_storage_buffers_per_shader_stage.to_string(),
        ),
        (
            "Workgroup memory",
            format!("{} KB", r.max_compute_workgroup_storage_size / 1024),
        ),
        (
            "Workgroup invocations",
            r.max_compute_invocations_per_workgroup.to_string(),
        ),
        ("Push constant bytes", r.max_immediate_size.to_string()),
        ("Vendor id", format!("{:#06x}", r.vendor)),
        ("Device id", format!("{:#06x}", r.device)),
    ];
    for (k, v) in rows {
        s.push_str(&format!("  {k:<26}{v}\n"));
    }
    s.push_str(&format!(
        "  {:<26}{}\n",
        "Features granted",
        r.granted_features.join(", ")
    ));
    s
}

pub fn render_json(adapters: &[AdapterLine], r: &CapabilityReport) -> Result<Value, Failure> {
    let list: Vec<Value> = adapters
        .iter()
        .map(
            |a| json!({"index": a.index, "name": a.name, "device_type": a.device_type, "backend": a.backend}),
        )
        .collect();
    Ok(json!({ "adapters": list, "chosen": serde_json::to_value(r)? }))
}

pub fn run(choice: &AdapterChoice, json_out: bool) -> Result<(), Failure> {
    let adapters: Vec<AdapterLine> = list_blocking(choice.backend)
        .iter()
        .enumerate()
        .map(|(index, i)| AdapterLine {
            index,
            name: i.name.clone(),
            device_type: format!("{:?}", i.device_type),
            backend: format!("{:?}", i.backend),
        })
        .collect();
    let gpu = open_blocking(choice)?;
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&render_json(&adapters, &gpu.report)?)?
        );
    } else {
        print!("{}", render_text(&adapters, &gpu.report));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use omnis_lens_core::device::Caps;

    fn report() -> CapabilityReport {
        CapabilityReport {
            index: 0,
            name: "Test GPU".into(),
            vendor: 0x10de,
            device: 0x2684,
            device_type: "DiscreteGpu".into(),
            backend: "Vulkan".into(),
            driver: "1.2.3".into(),
            driver_info: "".into(),
            caps: Caps {
                subgroups: true,
                f16: true,
                immediates: false,
                timestamps_in_passes: true,
                min_subgroup_size: 32,
                max_subgroup_size: 32,
                coopmat: true,
                coopmat8: false,
            },
            granted_features: vec!["SUBGROUP".into(), "SHADER_F16".into()],
            max_storage_buffer_binding_size: 2 << 30,
            max_buffer_size: 4 << 30,
            max_storage_buffers_per_shader_stage: 16,
            max_compute_workgroup_storage_size: 32768,
            max_compute_invocations_per_workgroup: 1024,
            max_immediate_size: 128,
        }
    }

    fn adapters() -> Vec<AdapterLine> {
        vec![AdapterLine {
            index: 0,
            name: "Test GPU".into(),
            device_type: "DiscreteGpu".into(),
            backend: "Vulkan".into(),
        }]
    }

    #[test]
    fn text_shows_gpu_backend_features_and_limits() {
        let t = render_text(&adapters(), &report());
        assert!(t.contains("* 0: Test GPU"));
        assert!(t.contains("Backend") && t.contains("Vulkan"));
        assert!(t.contains("32 to 32"));
        assert!(t.contains("4096 MB"));
        assert!(t.contains("SUBGROUP, SHADER_F16"));
    }

    #[test]
    fn json_carries_the_whole_capability_report() {
        let v = render_json(&adapters(), &report()).unwrap();
        assert_eq!(v["chosen"]["name"], "Test GPU");
        assert_eq!(v["chosen"]["caps"]["min_subgroup_size"], 32);
        assert_eq!(v["adapters"][0]["backend"], "Vulkan");
    }
}
