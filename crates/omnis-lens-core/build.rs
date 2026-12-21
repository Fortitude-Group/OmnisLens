//! Generates the kernel source table from every `src/kernels/*.wgsl` file, so adding a kernel
//! never means editing a shared list (parallel lanes each add their own files).

use std::{env, fs, path::Path};

fn main() {
    let dir = Path::new("src/kernels");
    println!("cargo:rerun-if-changed=src/kernels");
    let mut names: Vec<String> = fs::read_dir(dir)
        .expect("src/kernels exists")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "wgsl"))
        .map(|p| p.file_stem().unwrap().to_string_lossy().into_owned())
        .collect();
    names.sort();
    let mut out = String::from("/// (name, WGSL source) for every kernel file, sorted by name.\n");
    out.push_str("pub static SOURCES: &[(&str, &str)] = &[\n");
    let root = env::var("CARGO_MANIFEST_DIR").unwrap().replace('\\', "/");
    for n in &names {
        println!("cargo:rerun-if-changed=src/kernels/{n}.wgsl");
        out.push_str(&format!(
            "    (\"{n}\", include_str!(\"{root}/src/kernels/{n}.wgsl\")),\n"
        ));
    }
    out.push_str("];\n");
    fs::write(
        Path::new(&env::var("OUT_DIR").unwrap()).join("kernel_sources.rs"),
        out,
    )
    .unwrap();
}
