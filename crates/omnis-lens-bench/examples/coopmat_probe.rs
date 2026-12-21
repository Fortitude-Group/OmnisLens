//! M3: list the cooperative-matrix shapes wgpu reports for every adapter (tasks.md T015).
//! `cargo run --release -p omnis-lens-bench --example coopmat_probe`

fn main() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    for a in pollster::block_on(instance.enumerate_adapters(wgpu::Backends::PRIMARY)) {
        let i = a.get_info();
        let has = a
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX);
        println!(
            "{} [{:?}] experimental_cooperative_matrix feature: {has}",
            i.name, i.backend
        );
        for p in a.cooperative_matrix_properties() {
            println!("  {p:?}");
        }
    }
}
