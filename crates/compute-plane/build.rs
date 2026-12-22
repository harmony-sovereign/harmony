//! Build script for `compute-plane`: exports `HARMONY_CUDA_MIN_CC` when the
//! `cuda` feature is enabled.

#[allow(dead_code)]
#[path = "src/cuda_arch.rs"]
mod cuda_arch;

fn main() {
    println!("cargo:rerun-if-env-changed=HARMONY_CUDA_ARCHS");
    println!("cargo:rerun-if-env-changed=CUDA_COMPUTE_CAP");

    if std::env::var_os("CARGO_FEATURE_CUDA").is_some() {
        let harmony_archs = std::env::var("HARMONY_CUDA_ARCHS").ok();
        let cuda_cap = std::env::var("CUDA_COMPUTE_CAP").ok();
        let archs = cuda_arch::parse_cuda_arch_list(harmony_archs.as_deref(), cuda_cap.as_deref())
            .unwrap_or_else(|err| panic!("invalid CUDA arch configuration: {err}"));
        if let Some(&min_cc) = archs.first() {
            println!("cargo:rustc-env=HARMONY_CUDA_MIN_CC={min_cc}");
        }
    }
}
