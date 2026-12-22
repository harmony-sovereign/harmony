use cudaforge::{KernelBuilder, Result};
use std::env;
use std::path::PathBuf;

const CUTILE_FEATURE: &str = "CARGO_FEATURE_CUTILE";
const DEFAULT_CUDA_ARCHS: &[u32] = &[61, 75, 86, 89];
const MIN_SUPPORTED_CUDA_CC: u32 = 60;

fn parse_single_cuda_arch(token: &str) -> std::result::Result<u32, String> {
    let lower = token.to_ascii_lowercase();
    let stripped = lower
        .strip_prefix("sm_")
        .or_else(|| lower.strip_prefix("compute_"))
        .unwrap_or(&lower);

    if let Some((maj_s, min_s)) = stripped.split_once('.') {
        if maj_s.is_empty()
            || min_s.len() != 1
            || !maj_s.bytes().all(|b| b.is_ascii_digit())
            || !min_s.bytes().all(|b| b.is_ascii_digit())
        {
            return Err(format!("invalid CUDA arch token '{token}'"));
        }
        let maj: u32 = maj_s
            .parse()
            .map_err(|_| format!("invalid CUDA arch major version in '{token}'"))?;
        let min: u32 = min_s
            .parse()
            .map_err(|_| format!("invalid CUDA arch minor version in '{token}'"))?;
        return Ok(maj * 10 + min);
    }

    if stripped.is_empty() || !stripped.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("invalid CUDA arch token '{token}'"));
    }
    stripped
        .parse::<u32>()
        .map_err(|_| format!("invalid CUDA arch token '{token}'"))
}

fn parse_cuda_arch_list(
    harmony_archs: Option<&str>,
    cuda_compute_cap: Option<&str>,
) -> std::result::Result<Vec<u32>, String> {
    let raw = match harmony_archs.map(str::trim).filter(|s| !s.is_empty()) {
        Some(s) => s,
        None => match cuda_compute_cap.map(str::trim).filter(|s| !s.is_empty()) {
            Some(s) => s,
            None => return Ok(DEFAULT_CUDA_ARCHS.to_vec()),
        },
    };

    let mut archs = Vec::new();
    for raw_tok in raw.split(',') {
        let tok = raw_tok.trim();
        if tok.is_empty() {
            return Err(format!("empty CUDA arch token in '{raw}'"));
        }
        let cc = parse_single_cuda_arch(tok)?;
        if cc < MIN_SUPPORTED_CUDA_CC {
            return Err(format!(
                "CUDA compute capability sm_{cc} is below minimum supported sm_{MIN_SUPPORTED_CUDA_CC}"
            ));
        }
        archs.push(cc);
    }

    archs.sort_unstable();
    archs.dedup();
    Ok(archs)
}

fn gencode_args_for_archs(archs: &[u32]) -> (usize, Vec<String>, bool) {
    let min_cc = archs[0];
    let max_cc = *archs.last().expect("non-empty archs");
    let mut extra_args = Vec::with_capacity(archs.len());
    for &cc in &archs[1..] {
        extra_args.push(format!("-gencode=arch=compute_{cc},code=sm_{cc}"));
    }
    // PTX virtual-architecture fallback for forward compatibility (e.g., Hopper/Blackwell).
    extra_args.push(format!(
        "-gencode=arch=compute_{max_cc},code=compute_{max_cc}"
    ));
    let disable_bf16 = max_cc < 80;
    (min_cc as usize, extra_args, disable_bf16)
}

fn main() -> Result<()> {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=src");
    println!("cargo::rerun-if-changed=src/compatibility.cuh");
    println!("cargo::rerun-if-changed=src/cuda_utils.cuh");
    println!("cargo::rerun-if-changed=src/binary_op_macros.cuh");
    println!("cargo::rerun-if-env-changed=HARMONY_CUDA_ARCHS");
    println!("cargo::rerun-if-env-changed=CUDA_COMPUTE_CAP");

    let harmony_archs = env::var("HARMONY_CUDA_ARCHS").ok();
    let cuda_cap = env::var("CUDA_COMPUTE_CAP").ok();
    let archs = parse_cuda_arch_list(harmony_archs.as_deref(), cuda_cap.as_deref())
        .unwrap_or_else(|err| panic!("invalid CUDA arch configuration: {err}"));
    let (base_cc, extra_gencodes, disable_bf16) = gencode_args_for_archs(&archs);
    println!("cargo:rustc-env=HARMONY_CUDA_MIN_CC={base_cc}");

    // Build for PTX targeting compute_<min_cc> for forward JIT compatibility across >= min_cc GPUs.
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let ptx_path = out_dir.join("ptx.rs");
    let bindings = KernelBuilder::new()
        .compute_cap(base_cc)
        .source_dir("src") // Scan src/ for .cu files
        .exclude(&["moe_*.cu", "mmvq_gguf.cu", "mmq_*.cu"]) // Exclude statically compiled kernels from ptx build
        .arg("--expt-relaxed-constexpr")
        .arg("-std=c++17")
        .arg("-O3")
        .build_ptx()?;

    bindings.write(&ptx_path)?;

    let mut moe_sources = vec![
        "src/moe/moe_gguf.cu",
        "src/moe/moe_wmma.cu",
        "src/moe/moe_wmma_gguf.cu",
        "src/mmvq_gguf.cu",
        "src/mmq_gguf/mmq_quantize.cu",
        "src/mmq_gguf/mmq_instance_q4_0.cu",
        "src/mmq_gguf/mmq_instance_q4_1.cu",
        "src/mmq_gguf/mmq_instance_q5_0.cu",
        "src/mmq_gguf/mmq_instance_q5_1.cu",
        "src/mmq_gguf/mmq_instance_q8_0.cu",
        "src/mmq_gguf/mmq_instance_q2_k.cu",
        "src/mmq_gguf/mmq_instance_q3_k.cu",
        "src/mmq_gguf/mmq_instance_q4_k.cu",
        "src/mmq_gguf/mmq_instance_q5_k.cu",
        "src/mmq_gguf/mmq_instance_q6_k.cu",
    ];
    if env::var_os(CUTILE_FEATURE).is_some() {
        moe_sources.push("src/moe/moe_align.cu");
    }

    let mut moe_builder = KernelBuilder::default()
        .compute_cap(base_cc)
        .source_files(moe_sources)
        .args(&extra_gencodes)
        .arg("--expt-relaxed-constexpr")
        .arg("-std=c++17")
        .arg("-O3");

    // Disable bf16 WMMA kernels only when no target arch supports sm_80+ (Ampere or newer).
    // Per-arch __CUDA_ARCH__ >= 800 guards in moe_wmma*.cu keep sm_61/sm_75 fatbin passes clean.
    if disable_bf16 {
        moe_builder = moe_builder.arg("-DNO_BF16_KERNEL");
    }

    let mut is_target_msvc = false;
    if let Ok(target) = std::env::var("TARGET") {
        if target.contains("msvc") {
            is_target_msvc = true;
            let target_features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
            let xcompiler_crt_flag = if target_features.split(',').any(|f| f == "crt-static") {
                "-Xcompiler=/MT"
            } else {
                "-Xcompiler=/MD"
            };
            moe_builder = moe_builder
                .arg("-D_USE_MATH_DEFINES")
                .arg(xcompiler_crt_flag);
        }
    }

    if !is_target_msvc {
        moe_builder = moe_builder.arg("-Xcompiler").arg("-fPIC");
    }

    moe_builder.build_lib(out_dir.join("libmoe.a"))?;
    println!("cargo:rustc-link-search={}", out_dir.display());
    println!("cargo:rustc-link-lib=moe");
    println!("cargo:rustc-link-lib=dylib=cudart");
    if !is_target_msvc {
        println!("cargo:rustc-link-lib=stdc++");
    }
    Ok(())
}
