//! Pure-Rust CUDA architecture matrix parsing, `-gencode` argument generation,
//! and compile-time minimum compute capability metadata.
//!
//! Kept free of `nvcc` or CUDA driver dependencies so it is 100% unit-testable
//! on CPU-only CI hosts.

/// Default NVIDIA SM compute capability targets compiled into multi-arch binaries:
/// Pascal (`sm_61`), Turing (`sm_75`), Ampere (`sm_86`), and Ada Lovelace (`sm_89`).
pub const DEFAULT_CUDA_ARCHS: &[u32] = &[61, 75, 86, 89];

/// Minimum supported NVIDIA SM compute capability (`sm_60` Pascal).
pub const MIN_SUPPORTED_CUDA_CC: u32 = 60;

/// Minimum NVIDIA SM compute capability (e.g., `Some(61)` for `sm_61`) compiled into
/// static CUDA kernels when the `cuda` feature is enabled; `None` on non-CUDA builds.
#[cfg(feature = "cuda")]
pub const HARMONY_CUDA_MIN_CC: Option<u32> = parse_const_u32(option_env!("HARMONY_CUDA_MIN_CC"));

/// Minimum NVIDIA SM compute capability compiled into static CUDA kernels;
/// `None` when the `cuda` feature is disabled.
#[cfg(not(feature = "cuda"))]
pub const HARMONY_CUDA_MIN_CC: Option<u32> = None;

#[cfg(feature = "cuda")]
const fn parse_const_u32(raw: Option<&str>) -> Option<u32> {
    let Some(s) = raw else {
        return None;
    };
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let mut acc: u32 = 0;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b < b'0' || b > b'9' {
            return None;
        }
        acc = acc * 10 + (b - b'0') as u32;
        i += 1;
    }
    Some(acc)
}

/// Parses `HARMONY_CUDA_ARCHS` (with `CUDA_COMPUTE_CAP` fallback) into a sorted,
/// deduplicated list of SM numeric compute capabilities (`>= 60`).
pub fn parse_cuda_arch_list(
    harmony_archs: Option<&str>,
    cuda_compute_cap: Option<&str>,
) -> Result<Vec<u32>, String> {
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

fn parse_single_cuda_arch(token: &str) -> Result<u32, String> {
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

/// Computes `(base_cc, extra_gencode_args, disable_bf16)` for `cudaforge::KernelBuilder`
/// from a sorted, non-empty slice of SM compute capabilities.
pub fn gencode_args_for_archs(archs: &[u32]) -> Result<(usize, Vec<String>, bool), String> {
    let Some(&min_cc) = archs.first() else {
        return Err("CUDA arch list must not be empty".to_string());
    };
    let Some(&max_cc) = archs.last() else {
        return Err("CUDA arch list must not be empty".to_string());
    };

    let mut extra_args = Vec::with_capacity(archs.len());
    for &cc in &archs[1..] {
        extra_args.push(format!("-gencode=arch=compute_{cc},code=sm_{cc}"));
    }
    // PTX virtual-architecture fallback for forward compatibility (e.g., Hopper/Blackwell).
    extra_args.push(format!(
        "-gencode=arch=compute_{max_cc},code=compute_{max_cc}"
    ));

    let disable_bf16 = max_cc < 80;
    Ok((min_cc as usize, extra_args, disable_bf16))
}

/// Returns `true` if a GPU with compute capability `device_cc` satisfies `min_cc`.
pub fn is_gpu_cc_supported(device_cc: u32, min_cc: Option<u32>) -> bool {
    match min_cc {
        Some(min) => device_cc >= min,
        None => true,
    }
}

#[cfg(test)]
#[path = "cuda_arch_tests.rs"]
mod tests;
