use super::*;

#[test]
fn test_parse_cuda_arch_list_default_matrix() {
    let archs = parse_cuda_arch_list(None, None).expect("default matrix");
    assert_eq!(archs, vec![61, 75, 86, 89]);
    assert_eq!(archs.first().copied(), Some(61));
    assert_eq!(archs.last().copied(), Some(89));
}

#[test]
fn test_parse_cuda_arch_list_custom_and_prefixed() {
    let archs =
        parse_cuda_arch_list(Some("sm_86, 61, 7.5, sm_61"), None).expect("custom prefixed archs");
    assert_eq!(archs, vec![61, 75, 86]);
}

#[test]
fn test_parse_cuda_arch_list_fallback_cuda_compute_cap() {
    let archs = parse_cuda_arch_list(None, Some("75")).expect("CUDA_COMPUTE_CAP fallback");
    assert_eq!(archs, vec![75]);
}

#[test]
fn test_parse_cuda_arch_list_rejects_pre_pascal_and_invalid() {
    assert!(parse_cuda_arch_list(Some("52,61"), None).is_err());
    assert!(parse_cuda_arch_list(Some("abc"), None).is_err());
    assert!(parse_cuda_arch_list(Some("61,,75"), None).is_err());
    assert!(parse_cuda_arch_list(Some("   "), None).is_ok()); // treated as unset -> default
}

#[test]
fn test_is_gpu_cc_supported_matrix() {
    assert!(is_gpu_cc_supported(61, Some(61)));
    assert!(is_gpu_cc_supported(75, Some(61)));
    assert!(!is_gpu_cc_supported(52, Some(61)));
    assert!(is_gpu_cc_supported(61, None));
}

#[test]
fn test_gencode_args_for_archs_default_and_no_bf16() {
    let (base_cc, extra, disable_bf16) =
        gencode_args_for_archs(&[61, 75, 86, 89]).expect("default gencode");
    assert_eq!(base_cc, 61);
    assert_eq!(
        extra,
        vec![
            "-gencode=arch=compute_75,code=sm_75",
            "-gencode=arch=compute_86,code=sm_86",
            "-gencode=arch=compute_89,code=sm_89",
            "-gencode=arch=compute_89,code=compute_89",
        ]
    );
    assert!(!disable_bf16);

    let (base_cc2, extra2, disable_bf16_2) =
        gencode_args_for_archs(&[61, 75]).expect("pascal+turing gencode");
    assert_eq!(base_cc2, 61);
    assert_eq!(
        extra2,
        vec![
            "-gencode=arch=compute_75,code=sm_75",
            "-gencode=arch=compute_75,code=compute_75",
        ]
    );
    assert!(disable_bf16_2);
}

#[test]
fn test_vendor_compatibility_cuh_has_pascal_half_atomic_add_cas() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../vendor/candle-kernels/src/compatibility.cuh"
    );
    let src = std::fs::read_to_string(path).expect("read vendor compatibility.cuh");
    assert!(
        src.contains("__CUDA_ARCH__ < 700") && src.contains("atomicCAS(address_as_ui"),
        "compatibility.cuh must implement 32-bit aligned atomicCAS fallback for __half atomicAdd on __CUDA_ARCH__ < 700"
    );
    assert!(
        !src.contains("//__device__ __half atomicAdd(__half *address, __half val)"),
        "compatibility.cuh must not leave __half atomicAdd commented out"
    );
}

#[test]
fn test_vendor_moe_wmma_guards_pascal_and_turing_bf16() {
    for rel in [
        "/../../vendor/candle-kernels/src/moe/moe_wmma.cu",
        "/../../vendor/candle-kernels/src/moe/moe_wmma_gguf.cu",
    ] {
        let path = format!("{}{}", env!("CARGO_MANIFEST_DIR"), rel);
        let src = std::fs::read_to_string(&path).expect("read vendor moe_wmma file");
        assert!(
            src.contains("__CUDA_ARCH__ >= 700"),
            "{rel} must guard half WMMA with __CUDA_ARCH__ >= 700"
        );
        assert!(
            src.contains("__CUDA_ARCH__ >= 800"),
            "{rel} must guard bf16 WMMA with __CUDA_ARCH__ >= 800"
        );
        assert!(
            src.contains("__trap()"),
            "{rel} must fail loudly with __trap() on unsupported __CUDA_ARCH__"
        );
    }
}

#[test]
fn test_vendor_candle_kernels_build_rs_exports_min_cc_and_multi_arch_gencode() {
    let build_rs_path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../vendor/candle-kernels/build.rs"
    );
    let build_rs = std::fs::read_to_string(build_rs_path).expect("read vendor build.rs");
    assert!(build_rs.contains("HARMONY_CUDA_ARCHS"));
    assert!(build_rs.contains("HARMONY_CUDA_MIN_CC="));
    assert!(build_rs.contains("-gencode=arch=compute_"));

    let lib_rs_path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../vendor/candle-kernels/src/lib.rs"
    );
    let lib_rs = std::fs::read_to_string(lib_rs_path).expect("read vendor lib.rs");
    assert!(lib_rs.contains("pub const HARMONY_CUDA_MIN_CC: u32"));
}
