//! Tests for [`crate::kv_cache`] (`KvCacheDType`, `KvCacheConfig`, geometry validation).

use super::*;

#[test]
fn kv_cache_dtype_parses_aliases_and_displays_canonical_slugs() {
    for (input, expected) in [
        ("f16", KvCacheDType::F16),
        ("fp16", KvCacheDType::F16),
        ("F16", KvCacheDType::F16),
        ("FP16", KvCacheDType::F16),
        ("q8_0", KvCacheDType::Q8_0),
        ("q8", KvCacheDType::Q8_0),
        ("Q8_0", KvCacheDType::Q8_0),
        ("q4_0", KvCacheDType::Q4_0),
        ("q4", KvCacheDType::Q4_0),
        ("Q4_0", KvCacheDType::Q4_0),
    ] {
        assert_eq!(input.parse::<KvCacheDType>().unwrap(), expected);
    }

    assert_eq!(KvCacheDType::F16.to_string(), "f16");
    assert_eq!(KvCacheDType::Q8_0.to_string(), "q8_0");
    assert_eq!(KvCacheDType::Q4_0.to_string(), "q4_0");
    assert!("q4_k".parse::<KvCacheDType>().is_err());
    assert!("bf16".parse::<KvCacheDType>().is_err());
}

#[test]
fn kv_cache_dtype_block_sizes_and_savings_match_spec() {
    assert_eq!(KvCacheDType::F16.block_size(), 1);
    assert_eq!(KvCacheDType::F16.block_bytes(), 2);
    assert!(!KvCacheDType::F16.is_quantized());
    assert!((KvCacheDType::F16.approx_savings_pct_vs_f16() - 0.0).abs() < 1e-4);

    assert_eq!(KvCacheDType::Q8_0.block_size(), 32);
    assert_eq!(KvCacheDType::Q8_0.block_bytes(), 34);
    assert!(KvCacheDType::Q8_0.is_quantized());
    assert!((KvCacheDType::Q8_0.approx_savings_pct_vs_f16() - 46.875).abs() < 1e-4);

    assert_eq!(KvCacheDType::Q4_0.block_size(), 32);
    assert_eq!(KvCacheDType::Q4_0.block_bytes(), 18);
    assert!(KvCacheDType::Q4_0.is_quantized());
    assert!((KvCacheDType::Q4_0.approx_savings_pct_vs_f16() - 71.875).abs() < 1e-4);
}

#[test]
fn kv_cache_dtype_validates_head_dim_divisibility() {
    for head_dim in [64, 96, 128, 256] {
        assert!(KvCacheDType::F16.validate_head_dim(head_dim).is_ok());
        assert!(KvCacheDType::Q8_0.validate_head_dim(head_dim).is_ok());
        assert!(KvCacheDType::Q4_0.validate_head_dim(head_dim).is_ok());
    }

    for invalid in [0, 80, 100, 31, 33] {
        assert!(KvCacheDType::Q8_0.validate_head_dim(invalid).is_err());
        assert!(KvCacheDType::Q4_0.validate_head_dim(invalid).is_err());
    }
    assert!(KvCacheDType::F16.validate_head_dim(0).is_err());
    assert!(KvCacheDType::F16.validate_head_dim(80).is_ok());
}

#[test]
fn kv_cache_config_validates_geometry_and_overflow() {
    let cfg = KvCacheConfig::new(KvCacheDType::Q8_0, KvCacheDType::Q4_0, 1024 * 1024, 2048);
    assert!(cfg.validate_geometry(28, 2, 128).is_ok());

    let per_tok = cfg.per_token_bytes(28, 2, 128).unwrap();
    // K: 4 blocks * 34B = 136B; V: 4 blocks * 18B = 72B => 208B per head * 2 * 28 = 11648B
    assert_eq!(per_tok, 28 * 2 * (136 + 72));

    let fp16_tok = KvCacheConfig::fp16_per_token_bytes(28, 2, 128).unwrap();
    assert_eq!(fp16_tok, 28 * 2 * 128 * 4);

    // Zero dimensions fail cleanly.
    assert!(cfg.validate_geometry(0, 2, 128).is_err());
    assert!(cfg.validate_geometry(28, 0, 128).is_err());
    assert!(cfg.validate_geometry(28, 2, 0).is_err());
    assert!(cfg.validate_geometry(28, 2, 80).is_err());

    // Overflow fails cleanly without panic.
    assert!(cfg.per_token_bytes(usize::MAX, 2, 128).is_err());
    assert!(KvCacheConfig::fp16_per_token_bytes(usize::MAX, 2, 128).is_err());
}

#[test]
fn kv_cache_config_default_is_f16() {
    let def = KvCacheConfig::default();
    assert_eq!(def.cache_type_k, KvCacheDType::F16);
    assert_eq!(def.cache_type_v, KvCacheDType::F16);
    assert!(def.max_bytes > 0);
    assert!(def.max_tokens > 0);
}

#[test]
fn kv_cache_overflow_edge_cases_are_rejected() {
    assert!(KvCacheDType::F16.row_bytes(usize::MAX).is_err());

    let cfg = KvCacheConfig::new(KvCacheDType::Q8_0, KvCacheDType::Q8_0, u64::MAX, 16);
    assert!(cfg.per_token_bytes(usize::MAX, usize::MAX, 64).is_err());
    assert!(cfg.per_token_bytes(u64::MAX as usize / 2, 4, 64).is_err());
    // heads_x_layers fits, final multiply overflows u64
    let big_layers = (u64::MAX as usize) / 128;
    assert!(cfg.per_token_bytes(big_layers, 2, 64).is_err());
    assert!(KvCacheConfig::fp16_per_token_bytes(big_layers, 2, 64).is_err());
    assert!(KvCacheDType::Q8_0.validate_head_dim(usize::MAX).is_err());
}
