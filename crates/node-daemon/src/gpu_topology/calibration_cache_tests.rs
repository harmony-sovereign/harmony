use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

fn with_warn_subscriber<F: FnOnce()>(f: F) {
    let sub = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::WARN)
        .with_test_writer()
        .finish();
    tracing::subscriber::with_default(sub, f);
}

struct CountingProbe {
    calls: AtomicUsize,
    fail: bool,
    gemv_gflops: f32,
    mem_bw_gbps: f32,
}

impl CountingProbe {
    fn ok(gemv_gflops: f32, mem_bw_gbps: f32) -> Self {
        Self {
            calls: AtomicUsize::new(0),
            fail: false,
            gemv_gflops,
            mem_bw_gbps,
        }
    }

    fn failing() -> Self {
        Self {
            calls: AtomicUsize::new(0),
            fail: true,
            gemv_gflops: 0.0,
            mem_bw_gbps: 0.0,
        }
    }

    fn call_count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl CalibrationProbe for CountingProbe {
    fn probe(&self, key: &CalibrationKey) -> Result<CalibrationMetrics, CalibrationError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if self.fail {
            return Err(CalibrationError::ProbeFailed(
                "cuda unavailable".to_string(),
            ));
        }
        Ok(CalibrationMetrics {
            gemv_gflops: self.gemv_gflops,
            mem_bw_gbps: self.mem_bw_gbps,
            router_ms: 0.45,
            best_cpu_repack: true,
            p_state_tag: key.p_state_tag.clone(),
        })
    }
}

fn temp_cache_path(tag: &str) -> PathBuf {
    let uniq = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    std::env::temp_dir()
        .join(format!("harmony-cal-test-{tag}-{uniq}"))
        .join("calibration-v1.json")
}

fn sample_key(driver: &str, p_state: &str) -> CalibrationKey {
    CalibrationKey {
        gpu_uuid: "GPU-1070-bbbb-2222".to_string(),
        sm_arch: 61,
        driver_version: driver.to_string(),
        cpu_isa: "x86_64-avx2".to_string(),
        p_state_tag: p_state.to_string(),
    }
}

#[test]
fn cache_hit_skips_probe_and_driver_or_pstate_change_invalidates() {
    let path = temp_cache_path("hit-invalidate");
    let cache = CalibrationCache::new(CalibrationCacheConfig {
        cache_path: path.clone(),
        ttl_secs: 3600,
        enabled: true,
    });
    let probe = CountingProbe::ok(512.0, 224.0);
    let key1 = sample_key("560.35.03", "P2");

    let first = cache.load_or_probe(&key1, &probe, 1_000);
    assert_eq!(first.source, CalibrationSource::ProbedAndCached);
    assert_eq!(probe.call_count(), 1);
    assert!((first.metrics.mem_bw_gbps - 224.0).abs() < 1e-3);

    // Same key within TTL -> cache hit, probe NOT called again.
    let second = cache.load_or_probe(&key1, &probe, 2_000);
    assert_eq!(second.source, CalibrationSource::CacheHit);
    assert_eq!(probe.call_count(), 1);

    // P-state change -> cache miss, re-probes.
    let key_p8 = sample_key("560.35.03", "P8");
    let third = cache.load_or_probe(&key_p8, &probe, 2_100);
    assert_eq!(third.source, CalibrationSource::ProbedAndCached);
    assert_eq!(probe.call_count(), 2);

    // Driver version change -> cache miss, re-probes.
    let key_drv = sample_key("565.57.01", "P2");
    let fourth = cache.load_or_probe(&key_drv, &probe, 2_200);
    assert_eq!(fourth.source, CalibrationSource::ProbedAndCached);
    assert_eq!(probe.call_count(), 3);

    // TTL expired on key1 -> re-probes.
    let expired = cache.load_or_probe(&key1, &probe, 1_000 + 3600);
    assert_eq!(expired.source, CalibrationSource::ProbedAndCached);
    assert_eq!(probe.call_count(), 4);

    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn corrupt_or_wrong_schema_cache_file_falls_back_cleanly_without_panicking() {
    with_warn_subscriber(|| {
        let path = temp_cache_path("corrupt");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, "{not valid json!!!").unwrap();

        let cache = CalibrationCache::new(CalibrationCacheConfig {
            cache_path: path.clone(),
            ttl_secs: 3600,
            enabled: true,
        });
        let probe = CountingProbe::ok(300.0, 192.0);
        let key = sample_key("560.35.03", "P0");

        let out = cache.load_or_probe(&key, &probe, 5_000);
        assert_eq!(out.source, CalibrationSource::ProbedAndCached);
        assert_eq!(probe.call_count(), 1);

        // Wrong schema version also triggers clean re-probe.
        std::fs::write(&path, r#"{"schema_version":999,"entries":[]}"#).unwrap();
        let out2 = cache.load_or_probe(&key, &probe, 5_100);
        assert_eq!(out2.source, CalibrationSource::ProbedAndCached);
        assert_eq!(probe.call_count(), 2);

        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    });
}

#[test]
fn disabled_cache_or_failing_probe_returns_uncalibrated_defaults() {
    with_warn_subscriber(|| {
        let path = temp_cache_path("disabled-fail");
        let key = sample_key("560.35.03", "P2");
        let probe = CountingProbe::failing();

        let disabled = CalibrationCache::new(CalibrationCacheConfig {
            cache_path: path.clone(),
            ttl_secs: 3600,
            enabled: false,
        });
        let d_out = disabled.load_or_probe(&key, &probe, 1_000);
        assert_eq!(d_out.source, CalibrationSource::DisabledDefault);
        assert_eq!(probe.call_count(), 0);
        assert_eq!(
            d_out.metrics,
            CalibrationMetrics::uncalibrated_default("P2")
        );

        let enabled = CalibrationCache::new(CalibrationCacheConfig {
            cache_path: path.clone(),
            ttl_secs: 3600,
            enabled: true,
        });
        let f_out = enabled.load_or_probe(&key, &probe, 1_000);
        assert_eq!(f_out.source, CalibrationSource::ProbeFailedDefault);
        assert_eq!(probe.call_count(), 1);
        assert_eq!(
            f_out.metrics,
            CalibrationMetrics::uncalibrated_default("P2")
        );

        let err_msg = CalibrationError::ProbeFailed("timeout".to_string()).to_string();
        assert!(err_msg.contains("timeout"));

        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    });
}

#[test]
fn write_error_degrades_to_probed_uncached_without_panicking() {
    with_warn_subscriber(|| {
        let dir_as_file = temp_cache_path("write-err");
        std::fs::create_dir_all(&dir_as_file).unwrap();

        let cache = CalibrationCache::new(CalibrationCacheConfig {
            cache_path: dir_as_file.clone(),
            ttl_secs: 3600,
            enabled: true,
        });
        let probe = CountingProbe::ok(250.0, 180.0);
        let key = sample_key("560.35.03", "P2");

        let out = cache.load_or_probe(&key, &probe, 9_000);
        assert_eq!(out.source, CalibrationSource::ProbedUncachedOnWriteError);
        assert!((out.metrics.mem_bw_gbps - 180.0).abs() < 1e-3);

        let _ = std::fs::remove_dir_all(dir_as_file.parent().unwrap());
    });
}
