use super::*;

fn profile(avail_ram_mb: u32, free_vram_mb: u32) -> HardwareProfile {
    HardwareProfile {
        total_ram_mb: avail_ram_mb * 2,
        available_ram_mb: avail_ram_mb,
        cpu_cores: 8,
        gpus: if free_vram_mb > 0 {
            vec![GpuInfo {
                vendor: GpuVendor::Nvidia,
                name: "Test GPU".into(),
                vram_total_mb: free_vram_mb,
                vram_free_mb: free_vram_mb,
                unified_memory: false,
            }]
        } else {
            vec![]
        },
        runtimes: vec![],
    }
}

#[test]
fn ram_defaults_to_half_of_available() {
    let r = resolve_pledge(&profile(16_000, 0), None, None);
    assert_eq!(
        r.pledge,
        ResourcePledge {
            ram_mb: 8_000,
            vram_mb: 0
        }
    );
    assert!(r.warnings.is_empty());
}

#[test]
fn explicit_caps_are_honoured_when_they_fit() {
    let r = resolve_pledge(&profile(16_000, 8_192), Some(4.0), Some(2.0));
    assert_eq!(
        r.pledge,
        ResourcePledge {
            ram_mb: 4096,
            vram_mb: 2048
        }
    );
    assert_eq!(r.pledge.budget_mb(), 6144);
    assert!(r.warnings.is_empty());
}

#[test]
fn oversized_requests_are_clamped_with_warnings() {
    let r = resolve_pledge(&profile(8_000, 4_000), Some(64.0), Some(24.0));
    assert_eq!(
        r.pledge,
        ResourcePledge {
            ram_mb: 8_000,
            vram_mb: 4_000
        }
    );
    assert_eq!(r.warnings.len(), 2);
}

#[test]
fn vram_without_gpu_is_zero_and_warns() {
    let r = resolve_pledge(&profile(8_000, 0), None, Some(4.0));
    assert_eq!(r.pledge.vram_mb, 0);
    assert_eq!(r.warnings.len(), 1);
}

#[test]
fn unified_memory_gpus_do_not_count_as_vram() {
    let mut p = profile(16_000, 0);
    p.gpus.push(GpuInfo {
        vendor: GpuVendor::Apple,
        name: "Apple Silicon (Metal)".into(),
        vram_total_mb: 32_000,
        vram_free_mb: 0,
        unified_memory: true,
    });
    assert_eq!(p.free_vram_mb(), 0);
    assert!(p.summary().contains("unified memory"));
}

#[test]
fn parses_nvidia_smi_output_including_commas_in_names() {
    let out = "NVIDIA GeForce RTX 4090, 24564, 23010\nNVIDIA A100-SXM4-40GB, MIG 1g.5gb, 4864, 4800\n\ngarbage line\n";
    let gpus = parse_nvidia_smi(out);
    assert_eq!(gpus.len(), 2);
    assert_eq!(gpus[0].name, "NVIDIA GeForce RTX 4090");
    assert_eq!(
        (gpus[0].vram_total_mb, gpus[0].vram_free_mb),
        (24564, 23010)
    );
    assert_eq!(gpus[1].name, "NVIDIA A100-SXM4-40GB, MIG 1g.5gb");
}

#[test]
fn parses_amd_sysfs_and_ignores_other_vendors() {
    let gib = 1024u64 * 1024 * 1024;
    let gpu = amd_gpu_from_sysfs(
        "card1",
        "0x1002\n",
        &format!("{}\n", 16 * gib),
        &format!("{}\n", 4 * gib),
    )
    .unwrap();
    assert_eq!((gpu.vram_total_mb, gpu.vram_free_mb), (16384, 12288));
    assert!(amd_gpu_from_sysfs("card0", "0x10de", "1", "0").is_none());
    assert!(amd_gpu_from_sysfs("card0", "0x1002", "nope", "0").is_none());
}

#[test]
fn compute_score_rewards_pledged_vram() {
    let p = profile(8_000, 8_192);
    let cpu_only = compute_score(
        &p,
        &ResourcePledge {
            ram_mb: 1,
            vram_mb: 0,
        },
    );
    let with_gpu = compute_score(
        &p,
        &ResourcePledge {
            ram_mb: 1,
            vram_mb: 8_192,
        },
    );
    assert!(with_gpu > cpu_only);
}

#[tokio::test]
async fn detects_real_ram_and_cores_without_probing() {
    let p = detect(ProbeOptions {
        gpus: false,
        runtimes: false,
        ..ProbeOptions::default()
    })
    .await;
    assert!(p.total_ram_mb > 0 && p.available_ram_mb > 0);
    assert!(p.available_ram_mb <= p.total_ram_mb);
    assert!(p.cpu_cores >= 1);
    assert!(p.gpus.is_empty() && p.runtimes.is_empty());
}

#[test]
fn resolve_specialization_respects_override_and_vram() {
    use crate::cli::NodeRoleArg;
    use protocol::ComputeSpecialization;

    let cpu_prof = profile(8_000, 0);
    let gpu_prof = profile(8_000, 8_192);
    let cpu_pledge = ResourcePledge {
        ram_mb: 2048,
        vram_mb: 0,
    };
    let gpu_pledge = ResourcePledge {
        ram_mb: 2048,
        vram_mb: 4096,
    };

    assert_eq!(
        resolve_specialization(NodeRoleArg::Auto, &cpu_prof, &cpu_pledge),
        ComputeSpecialization::Balanced
    );
    assert_eq!(
        resolve_specialization(NodeRoleArg::Auto, &gpu_prof, &gpu_pledge),
        ComputeSpecialization::PrefillHeavy
    );
    assert_eq!(
        resolve_specialization(NodeRoleArg::Decode, &gpu_prof, &gpu_pledge),
        ComputeSpecialization::DecodeHeavy
    );
    assert_eq!(
        resolve_specialization(NodeRoleArg::Prefill, &cpu_prof, &cpu_pledge),
        ComputeSpecialization::PrefillHeavy
    );
    assert_eq!(
        resolve_specialization(NodeRoleArg::Balanced, &gpu_prof, &gpu_pledge),
        ComputeSpecialization::Balanced
    );
}
