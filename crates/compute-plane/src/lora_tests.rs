//! Unit tests for hot-swappable LoRA & DoRA linear deltas and byte-bounded LRU registry.

use super::*;
use candle_core::{Device, Tensor};
use protocol::{AdapterDescriptor, LayerRange};
use serde_json::json;

fn build_safetensors(tensors: &[(&str, &[usize], &[f32])]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for &(name, shape, values) in tensors {
        let start = data.len();
        for &v in values {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let end = data.len();
        header.insert(
            name.to_string(),
            json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, end]
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut out = Vec::with_capacity(8 + header_bytes.len() + data.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&data);
    out
}

fn make_descriptor(id: &str, rank: u16, alpha: f32, bytes: &[u8]) -> AdapterDescriptor {
    AdapterDescriptor {
        adapter_id: id.to_string(),
        base_model: "tiny-llama".to_string(),
        rank,
        alpha,
        is_dora: false,
        blake3_hex: format!("fake-{id}"),
        byte_len: bytes.len() as u64,
    }
}

#[test]
fn test_lora_linear_delta_matches_closed_form_wx_plus_alpha_over_r_b_ax() {
    let device = Device::Cpu;

    // Input x: [1, 3, 8]
    let x_vals: Vec<f32> = (0..24).map(|i| (i as f32 - 12.0) * 0.1).collect();
    let x = Tensor::from_vec(x_vals.clone(), (1, 3, 8), &device).unwrap();

    // Frozen base weight W: [8, 8] (stored as [in, out] for x @ W)
    let w_vals: Vec<f32> = (0..64)
        .map(|i| ((i * 7) % 19) as f32 * 0.05 - 0.4)
        .collect();
    let w = Tensor::from_vec(w_vals.clone(), (8, 8), &device).unwrap();
    let w_snapshot = w.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let base_out = x.broadcast_matmul(&w).unwrap();

    // Rank-2 A: [2, 8], B: [8, 2], alpha = 4.0 -> scaling = 2.0
    let a_vals: Vec<f32> = (0..16).map(|i| (i as f32 + 1.0) * 0.05).collect();
    let b_vals: Vec<f32> = (0..16).map(|i| ((16 - i) as f32) * 0.03 - 0.2).collect();
    let st_a = build_safetensors(&[
        (
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
            &[2, 8],
            &a_vals,
        ),
        (
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
            &[8, 2],
            &b_vals,
        ),
    ]);
    let desc_a = make_descriptor("adapter-a", 2, 4.0, &st_a);

    // Compute analytical W x + 2.0 * (x @ A^T) @ B^T
    let a_t = Tensor::from_vec(a_vals.clone(), (2, 8), &device)
        .unwrap()
        .t()
        .unwrap()
        .contiguous()
        .unwrap();
    let b_t = Tensor::from_vec(b_vals.clone(), (8, 2), &device)
        .unwrap()
        .t()
        .unwrap()
        .contiguous()
        .unwrap();
    let expected = base_out
        .add(
            &(x.broadcast_matmul(&a_t)
                .unwrap()
                .broadcast_matmul(&b_t)
                .unwrap()
                * 2.0)
                .unwrap(),
        )
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();

    // Tensor memory for one rank-2 (2*8 + 8*2) f32 pair = 32 * 4 = 128 bytes.
    // Set max_bytes = 192 so 1 adapter fits, while inserting a 2nd triggers LRU eviction!
    let mut reg = LoraAdapterRegistry::new(192);
    reg.register_safetensors_bytes(
        desc_a.clone(),
        &st_a,
        LayerRange::new(0, 2).unwrap(),
        &device,
    )
    .unwrap();

    let delta = reg
        .get_delta("adapter-a", 0, LoraTarget::Q)
        .expect("delta loaded for layer 0 Q");
    let actual = delta
        .apply(&x, None, base_out.clone())
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();

    for (a, e) in actual.iter().zip(expected.iter()) {
        assert!(
            (a - e).abs() <= 1e-5,
            "LoRA output mismatch: actual={a}, expected={e}"
        );
    }
    // Base weight W must remain completely unmutated.
    assert_eq!(
        w.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
        w_snapshot
    );

    // Register a second adapter -> LRU evicts adapter-a because max_bytes = 192 < 256.
    let st_b = build_safetensors(&[
        (
            "model.layers.0.self_attn.q_proj.lora_A.weight",
            &[2, 8],
            &a_vals,
        ),
        (
            "model.layers.0.self_attn.q_proj.lora_B.weight",
            &[8, 2],
            &b_vals,
        ),
    ]);
    let desc_b = make_descriptor("adapter-b", 2, 4.0, &st_b);
    reg.register_safetensors_bytes(desc_b, &st_b, LayerRange::new(0, 2).unwrap(), &device)
        .unwrap();

    assert!(
        reg.get_delta("adapter-a", 0, LoraTarget::Q).is_none(),
        "LRU eviction must drop oldest adapter-a when max_bytes is exceeded"
    );
    assert!(reg.get_delta("adapter-b", 0, LoraTarget::Q).is_some());
    assert_eq!(reg.active_adapters().len(), 1);
    assert_eq!(reg.active_adapters()[0].adapter_id, "adapter-b");
}

#[test]
fn test_parse_safetensors_slice_rejects_shape_and_offset_overflow() {
    let device = Device::Cpu;
    let slice = LayerRange::new(0, 2).unwrap();
    let make_raw = |header: serde_json::Value, data: &[u8]| -> Vec<u8> {
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + data.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(data);
        out
    };

    // 1. Shape element multiplication overflow: (1 << 62) * 4 == 0 mod 2^64
    let shape_overflow = make_raw(
        json!({
            "model.layers.0.self_attn.q_proj.lora_A.weight": {
                "dtype": "F32",
                "shape": [4_611_686_018_427_387_904u64, 4u64],
                "data_offsets": [0u64, 0u64]
            }
        }),
        &[],
    );
    assert!(parse_safetensors_slice(&shape_overflow, slice, &device).is_err());

    // 2. elements * width overflow: (1 << 62) * 4 == 0 mod 2^64
    let width_overflow = make_raw(
        json!({
            "model.layers.0.self_attn.q_proj.lora_A.weight": {
                "dtype": "F32",
                "shape": [4_611_686_018_427_387_904u64],
                "data_offsets": [0u64, 0u64]
            }
        }),
        &[],
    );
    assert!(parse_safetensors_slice(&width_overflow, slice, &device).is_err());

    // 3. data_offsets u64 addition wraparound (data_start + u64::MAX would wrap)
    let offset_overflow = make_raw(
        json!({
            "model.layers.0.self_attn.q_proj.lora_A.weight": {
                "dtype": "F32",
                "shape": [1u64],
                "data_offsets": [u64::MAX - 3, u64::MAX]
            }
        }),
        &[0u8; 4],
    );
    assert!(parse_safetensors_slice(&offset_overflow, slice, &device).is_err());
}

#[test]
fn test_register_safetensors_file_enforces_path_containment_symlinks_and_sha256() {
    let device = Device::Cpu;
    let slice = LayerRange::new(0, 2).unwrap();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let root =
        std::env::temp_dir().join(format!("harmony-lora-sec-{}-{nanos}", std::process::id()));
    let adapter_dir = root.join("adapters");
    let outside_dir = root.join("outside");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&adapter_dir).unwrap();
    std::fs::create_dir_all(&outside_dir).unwrap();

    let st = build_safetensors(&[
        (
            "model.layers.0.self_attn.q_proj.lora_A.weight",
            &[2, 8],
            &[0.1; 16],
        ),
        (
            "model.layers.0.self_attn.q_proj.lora_B.weight",
            &[8, 2],
            &[0.2; 16],
        ),
    ]);
    let outside_file = outside_dir.join("escape.safetensors");
    std::fs::write(&outside_file, &st).unwrap();
    let local_file = adapter_dir.join("good.safetensors");
    std::fs::write(&local_file, &st).unwrap();

    let desc = make_descriptor("good", 2, 4.0, &st);
    let mut reg = LoraAdapterRegistry::new(1024 * 1024);

    // Reject path traversal
    assert!(reg
        .register_safetensors_file(
            &adapter_dir,
            "../outside/escape.safetensors",
            desc.clone(),
            slice,
            &device,
            &crate::path_safety::ModelLoadSecurity::default(),
        )
        .is_err());

    // Reject external symlink even when allow_symlinks = true
    let linked = adapter_dir.join("ext.safetensors");
    #[cfg(unix)]
    let linked_ok = std::os::unix::fs::symlink(&outside_file, &linked).is_ok();
    #[cfg(windows)]
    let linked_ok = std::os::windows::fs::symlink_file(&outside_file, &linked).is_ok();
    if linked_ok {
        assert!(reg
            .register_safetensors_file(
                &adapter_dir,
                "ext.safetensors",
                desc.clone(),
                slice,
                &device,
                &crate::path_safety::ModelLoadSecurity::default().with_allow_symlinks(true),
            )
            .is_err());
    }

    // Verify SHA256SUMS enforcement
    let good_sha = crate::path_safety::sha256_bytes_hex(&st);
    std::fs::write(
        adapter_dir.join("SHA256SUMS"),
        format!("{good_sha}  good.safetensors\n"),
    )
    .unwrap();
    let strict_sec = crate::path_safety::ModelLoadSecurity::default().with_require_checksums(true);
    assert!(reg
        .register_safetensors_file(
            &adapter_dir,
            "good.safetensors",
            desc.clone(),
            slice,
            &device,
            &strict_sec,
        )
        .is_ok());

    std::fs::write(
        adapter_dir.join("SHA256SUMS"),
        format!("{}  good.safetensors\n", "0".repeat(64)),
    )
    .unwrap();
    assert!(reg
        .register_safetensors_file(
            &adapter_dir,
            "good.safetensors",
            desc,
            slice,
            &device,
            &strict_sec,
        )
        .is_err());

    let _ = std::fs::remove_dir_all(&root);
}
