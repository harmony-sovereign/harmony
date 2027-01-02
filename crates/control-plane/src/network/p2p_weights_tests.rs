use super::*;
use crate::network::tests::{fast_cfg, seed_addr, start_with};
use crate::transport::RequestHandler;
use async_trait::async_trait;
use protocol::{LayerRange, Message, PeerId, RpcErrorCode, ShardChunkResponse};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

struct CorruptChunkHandler {
    catalog: Arc<LocalShardCatalog>,
    corrupted_sent: AtomicBool,
}

#[async_trait]
impl RequestHandler for CorruptChunkHandler {
    async fn handle(&self, _from: &PeerId, request: Message) -> Message {
        match request {
            Message::ShardManifestRequest(req) => {
                Message::ShardManifestResponse(self.catalog.handle_manifest_request(&req))
            }
            Message::ShardChunkRequest(req) => match self.catalog.handle_chunk_request(&req) {
                Ok(mut resp) => {
                    if !resp.data.is_empty() {
                        let mut tampered = resp.data.to_vec();
                        tampered[0] ^= 0xFF;
                        resp.data = bytes::Bytes::from(tampered);
                        self.corrupted_sent.store(true, Ordering::SeqCst);
                    }
                    Message::ShardChunkResponse(ShardChunkResponse { ..resp })
                }
                Err(msg) => Message::error(RpcErrorCode::BadRequest, msg),
            },
            _ => Message::error(RpcErrorCode::Unsupported, "unused"),
        }
    }
}

fn temp_shard_dir(label: &str) -> PathBuf {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "harmony-p2p-{label}-{}-{stamp}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[tokio::test]
async fn test_p2p_blake3_shard_swarming_verifies_chunks_and_rejects_corrupted_peer() {
    let dir_a = temp_shard_dir("peer-a");
    let dir_b = temp_shard_dir("peer-b");
    let dir_c = temp_shard_dir("peer-c");

    let model_id = "org/model-test";
    let shard_name = "model-00001-of-00002.safetensors";
    let total_len = (P2P_SHARD_CHUNK_BYTES as usize) * 2 + 12345;
    let payload: Vec<u8> = (0..total_len).map(|i| ((i * 31 + 7) % 251) as u8).collect();
    let shard_a = dir_a.join(shard_name);
    let shard_b = dir_b.join(shard_name);
    std::fs::write(&shard_a, &payload).unwrap();
    std::fs::write(&shard_b, &payload).unwrap();

    // Peer A: honest catalog served via ControlPlaneNetwork default handler.
    let peer_a = start_with(fast_cfg()).await;
    peer_a
        .shard_catalog()
        .register_shard(model_id, shard_name, shard_a.clone())
        .unwrap();

    // Peer B: Byzantine peer whose catalog returns valid manifest but tampers chunk bytes.
    let corrupt_catalog = Arc::new(LocalShardCatalog::new());
    corrupt_catalog
        .register_shard(model_id, shard_name, shard_b)
        .unwrap();
    let corrupt_handler = Arc::new(CorruptChunkHandler {
        catalog: corrupt_catalog,
        corrupted_sent: AtomicBool::new(false),
    });
    let peer_b = ControlPlaneNetwork::start(fast_cfg(), corrupt_handler)
        .await
        .unwrap();

    // Peer C connects to Peer B first, then Peer A.
    let peer_c = start_with(fast_cfg()).await;
    peer_c.connect_bootstrap(&seed_addr(&peer_b)).await.unwrap();
    peer_c.connect_bootstrap(&seed_addr(&peer_a)).await.unwrap();
    peer_c.set_local_capability(crate::network::tests::capability(
        peer_c.local_peer_id(),
        LayerRange { start: 0, end: 8 },
    ));
    peer_b.set_local_capability(crate::network::tests::capability(
        peer_b.local_peer_id(),
        LayerRange { start: 0, end: 8 },
    ));
    peer_a.set_local_capability(crate::network::tests::capability(
        peer_a.local_peer_id(),
        LayerRange { start: 0, end: 8 },
    ));
    peer_c.register_with_bootstrap().await.unwrap();

    // Path traversal shard names must be refused locally and remotely.
    assert!(peer_a
        .shard_catalog()
        .register_shard(model_id, "../escape.safetensors", shard_a.clone())
        .is_err());
    assert!(peer_c
        .fetch_shard_p2p(
            model_id,
            "../escape.safetensors",
            &dir_c.join("bad.safetensors"),
            &[],
        )
        .await
        .is_err());

    let dest = dir_c.join(shard_name);
    let ok = peer_c
        .fetch_shard_p2p(model_id, shard_name, &dest, &[])
        .await
        .unwrap();
    assert!(ok, "Peer C should recover shard from honest Peer A");
    assert_eq!(std::fs::read(&dest).unwrap(), payload);
    assert!(
        !dest.with_extension("safetensors.part").exists(),
        ".safetensors.part must be atomically renamed away on completion"
    );

    peer_c.shutdown().await;
    peer_b.shutdown().await;
    peer_a.shutdown().await;
    let _ = std::fs::remove_dir_all(dir_a);
    let _ = std::fs::remove_dir_all(dir_b);
    let _ = std::fs::remove_dir_all(dir_c);
}

#[test]
fn test_manifest_is_consistent_enforces_bounds_and_rejects_oom_manifests() {
    let valid_min_chunk = ShardManifestResponse {
        available: true,
        total_bytes: u64::from(MIN_P2P_CHUNK_BYTES),
        chunk_size: MIN_P2P_CHUNK_BYTES,
        root_blake3: [1u8; 32],
        chunk_blake3_hashes: vec![[2u8; 32]],
    };
    assert!(manifest_is_consistent(&valid_min_chunk));

    let valid_max_chunk = ShardManifestResponse {
        available: true,
        total_bytes: u64::from(MAX_P2P_CHUNK_BYTES) * 2 + 17,
        chunk_size: MAX_P2P_CHUNK_BYTES,
        root_blake3: [1u8; 32],
        chunk_blake3_hashes: vec![[2u8; 32]; 3],
    };
    assert!(manifest_is_consistent(&valid_max_chunk));

    let valid_max_shard = ShardManifestResponse {
        available: true,
        total_bytes: MAX_SHARD_BYTES,
        chunk_size: P2P_SHARD_CHUNK_BYTES,
        root_blake3: [1u8; 32],
        chunk_blake3_hashes: vec![[2u8; 32]; MAX_P2P_CHUNKS],
    };
    assert!(manifest_is_consistent(&valid_max_shard));

    // Exact HARM-SEC-032 OOM exploit: 4 TiB / u32::MAX = 1025 chunks.
    let four_tib: u64 = 4 * 1024 * 1024 * 1024 * 1024;
    let oom_4tib = ShardManifestResponse {
        available: true,
        total_bytes: four_tib,
        chunk_size: u32::MAX,
        root_blake3: [0xAB; 32],
        chunk_blake3_hashes: vec![[0xCD; 32]; four_tib.div_ceil(u64::from(u32::MAX)) as usize],
    };
    assert!(!manifest_is_consistent(&oom_4tib));

    // Exceeds MAX_SHARD_BYTES even with valid 4 MiB chunk size.
    let over_max_bytes = MAX_SHARD_BYTES + 1;
    let over_shard = ShardManifestResponse {
        available: true,
        total_bytes: over_max_bytes,
        chunk_size: MAX_P2P_CHUNK_BYTES,
        root_blake3: [3u8; 32],
        chunk_blake3_hashes: vec![
            [4u8; 32];
            over_max_bytes.div_ceil(u64::from(MAX_P2P_CHUNK_BYTES)) as usize
        ],
    };
    assert!(!manifest_is_consistent(&over_shard));

    // chunk_size below 64 KiB must be rejected.
    for bad_chunk in [0u32, 1, MIN_P2P_CHUNK_BYTES - 1] {
        let m = ShardManifestResponse {
            available: true,
            total_bytes: u64::from(bad_chunk.max(1)),
            chunk_size: bad_chunk,
            root_blake3: [5u8; 32],
            chunk_blake3_hashes: vec![[6u8; 32]],
        };
        assert!(
            !manifest_is_consistent(&m),
            "chunk_size {bad_chunk} should be rejected"
        );
    }

    // chunk_size above 4 MiB must be rejected.
    for bad_chunk in [MAX_P2P_CHUNK_BYTES + 1, u32::MAX] {
        let m = ShardManifestResponse {
            available: true,
            total_bytes: u64::from(bad_chunk),
            chunk_size: bad_chunk,
            root_blake3: [5u8; 32],
            chunk_blake3_hashes: vec![[6u8; 32]],
        };
        assert!(
            !manifest_is_consistent(&m),
            "chunk_size {bad_chunk} should be rejected"
        );
    }

    // More than 65_536 chunks must be rejected even when total_bytes <= MAX_SHARD_BYTES.
    let too_many_chunks = MAX_P2P_CHUNKS + 1;
    let m_many = ShardManifestResponse {
        available: true,
        total_bytes: (too_many_chunks as u64) * u64::from(MIN_P2P_CHUNK_BYTES),
        chunk_size: MIN_P2P_CHUNK_BYTES,
        root_blake3: [7u8; 32],
        chunk_blake3_hashes: vec![[8u8; 32]; too_many_chunks],
    };
    assert!(!manifest_is_consistent(&m_many));

    assert!(!manifest_is_consistent(&ShardManifestResponse {
        available: false,
        ..valid_min_chunk.clone()
    }));
    assert!(!manifest_is_consistent(&ShardManifestResponse {
        total_bytes: 0,
        chunk_blake3_hashes: vec![],
        ..valid_min_chunk.clone()
    }));
    assert!(!manifest_is_consistent(&ShardManifestResponse {
        chunk_blake3_hashes: vec![[2u8; 32]; 2],
        ..valid_min_chunk
    }));
}

struct MaliciousManifestHandler {
    manifest: ShardManifestResponse,
    chunk_requested: AtomicBool,
}

#[async_trait]
impl RequestHandler for MaliciousManifestHandler {
    async fn handle(&self, _from: &PeerId, request: Message) -> Message {
        match request {
            Message::ShardManifestRequest(_) => {
                Message::ShardManifestResponse(self.manifest.clone())
            }
            Message::ShardChunkRequest(_) => {
                self.chunk_requested.store(true, Ordering::SeqCst);
                Message::error(RpcErrorCode::BadRequest, "unexpected chunk request")
            }
            _ => Message::error(RpcErrorCode::Unsupported, "unused"),
        }
    }
}

#[tokio::test]
async fn test_fetch_shard_p2p_rejects_oversized_4tib_manifest_without_oom_or_part_file() {
    let dir_c = temp_shard_dir("oom-client");
    let four_tib: u64 = 4 * 1024 * 1024 * 1024 * 1024;
    let malicious_4tib = Arc::new(MaliciousManifestHandler {
        manifest: ShardManifestResponse {
            available: true,
            total_bytes: four_tib,
            chunk_size: u32::MAX,
            root_blake3: [0xAB; 32],
            chunk_blake3_hashes: vec![[0xCD; 32]; four_tib.div_ceil(u64::from(u32::MAX)) as usize],
        },
        chunk_requested: AtomicBool::new(false),
    });

    let over_max = MAX_SHARD_BYTES + 4096;
    let malicious_over_max = Arc::new(MaliciousManifestHandler {
        manifest: ShardManifestResponse {
            available: true,
            total_bytes: over_max,
            chunk_size: MAX_P2P_CHUNK_BYTES,
            root_blake3: [0x11; 32],
            chunk_blake3_hashes: vec![
                [0x22; 32];
                over_max.div_ceil(u64::from(MAX_P2P_CHUNK_BYTES)) as usize
            ],
        },
        chunk_requested: AtomicBool::new(false),
    });

    let peer_bad_1 = ControlPlaneNetwork::start(fast_cfg(), malicious_4tib.clone())
        .await
        .unwrap();
    let peer_bad_2 = ControlPlaneNetwork::start(fast_cfg(), malicious_over_max.clone())
        .await
        .unwrap();
    let peer_c = start_with(fast_cfg()).await;

    peer_c
        .connect_bootstrap(&seed_addr(&peer_bad_1))
        .await
        .unwrap();
    peer_c
        .connect_bootstrap(&seed_addr(&peer_bad_2))
        .await
        .unwrap();

    let dest = dir_c.join("model-00001-of-00002.safetensors");
    let ok = peer_c
        .fetch_shard_p2p(
            "org/oom-test",
            "model-00001-of-00002.safetensors",
            &dest,
            &[],
        )
        .await
        .unwrap();
    assert!(!ok, "malicious oversized manifests must be rejected");
    assert!(!malicious_4tib.chunk_requested.load(Ordering::SeqCst));
    assert!(!malicious_over_max.chunk_requested.load(Ordering::SeqCst));
    assert!(!dest.exists());
    assert!(!dest.with_extension("safetensors.part").exists());

    peer_c.shutdown().await;
    peer_bad_1.shutdown().await;
    peer_bad_2.shutdown().await;
    let _ = std::fs::remove_dir_all(dir_c);
}

struct BadRootManifestHandler {
    catalog: Arc<LocalShardCatalog>,
}

#[async_trait]
impl RequestHandler for BadRootManifestHandler {
    async fn handle(&self, _from: &PeerId, request: Message) -> Message {
        match request {
            Message::ShardManifestRequest(req) => {
                let mut resp = self.catalog.handle_manifest_request(&req);
                if resp.available {
                    resp.root_blake3[0] ^= 0xFF;
                }
                Message::ShardManifestResponse(resp)
            }
            Message::ShardChunkRequest(req) => match self.catalog.handle_chunk_request(&req) {
                Ok(resp) => Message::ShardChunkResponse(resp),
                Err(msg) => Message::error(RpcErrorCode::BadRequest, msg),
            },
            _ => Message::error(RpcErrorCode::Unsupported, "unused"),
        }
    }
}

#[tokio::test]
async fn test_fetch_shard_p2p_streams_to_part_and_cleans_up_on_root_mismatch() {
    let dir_a = temp_shard_dir("bad-root-src");
    let dir_c = temp_shard_dir("bad-root-dst");
    let model_id = "org/bad-root-test";
    let shard_name = "model-00001-of-00001.safetensors";
    let payload: Vec<u8> = (0..(P2P_SHARD_CHUNK_BYTES as usize + 512))
        .map(|i| (i % 251) as u8)
        .collect();
    let shard_a = dir_a.join(shard_name);
    std::fs::write(&shard_a, &payload).unwrap();

    let catalog = Arc::new(LocalShardCatalog::new());
    catalog
        .register_shard(model_id, shard_name, shard_a)
        .unwrap();
    let handler = Arc::new(BadRootManifestHandler { catalog });
    let peer_a = ControlPlaneNetwork::start(fast_cfg(), handler)
        .await
        .unwrap();
    let peer_c = start_with(fast_cfg()).await;
    peer_c.connect_bootstrap(&seed_addr(&peer_a)).await.unwrap();

    let dest = dir_c.join(shard_name);
    let ok = peer_c
        .fetch_shard_p2p(model_id, shard_name, &dest, &[])
        .await
        .unwrap();
    assert!(!ok, "mismatched root_blake3 must fail verification");
    assert!(!dest.exists());
    assert!(
        !dest.with_extension("safetensors.part").exists(),
        "incomplete .safetensors.part must be cleaned up on root mismatch"
    );

    peer_c.shutdown().await;
    peer_a.shutdown().await;
    let _ = std::fs::remove_dir_all(dir_a);
    let _ = std::fs::remove_dir_all(dir_c);
}

#[test]
fn is_valid_shard_name_accepts_gguf_and_safetensors_and_rejects_traversal() {
    assert!(is_valid_shard_name("model-00001-of-00002.safetensors"));
    assert!(is_valid_shard_name("Qwen2.5-7B-Instruct-Q4_K_M.gguf"));
    assert!(is_valid_shard_name("model-00001-of-00003.gguf"));
    assert!(!is_valid_shard_name(".gguf"));
    assert!(!is_valid_shard_name(".hidden.gguf"));
    assert!(!is_valid_shard_name("../escape.gguf"));
    assert!(!is_valid_shard_name("sub/model.gguf"));
    assert!(!is_valid_shard_name("model.bin"));
}

/// A coordinator pin with the right shard name and byte length but the wrong root must
/// beat a perfectly self-consistent donor: `total_bytes` and the registration-level
/// `total_layers` / `vocab_fingerprint` gates all agree, only the BLAKE3 root differs.
#[tokio::test]
async fn test_fetch_shard_p2p_rejects_root_that_differs_from_the_pin_even_when_totals_and_vocab_match(
) {
    let dir_a = temp_shard_dir("pinned-src");
    let dir_c = temp_shard_dir("pinned-dst");
    let model_id = "org/pinned-model";
    let shard_name = "model-00001-of-00002.safetensors";
    let payload: Vec<u8> = (0..(P2P_SHARD_CHUNK_BYTES as usize + 777))
        .map(|i| ((i * 17 + 5) % 251) as u8)
        .collect();
    let shard_a = dir_a.join(shard_name);
    std::fs::write(&shard_a, &payload).unwrap();

    let peer_a = start_with(fast_cfg()).await;
    peer_a
        .shard_catalog()
        .register_shard(model_id, shard_name, shard_a.clone())
        .unwrap();
    let peer_c = start_with(fast_cfg()).await;
    peer_c.connect_bootstrap(&seed_addr(&peer_a)).await.unwrap();

    let true_root = *blake3::hash(&payload).as_bytes();
    let mut wrong_root = true_root;
    wrong_root[0] ^= 0xFF;

    // Same name, same length, different root: the donor is self-consistent but not pinned.
    let mismatched_pin = vec![protocol::ShardRootPin {
        shard_name: shard_name.to_string(),
        total_bytes: payload.len() as u64,
        root_blake3: wrong_root,
    }];
    let dest = dir_c.join(shard_name);
    let rejected = peer_c
        .fetch_shard_p2p(model_id, shard_name, &dest, &mismatched_pin)
        .await
        .unwrap();
    assert!(
        !rejected,
        "a donor whose verified BLAKE3 root disagrees with the pin must be rejected"
    );
    assert!(!dest.exists());
    assert!(
        !dest.with_extension("safetensors.part").exists(),
        "a rejected pinned transfer must not leave a .part file"
    );

    // With the true root pinned the very same donor is accepted.
    let good_pin = vec![protocol::ShardRootPin {
        shard_name: shard_name.to_string(),
        total_bytes: payload.len() as u64,
        root_blake3: true_root,
    }];
    let accepted = peer_c
        .fetch_shard_p2p(model_id, shard_name, &dest, &good_pin)
        .await
        .unwrap();
    assert!(accepted, "the pinned root must be accepted");
    assert_eq!(std::fs::read(&dest).unwrap(), payload);

    peer_c.shutdown().await;
    peer_a.shutdown().await;
    let _ = std::fs::remove_dir_all(dir_a);
    let _ = std::fs::remove_dir_all(dir_c);
}

/// With a non-empty pin set, a shard that is not pinned is refused outright — the
/// joiner never falls back to an unpinned transfer just because the donor is reachable.
#[tokio::test]
async fn test_fetch_shard_p2p_rejects_shard_missing_from_non_empty_pin_set() {
    let dir_a = temp_shard_dir("unpinned-src");
    let dir_c = temp_shard_dir("unpinned-dst");
    let model_id = "org/pinned-model";
    let shard_name = "model-00001-of-00002.safetensors";
    let payload: Vec<u8> = (0..(P2P_SHARD_CHUNK_BYTES as usize + 321))
        .map(|i| ((i * 13 + 3) % 251) as u8)
        .collect();
    let shard_a = dir_a.join(shard_name);
    std::fs::write(&shard_a, &payload).unwrap();

    let peer_a = start_with(fast_cfg()).await;
    peer_a
        .shard_catalog()
        .register_shard(model_id, shard_name, shard_a.clone())
        .unwrap();
    let peer_c = start_with(fast_cfg()).await;
    peer_c.connect_bootstrap(&seed_addr(&peer_a)).await.unwrap();

    // A non-empty pin set that only covers a *different* shard.
    let pins = vec![protocol::ShardRootPin {
        shard_name: "model-00002-of-00002.safetensors".to_string(),
        total_bytes: 1024,
        root_blake3: [9u8; 32],
    }];
    let dest = dir_c.join(shard_name);
    let fetched = peer_c
        .fetch_shard_p2p(model_id, shard_name, &dest, &pins)
        .await
        .unwrap();
    assert!(
        !fetched,
        "a shard absent from a non-empty pin set must not be fetched unpinned"
    );
    assert!(!dest.exists());
    assert!(!dest.with_extension("safetensors.part").exists());

    // The identical transfer succeeds once the pin set is empty (unpinned dev swarms).
    let fetched_unpinned = peer_c
        .fetch_shard_p2p(model_id, shard_name, &dest, &[])
        .await
        .unwrap();
    assert!(fetched_unpinned, "an empty pin set keeps the unpinned path");
    assert_eq!(std::fs::read(&dest).unwrap(), payload);

    peer_c.shutdown().await;
    peer_a.shutdown().await;
    let _ = std::fs::remove_dir_all(dir_a);
    let _ = std::fs::remove_dir_all(dir_c);
}
